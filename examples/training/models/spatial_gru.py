"""Example plug-in: waveform -> directions and speaker activity on the label clock."""
import torch
from torch import nn
from torch.nn import functional as F


class SpatialGRU(nn.Module):
    def __init__(self, *, context, hidden_size, bands, fft_length, stft_hop):
        super().__init__()
        self.window_length = context['segment_length']
        self.frame_step = context['segment_step']
        self.slots = context['max_sources']
        self.channels = context['microphone_count']
        self.nfft, self.hop, self.bands = fft_length, stft_hop, bands
        if not (0 < bands <= fft_length // 2 and 0 < stft_hop <= fft_length <= self.window_length):
            raise ValueError('Check bands, STFT hop, FFT length and label segment length')
        if self.frame_step % self.hop:
            raise ValueError('SpatialGRU requires segment_step to be a multiple of stft_hop')
        self.register_buffer('window', torch.hann_window(fft_length), persistent=False)
        features = bands * (2 * (self.channels - 1) + 1)
        self.encode = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, hidden_size), nn.GELU())
        self.temporal = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, self.slots * 4)

    # Keep complex STFT/IPD in eager PyTorch for variable-length recordings.
    @torch.compiler.disable
    def extract_features(self, audio):
        """Fixed, label-clock STFT/IPD features [batch, frames, features]."""
        batch, samples, channels = audio.shape
        if channels != self.channels or samples < self.window_length:
            raise ValueError('Check waveform [batch, samples, microphones] and segment_length')
        # STFT once per channel. Segment boundaries follow the dataset label clock.
        x = audio.transpose(1, 2).reshape(batch * channels, samples).float()
        spectrum = torch.stft(x, self.nfft, self.hop, window=self.window,
                              center=False, return_complex=True)[:, 1:, :]
        spectrum = spectrum.reshape(batch, channels, spectrum.shape[-2], -1)
        ref = spectrum[:, :1]
        cross = spectrum[:, 1:] * ref.conj()
        phat = cross / cross.abs().clamp_min(1e-6)
        features = torch.cat((ref.abs().log1p(), phat.real, phat.imag), dim=1)
        features = F.adaptive_avg_pool2d(features, (self.bands, features.size(-1)))
        width = 1 + (self.window_length - self.nfft) // self.hop
        frames = 1 + (samples - self.window_length) // self.frame_step
        features = features.unfold(-1, width, self.frame_step // self.hop)[..., :frames, :].mean(-1)
        return features.flatten(1, 2).transpose(1, 2)

    @torch.compiler.disable
    def _run_gru(self, encoded):
        # Run the native GRU between the compiled encoder and prediction head.
        hidden, _ = self.temporal(encoded)
        return hidden

    def forward_features(self, sequence):
        batch, frames = sequence.shape[:2]
        hidden = self._run_gru(self.encode(sequence))
        output = self.head(hidden).reshape(batch, frames, self.slots, 4).float()
        vectors = F.normalize(output[..., :3], dim=-1, eps=1e-6)
        x, y, z = vectors.unbind(-1)
        angles = torch.stack((torch.atan2(torch.hypot(x, y), z), torch.atan2(y, x)), -1)
        logits = output[..., 3]
        return {'doa': angles, 'activity': logits.sigmoid(), 'vectors': vectors, 'logits': logits}

    def forward(self, audio):
        return self.forward_features(self.extract_features(audio))


def build(**kwargs):
    return SpatialGRU(**kwargs)
