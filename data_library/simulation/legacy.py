"""Opt-in reader for user-owned historical FLOAT/PCM WAV + pickled .npz scene pairs."""
from collections import namedtuple
from dataclasses import replace
from pathlib import Path
import pickle

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


_ArraySetup = namedtuple('ArraySetup', 'arrayType orV mic_scale mic_pos mic_orV mic_pattern')


class _SceneUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Old scenes pickle Dataset.ArraySetup, an incidental dependency of the
        # original training program. Everything else uses ordinary trusted pickle.
        if name == 'ArraySetup' and module.rsplit('.', 1)[-1] in ('Dataset', 'Dataset_original', '__main__'):
            return _ArraySetup
        return super().find_class(module, name)


class TrustedLegacyDataset(Dataset):
    """Read explicitly trusted WAV/scene sidecars using original SRPDNN compact labels."""

    def __init__(self, path, config, mic_positions, *, trusted=False):
        if trusted is not True:
            raise ValueError('Legacy .npz files are executable Python pickles; only enable trusted=True for trusted files')
        self.path = Path(path)
        self.local_mics = np.array(mic_positions, dtype=np.float32)
        if not self.path.is_dir():
            raise FileNotFoundError(f'Legacy split directory not found: {self.path}')
        self.files = sorted(self.path.glob('*.wav'))[:config.count]
        if not self.files:
            raise ValueError(f'No legacy WAV samples selected in {self.path} (count={config.count})')
        self.config = replace(config, count=len(self.files))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        wav = self.files[index]
        audio, fs = sf.read(wav, dtype='float32', always_2d=True)
        cfg = self.config
        n = round(cfg.duration*cfg.fs)
        if audio.shape != (n, len(self.local_mics)) or fs != cfg.fs or not np.isfinite(audio).all():
            raise ValueError(f'{wav}: waveform shape, sample rate, or finite check failed')
        with wav.with_suffix('.npz').open('rb') as handle:
            scene = _SceneUnpickler(handle).load()
        setup = scene.get('array_setup')
        if hasattr(setup, 'mic_pos') and (
            np.shape(setup.mic_pos) != self.local_mics.shape or
            not np.allclose(setup.mic_pos, self.local_mics, rtol=0, atol=1e-7)
        ):
            raise ValueError(f'{wav}: legacy microphone topology/order differs')
        doa = np.asarray(scene['DOA'])
        vad = np.asarray(scene['mic_vad_sources'])
        if (doa.ndim != 3 or doa.shape[:2] != (n, 2) or not 1 <= doa.shape[2] <= cfg.max_sources or
            vad.ndim != 2 or vad.shape[1] != doa.shape[2] or len(vad) > n or
            not np.isfinite(doa).all() or not np.isfinite(vad).all() or np.any((vad < 0) | (vad > 1))):
            raise ValueError(f'{wav}: check DOA/VAD lengths and configured max_sources')
        window, step = cfg.segment_length, cfg.segment_step
        starts = range(0, n-window+1, step)
        sources = doa.shape[2]
        frame_doa = np.zeros((len(starts), 2, cfg.max_sources), dtype=np.float32)
        padded_vad = np.zeros((n,cfg.max_sources), dtype=np.float32)
        padded_vad[:len(vad),:sources] = vad
        # Match Segmenting_SRPDNN's branch-cut convention and per-source mean.
        for i, start in enumerate(starts):
            for source in range(sources):
                angles = np.array(doa[start:start+window,:,source], order='C', copy=True)
                if np.any(np.abs(np.diff(angles[:,1])) > np.pi):
                    angles[angles[:,1] < 0, 1] += 2*np.pi
                direction = angles.mean(axis=0)
                if direction[1] > np.pi:
                    direction[1] -= 2*np.pi
                frame_doa[i,:,source] = direction
        occupancy = torch.from_numpy(padded_vad).unfold(0, window, step).transpose(1,2).contiguous().mean(1)
        labels = dict(doa=frame_doa, vad_sources=occupancy.numpy(), num_sources=np.int64(sources))
        if scene.get('T60') is not None and np.size(scene['T60']) == 1:
            t60 = np.asarray(scene['T60']).item()
            if np.isfinite(t60):
                labels['t60_s'] = np.float32(t60)
        return audio, labels
