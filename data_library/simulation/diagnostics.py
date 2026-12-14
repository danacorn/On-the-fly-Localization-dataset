"""Independent signal-processing checks; no training-model predictions are used.

Angles are radians: polar elevation from +z, azimuth from +x towards +y.
SRP uses far-field microphone-pair delays in the *array's local frame*.
These simple estimators are sanity checks, not a tuned LOCATA benchmark.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def unit_vectors(doa):
    doa = np.asarray(doa)
    theta, phi = doa[..., 0], doa[..., 1]
    return np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), -1)


def angular_error(estimate, reference):
    return np.degrees(np.arccos(np.clip(np.sum(unit_vectors(estimate) * unit_vectors(reference), axis=-1), -1, 1)))


def schroeder_decay(rir, fs):
    """Energy decay curve and T20/T30 extrapolations; NaN if fit unavailable."""
    h = np.asarray(rir, dtype=np.float64)
    if h.ndim != 1 or not np.all(np.isfinite(h)):
        raise ValueError('A finite, one-dimensional impulse response is required')
    energy = np.cumsum(h[::-1] ** 2)[::-1]
    edc = 10 * np.log10(np.maximum(energy / max(energy[0], 1e-30), 1e-15))
    time = np.arange(len(h)) / fs
    out = {'time': time, 'edc_db': edc}
    for name, lower in [('t20', -25), ('t30', -35)]:
        mask = (edc <= -5) & (edc >= lower)
        if mask.sum() < 16 or time[mask][-1] <= time[mask][0]:
            out[name] = float('nan')
            out[name + '_r2'] = float('nan')
            continue
        slope, intercept = np.polyfit(time[mask], edc[mask], 1)
        residual = edc[mask] - (slope * time[mask] + intercept)
        out[name] = float(-60 / slope) if slope < 0 else float('nan')
        out[name + '_r2'] = float(1 - np.sum(residual ** 2) / max(np.sum((edc[mask] - edc[mask].mean()) ** 2), 1e-30))
    out['last_10ms_energy_fraction'] = float(np.sum(h[-max(1, int(fs * .01)):] ** 2) / max(energy[0], 1e-30))
    return out


def localize_phat(audio, mic_positions, fs=16000, c=343., nfft=1024,
                  hop=512, grid_degrees=5, oversample=8, frequency_range=(200, 7000)):
    """SRP-PHAT grid search plus independent GCC-PHAT least-squares estimate.

    Returns one estimate per STFT frame. GCC least squares is informative for
    full-rank arrays; rank-deficient arrays return NaN instead of inventing a
    direction. Quiet frames are also marked NaN. Multi-source input is allowed,
    but these baselines deliberately return only the dominant direction.
    """
    audio = np.asarray(audio, dtype=np.float64)
    mic = np.asarray(mic_positions, dtype=np.float64)
    if audio.ndim != 2 or mic.shape != (audio.shape[1], 3):
        raise ValueError('Expected audio [samples,microphones], geometry [microphones,3]')
    freq, times, stft = signal.stft(audio.T, fs=fs, window='hann', nperseg=nfft,
                                  noverlap=nfft-hop, nfft=nfft, boundary=None, padded=False)
    # [pair,frequency,frame], with X_i conj(X_j) -> positive lag for tau_i > tau_j.
    first, second = np.triu_indices(len(mic), 1)
    baselines = mic[first] - mic[second]
    cross = stft[first] * stft[second].conj()
    cross /= np.maximum(np.abs(cross), 1e-15)
    cross *= ((freq >= frequency_range[0]) & (freq <= min(fs/2, frequency_range[1])))[None, :, None]
    gcc = np.fft.irfft(cross, n=nfft*oversample, axis=1)
    theta = np.deg2rad(np.arange(0, 180. + grid_degrees/2, grid_degrees))
    phi = np.deg2rad(np.arange(-180, 180, grid_degrees))
    th, ph = np.meshgrid(theta, phi, indexing='ij')
    grid = np.stack((th.ravel(), ph.ravel()), -1)
    delays = -baselines @ unit_vectors(grid).T / c
    indices = np.rint(delays * fs * oversample).astype(int) % (nfft * oversample)
    response = np.zeros((len(grid), len(times)), np.float64)
    measured_delay = []
    for p in range(len(first)):
        response += gcc[p, indices[p], :]
        maxlag = int(np.ceil(np.linalg.norm(baselines[p]) / c * fs * oversample))
        lags = np.arange(-maxlag, maxlag+1)
        best = np.argmax(gcc[p, lags % (nfft*oversample), :], axis=0)
        measured_delay.append(lags[best] / (fs * oversample))
    best = np.argmax(response, axis=0)
    srp_doa = grid[best].copy()
    energy = np.mean(np.abs(stft) ** 2, axis=(0, 1))
    quiet = energy < max(1e-15, energy.max() * 1e-5)
    srp_doa[quiet] = np.nan
    gcc_doa = np.full_like(srp_doa, np.nan)
    if np.linalg.matrix_rank(baselines) == 3:
        vectors = np.linalg.lstsq(-baselines/c, np.asarray(measured_delay), rcond=None)[0].T
        norm = np.linalg.norm(vectors, axis=1)
        gcc_doa[:, 0] = np.arccos(np.clip(vectors[:, 2] / np.maximum(norm, 1e-12), -1, 1))
        gcc_doa[:, 1] = np.arctan2(vectors[:, 1], vectors[:, 0])
        gcc_doa[quiet | (norm < 1e-8)] = np.nan
    return dict(times=times, srp_doa=srp_doa, gcc_doa=gcc_doa,
                grid_doa=grid, response=response.T, energy=energy)


def trajectory_doa_at(times, geometry):
    """Interpolate a recipe's local source directions by unit vector, never angles."""
    knots = np.asarray(geometry['timestamps'])
    source = np.asarray(geometry['source_positions'])
    centers = np.asarray(geometry['array_centers'])
    rotation = np.asarray(geometry['rotations'])
    relative = np.einsum('kji,ksj->ksi', rotation, source - centers[:, None, :])
    interpolated = np.stack([np.stack([np.interp(times, knots, relative[:, s, axis])
                                       for axis in range(3)], -1) for s in range(source.shape[1])], 1)
    norm = np.linalg.norm(interpolated, axis=-1)
    return np.stack((np.arccos(np.clip(interpolated[..., 2] / np.maximum(norm, 1e-12), -1, 1)),
                     np.arctan2(interpolated[..., 1], interpolated[..., 0])), -1)
