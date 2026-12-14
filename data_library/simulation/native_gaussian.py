"""Power-complementary partial diffuse extension of the Hybrid native RIR."""
import math

import numpy as np
import torch


def mix_native_gaussian_(h, distance, cfg, t60, seed, source_offset, workspace_bytes):
    """Mix into valid [K,S,M,L] samples in place. One carrier per scene/source/mic."""
    k, sources, mics, length = h.shape
    begin = math.ceil(cfg.fs * cfg.late_handoff_seconds)
    if length <= begin:
        return
    nref = max(1, round(cfg.fs * cfg.late_calibration_ms / 1000))
    nblend = max(1, round(cfg.fs * cfg.late_crossfade_ms / 1000))
    shift = cfg.common_jitter_samples + cfg.direct_jitter_fraction * (
        math.radians(cfg.jitter_phase_deg) * cfg.fs / (4 * math.pi * cfg.jitter_frequency_hz))
    guard = math.ceil(shift) + cfg.fractional_taps // 2 + 1
    # Each calibration window lies beyond the entire direct-path sinc support.
    cut = torch.ceil(distance * (cfg.fs / cfg.c)).to(torch.int64) + guard + nref
    cut.clamp_min_(begin)
    # A shorter fixed horizon must have exactly the same prefix as a long render.
    # Past-the-end cuts can never contribute to the returned samples.
    if nref >= length:
        return
    budget = int(workspace_bytes)
    item = h.element_size()
    rows = k * mics
    carrier_bytes = mics * (length-begin) * item
    calib_bytes = rows * nref * (8 + 3*item)
    if carrier_bytes + calib_bytes + rows*128 >= budget:
        raise MemoryError('Partial Gaussian late field exceeds RIR workspace; reduce the knot group or raise the RIR budget')
    chunk = max(1, min(length, (budget - carrier_bytes - calib_bytes) // (rows * 64)))
    frame = torch.arange(-nref, 0, device=h.device)
    rate = math.log(1000.) / (cfg.fs * t60)
    target_angle = math.asin(math.sqrt(cfg.hybrid_late_gaussian_fraction))
    for source in range(sources):
        window_end = cut[:, source]
        ref = (window_end[..., None] + frame).clamp_max(length-1)
        original = h[:, source]
        rms = original.gather(-1, ref).square().mean(-1).sqrt()
        # Do not attenuate native energy when its reflected reference is silent.
        # No artificial floor injects noise into otherwise silent paths.
        valid = (rms > 0) & (window_end < length)
        # Only the short transition has time-varying native gain. The remaining
        # tail is separable in time and pose, so it needs no K x M x L workspace.
        steady = min(length, int(window_end.max()) + nblend)
        noise_np = np.empty((mics, length-begin), dtype=np.float32)
        for channel in range(mics):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 8273, int(source_offset)+source, channel]))
            rng.standard_normal(length-begin, dtype=np.float32, out=noise_np[channel])
        noise = torch.as_tensor(noise_np, device=h.device)
        for first in range(begin, steady, chunk):
            stop = min(first + chunk, steady)
            times = torch.arange(first, stop, device=h.device)
            age = times - window_end[..., None]
            if nblend > 1:
                fraction = (age.to(h.dtype)/(nblend-1)).clamp_(0, 1)
            else:
                fraction = (age >= 0).to(h.dtype)
            phase = fraction * target_angle * valid[..., None]
            native = original[..., first:stop]
            gaussian = noise[:, first-begin:stop-begin] * torch.exp(-rate * age.clamp_min(0)) * rms[..., None]
            native.mul_(phase.cos()).addcmul_(gaussian, phase.sin())
        if steady < length:
            scale = rms * math.sin(target_angle) * torch.exp(-rate*(steady-window_end)) * valid
            native_gain = torch.where(valid, math.cos(target_angle), 1.).to(h.dtype)
            carrier = noise[:, steady-begin:]
            decay = torch.arange(length-steady, device=h.device, dtype=h.dtype).mul_(-rate).exp_()
            carrier.mul_(decay)
            original[...,steady:].mul_(native_gain[...,None]).addcmul_(scale[...,None],carrier)
