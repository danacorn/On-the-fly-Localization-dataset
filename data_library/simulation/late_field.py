"""Diffuse late-field experiments, shared by the FRAM and shoebox early fields.

Time is measured from emission. Early energy calibration is per knot, source
and microphone. The carrier is frozen in room coordinates, so rendering a
trajectory, a repeated pose or a source chunk never redraws the late field.
"""
import math

import numpy as np
import torch


def finish_rir(h, fs, samples=None, fade_ms=0.):
    """Crop/pad to the requested buffer size, then taper the actual buffer end."""
    if samples is None:
        samples = h.shape[-1]
    if isinstance(samples, bool) or int(samples) != samples or samples <= 0:
        raise ValueError('output_samples must be a positive integer')
    samples = int(samples)
    if h.shape[-1] < samples:
        h = torch.nn.functional.pad(h, (0, samples - h.shape[-1]))
    else:
        h = h[..., :samples]
    fade = min(samples, round(fs * fade_ms / 1000))
    if fade > 0:
        h = h.clone()
        window = (torch.cos(torch.linspace(0, math.pi, fade, device=h.device, dtype=h.dtype)) + 1) * .5
        window[-1] = 0.
        h[..., -fade:] *= window
    return h


def _innovations(seed_tuple, size, policy, device, dtype):
    rng = np.random.default_rng(np.random.SeedSequence(seed_tuple))
    if policy == 'gpu_diffuse':
        values = rng.logistic(0., math.sqrt(3)/math.pi, size)
    else:
        values = rng.standard_normal(size)
    return torch.as_tensor(values, device=device, dtype=dtype)


def _plane_carrier(mic, start, stop, seed, source, cfg):
    """Stationary sum of finite isotropic plane waves at moving receiver positions.

    Independent draws on the two sides of the world time origin allow any
    room position and preserve samples when a buffer or knot group is resized.
    Windowed sinc interpolation avoids nearest-sample phase jumps during motion.
    Finite sums of logistic carriers become more Gaussian as wave count increases.
    """
    device, dtype = mic.device, mic.dtype
    count = cfg.late_plane_waves
    rng = np.random.default_rng(np.random.SeedSequence([seed, 897, source]))
    unit = rng.standard_normal((count, 3))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    directions = torch.as_tensor(unit, device=device, dtype=dtype)
    # A homogeneous room-frame field has relative delay mic dot direction / c.
    offsets = -(mic @ directions.T) * (cfg.fs / cfg.c)
    taps = torch.arange(-4, 5, device=device)
    if device.type == 'cuda' and dtype == torch.float32 and count <= 32 and not (
            torch.is_grad_enabled() and offsets.requires_grad):
        from .fused_plane import triton
        if triton is not None:
            fused = _plane_carrier_cuda(offsets, taps, start, stop, seed, source, cfg)
            if fused is not None:
                return fused
    times = torch.arange(start, stop, device=device)
    output = mic.new_zeros((*mic.shape[:-1], stop-start))
    for w in range(count):
        shift = offsets[..., w]
        integer = shift.round().long()
        x = taps - (shift - integer.to(dtype))[..., None]
        weights = torch.sinc(x) * (.5 + .5*torch.cos(math.pi*x/5))
        weights /= weights.square().sum(dim=-1, keepdim=True).sqrt()
        lo = min(0, start + int(integer.min()) - 4)
        hi = max(0, stop + int(integer.max()) + 4)
        key = [seed, 929, source, w]
        neg = _innovations([*key, 0], -lo, cfg.late_policy, device, dtype).flip((0,))
        pos = _innovations([*key, 1], hi, cfg.late_policy, device, dtype)
        noise = torch.cat((neg, pos))
        indices = integer[..., None] + times - lo
        for j, tap in enumerate(range(-4, 5)):
            output.add_(noise[indices + tap] * weights[..., j, None])
    return output / math.sqrt(count)


def _plane_carrier_cuda(offsets, taps, start, stop, seed, source, cfg):
    from .fused_plane import plane_wave_sum

    integer = offsets.round().long()
    extrema = torch.stack((integer.amin((0, 1)), integer.amax((0, 1)))).cpu().numpy()
    lower = np.minimum(0, start + extrema[0] - 4)
    upper = np.maximum(0, stop + extrema[1] + 4)
    widths = upper - lower
    samples = stop - start
    rows = offsets.shape[0] * offsets.shape[1]
    # Preserve bounded storage for unusual room scales or short buffers.
    # The late field already budgets 64 bytes per row/sample for this work.
    if samples <= 0 or widths.sum() * 4 + offsets.numel() * 52 > rows * samples * 40:
        return None
    waves = []
    for w, (lo, hi) in enumerate(zip(lower, upper)):
        key = [seed, 929, source, w]
        waves.append(_innovations([*key, 0], int(-lo), cfg.late_policy, 'cpu', offsets.dtype).flip((0,)))
        waves.append(_innovations([*key, 1], int(hi), cfg.late_policy, 'cpu', offsets.dtype))
    signal = torch.cat(waves).to(offsets.device)
    origins = np.r_[0, np.cumsum(widths[:-1])] - lower + start
    origins = (integer + torch.as_tensor(origins, device=offsets.device)).contiguous()
    x = taps - (offsets - integer.to(offsets.dtype))[..., None]
    weights = torch.sinc(x) * (.5 + .5*torch.cos(math.pi*x/5))
    weights /= weights.square().sum(dim=-1, keepdim=True).sqrt()
    return plane_wave_sum(signal, origins, weights.contiguous(), samples)


def _calibrate(early, distance, cfg, t60):
    # Never use a large direct impulse to drive an otherwise silent diffuse tail.
    # Allow the complete direct FIR and both common and relative jitter ranges.
    max_shift = cfg.common_jitter_samples + cfg.direct_jitter_fraction * (
        math.radians(cfg.jitter_phase_deg)/(4*math.pi*cfg.jitter_frequency_hz) * cfg.fs)
    after_direct = (distance * (cfg.fs/cfg.c)).ceil().long() + math.ceil(max_shift) + cfg.fractional_taps//2 + 1
    nref = max(1, round(cfg.late_calibration_ms * cfg.fs / 1000))
    handoff = torch.maximum(torch.full_like(after_direct, math.ceil(cfg.fs*cfg.late_handoff_seconds)),
                            after_direct+nref)
    if cfg.late_policy == 'gpu_diffuse':
        handoff = handoff + handoff.remainder(2)
    length = early.shape[-1]
    cut = handoff.clamp(max=length)
    lo = (cut-nref).clamp_min(0).maximum(after_direct.clamp(max=length))
    # Bound any past-energy fallback to reflected samples. Cumulative *differences*
    # after a large direct arrival lose very weak reflections in float32; compute
    # the small variable window directly instead.
    indices = torch.arange(length, device=early.device)
    in_win = (indices >= lo[..., None]) & (indices < cut[..., None])
    power = early.square()
    e = (in_win*power).sum(-1)
    fallback = e == 0
    if fallback.any():
        past = (indices >= after_direct[..., None]) & (indices < cut[..., None]) & (power > 0)
        end = torch.where(past, indices+1, 0).amax(-1)
        fallback_lo = (end-nref).clamp_min(0).maximum(after_direct.clamp(max=length))
        prior = (indices >= fallback_lo[..., None]) & (indices < end[..., None])
        e = torch.where(fallback, (prior * power).sum(-1), e)
        lo, cut = torch.where(fallback,fallback_lo,lo), torch.where(fallback,end,cut)
    amp = (e / (cut-lo).clamp_min(1)).sqrt()
    # gpuRIR extrapolates from the observed window centre. In torch mode the
    # anchor is the end of the RMS window; a sparse-window fallback may be older.
    anchor = (lo+cut)*.5 if cfg.late_policy=='gpu_diffuse' else cut
    alpha = math.log(1000)/(t60*cfg.fs)
    scale = amp * torch.exp(-alpha * (handoff-anchor).clamp_min(0))
    return handoff, scale * (10 ** (cfg.late_level_db/20))


def apply_late_field(early, distance, mic, cfg, t60, seed, source_offset=0, output_samples=None):
    """Replace the late part of [K,S,M,L] with a calibrated stochastic field.

    A zero-energy calibration uses the last available reflected 10-ms window
    before handoff (or configured window width) and accounts for its age.
    If there was no reflected energy at all the geometric field is preserved
    for that source/receiver/knot. No arbitrary RMS floor injects reverberation.
    The output horizon of an unconstrained diffuse field reaches tail_db below
    handoff; explicit shorter horizons deliberately crop it.
    """
    if cfg.late_policy == 'native' or cfg.direct_only or t60 <= 0:
        return finish_rir(early, cfg.fs, output_samples, cfg.end_fade_ms)
    k, s, m, length = early.shape
    # Calibrate in slices to keep temporary masks and powers bounded even for
    # inputs that contain a full native tail. Only the prefix up to the latest
    # potential handoff is needed, independent of the requested output horizon.
    distance = torch.as_tensor(distance, device=early.device, dtype=early.dtype)
    mic = torch.as_tensor(mic, device=early.device, dtype=early.dtype)
    blocks = []
    budget = cfg.memory_budget_mb * 1024**2
    nref = max(1, round(cfg.late_calibration_ms * cfg.fs / 1000))
    shift = cfg.common_jitter_samples + cfg.direct_jitter_fraction * math.radians(cfg.jitter_phase_deg)*cfg.fs/(4*math.pi*cfg.jitter_frequency_hz)
    prefix = min(length, max(math.ceil(cfg.late_handoff_seconds * cfg.fs),
                             math.ceil(float(distance.max())*cfg.fs/cfg.c) + math.ceil(shift)
                             + cfg.fractional_taps//2 + nref + 3) + 2)
    calibrate_chunk = min(cfg.trajectory_chunk, max(1, int(budget*.15 / max(1, s*m*prefix*24))))
    for kc in range(0,k,calibrate_chunk):
        sl = slice(kc,kc+calibrate_chunk)
        blocks.append(_calibrate(early[sl,...,:prefix], distance[sl], cfg,t60))
    cut, scale = (torch.cat(arr,dim=0) for arr in zip(*blocks))
    samples = output_samples
    if samples is None:
        samples = max(length, int(cut.max()) + math.ceil(t60*cfg.fs*cfg.tail_db/60)+1)
    if isinstance(samples,bool) or int(samples)!=samples or samples < 1:
        raise ValueError('output_samples must be a positive integer')
    samples = int(samples)
    resident = (samples + length)*k*s*m*early.element_size()
    if resident > budget*.92:
        raise MemoryError('Diffuse RIR input and output exceed memory_budget_mb. Reduce scene/source chunk or raise RIR budget.')
    result = early.new_zeros((k,s,m,samples))
    overlap = min(samples,length)
    result[...,:overlap].copy_(early[...,:overlap])
    begin = int(cut.min())
    if begin >= samples or not (scale > 0).any():
        return finish_rir(result, cfg.fs, fade_ms=cfg.end_fade_ms)
    alpha = math.log(1000)/(cfg.fs*t60)
    blend = max(0,round(cfg.late_crossfade_ms*cfg.fs/1000)) if cfg.late_policy=='torch_diffuse' else 0
    workspace = budget-resident
    # 8-byte indexing and multiple float temporaries are simultaneously live in
    # the plane-wave gather. Keep at most one source and a knot chunk resident.
    bytes_per_knot = m*(samples-begin)*64
    if bytes_per_knot > workspace:
        raise MemoryError('Diffuse field workspace exceeds memory_budget_mb; shorten output length or raise RIR budget.')
    chunk = max(1,min(cfg.trajectory_chunk,int(workspace//bytes_per_knot)))
    time = torch.arange(begin,samples,device=early.device)
    for source in range(s):
        global_source = source_offset+source
        if cfg.late_spatial_mode=='independent':
            carrier = torch.stack([
                _innovations([seed, 977, global_source, channel],samples,cfg.late_policy,
                             early.device,early.dtype)[begin:] for channel in range(m)
            ])
        for kc in range(0,k,chunk):
            sl = slice(kc,kc+chunk)
            if cfg.late_spatial_mode=='plane_waves':
                carrier = _plane_carrier(mic[sl],begin,samples,seed,global_source,cfg)
            age = time - cut[sl,source,:,None]
            valid = (age>=0) & (scale[sl,source,:,None]>0)
            tail = carrier*scale[sl,source,:,None]*torch.exp(-alpha*age.clamp_min(0))
            if blend>1:
                phase = (age.clamp(0,blend-1) * (math.pi/2/(blend-1))).to(early.dtype)
                tail = torch.where(age<blend, result[sl,source,:,begin:]*phase.cos()+tail*phase.sin(),tail)
            result[sl,source,:,begin:] = torch.where(valid,tail,result[sl,source,:,begin:])
    return finish_rir(result,cfg.fs,fade_ms=cfg.end_fade_ms)
