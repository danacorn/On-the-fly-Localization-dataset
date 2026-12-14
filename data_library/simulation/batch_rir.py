"""Hybrid RIR generation across independent rooms in one bounded CUDA batch.

The scene axis is retained through distance, fractional-delay and scatter
operations. CPU random latents are drawn at each scene's original source count,
so padding/chunking cannot change a room's random realization. Native reference
backends remain the responsibility of the explicit sequential fallback.
"""
from __future__ import annotations

from itertools import product
import math
import numpy as np
import torch

from .acoustics import RIRConfig, _hybrid_arrivals, jitter_recommendation, reflection_coefficients
from .early_polarity import early_image_keys, early_negative_mask, early_source_keys
from .fused_scatter import resolve_scatter_backend, triton_add_paths_batch, triton_add_late_paths_batch


def _host(value, dtype=None):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _integers(value, batch, default, name):
    values = np.full(batch, default, dtype=np.int64) if value is None else _host(value)
    if values.ndim == 0:
        values = np.full(batch, values.item())
    if values.shape != (batch,) or not np.isfinite(values).all() or np.any(values != np.floor(values)):
        raise ValueError(f'{name} must contain one finite integer per scene')
    return values.astype(np.int64)



def _seeds(value, batch):
    raw = _host(value)
    values = [raw.item()] * batch if raw.ndim == 0 else raw.tolist()
    if len(values) != batch:
        raise ValueError('seeds must contain one nonnegative integer per scene')
    result = []
    for item in values:
        try:
            integer = int(item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('seeds must contain nonnegative integers') from exc
        if integer != item or integer < 0:
            raise ValueError('seeds must contain nonnegative integers')
        result.append(integer)
    return result


def _source_axes(batch, padded_sources, source_counts, source_offsets, total_sources):
    counts = _integers(source_counts, batch, padded_sources, 'source_counts')
    offsets = _integers(source_offsets, batch, 0, 'source_offsets')
    totals = counts.copy() if total_sources is None else _integers(total_sources, batch, 0, 'total_sources')
    if np.any(counts < 0) or np.any(counts > padded_sources):
        raise ValueError('source_counts must be between zero and padded source count')
    if np.any(offsets < 0) or np.any(totals < 0) or np.any(offsets + counts > totals):
        raise ValueError('source offsets/counts must fit each scene total_sources')
    return counts, offsets, totals


def prepare_rir_host(source_positions, mic_positions, room_sizes, t60, seeds,
                     config=None, absorption_weights=None, source_counts=None,
                     source_offsets=None, total_sources=None):
    """Prepare deterministic CPU work before GPU batch rendering.

    Returned arrays retain a scene axis and, where applicable, a source axis.
    A worker can place them in the same shared storage as audio/geometry. No
    CUDA context is used. The renderer may slice source axes without redrawing
    random values, preserving the original per-scene/source RNG contract.
    """
    cfg=config or RIRConfig()
    if cfg.backend != 'hybrid' or cfg.needs_scene_renderer:
        raise ValueError("prepare_rir_host requires native batched hybrid settings")
    src=_host(source_positions,np.float32);mic=_host(mic_positions,np.float32)
    rooms=_host(room_sizes,np.float32);times=_host(t60,np.float64)
    b,k,s,_=src.shape;m=mic.shape[2]
    if times.ndim==0:times=np.full(b,times.item())
    counts,offsets,totals=_source_axes(b,s,source_counts,source_offsets,total_sources)
    seed_values=_seeds(seeds,b)
    weights=np.ones((b,6)) if absorption_weights is None else _host(absorption_weights)
    distance=np.linalg.norm(src[:,:,:,None]-mic[:,:,None],axis=-1)
    path_counts = [cfg.late_path_count(t) for t in times]
    padded_paths = max(path_counts)
    result={
        'distance_min':distance.min(axis=(1,3)),
        'distance_max':distance.max(axis=(1,3)),
        'room_diagonal':np.linalg.norm(rooms,axis=-1),
        'beta':np.zeros((b,6),np.float32),
        'room_constants':np.zeros(b,np.float64),
        'jitter_base':np.zeros((b,s,m),np.float32),
        'jitter_phase':np.zeros((b,s,m),np.float32),
        'jitter_common':np.zeros((b,s,1),np.float32),
        'jitter_bounds':np.zeros(b,np.float32),
        'late_virtual':np.zeros((b,s,padded_paths,3),np.float32),
        'late_amplitude':np.zeros((b,s,padded_paths),np.float32),
        'late_nominal':np.zeros((b,s,padded_paths),np.float32),
        'late_rates':np.zeros(b,np.float32),
    }
    for i in range(b):
        result['beta'][i],result['room_constants'][i]=reflection_coefficients(rooms[i],float(times[i]),weights[i],cfg.c)
        count,offset,total=int(counts[i]),int(offsets[i]),int(totals[i])
        if not count:continue
        sl=slice(offset,offset+count)
        rng=np.random.default_rng(np.random.SeedSequence([seed_values[i],431]))
        result['jitter_base'][i,:count]=rng.uniform(-1,1,(total,m))[sl]
        result['jitter_phase'][i,:count]=rng.uniform(-math.pi,math.pi,(total,m))[sl]
        result['jitter_common'][i,:count]=rng.uniform(-1,1,(1,total,1))[0,sl]
        result['jitter_bounds'][i]=jitter_recommendation(mic[i],cfg)['per_mic_bound_samples']
        if times[i]<=0 or cfg.direct_only or not cfg.late_paths:continue
        rng=np.random.default_rng(np.random.SeedSequence([seed_values[i],991]))
        p=path_counts[i];tail=float(times[i])*cfg.tail_db/60
        start=min(cfg.late_start_seconds,float(times[i])*.1)
        arrival = _hybrid_arrivals(rng, total, p, sl, cfg.hybrid_late_sampling)
        arrival=start+arrival*(tail-start)
        direction=rng.normal(size=(total,p,3))[sl]
        direction/=np.linalg.norm(direction,axis=-1,keepdims=True)
        signs=rng.choice(np.array([-1.,1.]),size=(total,p))[sl]
        rate=math.log(1000)/float(times[i])
        ramp=np.minimum(1.,(arrival-start)/max(.005,min(.015,float(times[i])*.05)))
        envelope=np.exp(-rate*arrival)*ramp
        energy=1/(math.pi*max(result['room_constants'][i],1e-9))*10**(cfg.late_level_db/10)
        amplitude=signs*envelope*np.sqrt(energy/np.maximum(np.sum(envelope**2,axis=-1,keepdims=True),1e-30))
        result['late_virtual'][i,:count,:p]=direction*(arrival*cfg.c)[...,None]
        result['late_amplitude'][i,:count,:p]=amplitude
        result['late_nominal'][i,:count,:p]=arrival
        result['late_rates'][i]=rate
    result['late_radius']=np.linalg.norm(result['late_virtual'].astype(np.float64),axis=-1)
    return result


def _jitter_batch(src, mic, seeds, cfg, source_counts=None, source_offsets=None,
                  total_sources=None, *, mic_positions_host=None, prepared_host=None):
    """Original per-room RNG, batched GPU spatial field; padded sources are zero."""
    b, k, s, _ = src.shape
    m = mic.shape[2]
    counts, offsets, totals = _source_axes(b, s, source_counts, source_offsets, total_sources)
    seeds = _seeds(seeds, b)
    host_mics = _host(mic if mic_positions_host is None else mic_positions_host, np.float32)
    base = np.zeros((b, s, m), np.float32) if prepared_host is None else _host(prepared_host['jitter_base'])
    phase = np.zeros_like(base) if prepared_host is None else _host(prepared_host['jitter_phase'])
    common = np.zeros((b, 1, s, 1), np.float32) if prepared_host is None else _host(prepared_host['jitter_common'])[:,None]
    bounds = np.zeros(b, np.float32) if prepared_host is None else _host(prepared_host['jitter_bounds'])
    for i in range(b if prepared_host is None else 0):
        count, offset, total = int(counts[i]), int(offsets[i]), int(totals[i])
        if not count:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([int(seeds[i]), 431]))
        sl = slice(offset, offset + count)
        base[i, :count] = rng.uniform(-1, 1, (total, m))[sl]
        phase[i, :count] = rng.uniform(-math.pi, math.pi, (total, m))[sl]
        common[i, :, :count] = rng.uniform(-1, 1, (1, total, 1))[:, sl]
        bounds[i] = jitter_recommendation(host_mics[i], cfg)['per_mic_bound_samples']
    base = torch.as_tensor(base, device=src.device, dtype=src.dtype)
    phase = torch.as_tensor(phase, device=src.device, dtype=src.dtype)
    common = torch.as_tensor(common, device=src.device, dtype=src.dtype) * cfg.common_jitter_samples
    bound = torch.as_tensor(bounds, device=src.device, dtype=src.dtype)
    spatial = (src[..., 0] + src[..., 1] * .71 + mic.mean(2)[:, :, None, 2] * .37)[..., None]
    differential = (.7 * base[:, None] + .3 * torch.sin(.6 * spatial + phase[:, None])) * bound[:, None, None, None]
    mask = torch.arange(s, device=src.device)[None] < torch.as_tensor(counts, device=src.device)[:, None]
    return differential * mask[:, None, :, None], common


def _add_paths_batch(rir, delays, amplitudes, taps, lengths):
    """Scatter [B,K,S,M,P] paths, clipping each room to its original support."""
    half = taps // 2
    center = torch.round(delays).long()
    offsets = torch.arange(-half, half + 1, device=rir.device)
    indices = center[..., None] + offsets
    delta = indices.to(delays.dtype) - delays[..., None]
    kernel = torch.sinc(delta) * (.5 + .5 * torch.cos(math.pi * delta / (half + 1)))
    kernel = kernel / kernel.sum(-1, keepdim=True).clamp_min(1e-8)
    values = amplitudes[..., None] * kernel
    valid = (indices >= 0) & (indices < lengths[:, None, None, None, None, None])
    values = values * valid
    rir.scatter_add_(-1, indices.clamp(0, rir.shape[-1] - 1).flatten(-2), values.flatten(-2))


@torch.no_grad()
def generate_rirs_batch(source_positions, mic_positions, room_sizes, t60, seeds,
                        config: RIRConfig | None = None, device='cpu', absorption_weights=None,
                        source_counts=None, source_offsets=None, total_sources=None,
                        return_lengths=False, scatter_backend='auto', fixed_length=None, out=None,
                        prepared_host=None):
    """Return RIR[B,K,S,M,Lmax], optionally paired with valid lengths[B].

    Source/mic/room inputs are metres. ``source_counts`` masks padded sources;
    zero-source scenes produce zeros with valid length1. Total RIR output and
    path workspace share ``config.memory_budget_mb`` across the entire batch.
    By default each room keeps its natural acoustic support. ``fixed_length``
    instead selects an exact sample count: shorter RIRs are zero padded and
    longer ones are cropped, without changing path sampling or decay. Cropped
    samples are never allocated. Returned valid lengths are capped at this
    count, so fixed output equals padding/cropping the dynamic result.
    ``out`` optionally supplies a contiguous float32 buffer of the exact
    output shape and device. It is cleared on every call and returned by alias;
    its caller owns its lifetime and must finish consuming it before reuse.
    Memory budgeting never silently shortens a tail, drops a path or reduces
    taps; truncation occurs only through an explicit ``fixed_length``.
    scatter_backend=auto selects fused Triton for CUDA float32 when installed;
    torch is the selectable unfused reference. Triton specializes taps only.
    """
    cfg = config or RIRConfig()
    if fixed_length is not None:
        if isinstance(fixed_length, (bool, np.bool_)) or not isinstance(fixed_length, (int, np.integer)) or fixed_length < 1:
            raise ValueError('fixed_length must be a positive integer number of samples or None')
        fixed_length = int(fixed_length)
    resolved_scatter = resolve_scatter_backend(scatter_backend, device, torch.float32)
    add_paths = triton_add_paths_batch if resolved_scatter == 'triton' else _add_paths_batch
    if cfg.backend != 'hybrid' or cfg.needs_scene_renderer:
        raise ValueError('generate_rirs_batch requires native batched hybrid settings; use generate_rirs or MovingDataset.render_many for this acoustic model')
    src_np = _host(source_positions, np.float32)
    mic_np = _host(mic_positions, np.float32)
    rooms_np = _host(room_sizes, np.float32)
    if src_np.ndim != 4 or mic_np.ndim != 4 or src_np.shape[:2] != mic_np.shape[:2] or src_np.shape[-1] != 3 or mic_np.shape[-1] != 3:
        raise ValueError('expected source[B,K,S,3] and microphones[B,K,M,3]')
    b, k, s, _ = src_np.shape
    m = mic_np.shape[2]
    if min(b, k, s, m) < 1:
        raise ValueError('batch/knot/padded-source/microphone dimensions must be positive')
    if rooms_np.shape != (b, 3) or not np.isfinite(rooms_np).all() or np.any(rooms_np <= 0):
        raise ValueError('room_sizes must be finite positive[B,3]')
    t60_np = _host(t60, np.float64)
    if t60_np.ndim == 0:
        t60_np = np.full(b, t60_np.item())
    if t60_np.shape != (b,) or not np.isfinite(t60_np).all() or np.any(t60_np < 0):
        raise ValueError('t60 must contain a finite nonnegative value per scene')
    seed_np = _seeds(seeds, b)
    counts, offsets, totals = _source_axes(b, s, source_counts, source_offsets, total_sources)
    active_np = np.arange(s)[None] < counts[:, None]
    if not np.isfinite(src_np).all() or not np.isfinite(mic_np).all():
        raise ValueError('geometry must be finite, including padding')
    src_invalid = np.any((src_np <= 0) | (src_np >= rooms_np[:, None, None]), axis=-1)
    if np.any(src_invalid & active_np[:, None]) or np.any(mic_np <= 0) or np.any(mic_np >= rooms_np[:, None, None]):
        raise ValueError('active sources and microphones must be strictly inside their own room')
    if absorption_weights is None:
        weights_np = np.ones((b, 6))
    else:
        weights_np = _host(absorption_weights)
        if weights_np.shape != (b, 6) or not np.isfinite(weights_np).all() or np.any(weights_np <= 0):
            raise ValueError('absorption_weights must be finite positive[B,6]')
    # Invalid source padding is permitted but replaced before geometric arithmetic.
    src_np = np.where(active_np[:, None, :, None], src_np, rooms_np[:, None, None] * .5)
    src = torch.as_tensor(src_np, device=device)
    mic = torch.as_tensor(mic_np, device=device)
    rooms = torch.as_tensor(rooms_np, device=device)
    active = torch.as_tensor(active_np, device=device)
    if prepared_host is None:
        distance = torch.linalg.vector_norm(src[:, :, :, None] - mic[:, :, None], dim=-1)
        active_distance = torch.where(active[:, None, :, None], distance, torch.inf)
        minimum = active_distance.amin(dim=(1, 2, 3))
        maximum = torch.where(active[:, None, :, None], distance, 0).amax(dim=(1, 2, 3))
        room_diagonal = torch.linalg.vector_norm(rooms, dim=-1)
        stats = torch.stack([minimum, maximum, room_diagonal], -1).cpu().numpy()
    else:
        host_min=_host(prepared_host['distance_min'],np.float32)
        host_max=_host(prepared_host['distance_max'],np.float32)
        if host_min.shape!=(b,s) or host_max.shape!=(b,s):
            raise ValueError('prepared_host distance arrays must match [B,S]')
        stats=np.stack([np.where(active_np,host_min,np.inf).min(1),
                        np.where(active_np,host_max,0).max(1),
                        _host(prepared_host['room_diagonal'],np.float32)],-1)
    if np.any(stats[:, 0] < .01):
        raise ValueError('source-microphone separation must be at least1cm')
    tail_seconds = np.where((counts > 0) & (not cfg.direct_only), t60_np * cfg.tail_db / 60, 0.)
    geometry_pad = np.where(tail_seconds > 0, stats[:, 2].astype(float) / cfg.c, 0.)
    lengths_np = np.ceil((stats[:, 1].astype(float) / cfg.c + tail_seconds + geometry_pad) * cfg.fs).astype(np.int64)
    lengths_np += cfg.fractional_taps + math.ceil(cfg.common_jitter_samples) + 2
    lengths_np[counts == 0] = 1
    if fixed_length is None:
        length = int(lengths_np.max())
    else:
        length = fixed_length
        lengths_np = np.minimum(lengths_np, fixed_length)
    order = 0 if cfg.direct_only or not np.any(t60_np > 0) else cfg.early_order
    images = [v for v in product(range(-order, order + 1), repeat=3) if sum(abs(q) for q in v) <= order]
    negative_count = int(cfg.hybrid_early_negative_probability * (1 << 32)) if order else 0
    output_bytes = b * k * s * m * length * 4
    budget = int(cfg.memory_budget_mb * 1024**2)
    if output_bytes >= budget * .9:
        raise MemoryError(f'Batched RIR output requires {output_bytes / 1024**2:.1f}MiB for B={b}; budget={cfg.memory_budget_mb:g}MiB. Reduce scene/source microbatch or increase memory budget.')
    # Count the long-lived GPU geometry/jitter/late-latent tensors as well as
    # output. This matters when late_paths is explicitly raised by the user.
    geometry_bytes = 4 * (2 * b*k*s*m + b*k*(s+m)*3 + b*s*m*2 + b*s + b*3)
    path_counts = [cfg.late_path_count(t) for t in t60_np]
    padded_paths = max(path_counts)
    late_latent_bytes = 0 if cfg.direct_only or not np.any(tail_seconds > 0) else b*s*padded_paths*5*4
    polarity_bytes = 8 * (b*s + len(images)) if negative_count and resolved_scatter == 'triton' else 0
    resident_bytes = output_bytes + geometry_bytes + late_latent_bytes + polarity_bytes
    if resident_bytes >= budget * .95:
        raise MemoryError(f'Batched RIR output and latent geometry require {resident_bytes / 1024**2:.1f}MiB; budget={cfg.memory_budget_mb:g}MiB. Reduce scene/source microbatch or increase memory budget.')
    # Fused scatter keeps tap kernels/indices in GPU registers and writes the
    # output directly. Geometry/delay/gain temporaries still consume workspace.
    workspace_pair_path = 80 if resolved_scatter == 'triton' else cfg.fractional_taps * 32 + 64
    if negative_count and resolved_scatter == 'torch':
        workspace_pair_path += 16
    remaining = budget - resident_bytes
    chunk_k = min(k, cfg.trajectory_chunk)
    if b * chunk_k * s * m * workspace_pair_path > remaining:
        raise MemoryError('Batched RIR budget cannot hold one path workspace; reduce scene/trajectory chunk')
    chunk_p = min(cfg.path_chunk, max(1, remaining // max(1, b * chunk_k * s * m * workspace_pair_path)))
    output_shape = (b, k, s, m, length)
    if out is None:
        output = torch.zeros(output_shape, device=device, dtype=torch.float32)
    else:
        if not isinstance(out, torch.Tensor):
            raise ValueError('out must be a contiguous float32 tensor of the exact output shape and device')
        if tuple(out.shape) != output_shape or out.dtype != torch.float32 or out.device != src.device:
            raise ValueError(f'out must have shape {output_shape}, dtype float32 and device {src.device}')
        if out.layout != torch.strided or not out.is_contiguous() or out.requires_grad:
            raise ValueError('out must be contiguous, strided and not require gradients')
        output = out.zero_()
    source_keys_cuda = image_keys_cuda = None
    lengths_host = lengths_np
    if negative_count:
        source_keys = early_source_keys(seed_np, offsets, s)
        image_keys = early_image_keys(images)
        direct_path = images.index((0, 0, 0))
        if resolved_scatter == 'triton':
            # Pack the small sign keys into the existing lengths transfer.
            lengths_host = np.concatenate((lengths_np, source_keys.ravel(), image_keys))
    metadata = torch.as_tensor(lengths_host, device=device)
    lengths = metadata[:b]
    if negative_count and resolved_scatter == 'triton':
        source_keys_cuda = metadata[b:b+b*s]
        image_keys_cuda = metadata[b+b*s:]
    diff, common = _jitter_batch(src, mic, seed_np, cfg, counts, offsets, totals,
                               mic_positions_host=mic_np,prepared_host=prepared_host)
    # Most configurations can prove nonnegative direct TOA from a host-side
    # conservative bound, avoiding a second CUDA synchronization. Only extreme
    # jitter settings need the exact tensor check.
    phase_bound = math.radians(cfg.jitter_phase_deg) / (4 * math.pi * cfg.jitter_frequency_hz) * cfg.fs
    jitter_limit = cfg.common_jitter_samples + cfg.direct_jitter_fraction * phase_bound
    if np.any(stats[:, 0].astype(float) * cfg.fs / cfg.c < jitter_limit):
        if prepared_host is not None:
            distance = torch.linalg.vector_norm(src[:, :, :, None] - mic[:, :, None], dim=-1)
        direct_delay = distance * cfg.fs / cfg.c + common + cfg.direct_jitter_fraction * diff
        if bool(((direct_delay < 0) & active[:, None, :, None]).any()):
            raise ValueError('TOA augmentation makes direct arrivals negative; reduce jitter')
    beta_np = np.zeros((b, 6), np.float32) if prepared_host is None else _host(prepared_host['beta'])
    room_constants = np.zeros(b) if prepared_host is None else _host(prepared_host['room_constants'])
    for i in range(b if prepared_host is None else 0):
        beta_np[i], room_constants[i] = reflection_coefficients(rooms_np[i], float(t60_np[i]), weights_np[i], cfg.c)
    beta = torch.as_tensor(beta_np, device=device)
    image_np = np.asarray(images, np.int64)
    counts_np = np.asarray([[item for q in n for item in (abs(q)//2 + int(q < 0 and q % 2 != 0), abs(q)//2 + int(q > 0 and q % 2 != 0))] for n in images])
    image_indices = torch.as_tensor(image_np, device=device)
    reflection_counts = torch.as_tensor(counts_np, device=device)
    gains = torch.prod(beta[:, None] ** reflection_counts[None], dim=-1)
    direct_image = torch.as_tensor(np.all(image_np == 0, axis=1), device=device)
    reverberant = torch.as_tensor((t60_np > 0) & (not cfg.direct_only), device=device)
    gains *= (direct_image[None] | reverberant[:, None])
    jitter_factors = torch.where(direct_image, cfg.direct_jitter_fraction, cfg.early_jitter_fraction)
    # The scene and image axes are genuinely batched; only bounded K/P blocks loop.
    for ki in range(0, k, chunk_k):
        kc = slice(ki, min(k, ki + chunk_k))
        for pi in range(0, len(images), chunk_p):
            pc = slice(pi, min(len(images), pi + chunk_p))
            n = image_indices[pc]
            image_pos = 2 * rooms[:, None, None, None] * torch.div(n + 1, 2, rounding_mode='floor')[None, None, None]
            image_pos = image_pos + src[:, kc, :, None] * torch.where(n % 2 == 0, 1, -1)[None, None, None]
            d = torch.linalg.vector_norm(image_pos[:, :, :, None] - mic[:, kc, None, :, None], dim=-1).clamp_min(1e-9)
            gain = gains[:, None, None, None, pc] / (4 * math.pi * d)
            gain *= active[:, None, :, None, None]
            delay = d * cfg.fs / cfg.c + common[..., None] + diff[:, kc, :, :, None] * jitter_factors[pc]
            if negative_count:
                if source_keys_cuda is not None:
                    triton_add_paths_batch(
                        output[:, kc], delay, gain, cfg.fractional_taps, lengths,
                        early_polarity=(source_keys_cuda, image_keys_cuda, ki, pi, direct_path, negative_count - 1),
                    )
                    continue
                flip = early_negative_mask(source_keys, image_keys[pc], ki, d.shape[1], m, negative_count)
                if pi <= direct_path < pc.stop:
                    flip[..., direct_path-pi] = False
                gain = torch.where(torch.as_tensor(flip, device=device), -gain, gain)
            add_paths(output[:, kc], delay, gain, cfg.fractional_taps, lengths)
    late_active = (tail_seconds > 0) & (counts > 0)
    if cfg.late_paths == 0 or not np.any(late_active):
        return (output, lengths_np) if return_lengths else output
    p = padded_paths
    virtual_np = np.zeros((b, s, p, 3), np.float32) if prepared_host is None else _host(prepared_host['late_virtual'])[:, :, :p]
    amplitude_np = np.zeros((b, s, p), np.float32) if prepared_host is None else _host(prepared_host['late_amplitude'])[:, :, :p]
    nominal_np = np.zeros((b, s, p), np.float32) if prepared_host is None else _host(prepared_host['late_nominal'])[:, :, :p]
    rates_np = np.zeros(b, np.float32) if prepared_host is None else _host(prepared_host['late_rates'])
    for i in range(b if prepared_host is None else 0):
        if not late_active[i]:
            continue
        count, offset, total = int(counts[i]), int(offsets[i]), int(totals[i])
        rng = np.random.default_rng(np.random.SeedSequence([int(seed_np[i]), 991]))
        sl = slice(offset, offset + count)
        start = min(cfg.late_start_seconds, float(t60_np[i]) * .1)
        room_paths = path_counts[i]
        arrival = _hybrid_arrivals(rng, total, room_paths, sl, cfg.hybrid_late_sampling)
        arrival = start + arrival * (tail_seconds[i] - start)
        direction = rng.normal(size=(total, room_paths, 3))[sl]
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        signs = rng.choice(np.array([-1., 1.]), size=(total, room_paths))[sl]
        rate = math.log(1000) / float(t60_np[i])
        ramp = np.minimum(1., (arrival - start) / max(.005, min(.015, float(t60_np[i]) * .05)))
        envelope = np.exp(-rate * arrival) * ramp
        energy = 1 / (math.pi * max(room_constants[i], 1e-9)) * 10 ** (cfg.late_level_db / 10)
        amplitude = signs * envelope * np.sqrt(energy / np.maximum(np.sum(envelope ** 2, axis=-1, keepdims=True), 1e-30))
        virtual_np[i, :count, :room_paths] = direction * (arrival * cfg.c)[..., None]
        amplitude_np[i, :count, :room_paths] = amplitude
        nominal_np[i, :count, :room_paths] = arrival
        rates_np[i] = rate
    if fixed_length is not None:
        # Keep all RNG draws and full-tail energy normalization above. Only a
        # suffix whose fractional kernels cannot touch the requested output is
        # omitted from GPU transfer and geometry/scatter work. Reverse triangle
        # inequality gives d >= |virtual| - max|source - microphone|; the extra
        # initial-source delay is nonnegative, and late paths have no TOA jitter.
        # Use the actual stored float32 virtual vectors in float64 on the host,
        # plus a conservative floating-point margin and the full tap radius.
        radius = np.linalg.norm(virtual_np.astype(np.float64), axis=-1) if prepared_host is None else _host(prepared_host['late_radius'])[:, :, :p]
        maximum_distance = stats[:, None, None, 1].astype(np.float64)
        scale = radius + maximum_distance + stats[:, None, None, 2].astype(np.float64)
        roundoff = 32 * np.finfo(np.float32).eps * scale * cfg.fs / cfg.c + 1.
        lower_delay = (radius - maximum_distance) * cfg.fs / cfg.c - roundoff
        may_overlap = lower_delay < fixed_length + cfg.fractional_taps // 2 + 1
        may_overlap &= active_np[:, :, None] & late_active[:, None, None]
        if cfg.hybrid_late_paths_reference_t60 is not None:
            may_overlap &= np.arange(p)[None, None, :] < np.asarray(path_counts)[:, None, None]
        relevant = np.flatnonzero(np.any(may_overlap, axis=(0, 1)))
        if relevant.size == 0 and not cfg.hybrid_late_gaussian_fraction:
            return (output, lengths_np) if return_lengths else output
        p = int(relevant[-1]) + 1 if relevant.size else 0
        virtual_np = virtual_np[:, :, :p]
        amplitude_np = amplitude_np[:, :, :p]
        nominal_np = nominal_np[:, :, :p]
    virtual = torch.as_tensor(virtual_np, device=device).contiguous()
    amplitude = torch.as_tensor(amplitude_np, device=device).contiguous()
    nominal = torch.as_tensor(nominal_np, device=device).contiguous()
    rates = torch.as_tensor(rates_np, device=device)
    initial = torch.linalg.vector_norm(src[:, 0] - mic[:, 0].mean(1)[:, None], dim=-1)
    if resolved_scatter == 'triton':
        src = src.contiguous()
        mic = mic.contiguous()
    for ki in range(0, k, chunk_k):
        kc = slice(ki, min(k, ki + chunk_k))
        src_k, mic_k, out_k = src[:, kc], mic[:, kc], output[:, kc]
        for pi in range(0, p, chunk_p):
            end = min(p, pi + chunk_p)
            if resolved_scatter == 'triton':
                triton_add_late_paths_batch(out_k, src_k, mic_k, virtual, amplitude, nominal,
                                            rates, initial, lengths, pi, end, cfg)
                continue
            pc = slice(pi, end)
            image_pos = src_k[:, :, :, None] + virtual[:, None, :, pc]
            d = torch.linalg.vector_norm(image_pos[:, :, :, None] - mic_k[:, :, None, :, None], dim=-1)
            delay = d / cfg.c + initial[:, None, :, None, None] / cfg.c
            delta = delay - nominal[:, None, :, None, pc]
            gain = amplitude[:, None, :, None, pc] * torch.exp(-rates[:, None, None, None, None] * delta)
            add_paths(out_k, delay * cfg.fs, gain, cfg.fractional_taps, lengths)
    if cfg.hybrid_late_gaussian_fraction:
        from .native_gaussian import mix_native_gaussian_
        if p and resolved_scatter != 'triton':
            del image_pos, d, delta, delay, gain
        for i in np.flatnonzero(late_active):
            count = counts[i]
            h = output[i, :, :count, :, :lengths_np[i]]
            pair_distance = torch.linalg.vector_norm(src[i, :, :count, None] - mic[i, :, None], dim=-1)
            mix_native_gaussian_(h, pair_distance, cfg, t60_np[i], seed_np[i], offsets[i], remaining)
    return (output, lengths_np) if return_lengths else output
