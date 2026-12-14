"""Torch moving-room acoustics with bounded memory and explicit approximations.

``hybrid`` combines low-order shoebox images and a signed random-image late
field. The same random late images follow a source for the entire trajectory.
Early wall reflection signs can optionally vary by knot. This is an augmentation simulator, not
a wave-equation model of microphone enclosures. All distances are metres, time
is seconds, and tensors are float32 unless convolution inputs are float64.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice, product
import math
from threading import Lock
import numpy as np
import torch

from .early_polarity import early_image_keys, early_negative_mask, early_source_keys


_GPURIR_LOCK = Lock()


def require_seeded_gpurir():
    """The stock binding cannot reproduce a stochastic OTF scene by seed."""
    try:
        from gpuRIR_bind import set_seed
    except ImportError as exc:
        raise ValueError('gpuRIR OTF requires the optional seed-enabled gpuRIR binding') from exc
    return set_seed


@dataclass(frozen=True)
class RIRConfig:
    fs: int = 16000
    c: float = 343.0
    backend: str = "hybrid"
    direct_only: bool = False
    early_order: int = 2
    late_paths: int = 1024
    tail_db: float = 80.0
    fractional_taps: int = 9
    reference_fractional_taps: int = 81
    trajectory_chunk: int = 4
    path_chunk: int = 256
    memory_budget_mb: float = 512.0
    direct_jitter_fraction: float = 0.5
    early_jitter_fraction: float = 1.0
    common_jitter_samples: float = 0.1
    jitter_angle_deg: float = 3.0
    jitter_phase_deg: float = 10.0
    jitter_frequency_hz: float = 4000.0
    jitter_bound_mode: str = "array"
    late_start_seconds: float = 0.02
    late_level_db: float = 0.0

    # FRAM parameters follow the archived signed GPU variant. All random path
    # identities are held across the complete trajectory.
    fram_images: tuple = (1024, 4096)
    fram_a: float = -1.0
    fram_b: float = 1.0
    fram_tau: float = 0.10
    fram_gain_budget_db: float | None = 3.0
    fram_polarity: str = "per_mic"
    fram_negative_probability: float = 0.5
    fram_direction_sampling: str = "legacy"
    fram_early: str = "random"
    fram_sampling: str = "full"
    fram_energy_reference_images: int | None = 3072
    wall_jitter_samples: float = 0.0
    hybrid_early_coverage: str = "order"
    hybrid_early_negative_probability: float = 0.0
    hybrid_late_paths_min: int | None = None
    hybrid_late_sampling: str = "stratified"
    late_policy: str = "native"
    late_handoff_seconds: float = 0.05
    late_calibration_ms: float = 10.0
    late_crossfade_ms: float = 5.0
    late_spatial_mode: str = "independent"
    late_plane_waves: int = 12
    end_fade_ms: float = 0.0
    hybrid_late_gaussian_fraction: float = 0.0
    hybrid_late_paths_reference_t60: float | None = None

    def late_path_count(self, t60):
        """Number of virtual late paths for this room before optional count sampling."""
        if self.hybrid_late_paths_reference_t60 is None:
            return self.late_paths
        if self.direct_only or t60 <= 0 or self.late_paths == 0:
            return 0
        return max(1, round(self.late_paths * float(t60) / self.hybrid_late_paths_reference_t60))

    @property
    def needs_scene_renderer(self):
        return (self.backend == "fram" or self.wall_jitter_samples > 0
                or self.hybrid_late_paths_min is not None
                or (self.backend != "hybrid" and self.hybrid_late_sampling != "stratified")
                or self.late_policy != "native" or self.end_fade_ms > 0)

    def __post_init__(self):
        for key in ("fs", "fractional_taps", "reference_fractional_taps", "trajectory_chunk", "path_chunk"):
            if int(getattr(self, key)) != getattr(self, key) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.fractional_taps % 2 != 1 or self.reference_fractional_taps % 2 != 1:
            raise ValueError("fractional_taps and reference_fractional_taps must be odd")
        if int(self.early_order) != self.early_order or int(self.late_paths) != self.late_paths or self.early_order < 0 or self.early_order > 8 or self.late_paths < 0:
            raise ValueError("early_order must be 0..8 and late_paths nonnegative")
        if self.backend not in ("hybrid", "fram", "torchrir", "gpurir"):
            raise ValueError("backend must be hybrid, fram, torchrir, or gpurir")
        choices = {
            "fram_early": ("random", "wall_anchored"),
            "fram_sampling": ("full", "early_focused"),
            "fram_polarity": ("per_mic", "shared", "positive"),
            "fram_direction_sampling": ("legacy", "isotropic"),
            "hybrid_early_coverage": ("order", "to_handoff"),
            "hybrid_late_sampling": ("stratified", "iid"),
            "late_policy": ("native", "gpu_diffuse", "torch_diffuse"),
            "late_spatial_mode": ("independent", "plane_waves"),
        }
        for key, options in choices.items():
            if getattr(self, key) not in options:
                raise ValueError(f"{key} must be one of {options}")
        for key in ("wall_jitter_samples", "fram_tau", "late_crossfade_ms", "end_fade_ms"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not math.isfinite(self.fram_a) or not math.isfinite(self.fram_b) or self.fram_a > self.fram_b:
            raise ValueError("fram_a and fram_b must be finite and ordered")
        if not 0 <= self.fram_negative_probability <= 1:
            raise ValueError("fram_negative_probability must be in [0,1]")
        if not 0 <= self.hybrid_early_negative_probability <= 1:
            raise ValueError("hybrid_early_negative_probability must be in [0,1]")
        if self.hybrid_early_negative_probability and self.backend != "hybrid":
            raise ValueError("hybrid_early_negative_probability requires the Hybrid backend")
        if self.fram_gain_budget_db is not None and not (math.isfinite(self.fram_gain_budget_db) and self.fram_gain_budget_db >= 0):
            raise ValueError("fram_gain_budget_db must be null or finite and nonnegative")
        if not isinstance(self.fram_images, (tuple, list)) or len(self.fram_images) != 2 or not all(type(x) is int for x in self.fram_images) or not 1 <= self.fram_images[0] <= self.fram_images[1]:
            raise ValueError("fram_images must be an inclusive positive integer [min, max]")
        if self.fram_energy_reference_images is not None and (type(self.fram_energy_reference_images) is not int or self.fram_energy_reference_images < 1):
            raise ValueError("fram_energy_reference_images must be null or a positive integer")
        if self.hybrid_late_paths_min is not None and (type(self.hybrid_late_paths_min) is not int or not 0 <= self.hybrid_late_paths_min <= self.late_paths):
            raise ValueError("hybrid_late_paths_min must be null or in [0,late_paths]")
        if self.hybrid_late_paths_reference_t60 is not None:
            ref = self.hybrid_late_paths_reference_t60
            if isinstance(ref, bool) or not isinstance(ref, (int, float)) or not math.isfinite(ref) or ref <= 0:
                raise ValueError("hybrid_late_paths_reference_t60 must be a finite positive time in seconds")
            if self.backend != "hybrid" or self.late_policy != "native" or self.hybrid_late_paths_min is not None:
                raise ValueError("T60-scaled path counts require hybrid/native with fixed reference path count")
        if not 0 <= self.hybrid_late_gaussian_fraction <= 1:
            raise ValueError("hybrid_late_gaussian_fraction must be in [0,1]")
        if self.hybrid_late_gaussian_fraction and (self.backend != 'hybrid' or self.late_policy != 'native'):
            raise ValueError("hybrid_late_gaussian_fraction requires hybrid with native late_policy")
        if type(self.late_plane_waves) is not int or self.late_plane_waves < 1:
            raise ValueError("late_plane_waves must be a positive integer")
        for key in ("late_handoff_seconds", "late_calibration_ms"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.hybrid_early_coverage == "to_handoff" and (self.backend != "hybrid" or self.late_policy == "native"):
            raise ValueError("hybrid_early_coverage=to_handoff requires a hybrid backend and a diffuse late_policy")
        if self.backend == "fram" and self.fram_sampling == "early_focused" and self.late_policy == "native":
            raise ValueError("early_focused FRAM requires a diffuse late_policy to render the remaining tail")
        if self.backend in ("torchrir", "gpurir") and self.needs_scene_renderer:
            raise ValueError("Custom room/late policies apply to hybrid or fram")
        if self.jitter_bound_mode not in ("array", "pair"):
            raise ValueError("jitter_bound_mode must be array or pair")
        for key in ("c", "memory_budget_mb", "jitter_frequency_hz"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("direct_jitter_fraction", "early_jitter_fraction", "common_jitter_samples", "jitter_angle_deg", "jitter_phase_deg", "late_start_seconds"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not 60 <= self.tail_db <= 120 or not math.isfinite(self.late_level_db):
            raise ValueError("tail_db must be 60..120 and late_level_db finite")


def _hybrid_arrivals(rng, total_sources, paths, sources, sampling):
    """Draw all source rows before slicing so chunk sizes preserve each room."""
    arrivals = rng.uniform(size=(total_sources, paths))[sources]
    if sampling == "stratified":
        arrivals = (np.arange(paths)[None] + arrivals) / paths
    return arrivals


def jitter_recommendation(mic_positions, config: RIRConfig | None = None) -> dict:
    """Conservative per-mic bound, not a guarantee at endfire/degenerate arrays.

    For a full-rank centred array X, ||delta_u|| <= c*sqrt(M)*J/sigma_min(X).
    The default uses J <= sin(angle)*sigma_min(X)/(c*sqrt(M)). Pair mode uses
    d_min*sin(angle)/(2*c). Both impose J <= phase/(4*pi*f_max). The array bound
    concerns a far-field least-squares direction vector before normalization,
    not arbitrary reverberant SRP error. Rank-deficient arrays use the pair
    guideline and need an ambiguity/endfire sweep. Fractions >1 are stress tests.
    """
    cfg = config or RIRConfig()
    xyz = np.asarray(torch.as_tensor(mic_positions).detach().cpu(), dtype=float)
    if xyz.ndim == 3:
        xyz = xyz[0]
    d = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    positive = d[d > 1e-8]
    baseline = float(positive.min()) if positive.size else 0.0
    centered=xyz-xyz.mean(axis=0,keepdims=True)
    singular=np.linalg.svd(centered,compute_uv=False)
    rank=int(np.sum(singular>max(1e-8,float(singular.max(initial=0))*1e-6)))
    pair_bound = baseline * math.sin(math.radians(cfg.jitter_angle_deg)) / (2 * cfg.c)
    array_bound = float(singular[-1])*math.sin(math.radians(cfg.jitter_angle_deg))/(cfg.c*math.sqrt(len(xyz))) if rank==3 else 0.0
    mode="array" if cfg.jitter_bound_mode=="array" and rank==3 else "pair"
    geometric = array_bound if mode=="array" else pair_bound
    phase = math.radians(cfg.jitter_phase_deg) / (4 * math.pi * cfg.jitter_frequency_hz)
    bound = min(geometric, phase)
    return {"minimum_baseline_m": baseline, "per_mic_bound_seconds": bound,
            "per_mic_bound_samples": bound * cfg.fs,
            "maximum_pair_error_samples": 2 * bound * cfg.fs,
            "angle_budget_deg": cfg.jitter_angle_deg,
            "phase_budget_deg": cfg.jitter_phase_deg,
            "frequency_hz": cfg.jitter_frequency_hz,
            "bound_mode":mode,"requested_bound_mode":cfg.jitter_bound_mode,
            "array_rank":rank,"singular_values_m":singular.tolist(),
            "pair_bound_samples":pair_bound*cfg.fs,"array_bound_samples":array_bound*cfg.fs,
            "identifiability_warning":None if rank==3 else "Rank-deficient array: full 3D DOA is ambiguous; pair bound is a broadside guideline only."}


def reflection_coefficients(room_size, t60, weights=None, c=343.0):
    """Eyring-calibrated positive pressure wall coefficients, x-/x+/y-/y+/z-/z+."""
    r = np.asarray(room_size, dtype=float)
    areas = np.repeat([r[1]*r[2], r[0]*r[2], r[0]*r[1]], 2)
    w = np.ones(6) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (6,) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("absorption_weights must be six finite positive values")
    if t60 == 0:
        return np.zeros(6, dtype=np.float32), 0.0
    k = 24 * math.log(10) * np.prod(r) / (c * t60 * np.dot(areas, w))
    alpha = -np.expm1(-k * w)
    a_bar = np.dot(areas, alpha) / areas.sum()
    room_constant = areas.sum() * a_bar / max(1 - a_bar, 1e-12)
    return np.sqrt(1 - alpha).astype(np.float32), float(room_constant)


def _jitter(src, mic, seed, cfg, source_offset=0, total_sources=None):
    # CPU RNG gives identical scene randomness irrespective of device/chunking.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 431]))
    k, s, _ = src.shape
    m = mic.shape[1]
    total=s if total_sources is None else total_sources
    ss=slice(source_offset,source_offset+s)
    base = torch.as_tensor(rng.uniform(-1, 1, (total, m))[ss], device=src.device, dtype=src.dtype)
    phase = torch.as_tensor(rng.uniform(-math.pi, math.pi, (total, m))[ss], device=src.device, dtype=src.dtype)
    # Slowly varying spatial field: identical geometry yields identical jitter.
    spatial = (src[..., 0] + src[..., 1] * .71 + mic.mean(1)[:, None, 2] * .37)[..., None]
    differential = .7 * base[None] + .3 * torch.sin(.6 * spatial + phase[None])
    bound = jitter_recommendation(mic, cfg)["per_mic_bound_samples"]
    common = torch.as_tensor(rng.uniform(-1, 1, (1, total, 1))[:,ss], device=src.device, dtype=src.dtype)
    return differential * bound, common * cfg.common_jitter_samples


def _add_paths(rir, delays, amplitudes, taps, emission_samples=None):
    """Scatter windowed-sinc impulses. Last dimension in delays is path."""
    half = taps // 2
    center = torch.round(delays).long()
    offsets = torch.arange(-half, half+1, device=rir.device)
    indices = center[..., None] + offsets
    delta = indices.to(delays.dtype) - delays[..., None]
    if emission_samples is not None:
        # Keep fractional delay separate from the large recording sample
        # index; float32 addition would quantize sub-sample jitter late in a clip.
        indices=indices+emission_samples[...,None]
    kernel = torch.sinc(delta) * (0.5 + 0.5 * torch.cos(math.pi * delta / (half + 1)))
    kernel = kernel / kernel.sum(-1, keepdim=True).clamp_min(1e-8)
    values = amplitudes[..., None] * kernel
    valid = (indices >= 0) & (indices < rir.shape[-1])
    values = values * valid
    rir.scatter_add_(-1, indices.clamp(0, rir.shape[-1]-1).flatten(-2), values.flatten(-2))


def _reachable_images(sides, radius):
    """Yield shoebox lattice cells within propagation distance of the real room.

    Image cell n occupies [nL, (n+1)L] on an axis. Its distance to [0,L]
    is at least max(|n|-1, 0)*L. Using this bound retains every reachable
    image even as the source and receiver move inside either cell.
    """
    def limit(distance, side):
        return math.floor(distance / side) + 1

    lx, ly, lz = sides
    xmax = limit(radius, lx)
    for x in range(-xmax, xmax + 1):
        dx = max(abs(x) - 1, 0) * lx
        yz2 = max(0., radius**2 - dx**2)
        ymax = limit(math.sqrt(yz2), ly)
        for y in range(-ymax, ymax + 1):
            dy = max(abs(y) - 1, 0) * ly
            zmax = limit(math.sqrt(max(0., yz2 - dy**2)), lz)
            for z in range(-zmax, zmax + 1):
                if x or y or z:
                    yield x, y, z


def _walls_to_handoff(output, src, mic, room, beta, cfg, seed, source_offset, total_sources,
                      distance, direct_delay, common, diff, prefix_samples):
    """Render every geometric reflection reaching the early buffer, in bounded blocks."""
    k, s, m, _ = output.shape
    # A negative jitter can move a path into the buffer, as can the front of
    # its sinc kernel. Include both margins in the image-cell search.
    jitter = (cfg.common_jitter_samples + cfg.wall_jitter_samples
              + cfg.early_jitter_fraction * math.radians(cfg.jitter_phase_deg)
              * cfg.fs / (4 * math.pi * cfg.jitter_frequency_hz))
    radius = (prefix_samples + cfg.fractional_taps // 2 + 2 + jitter) * cfg.c / cfg.fs
    cells = _reachable_images(room.tolist(), radius)
    negative_count = int(cfg.hybrid_early_negative_probability * (1 << 32))
    source_keys = early_source_keys([seed], [source_offset], s) if negative_count else None
    bytes_left = int(cfg.memory_budget_mb * 1024**2) - output.numel() * output.element_size()
    unit = s * m * (cfg.fractional_taps * 40 + 160 + (16 if negative_count else 0))
    if unit > bytes_left:
        raise MemoryError("Memory budget cannot hold one hybrid early image workspace")
    knot_chunk = min(k, cfg.trajectory_chunk, bytes_left // unit)
    path_chunk = min(cfg.path_chunk, bytes_left // (knot_chunk * unit))

    while paths := list(islice(cells, path_chunk)):
        indices = np.asarray(paths, dtype=np.int64)
        image_keys = early_image_keys(indices) if negative_count else None
        # Both gain counts and signed wall jitter use the same axis order and
        # random identity as the scalar, fixed-order shoebox renderer.
        pairs, odd = np.abs(indices) // 2, indices % 2
        counts = np.stack((pairs + (indices < 0) * odd, pairs + (indices > 0) * odd), axis=-1)
        counts = torch.as_tensor(counts.reshape(-1, 6), device=src.device)
        gains = (beta ** counts).prod(-1)
        n = torch.as_tensor(indices, device=src.device)
        translation = 2 * room * torch.div(n + 1, 2, rounding_mode="floor")
        sign = torch.where(n % 2 == 0, 1, -1)
        if cfg.wall_jitter_samples > 0:
            latent = []
            for path in paths:
                # Keep the original seed identities for all orders supported
                # by the legacy renderer; use a disjoint key for larger ones.
                key = [v + 8 for v in path]
                if min(key) < 0:
                    key = [17, *(2 * abs(v) - int(v < 0) for v in path)]
                rng = np.random.default_rng(np.random.SeedSequence([int(seed), 587, *key]))
                latent.append(rng.uniform(-1, 1, (total_sources, 2))[source_offset:source_offset+s])
            latent = torch.as_tensor(np.stack(latent, axis=1), device=src.device, dtype=src.dtype)
        for start in range(0, k, knot_chunk):
            sl = slice(start, start + knot_chunk)
            image = translation + src[sl, :, None] * sign
            d = torch.linalg.vector_norm(image[:, :, None] - mic[sl, None, :, None], dim=-1)
            delays = d * cfg.fs / cfg.c + common[..., None] + cfg.early_jitter_fraction * diff[sl, ..., None]
            if cfg.wall_jitter_samples > 0:
                offset = (.7 * latent[..., 0] + .3 * torch.sin(.5 * src[sl].sum(-1)[..., None]
                                                                  + latent[..., 1] * math.pi))
                delays += cfg.wall_jitter_samples * offset[:, :, None]
                lower = direct_delay[sl, ..., None] + .1 * ((d - distance[sl, ..., None]) * cfg.fs / cfg.c).clamp_min(0)
                delays = torch.maximum(delays, lower)
            gain = gains / (4 * math.pi * d)
            if negative_count:
                flip = early_negative_mask(source_keys, image_keys, start, len(d), m, negative_count)[0]
                gain = torch.where(torch.as_tensor(flip, device=src.device), -gain, gain)
            _add_paths(output[sl], delays, gain, cfg.fractional_taps)


@torch.no_grad()
def generate_rirs(source_positions, mic_positions, room_size, t60, seed,
                  config: RIRConfig | None = None, device="cpu", absorption_weights=None,
                  source_offset=0, total_sources=None, fixed_length=None):
    """Return [knots, sources, microphones, samples] RIRs.

    Memory budget includes the output tensor and a conservative scatter
    workspace estimate. Chunk parameters bound parallel knots and random paths.
    The output allocation itself cannot be reduced by path chunking.
    """
    cfg = config or RIRConfig()
    src = torch.as_tensor(source_positions, dtype=torch.float32, device=device)
    mic = torch.as_tensor(mic_positions, dtype=torch.float32, device=device)
    room = torch.as_tensor(room_size, dtype=torch.float32, device=device)
    if src.ndim != 3 or mic.ndim != 3 or src.shape[0] != mic.shape[0] or src.shape[-1] != 3 or mic.shape[-1] != 3:
        raise ValueError("expected source[K,S,3], microphones[K,M,3] with common K")
    if room.shape != (3,) or not torch.isfinite(room).all() or (room <= 0).any():
        raise ValueError("room_size must contain three finite positive dimensions")
    if min(src.shape[:2]) == 0 or min(mic.shape[:2]) == 0:
        raise ValueError("empty trajectory/source/microphone axis")
    if not torch.isfinite(src).all() or not torch.isfinite(mic).all():
        raise ValueError("geometry must be finite")
    if (src <= 0).any() or (src >= room).any() or (mic <= 0).any() or (mic >= room).any():
        raise ValueError("sources and microphones must be strictly inside the room")
    if not math.isfinite(float(t60)) or t60 < 0:
        raise ValueError("t60 must be finite and nonnegative")
    distance = torch.linalg.vector_norm(src[:, :, None] - mic[:, None], dim=-1)
    if (distance < .01).any():
        raise ValueError("source-microphone separation must be at least 1 cm")
    k, s, m = distance.shape
    if int(source_offset) != source_offset or (total_sources is not None and int(total_sources) != total_sources):
        raise ValueError("source_offset and total_sources must be integers")
    source_offset=int(source_offset)
    total_sources=s if total_sources is None else int(total_sources)
    if source_offset<0 or source_offset+s>total_sources:
        raise ValueError("source_offset and source count must fit total_sources")
    max_direct = float(distance.max().cpu()) / cfg.c
    tail_seconds = 0 if cfg.direct_only or t60 == 0 else float(t60) * cfg.tail_db / 60
    # Room diagonal accommodates random-image geometric offsets at the far end.
    geometry_pad = 0 if cfg.direct_only or t60 == 0 else float(torch.linalg.vector_norm(room).cpu()) / cfg.c
    support = cfg.reference_fractional_taps if cfg.backend=="torchrir" else 129 if cfg.backend=="gpurir" else cfg.fractional_taps
    length = math.ceil((max_direct + tail_seconds + geometry_pad) * cfg.fs) + support + math.ceil(cfg.common_jitter_samples) + 2
    from .late_field import finish_rir, apply_late_field
    if fixed_length is not None and (type(fixed_length) is not int or fixed_length < 1):
        raise ValueError("fixed_length must be a positive integer or None")
    budget = int(cfg.memory_budget_mb * 1024**2)
    if fixed_length is not None and k*s*m*fixed_length*4 >= .9*budget:
        raise MemoryError("Fixed RIR output exceeds memory_budget_mb")
    diffuse = cfg.late_policy != "native" and tail_seconds > 0
    if cfg.backend == "fram" and tail_seconds > 0 and not diffuse:
        length = max(math.ceil(float(t60)*cfg.fs), math.ceil(max_direct*cfg.fs)+support+2)
    prefix_seconds = None
    if diffuse:
        guard = (math.ceil(cfg.common_jitter_samples + cfg.direct_jitter_fraction *
                 math.radians(cfg.jitter_phase_deg)*cfg.fs/(4*math.pi*cfg.jitter_frequency_hz))
                 + cfg.fractional_taps // 2 + 4)
        nref = max(1,round(cfg.late_calibration_ms*cfg.fs/1000))
        blend_ms = cfg.late_crossfade_ms if cfg.late_policy == "torch_diffuse" else 0.
        nblend = math.ceil(blend_ms*cfg.fs/1000) + support + 3
        handoffs = torch.clamp_min((distance.amax(dim=(0,2))*(cfg.fs/cfg.c)).ceil() + guard + nref,
                                   math.ceil(cfg.late_handoff_seconds*cfg.fs))
        # One sampling horizon per source, independent of source chunks and of
        # a later fixed-size crop. This keeps the early paths reproducible.
        prefix_seconds = (handoffs + nblend) / cfg.fs
        length = int(handoffs.max()) + nblend
    # Reference backends must generate their full natural output before resizing.
    # Rendering only the requested prefix is safe for our scatter kernels.
    if fixed_length is not None and cfg.backend in ("hybrid","fram"):
        length = min(length, fixed_length)
    output_bytes = k * s * m * length * 4
    budget = int(cfg.memory_budget_mb * 1024**2)
    if output_bytes >= budget * .9:
        raise MemoryError(f"RIR output requires {output_bytes/1024**2:.1f} MiB; budget is {cfg.memory_budget_mb:g} MiB. Reduce trajectory/source microbatch or raise memory_budget_mb.")
    if cfg.backend not in ("hybrid","fram"):
        if source_offset or total_sources != s:
            raise ValueError("source-axis chunking is supported by hybrid and fram only")
        return finish_rir(_external_rirs(src, mic, room, float(t60), int(seed), cfg, absorption_weights, length), cfg.fs, fixed_length)
    output = torch.zeros((k, s, m, length), dtype=torch.float32, device=device)
    diff, common = _jitter(src, mic, seed, cfg,source_offset,total_sources)
    direct_delay = distance*cfg.fs/cfg.c+common+cfg.direct_jitter_fraction*diff
    if (direct_delay<0).any():
        raise ValueError("TOA augmentation makes direct arrivals negative; reduce jitter")
    beta_np, room_constant = reflection_coefficients(room.detach().cpu().numpy(), float(t60), absorption_weights, cfg.c)
    beta = torch.as_tensor(beta_np, device=device)
    early_order = 0 if cfg.direct_only or t60 == 0 else cfg.early_order
    if diffuse and cfg.hybrid_early_coverage == "to_handoff":
        _walls_to_handoff(output, src, mic, room, beta, cfg, seed, source_offset, total_sources,
                          distance, direct_delay, common, diff, int(handoffs.max()) + nblend)
        early_order = 0  # the direct path uses the common scalar kernel below
    if cfg.backend == "fram":
        early_order = int(tail_seconds > 0 and cfg.fram_early == "wall_anchored")
    earliest_wall = None
    ns = [v for v in product(range(-early_order, early_order+1), repeat=3) if sum(abs(x) for x in v) <= early_order]
    negative_count = int(cfg.hybrid_early_negative_probability * (1 << 32)) if early_order else 0
    if negative_count:
        source_keys = early_source_keys([seed], [source_offset], s)
        image_keys = early_image_keys(ns)
    # Process each image separately: deterministic addition order on CPU/CUDA.
    for path, n in enumerate(ns):
        nv = torch.tensor(n, device=device)
        image = 2 * room * torch.div(nv+1, 2, rounding_mode="floor") + src * torch.where(nv % 2 == 0, 1, -1)
        d = torch.linalg.vector_norm(image[:, :, None] - mic[:, None], dim=-1)
        counts = []
        for q in n:
            counts.extend([abs(q)//2 + int(q < 0 and q % 2 != 0), abs(q)//2 + int(q > 0 and q % 2 != 0)])
        gain = torch.prod(beta ** torch.tensor(counts, device=device)) / (4 * math.pi * d)
        if negative_count and n != (0, 0, 0):
            flip = early_negative_mask(source_keys, image_keys[path:path+1], 0, k, m, negative_count)[0, ..., 0]
            gain = torch.where(torch.as_tensor(flip, device=device), -gain, gain)
        factor = cfg.direct_jitter_fraction if n == (0, 0, 0) else cfg.early_jitter_fraction
        delay = d * cfg.fs / cfg.c + common + factor * diff
        if n != (0,0,0) and (cfg.wall_jitter_samples > 0 or cfg.backend == "fram"):
            if cfg.wall_jitter_samples > 0:
                # Per-image, per-source latent offset in samples. The spatial
                # field varies smoothly with pose and is shared across mics.
                wall_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 587, *(v+8 for v in n)]))
                latent = wall_rng.uniform(-1,1,(total_sources,2))[source_offset:source_offset+s]
                latent = torch.as_tensor(latent,device=src.device,dtype=src.dtype)
                delay = delay + cfg.wall_jitter_samples * (
                    .7*latent[None,:,0] + .3*torch.sin(.5*src.sum(-1)+latent[None,:,1]*math.pi)
                )[...,None]
            delay = torch.maximum(delay, direct_delay + .1*((d-distance)*cfg.fs/cfg.c).clamp_min(0))
        if cfg.backend == "fram" and n != (0,0,0):
            earliest_wall = delay if earliest_wall is None else torch.minimum(earliest_wall,delay)
        _add_paths(output, delay[..., None], gain[..., None], cfg.fractional_taps)
    if cfg.backend == "fram" and tail_seconds > 0:
        from .fram import add_fram_images
        add_fram_images(output,src,mic,room,distance,earliest_wall,direct_delay,
                        diff,common,cfg,float(t60),int(seed),source_offset,prefix_seconds)
    if diffuse:
        return apply_late_field(output,distance,mic,cfg,float(t60),int(seed),source_offset,fixed_length)
    fade = 0. if cfg.direct_only or t60 == 0 else cfg.end_fade_ms
    if tail_seconds == 0 or cfg.backend == "fram" or cfg.late_paths == 0:
        return finish_rir(output,cfg.fs,fixed_length,fade)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 991]))
    p = cfg.late_path_count(t60)
    if cfg.hybrid_late_paths_min is not None:
        rng_count = np.random.default_rng(np.random.SeedSequence([int(seed), 994]))
        p = int(rng_count.integers(cfg.hybrid_late_paths_min,p+1))
        if p == 0:
            return finish_rir(output,cfg.fs,fixed_length,fade)
    # Stratified arrivals avoid large stochastic temporal holes. Ray direction,
    # sign and relative radius stay attached to each source for all RIR knots.
    start = min(cfg.late_start_seconds, float(t60) * .1)
    ss=slice(source_offset,source_offset+s)
    arrival = _hybrid_arrivals(rng, total_sources, p, ss, cfg.hybrid_late_sampling)
    arrival = start + arrival * (tail_seconds - start)
    direction = rng.normal(size=(total_sources, p, 3))[ss]; direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    signs = rng.choice(np.array([-1., 1.]), size=(total_sources, p))[ss]
    # Reflection density is uniform in delay; amplitudes carry the exact
    # exp(-6.9078*t/T60) decay rather than a reflection-count surrogate.
    rate = math.log(1000) / float(t60)
    ramp = np.minimum(1.0, (arrival - start) / max(.005, min(.015, float(t60)*.05)))
    envelope = np.exp(-rate * arrival) * ramp
    energy = 1 / (math.pi * max(room_constant, 1e-9)) * 10 ** (cfg.late_level_db/10)
    amplitude = signs * envelope * np.sqrt(energy / np.maximum(np.sum(envelope**2, axis=-1, keepdims=True), 1e-30))
    virtual_offset = torch.as_tensor(direction * (arrival * cfg.c)[..., None], dtype=src.dtype, device=device)
    amplitude = torch.as_tensor(amplitude, dtype=src.dtype, device=device)
    initial_center_distance = torch.linalg.vector_norm(src[0] - mic[0].mean(0), dim=-1)
    # Small geometry perturbations change individual arrival times. Account for
    # that change in the envelope, preserving the requested decay slope.
    nominal = torch.as_tensor(arrival, dtype=src.dtype, device=device)
    remaining = budget - output_bytes
    workspace_per_pair_path = cfg.fractional_taps * 32 + 64
    chunk_k = min(k, cfg.trajectory_chunk)
    chunk_p = min(p, cfg.path_chunk, max(1, remaining // max(1, chunk_k*s*m*workspace_per_pair_path)))
    if chunk_k*s*m*workspace_per_pair_path > remaining:
        raise MemoryError("memory budget cannot hold one path workspace; reduce trajectory_chunk")
    for ki in range(0, k, chunk_k):
        kc = slice(ki, min(ki+chunk_k, k))
        for pi in range(0, p, chunk_p):
            pc = slice(pi, min(pi+chunk_p, p))
            images = src[kc, :, None] + virtual_offset[None, :, pc]
            d = torch.linalg.vector_norm(images[:, :, None] - mic[kc, None, :, None], dim=-1)
            delay_seconds = d / cfg.c + initial_center_distance[None, :, None, None] / cfg.c
            delta = delay_seconds - nominal[None, :, None, pc]
            gain = amplitude[None, :, None, pc] * torch.exp(-rate * delta)
            _add_paths(output[kc], delay_seconds * cfg.fs, gain, cfg.fractional_taps)
    if cfg.hybrid_late_gaussian_fraction:
        from .native_gaussian import mix_native_gaussian_
        del images, d, delay_seconds, gain, delta
        mix_native_gaussian_(output, distance, cfg, t60, seed, source_offset, remaining)
    return finish_rir(output,cfg.fs,fixed_length,fade)


def _external_rirs(src, mic, room, t60, seed, cfg, weights, length):
    """Optional reference backends. Imports never occur for the default hybrid."""
    # Both reference packages infer their stochastic-tail decay from Sabine
    # beta. Passing the hybrid's Eyring beta would silently change their T60.
    r = room.cpu().numpy()
    area = np.repeat([r[1]*r[2], r[0]*r[2], r[0]*r[1]], 2)
    w = np.ones(6) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (6,) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("absorption_weights must be six finite positive values")
    alpha = np.ones(6) if t60 == 0 else 24*math.log(10)*np.prod(r)/(cfg.c*t60*np.dot(area,w))*w
    if (alpha > 1).any():
        raise ValueError("requested T60/wall weights are infeasible for the reference backend's Sabine model; use hybrid or increase T60")
    beta = np.sqrt(1-alpha).astype(np.float32)
    if cfg.backend == "torchrir":
        try:
            from torchrir import Room, DynamicScene, Source, MicrophoneArray
            from torchrir.config import SimulationConfig
            from torchrir.sim import simulate
        except ImportError as exc:
            raise ImportError("torchrir backend requires the separately installed torchrir package; hybrid has no such dependency") from exc
        acoustic_room = Room.shoebox(room, fs=cfg.fs, c=cfg.c, beta=beta, device=src.device)
        tdiff = min(.05, max(.005, t60/3))
        image_limit = {"max_order": 0} if cfg.direct_only or t60 == 0 else {"nb_img": tuple(int(math.ceil(tdiff*cfg.c/q))+1 for q in room.cpu().tolist())}
        sim_cfg = SimulationConfig(**image_limit,
                                   nsample=length, tdiff=None if cfg.direct_only or t60 == 0 else tdiff,
                                   device=src.device, frac_delay_length=cfg.reference_fractional_taps,
                                   image_chunk_size=cfg.path_chunk, accumulate_chunk_size=cfg.path_chunk, seed=seed)
        result = src.new_empty((src.shape[0],src.shape[1],mic.shape[1],length))
        for first in range(0,src.shape[0],cfg.trajectory_chunk):
            sc = src[first:first+cfg.trajectory_chunk]
            mc = mic[first:first+cfg.trajectory_chunk]
            scene = DynamicScene(room=acoustic_room,
                                 sources=Source(positions=sc[0]), mics=MicrophoneArray(positions=mc[0]),
                                 src_traj=sc, mic_traj=mc)
            # torchrir uses 1/r; the dataset's pressure convention is 1/(4*pi*r).
            # Normalize the whole field before replacing its direct path.
            result[first:first+len(sc)] = simulate(scene, sim_cfg).rirs / (4*math.pi)
    else:
        if src.device.type != "cuda":
            raise ValueError("gpurir backend requires a CUDA device")
        room_np = room.cpu().numpy()
        sources, microphones = src.cpu().numpy(), mic.cpu().numpy()
        tdiff = min(.05, max(.005, t60/3))
        with _GPURIR_LOCK, torch.cuda.device(src.device):
            try:
                import gpuRIR
                import gpuRIR_bind
            except ImportError as exc:
                raise ImportError("gpurir backend requires gpuRIR") from exc
            nb_img = [1, 1, 1] if cfg.direct_only or t60 == 0 else gpuRIR.t2n(tdiff, room_np)
            set_seed = getattr(gpuRIR_bind, 'set_seed', None)
            if set_seed is not None:
                set_seed(int(seed))
            chunks = [gpuRIR.simulateRIR(room_np, beta, a, b, nb_img, length/cfg.fs, cfg.fs,
                                        Tdiff=None if cfg.direct_only or t60 == 0 else tdiff, c=cfg.c)
                      for a, b in zip(sources, microphones)]
        result = torch.as_tensor(np.stack(chunks), device=src.device)
    if cfg.common_jitter_samples or cfg.direct_jitter_fraction:
        diff, common = _jitter(src, mic, seed, cfg)
        shifts = common + cfg.direct_jitter_fraction * diff
        nfft = 1 << (result.shape[-1] + 2*cfg.fractional_taps - 1).bit_length()
        freq = torch.fft.rfftfreq(nfft, device=result.device)
        for first in range(0,len(result),cfg.trajectory_chunk):
            sl=slice(first,first+cfg.trajectory_chunk)
            shifted = torch.fft.irfft(torch.fft.rfft(result[sl], nfft) * torch.exp(-2j*math.pi*freq*shifts[sl,..., None]), nfft)
            result[sl] = shifted[..., :result.shape[-1]]
    return result


def dynamic_convolve(signals, rirs, timestamps, fs=16000, *, chunk_size=4,
                     memory_budget_mb=512.0, output_length=None, window="linear", backend="loop"):
    """Emission-time crossfade overlap-add, summed over sources.

    Input [N,S], RIR [K,S,M,L], knot timestamps in seconds. ``linear`` uses
    triangular weights; ``hann`` uses complementary raised-cosine weights. Both
    sum to one at irregular knots and recording boundaries. The latter differs
    slightly from a discrete ``torch.hann_window(..., periodic=False)``: it
    preserves exact partition of unity instead of its small overlap-gain ripple.
    ``backend='loop'`` retains the established implementation. ``vectorized``
    uses the same explicit-knot windows with batched gather/scatter operations;
    float32 reduction order can differ slightly. ``gpurir`` calls the actual
    optional gpuRIR.simulateTrajectory with rectangular emission blocks and
    therefore requires ``window='rectangular'``. It requires CUDA/float32, uses
    host transfers, and is not a Hann implementation or an autograd operation.
    Full tails are retained unless output_length asks
    for an explicit recording crop. This quasi-static interpolation does not
    solve receiver motion during a long reverberant flight path or exact Doppler.
    """
    if backend not in ("loop", "vectorized", "gpurir"):
        raise ValueError("backend must be loop, vectorized, or gpurir")
    if backend == "gpurir" and window != "rectangular":
        raise ValueError("gpurir uses native rectangular emission blocks; set window='rectangular'")
    if backend != "gpurir" and window not in ("linear", "hann"):
        raise ValueError("loop/vectorized window must be linear or hann")
    h = torch.as_tensor(rirs)
    x = torch.as_tensor(signals, device=h.device, dtype=h.dtype)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or h.ndim != 4 or x.shape[1] != h.shape[1]:
        raise ValueError("signals[N,S] and rirs[K,S,M,L] must agree on S")
    if x.dtype not in (torch.float32, torch.float64):
        raise ValueError("convolution requires float32 or float64")
    if min(x.shape) < 1 or min(h.shape) < 1 or fs <= 0 or chunk_size < 1 or memory_budget_mb <= 0:
        raise ValueError("nonempty inputs and positive fs/chunk_size/memory budget required")
    if not torch.isfinite(x).all() or not torch.isfinite(h).all():
        raise ValueError("convolution input contains NaN or Inf")
    n, s = x.shape; k, _, m, length = h.shape
    knots = np.asarray(torch.as_tensor(timestamps).detach().cpu(), dtype=float) * fs
    if knots.shape != (k,) or not np.isfinite(knots).all() or (k > 1 and np.any(np.diff(knots) <= 0)):
        raise ValueError("timestamps must be finite strictly increasing with one value per RIR")
    if knots[0] > 1e-4 or knots[-1] < -1e-4 or knots[-1] > n + 1:
        raise ValueError("RIR knots must start at or before zero and end within the recording")
    full_length = n + length - 1
    outlen = full_length if output_length is None else int(output_length)
    if outlen < 1 or outlen > full_length:
        raise ValueError("output_length must lie in 1..N+L-1")
    if backend == "gpurir":
        return _gpurir_convolve(x, h, knots, outlen, int(chunk_size), memory_budget_mb)
    output = x.new_zeros((outlen, m)) if backend == "loop" else None
    starts, ends = [], []
    for j in range(k):
        starts.append(0 if j == 0 else max(0, int(math.floor(knots[j-1]))))
        ends.append(n if j == k-1 else min(n, int(math.ceil(knots[j+1]))))
    max_width = max(b-a for a,b in zip(starts, ends))
    nfft = 1 << (max_width + length - 2).bit_length()
    element = x.element_size()
    # FFT inputs, spectra, products and output plus resident source/RIR/output.
    resident = h.numel()*element + x.numel()*element + outlen*m*element
    per_knot = element*nfft*(3*s*m + 3*s + 4*m)
    if backend == "vectorized":
        per_knot += max_width*(2*s*element+48) + nfft*(8+element*m)
    budget = int(memory_budget_mb*1024**2)
    available = budget-resident
    if available < per_knot:
        raise MemoryError(f"convolution needs about {(resident+per_knot)/1024**2:.1f} MiB including RIRs; raise memory_budget_mb or reduce source/trajectory microbatch")
    chunk = min(k, int(chunk_size), max(1, available//per_knot))
    if backend == "vectorized":
        return _vectorized_convolve(x,h,knots,starts,ends,max_width,nfft,chunk,outlen,window)
    for begin in range(0, k, chunk):
        end = min(k, begin+chunk)
        blocks = x.new_zeros((end-begin, s, max_width))
        for jj, j in enumerate(range(begin, end)):
            a,b=starts[j],ends[j]
            t = torch.arange(a,b,device=x.device,dtype=x.dtype)
            left = torch.ones_like(t) if j == 0 else ((t-knots[j-1])/(knots[j]-knots[j-1])).clamp(0,1)
            right = torch.ones_like(t) if j == k-1 else ((knots[j+1]-t)/(knots[j+1]-knots[j])).clamp(0,1)
            weights = torch.minimum(left,right)
            if window == "hann":
                weights = .5 - .5 * torch.cos(math.pi * weights)
            blocks[jj,:,:b-a] = (x[a:b] * weights[:,None]).T
        xf = torch.fft.rfft(blocks, nfft)
        hf = torch.fft.rfft(h[begin:end], nfft)
        yf = torch.einsum("bsf,bsmf->bmf", xf, hf)
        y = torch.fft.irfft(yf, nfft)
        for jj,j in enumerate(range(begin,end)):
            a=starts[j]; usable=min(ends[j]-a+length-1,outlen-a)
            if usable > 0:
                output[a:a+usable] += y[jj,:,:usable].T
    return output


def _sum_source_spectra(signal, rir):
    """Contract the source axis while keeping short CUDA sums in FFT layout."""
    sources = signal.shape[-2]
    if rir.is_cuda and sources == 1:
        return rir.select(-3, 0) * signal
    if rir.is_cuda and sources == 2:
        first = rir.select(-3, 0) * signal[..., :1, :]
        return torch.addcmul(first, rir.select(-3, 1), signal[..., 1:, :])
    return torch.einsum('...sf,...smf->...mf', signal, rir)


def _vectorized_convolve(x,h,knots,starts,ends,max_width,nfft,chunk,outlen,window):
    """Same explicit-knot model as loop OLA; no implicit original-Hann clock."""
    n,s=x.shape;k,_,m,length=h.shape
    start=torch.as_tensor(starts,device=x.device,dtype=torch.long)
    stop=torch.as_tensor(ends,device=x.device,dtype=torch.long)
    previous=torch.as_tensor(np.r_[knots[0],knots[:-1]],device=x.device,dtype=x.dtype)
    following=torch.as_tensor(np.r_[knots[1:],knots[-1]],device=x.device,dtype=x.dtype)
    # Subtract in NumPy before casting, matching the loop's Python-scalar
    # denominator calculation rather than subtracting rounded float32 knots.
    left_span=torch.as_tensor(np.r_[1.,np.diff(knots)],device=x.device,dtype=x.dtype)
    right_span=torch.as_tensor(np.r_[np.diff(knots),1.],device=x.device,dtype=x.dtype)
    window_index=torch.arange(max_width,device=x.device)
    convolution_index=torch.arange(nfft,device=x.device)
    output=x.new_zeros((m,outlen))
    for first in range(0,k,chunk):
        last=min(first+chunk,k);sl=slice(first,last)
        ids=torch.arange(first,last,device=x.device)[:,None]
        samples=start[sl,None]+window_index[None]
        position=samples.to(x.dtype)
        left=((position-previous[sl,None])/left_span[sl,None]).clamp(0,1)
        right=((following[sl,None]-position)/right_span[sl,None]).clamp(0,1)
        left=torch.where(ids==0,1.,left)
        right=torch.where(ids==k-1,1.,right)
        weights=torch.minimum(left,right)
        if window=='hann':weights=.5-.5*torch.cos(math.pi*weights)
        weights=weights*(samples<stop[sl,None])
        blocks=(x[samples.clamp(0,n-1)]*weights[...,None]).permute(0,2,1).contiguous()
        xf=torch.fft.rfft(blocks,nfft)
        hf=torch.fft.rfft(h[sl],nfft)
        y=torch.fft.irfft(_sum_source_spectra(xf,hf),nfft)
        indices=start[sl,None]+convolution_index[None]
        valid=(indices<outlen)&(convolution_index[None]<(stop[sl]-start[sl]+length-1)[:,None])
        values=torch.where(valid[:,None],y,0.).permute(1,0,2).reshape(m,-1)
        # Invalid entries add exactly zero. Modulo spreads those zero writes
        # rather than creating a contention hotspot at one clamped endpoint.
        indices=indices.remainder(outlen).reshape(1,-1).expand(m,-1)
        output.scatter_add_(1,indices,values)
    return output.T.contiguous()


def _gpurir_convolve(x,h,knot_samples,outlen,chunk_size,memory_budget_mb):
    """Actual gpuRIR.simulateTrajectory, partitioned only to bound its workspace.

    gpuRIR itself truncates timestamps to integer sample boundaries. Passing
    those integer offsets with fs=1 avoids an additional seconds round trip.
    Its emission blocks are rectangular. Source and knot chunks preserve that
    model; float32 FFT partition choices can cause small rounding differences.
    """
    if h.device.type!='cuda' or h.dtype!=torch.float32:
        raise ValueError('gpurir convolution requires CUDA float32 tensors')
    if x.requires_grad or h.requires_grad:
        raise ValueError('gpurir convolution does not support autograd')
    n,s=x.shape;k,_,m,length=h.shape
    if knot_samples[0]!=0 or (knot_samples<0).any() or (knot_samples>n).any():
        raise ValueError('gpurir timestamps must begin at zero and lie within the recording')
    boundaries=np.r_[knot_samples.astype(np.int64),n]
    widths=np.diff(boundaries)
    if widths.min(initial=0)<0:
        raise ValueError('gpurir emission boundaries must be nondecreasing')
    longest=int(widths.max(initial=0))
    if longest<1:raise ValueError('gpurir requires a nonempty emission interval')
    nfft=1<<(longest+length-2).bit_length()
    resident=4*(h.numel()+x.numel()+outlen*m)
    # Native code allocates signal/RIR in-place FFT buffers. Reserve four
    # times those buffers for its separate cuFFT plans and transient storage.
    # This is an estimate, not a hard cap on a third-party CUDA allocator.
    per_knot=4*4*(nfft+2)*(m+1)
    available=int(memory_budget_mb*1024**2)-resident
    with torch.cuda.device(h.device):
        free,_=torch.cuda.mem_get_info(h.device)
        available=min(available,int(free*.8))
        if available<per_knot:
            raise MemoryError('gpurir output/native FFT workspace exceeds memory_budget_mb or available CUDA memory')
        chunk=min(k,chunk_size,max(1,available//per_knot))
        try:
            import gpuRIR
        except ImportError as exc:
            raise ImportError('gpurir convolution backend requires the optional gpuRIR package') from exc
        dry=x.detach().cpu().numpy()
        kernels=h.detach().cpu().numpy()
        output=np.zeros((outlen,m),dtype=np.float64)
        for source in range(s):
            for first in range(0,k,chunk):
                last=min(first+chunk,k);begin=int(boundaries[first]);end=int(boundaries[last])
                if end<=begin or begin>=outlen:continue
                native=gpuRIR.simulateTrajectory(np.ascontiguousarray(dry[begin:end,source]),
                    np.ascontiguousarray(kernels[first:last,source]),
                    timestamps=(boundaries[first:last]-begin).astype(np.float64),fs=1.)
                useful=min(len(native),outlen-begin)
                output[begin:begin+useful]+=native[:useful]
        return torch.as_tensor(output,dtype=h.dtype,device=h.device)


@torch.no_grad()
def render_direct(signals, source_positions, mic_positions, timestamps, *, seed,
                  config: RIRConfig | None = None, device="cpu", sample_chunk=4096,
                  output_length=None, source_offset=0, total_sources=None):
    """Samplewise fractional-delay direct path with continuous delay interpolation.

    Interpolate the physical delay and gain, then scatter each emitted sample
    through a normalized windowed sinc. This is the emission-time moving-path
    model, including Doppler from delay changes. Receiver pose is frozen at each
    emission knot; propagation-time receiver motion remains an approximation.
    For hybrid rendering, subtract the direct-only RIR from the full RIR before
    OLA and add this waveform once. Source-axis RNG offsets match generate_rirs.
    """
    cfg=config or RIRConfig()
    src=torch.as_tensor(source_positions,dtype=torch.float32,device=device)
    mic=torch.as_tensor(mic_positions,dtype=torch.float32,device=device)
    x=torch.as_tensor(signals,dtype=torch.float32,device=device)
    if x.ndim==1:x=x[:,None]
    if src.ndim!=3 or mic.ndim!=3 or x.ndim!=2 or src.shape[-1]!=3 or mic.shape[-1]!=3 or src.shape[1]!=x.shape[1] or src.shape[0]!=mic.shape[0]:
        raise ValueError("expected signal[N,S], source[K,S,3], microphone[K,M,3]")
    if min(src.shape)<1 or min(mic.shape)<1 or min(x.shape)<1:
        raise ValueError("direct render requires nonempty signals and geometry")
    if not torch.isfinite(x).all() or not torch.isfinite(src).all() or not torch.isfinite(mic).all():
        raise ValueError("direct render requires finite signal and geometry")
    if int(sample_chunk)!=sample_chunk or sample_chunk<1:
        raise ValueError("sample_chunk must be a positive integer")
    if int(source_offset)!=source_offset or (total_sources is not None and int(total_sources)!=total_sources):
        raise ValueError("source_offset and total_sources must be integers")
    source_offset=int(source_offset)
    total_sources=src.shape[1] if total_sources is None else int(total_sources)
    if source_offset<0 or source_offset+src.shape[1]>total_sources:
        raise ValueError("source_offset and source count must fit total_sources")
    times=torch.as_tensor(timestamps,dtype=torch.float64,device=device)*cfg.fs
    if times.shape!=(len(src),) or not torch.isfinite(times).all() or (len(times)>1 and (times[1:]<=times[:-1]).any()):
        raise ValueError("timestamps must be finite and increasing with one value per knot")
    if times[0]>1e-4 or times[-1]<-1e-4 or times[-1]>len(x)+1:
        raise ValueError("RIR knots must start at or before zero and end within the recording")
    distance=torch.linalg.vector_norm(src[:,:,None]-mic[:,None],dim=-1)
    if (distance<.01).any():
        raise ValueError("source-microphone separation must be at least 1 cm")
    diff,common=_jitter(src,mic,seed,cfg,source_offset,total_sources)
    delays=distance*cfg.fs/cfg.c+common+cfg.direct_jitter_fraction*diff
    if (delays<0).any():
        raise ValueError("TOA augmentation makes direct arrivals negative; reduce jitter")
    if len(times)>1 and ((delays[1:]-delays[:-1])+(times[1:]-times[:-1])[:,None,None]<=0).any():
        raise ValueError("arrival times must increase; source motion must be subsonic")
    gains=1/(4*math.pi*distance)
    n,s=x.shape;m=mic.shape[1]
    full=n+int(torch.ceil(delays.max()).cpu())+cfg.fractional_taps
    outlen=full if output_length is None else int(output_length)
    if outlen<1 or outlen>full:
        raise ValueError("output_length must fit direct arrival support")
    resident=(s*m*outlen+x.numel()+src.numel()+mic.numel())*4
    available=int(cfg.memory_budget_mb*1024**2)-resident
    per_sample=s*m*(cfg.fractional_taps*32+64)
    if available<per_sample:
        raise MemoryError("direct rendering output/workspace exceeds memory_budget_mb")
    chunk=min(int(sample_chunk),max(1,available//per_sample))
    out=x.new_zeros((s,m,outlen))
    for start in range(0,n,chunk):
        stop=min(start+chunk,n)
        t=torch.arange(start,stop,device=device,dtype=torch.float64)
        if len(times)==1:
            d=delays[0,:,:,None].expand(s,m,stop-start)
            gain=gains[0,:,:,None].expand_as(d)
        else:
            hi=torch.searchsorted(times,t).clamp(1,len(times)-1)
            lo=hi-1
            w=((t-times[lo])/(times[hi]-times[lo])).clamp(0,1).to(x.dtype)
            d=torch.lerp(delays[lo],delays[hi],w[:,None,None]).permute(1,2,0)
            gain=torch.lerp(gains[lo],gains[hi],w[:,None,None]).permute(1,2,0)
        amplitude=x[start:stop].T[:,None,:]*gain
        _add_paths(out,d,amplitude,cfg.fractional_taps,emission_samples=t.long()[None,None])
    return out.sum(0).T


def estimate_t60(rir, fs=16000, lower_db=-35.0, upper_db=-5.0):
    """Schroeder T30 (or requested interval) fit; nan if insufficient decay."""
    h = np.asarray(torch.as_tensor(rir).detach().cpu(), dtype=np.float64)
    energy = np.mean(h.reshape(-1,h.shape[-1])**2, axis=0)
    edc = np.cumsum(energy[::-1])[::-1]
    db = 10*np.log10(np.maximum(edc,1e-300)/max(edc[0],1e-300))
    mask=(db >= lower_db)&(db <= upper_db)
    if mask.sum()<8:
        return float("nan")
    slope=np.polyfit(np.arange(len(db))[mask]/fs,db[mask],1)[0]
    return float(-60/slope) if slope<0 else float("nan")
