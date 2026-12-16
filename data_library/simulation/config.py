"""Explicit simulation controls. Positions are metres, angles radians, time seconds."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import math
import os
from numbers import Integral, Real

def default_data_root():
    """Corpus parent, configurable without editing or installing into a workspace."""
    return Path('data')


def _speech_root(data_root, corpus_split):
    root = Path(data_root).expanduser()
    # The first existing location wins. The standard extracted LibriSpeech
    # layout is the default; the nested historical layout is also recognized.
    candidates = (
        root / 'LibriSpeech' / corpus_split / 'LibriSpeech' / corpus_split,
        root / 'LibriSpeech' / corpus_split,
        root / corpus_split,
    )
    return str(next((path for path in candidates if path.is_dir()), candidates[1]))


def _noise_root(data_root):
    root = Path(data_root).expanduser()
    candidates = (
        root / 'DNS_challenge' / 'DNS-Challenge' / 'datasets' / 'noise',
        root / 'DNS-Challenge' / 'datasets' / 'noise',
        root / 'noise',
    )
    return str(next((path for path in candidates if path.is_dir()), candidates[1]))


def _audio_path(value):
    if not isinstance(value, (str, os.PathLike)) or not os.fspath(value).strip():
        raise ValueError('Audio roots must be nonempty directory paths')
    return str(Path(value).expanduser())


def _source_roots(value):
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError('source_root must contain at least one directory')
        return tuple(_audio_path(path) for path in value)
    return _audio_path(value)


RENDER_PRESETS = Path(__file__).resolve().parents[1] / 'configs' / 'renderer'

def _validate_trajectory_height_profile(profile):
    if profile is None:
        return
    if not isinstance(profile, dict) or set(profile) != {'probability', 'array_center_z_m', 'speech_z_m'}:
        raise ValueError('trajectory_height_profile requires probability, array_center_z_m and speech_z_m')
    p = profile['probability']
    if isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1:
        raise ValueError('trajectory_height_profile.probability must be a number in [0,1]')
    for key in ('array_center_z_m', 'speech_z_m'):
        limits = profile[key]
        if (not isinstance(limits, (list, tuple)) or len(limits) != 2
                or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in limits)
                or not 0 <= limits[0] <= limits[1]):
            raise ValueError(f'trajectory_height_profile.{key} requires nonnegative finite [lower, upper] metres')


def _validate_rir_ranges(ranges, rir):
    """Validate split-level scene draws against the renderer which consumes them."""
    if not isinstance(ranges, dict):
        raise ValueError('rir_ranges must be an object mapping controls to [min,max]')
    if not ranges:
        return
    from .acoustics import RIRConfig
    base = RIRConfig(**rir)
    allowed = {'direct_jitter_fraction', 'common_jitter_samples'}
    if base.backend in ('fram', 'hybrid'):
        allowed.add('early_jitter_fraction')
        if base.backend == 'hybrid' or base.fram_early == 'wall_anchored':
            allowed.add('wall_jitter_samples')
        if base.backend == 'hybrid' or base.late_policy != 'native':
            allowed.add('late_level_db')
    if base.backend == 'fram':
        allowed.update(('fram_a', 'fram_b', 'fram_tau', 'fram_gain_budget_db'))
        if base.fram_polarity != 'positive':
            allowed.add('fram_negative_probability')
    for key, limits in ranges.items():
        if key not in allowed:
            raise ValueError(f'Unsupported rir_ranges control {key!r} for {base.backend}/{base.late_policy}')
        if (not isinstance(limits, (list, tuple)) or len(limits) != 2
                or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in limits)
                or limits[1] < limits[0]):
            raise ValueError(f'rir_ranges.{key} requires ordered finite [min,max]')
        if key not in ('fram_a', 'fram_b', 'late_level_db') and limits[0] < 0:
            raise ValueError(f'rir_ranges.{key} must be nonnegative')
        if key == 'fram_negative_probability' and limits[1] > 1:
            raise ValueError('rir_ranges.fram_negative_probability must fit [0,1]')
    # Independently sampled endpoints must yield a valid uniform law on every draw.
    if ranges.get('fram_a', (base.fram_a,) * 2)[1] > ranges.get('fram_b', (base.fram_b,) * 2)[0]:
        raise ValueError('maximum sampled fram_a must be <= minimum sampled fram_b')


@dataclass(frozen=True)
class DatasetConfig:
    fs: int = 16000
    duration: float = 5.0
    count: int = 1000
    seed: int = 100
    split: str = 'train'
    source_root: str | tuple[str, ...] = field(default_factory=lambda: _speech_root(default_data_root(), 'train-clean-100'))
    noise_root: str = field(default_factory=lambda: _noise_root(default_data_root()))
    sources: tuple = (1, 2, 3, 4, 5)
    max_sources: int = 5
    t60: tuple = (0.2, 1.3)
    room_min: tuple = (3.0, 3.0, 2.5)
    room_max: tuple = (11.0, 8.0, 6.0)
    abs_weights_min: tuple = (0.5,) * 6
    abs_weights_max: tuple = (1.0,) * 6
    white_snr: tuple = (-5.0, 20.0)
    directional_snr: tuple = (-5.0, 20.0)
    noise_mode_probabilities: tuple = (1/3, 1/3, 1/3)  # white, both, directional
    snr_time_variation_db: float | tuple = 0.0
    snr_control_period: float | tuple = 1.0
    directional_sources: int = 1
    trajectory_points: int = 50
    rir_rate_hz: float | None = None
    ola_window: str = 'linear'
    conv_backend: str = 'loop'
    source_state: str = 'mobile'
    trajectory_types: tuple = ('bezier', 'sinusoid', 'linear')
    static_probability: float = 0.25
    array_moving: bool = True
    array_rotating: bool = True
    random_initial_orientation: bool = True
    source_max_speed: float = 1.5
    array_max_speed: float = 0.35
    array_max_rotation_deg_s: float = 20.0
    wall_margin: float = 0.2
    min_source_array_distance: float = 0.5
    min_source_source_distance: float = 0.1
    array_pos_min: tuple = (0.3, 0.3, 0.3)
    array_pos_max: tuple = (0.7, 0.7, 0.6)
    source_gain_db: tuple = (0.0, 0.0)
    clean_silence: bool = True
    activity_dropout_probability: float = 0.2
    activity_dropout_max_seconds: float = 2.0
    conv_chunk_size: int = 4
    source_chunk_size: int = 2
    otf_mode: str = 'dynamic_otf'
    # Tensor OTF dispatch is selected at construction, independently of workers.
    parallel_level: int = 3  # 1: microphones/time, 2: +sources, 3: +scenes
    tensor_fixed_capacity: bool = True
    fixed_rir_seconds: float = 1.2
    fixed_reuse_buffers: bool = True
    fixed_workspace_mb: float = 4096.0
    # Independent of the model batch: bounds simultaneous acoustic scenes.
    scene_microbatch_size: int = 1
    scene_memory_budget_mb: float = 2048.0
    render_prefetch_batches: int = 0
    renderer_model_reserve_mb: float = 0.0
    rir_scatter_backend: str = 'auto'  # fused CUDA when available; explicit torch reference
    ola_backend: str = 'auto'  # fused deterministic Triton OLA when available; explicit torch reference
    conv_precision: str = 'fp32'  # fp32 exact default; opt-in fp16 scaled cuFFT
    late_ola_stride: int = 1  # 1 exact full-rate OLA; >1 opt-in dual-rate coarse late knots
    early_rir_seconds: float = 0.1  # split horizon when late_ola_stride > 1
    scene_render_mode: str = 'batched'  # sequential retains the old renderer explicitly
    scene_grouping: str = 'fft'  # fft: reduce padded tails; input_order: stable groups
    worker_cpu_threads: int = 1
    worker_start_method: str = 'fork'
    recipe_transport: str = 'numpy'  # shared_memory bypasses large worker pipe payloads
    precompute_labels: bool = True
    precompute_white_noise: bool = False
    audio_cache_mb: float = 128.0
    audio_cache_dir: str | None = None
    direct_render_mode: str = 'samplewise'
    direct_sample_chunk: int = 4096
    segment_length: int = 3328
    segment_step: int = 3072
    peak_limit: float = 0.95
    max_audio_retries: int = 64
    rir: dict = field(default_factory=lambda: {"backend": "fram"})
    # Explicit synthetic mode is ONLY for numerical tests, never an automatic fallback.
    synthetic_audio: bool = False

    rir_ranges: dict = field(default_factory=dict)
    trajectory_height_profile: dict | None = None
    t60_curriculum: dict | None = None
    rir_mix: tuple[dict, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'source_root', _source_roots(self.source_root))
        _validate_rir_ranges(self.rir_ranges, self.rir)
        _validate_trajectory_height_profile(self.trajectory_height_profile)
        if self.split not in ('train', 'val', 'dev', 'test'):
            raise ValueError('split must be train, val, or test (dev is accepted for saved manifests)')
        for name in ('fs', 'count', 'max_sources', 'trajectory_points', 'directional_sources', 'segment_length', 'segment_step', 'max_audio_retries', 'conv_chunk_size', 'source_chunk_size', 'direct_sample_chunk', 'scene_microbatch_size', 'worker_cpu_threads', 'late_ola_stride'):
            if not isinstance(getattr(self, name), Integral) or isinstance(getattr(self,name),bool) or getattr(self, name) < (0 if name == 'count' else 1):
                raise ValueError(f'{name} must be a positive integer (count may be zero)')
        if not math.isfinite(self.duration) or self.duration <= 0 or self.fs * self.duration < self.segment_length:
            raise ValueError('duration must contain at least one label segment')
        if not self.sources or any(int(s) != s or s < 1 or s > self.max_sources for s in self.sources):
            raise ValueError('sources must be integers in [1,max_sources]')
        for name in ('t60','white_snr','directional_snr','source_gain_db'):
            r = getattr(self, name)
            if len(r) != 2 or not all(math.isfinite(v) for v in r) or r[1] < r[0]:
                raise ValueError(f'{name} must be a finite [minimum,maximum] range')
        if self.t60[0] < 0:
            raise ValueError('t60 must be nonnegative')
        if self.t60_curriculum is not None:
            c = self.t60_curriculum
            if (self.split != 'train' or not isinstance(c, dict)
                    or set(c) != {'start_range', 'ramp_epochs'}):
                raise ValueError('Training t60_curriculum requires start_range and ramp_epochs')
            start, epochs = c['start_range'], c['ramp_epochs']
            if (not isinstance(start, (list, tuple)) or len(start) != 2
                    or any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in start)
                    or not 0 <= start[0] <= start[1] <= self.t60[1]
                    or type(epochs) is not int or epochs < 1):
                raise ValueError('t60_curriculum needs an ordered lower-reverberation range and positive ramp_epochs')
        if not isinstance(self.rir_mix, (list, tuple)):
            raise ValueError('rir_mix must be a list of RIR overrides')
        if self.rir_mix:
            from .acoustics import RIRConfig
            if self.otf_mode != 'dynamic_otf' or len(self.rir_mix) < 2:
                raise ValueError('rir_mix requires dynamic_otf and at least two variants')
            for override in self.rir_mix:
                if not isinstance(override, dict) or 'fs' in override or 'c' in override:
                    raise ValueError('rir_mix overrides must share sample rate and speed of sound')
                try:
                    variant = RIRConfig(**(dict(self.rir, fs=self.fs) | override))
                except TypeError as exc:
                    raise ValueError(f'Invalid rir_mix override: {override!r}') from exc
                if variant.backend in ('torchrir', 'gpurir') and self.source_chunk_size < max(max(self.sources), self.directional_sources):
                    raise ValueError('External RIR variants require source_chunk_size >= all speech/directional sources')
                _validate_rir_ranges(self.rir_ranges, self.rir | override)
        object.__setattr__(self, 'rir_mix', tuple(self.rir_mix))
        p = self.noise_mode_probabilities
        if len(p) != 3 or any(not math.isfinite(v) or v < 0 for v in p) or not math.isclose(sum(p),1,abs_tol=1e-6):
            raise ValueError('noise_mode_probabilities must sum to one: white,both,directional')
        if self.rir_rate_hz is not None:
            if isinstance(self.rir_rate_hz, bool) or not isinstance(self.rir_rate_hz, Real) or not math.isfinite(self.rir_rate_hz) or self.rir_rate_hz <= 0:
                raise ValueError('rir_rate_hz must be a finite positive rate or None')
        if self.conv_backend not in ('loop', 'vectorized', 'gpurir'):
            raise ValueError('conv_backend must be loop, vectorized, or gpurir')
        if self.otf_mode not in ('dynamic_otf', 'fixed_otf', 'tensor_otf'):
            raise ValueError('otf_mode must be dynamic_otf, fixed_otf or tensor_otf')
        if isinstance(self.parallel_level, bool) or not isinstance(self.parallel_level, Integral) or self.parallel_level not in (1, 2, 3):
            raise ValueError('parallel_level must be 1, 2 or 3')
        if not isinstance(self.tensor_fixed_capacity, bool):
            raise ValueError('tensor_fixed_capacity must be bool')
        if self.worker_start_method not in ('spawn', 'forkserver', 'fork'):
            raise ValueError('worker_start_method must be spawn, forkserver or fork')
        if isinstance(self.fixed_rir_seconds, bool) or not math.isfinite(self.fixed_rir_seconds) or self.fixed_rir_seconds <= 0:
            raise ValueError('fixed_rir_seconds must be finite and positive')
        if not isinstance(self.fixed_reuse_buffers, bool):
            raise ValueError('fixed_reuse_buffers must be bool')
        if isinstance(self.fixed_workspace_mb, bool) or not math.isfinite(self.fixed_workspace_mb) or self.fixed_workspace_mb < 0:
            raise ValueError('fixed_workspace_mb must be finite and nonnegative')
        if self.ola_window not in ('linear', 'hann', 'rectangular'):
            raise ValueError('ola_window must be linear, hann, or rectangular')
        if (self.conv_backend == 'gpurir') != (self.ola_window == 'rectangular'):
            raise ValueError('conv_backend=gpurir requires ola_window=rectangular; rectangular is only available with gpurir')
        if not math.isfinite(self.scene_memory_budget_mb) or self.scene_memory_budget_mb <= 0:
            raise ValueError('scene_memory_budget_mb must be finite and positive')
        if isinstance(self.render_prefetch_batches,bool) or not isinstance(self.render_prefetch_batches,Integral) or self.render_prefetch_batches not in (0,1,2):
            raise ValueError('render_prefetch_batches must be 0, 1 or 2')
        if not math.isfinite(self.renderer_model_reserve_mb) or self.renderer_model_reserve_mb<0:
            raise ValueError('renderer_model_reserve_mb must be finite and nonnegative')
        if self.rir_scatter_backend not in ('auto', 'torch', 'triton'):
            raise ValueError('rir_scatter_backend must be auto, torch or triton')
        if self.ola_backend not in ('auto', 'torch', 'triton'):
            raise ValueError('ola_backend must be auto, torch or triton')
        if self.conv_precision not in ('fp32', 'fp16'):
            raise ValueError('conv_precision must be fp32 or fp16')
        if isinstance(self.early_rir_seconds, bool) or not math.isfinite(self.early_rir_seconds) or self.early_rir_seconds <= 0:
            raise ValueError('early_rir_seconds must be finite and positive')
        if self.scene_render_mode not in ('batched', 'sequential'):
            raise ValueError('scene_render_mode must be batched or sequential')
        if self.scene_grouping not in ('fft', 'input_order'):
            raise ValueError('scene_grouping must be fft or input_order')
        if self.recipe_transport not in ('numpy', 'shared_memory'):
            raise ValueError('recipe_transport must be numpy or shared_memory')
        for name in ('precompute_labels', 'precompute_white_noise'):
            if not isinstance(getattr(self,name), bool):
                raise ValueError(f'{name} must be bool')
        if not math.isfinite(self.audio_cache_mb) or self.audio_cache_mb < 0:
            raise ValueError('audio_cache_mb must be finite and nonnegative')
        if self.audio_cache_dir is not None and not isinstance(self.audio_cache_dir, (str, Path)):
            raise ValueError('audio_cache_dir must be a path string or None')
        if self.direct_render_mode not in ('samplewise','rir_ola'):
            raise ValueError('direct_render_mode must be samplewise or rir_ola')
        if self.source_state not in ('static','mobile'):
            raise ValueError('source_state must be static or mobile')
        if any(t not in ('bezier','sinusoid','linear') for t in self.trajectory_types) or not self.trajectory_types:
            raise ValueError('trajectory_types must use bezier, sinusoid, linear')
        for name in ('static_probability','activity_dropout_probability'):
            if not 0 <= getattr(self,name) <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        for name in ('source_max_speed','array_max_speed','array_max_rotation_deg_s','activity_dropout_max_seconds','min_source_array_distance','min_source_source_distance'):
            if getattr(self,name) < 0 or not math.isfinite(getattr(self,name)):
                raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('snr_time_variation_db', 'snr_control_period'):
            for value in self.noise_pair(getattr(self, name)):
                if (not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value)
                        or value < 0 or (name == 'snr_control_period' and value == 0)):
                    raise ValueError(f'{name}: expected finite nonnegative dB variation or strictly positive period')
        if not 0 < self.peak_limit <= 1:
            raise ValueError('peak_limit must be in (0,1]')
        for lo, hi, n in ((self.room_min,self.room_max,3),(self.array_pos_min,self.array_pos_max,3),(self.abs_weights_min,self.abs_weights_max,6)):
            if len(lo)!=n or len(hi)!=n or any(not math.isfinite(a+b) or a>b for a,b in zip(lo,hi)):
                raise ValueError('invalid geometry/absorption range')
        if min(self.room_min) <= 2*self.wall_margin or self.wall_margin < 0:
            raise ValueError('room must contain wall margins')
        if not isinstance(self.seed,Integral) or self.seed<0:
            raise ValueError('seed must be a nonnegative integer')
        if any(a<0 or b>1 for a,b in zip(self.array_pos_min,self.array_pos_max)):
            raise ValueError('array_pos bounds are room fractions in [0,1]')
        if self.source_max_speed>=300 or self.array_max_speed>=300:
            raise ValueError('Trajectory simulator requires subsonic speeds below 300 m/s')
        if min(self.abs_weights_min) <= 0 or max(self.abs_weights_max)>1:
            raise ValueError('absorption weights must be in (0,1]')

    @staticmethod
    def noise_pair(value):
        """Allow a shared scalar or explicit [white, directional] controls."""
        if isinstance(value, Real):
            return value, value
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return tuple(value)
        raise ValueError('noise envelope setting must be a scalar or [white, directional]')

    @classmethod
    def for_split(cls, split, *, data_root=None, source_root=None, noise_root=None, **overrides):
        """Build train/validation/test settings with distinct speech corpora.

        ``data_root`` contains ``LibriSpeech`` and ``DNS-Challenge`` directories.
        It defaults to ``./data``. Explicit
        ``source_root`` and ``noise_root`` override discovery. Equal range
        endpoints, such as ``white_snr=(10, 10)``, fix an acoustic condition.
        """
        if split not in ('train', 'val', 'test'):
            raise ValueError('for_split expects train, val, or test')
        root = default_data_root() if data_root is None else Path(data_root).expanduser()
        corpus = {'train': 'train-clean-100', 'val': 'dev-clean', 'test': 'test-clean'}[split]
        defaults = {
            'train': dict(seed=100, count=1000),
            'val': dict(seed=102, count=300),
            'test': dict(seed=101, count=1000, t60=(0.2, 2.0),
                         white_snr=(-15.0, 25.0), directional_snr=(-15.0, 25.0)),
        }[split]
        defaults.update(overrides)
        if source_root is None:
            source_root = _speech_root(root, corpus)
        if noise_root is None:
            noise_root = _noise_root(root)
        return cls(
            split=split,
            source_root=source_root,
            noise_root=_audio_path(noise_root),
            **defaults,
        )

    def t60_at_epoch(self, epoch):
        """Interpolate the train range from epoch 1 to the full-range epoch."""
        c = self.t60_curriculum
        if c is None or epoch >= c['ramp_epochs']:
            return self.t60
        progress = max(0, epoch) / c['ramp_epochs']
        return tuple(start + (end - start) * progress
                     for start, end in zip(c['start_range'], self.t60))

    @property
    def resolved_trajectory_points(self):
        """RIR knots including both endpoints; explicit rate overrides point count."""
        if self.rir_rate_hz is None:
            return self.trajectory_points
        return math.ceil(self.duration * self.rir_rate_hz) + 1

    @property
    def resolved_rir_rate_hz(self):
        """Actual knot intervals/second: 50 points over 5 s means 9.8 Hz."""
        return (self.resolved_trajectory_points - 1) / self.duration

    def as_dict(self):
        values=asdict(self)
        if values['audio_cache_dir'] is not None:values['audio_cache_dir']=str(values['audio_cache_dir'])
        return values

    @classmethod
    def from_dict(cls, values):
        """Read a flat serialized config. Historical files without RIR settings used hybrid."""
        return cls(**({"rir": {"backend": "hybrid"}} | values))

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def available_presets(cls):
        """Names of portable presets included in the installed package."""
        return tuple(sorted(path.name[:-5] for path in RENDER_PRESETS.iterdir()
                            if path.name.endswith('.json')))

    @classmethod
    def from_preset(cls, name, *, split='train', data_root=None, source_root=None,
                    noise_root=None, **overrides):
        """Combine a bundled rendering preset with corpus and split defaults.

        Explicit keyword overrides win. ``rir`` overrides are merged with the
        preset's nested RIR controls so changing one limit retains the others.
        Presets describe a performance/quality choice, not a measured guarantee.
        """
        if name not in cls.available_presets():
            raise ValueError(f'unknown preset {name!r}; choose from {cls.available_presets()}')
        resource = RENDER_PRESETS / (name + '.json')
        values = json.loads(resource.read_text(encoding='utf-8'))
        if 'rir' in overrides:
            overrides['rir'] = dict(values.get('rir', {}), **overrides['rir'])
        values.update(overrides)
        return cls.for_split(split, data_root=data_root, source_root=source_root,
                             noise_root=noise_root, **values)

    def to_json(self,path):
        Path(path).write_text(json.dumps(self.as_dict(),indent=2)+'\n')
