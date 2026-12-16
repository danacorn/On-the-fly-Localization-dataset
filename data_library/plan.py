"""Compose explicit simulation and loader JSON settings without changing the render engine."""
from copy import deepcopy
from dataclasses import fields, replace
from .paths import DataPaths, SPLITS
import json
from pathlib import Path

import numpy as np

from .simulation.acoustics import RIRConfig
from .simulation.config import DatasetConfig
from .simulation.legacy import TrustedLegacyDataset
from .simulation.loaders import make_dataset, make_loader
from .simulation.storage import SavedDataset


CONFIGS = Path(__file__).with_name('configs')
# Runtime controls live in the loader document even when the low-level renderer
# receives them as part of a DatasetConfig. Each option has exactly one owner.
RIR_CHUNKS = {'memory_budget_mb', 'trajectory_chunk', 'path_chunk'}
# Older releases required these keys in their portable plan files. New
# model controls default on read so those plans retain their original sound.
LEGACY_ACOUSTIC_FIELDS = {
    'c', 'backend', 'direct_only', 'early_order', 'late_paths', 'tail_db', 'fractional_taps',
    'reference_fractional_taps', 'direct_jitter_fraction', 'early_jitter_fraction',
    'common_jitter_samples', 'jitter_angle_deg', 'jitter_phase_deg', 'jitter_frequency_hz',
    'jitter_bound_mode', 'late_start_seconds', 'late_level_db',
}
RENDER_FIELDS = {
    'audio_cache_dir', 'audio_cache_mb', 'conv_backend', 'conv_chunk_size', 'conv_precision',
    'direct_sample_chunk', 'early_rir_seconds', 'fixed_reuse_buffers',
    'fixed_workspace_mb', 'late_ola_stride', 'ola_backend', 'otf_mode', 'parallel_level',
    'precompute_labels', 'precompute_white_noise', 'recipe_transport', 'render_prefetch_batches',
    'renderer_model_reserve_mb', 'rir_scatter_backend', 'scene_grouping', 'scene_memory_budget_mb',
    'scene_microbatch_size', 'scene_render_mode', 'source_chunk_size', 'tensor_fixed_capacity',
    'worker_cpu_threads', 'worker_start_method',
}
RUN_FIELDS = {'training', 'evaluation'}


def _read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def _keys(mapping, expected, location):
    if not isinstance(mapping, dict) or set(mapping) != set(expected):
        actual = set(mapping) if isinstance(mapping, dict) else set()
        raise ValueError(f'{location}: missing {sorted(set(expected)-actual)}, unexpected {sorted(actual-set(expected))}')


def _path(value, base):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f'Expected a path or null, got {value!r}')
    return str((base / Path(value).expanduser()).resolve())


def _overlay(base, changes):
    """Apply nested overrides to privately owned settings."""
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _overlay(base[key], value)
        else:
            base[key] = deepcopy(value)


def _preset(name, renderer):
    name = {'default': 'fram_native', 'torchrir_cuda': 'torchrir', 'gpurir_cuda': 'gpurir',
            'mixed_rir_cuda': 'mixed_rir', 'fram_plane_waves_cuda': 'fram_plane_waves',
            'hybrid_native_cuda_5s': 'hybrid_native_5s', 'hybrid_native_cuda_20s': 'hybrid_native_20s'}.get(name, name)
    profiles = CONFIGS / 'profiles'
    if name not in {path.stem for path in profiles.glob('*.json')}:
        raise ValueError(f'Unknown preset {name!r}. Available presets: {DataPlan.presets()}')
    data = _read(CONFIGS / 'defaults' / 'scene.json')
    loader = _read(CONFIGS / 'defaults' / 'loader.json')
    profile = _read(profiles / (name + '.json'))
    _overlay(loader, profile.pop('loader', {}))
    _overlay(data, profile)
    if renderer is not None:
        names = DatasetConfig.available_presets()
        if renderer not in names:
            raise ValueError(f'Unknown renderer {renderer!r}. Available renderers: {names}')
        settings = _read(CONFIGS / 'renderer' / (renderer + '.json'))
        for key, value in settings.items():
            if key == 'rir':
                _keys(value, RIR_CHUNKS, f'renderer.{renderer}.rir')
                loader['rir_chunks'].update(value)
            elif key in RENDER_FIELDS:
                loader['render'][key] = value
            else:
                data['scene'][key] = value
    return data, loader


def _run_options(training, evaluation):
    training = {} if training is None else training
    evaluation = {} if evaluation is None else evaluation
    if not isinstance(training, dict) or training.keys() - {'accumulate_loader_batches'}:
        raise ValueError('plan.training accepts accumulate_loader_batches')
    count = training.get('accumulate_loader_batches', 1)
    if type(count) is not int or count < 1:
        raise ValueError('training.accumulate_loader_batches must be a positive integer')
    if not isinstance(evaluation, dict) or evaluation.keys() - {'datasets'}:
        raise ValueError('plan.evaluation accepts datasets')
    if 'datasets' in evaluation:
        names = evaluation['datasets']
        if (not isinstance(names, list) or not names
                or any(name not in ('simulated', 'locata') for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('evaluation.datasets must select simulated, locata, or both once each')
    return deepcopy(training), deepcopy(evaluation)


def _locations(data, loader, data_dir, loader_dir, paths):
    # Read older plan documents which stored locations alongside scene settings.
    legacy = {'root': data.pop('data_root', None), 'noise': data.pop('noise_root', None), 'archives': {}}
    for split in SPLITS:
        section = data['splits'][split]
        legacy[split] = section.pop('source_root', None)
        archive = section.pop('saved_path', None)
        if archive is not None:
            if section['mode'] == 'otf':
                raise ValueError(f'{split}: mode=otf requires saved_path=null')
            legacy['archives'][split] = archive
    legacy['audio_cache'] = _path(loader['render'].pop('audio_cache_dir', None), loader_dir)
    return DataPaths.load(legacy, base_dir=data_dir) if paths is None else DataPaths.load(paths)


class DataPlan:
    """An acoustic preset, corpus locations and loader settings. Opens corpora on demand."""

    def __init__(self, preset='fram_native', loader=None, *, paths=None, scene=None, rir=None,
                 splits=None, mic_positions=None, renderer=None, training=None, evaluation=None,
                 data_dir='.', loader_dir='.', data=None):
        if data is not None:
            if preset != 'fram_native':
                raise ValueError('Choose a preset or a complete data document')
            preset = data
        if isinstance(preset, dict):
            if not isinstance(loader, dict):
                raise ValueError('A complete data document requires a loader document')
            if renderer is not None:
                raise ValueError('renderer is a preset selector for inline plans')
            data, loader = deepcopy(preset), deepcopy(loader)
        else:
            data, defaults = _preset(preset, renderer)
            if loader is not None:
                _overlay(defaults, loader)
            loader = defaults
        for key, changes in (('scene', scene), ('rir', rir), ('splits', splits)):
            if changes is not None:
                if not isinstance(changes, dict):
                    raise ValueError(f'{key} must be a mapping of setting names to values')
                _overlay(data[key], changes)
        if mic_positions is not None:
            data['mic_positions'] = np.asarray(mic_positions).tolist()
        self.paths = _locations(data, loader, Path(data_dir), Path(loader_dir), paths)
        self.training, self.evaluation = _run_options(training, evaluation)
        self._data, self._loader = data, loader
        _keys(data, ('mic_positions', 'scene', 'rir', 'splits'), 'data')
        loader.setdefault('persistent_workers', False)
        loader.setdefault('persistent_render_cache', False)
        _keys(loader, ('device', 'num_workers', 'pin_memory', 'prefetch_factor',
                       'persistent_workers', 'persistent_render_cache', 'render', 'rir_chunks', 'splits'), 'loader')
        split_fields = {'mode', 'seed', 'count',
                        't60', 'white_snr', 'directional_snr', 'rir_ranges', 'trajectory_height_profile',
                        't60_curriculum', 'rir_mix'}
        scene_fields = {f.name for f in fields(DatasetConfig)} - (
            split_fields | RENDER_FIELDS | {'split', 'source_root', 'noise_root', 'rir'})
        _keys(data['scene'], scene_fields, 'data.scene')
        acoustic_fields = {f.name: f for f in fields(RIRConfig) if f.name not in RIR_CHUNKS | {'fs'}}
        rir_settings = self._data['rir']
        if isinstance(rir_settings, dict):
            # Preserve serialized acoustic identity for existing archives.
            for optional in ('hybrid_early_negative_probability', 'hybrid_late_gaussian_fraction',
                             'hybrid_late_paths_reference_t60'):
                if optional not in rir_settings:
                    acoustic_fields.pop(optional)
            for name in acoustic_fields.keys() - LEGACY_ACOUSTIC_FIELDS:
                rir_settings.setdefault(name, acoustic_fields[name].default)
        _keys(rir_settings, acoustic_fields, 'data.rir')
        if isinstance(loader.get('render'), dict):
            loader['render'].setdefault('worker_start_method', DatasetConfig.worker_start_method)
            for name, default in (('ola_backend', 'auto'), ('conv_precision', 'fp32'),
                                  ('late_ola_stride', 1), ('early_rir_seconds', 0.1)):
                loader['render'].setdefault(name, default)
        _keys(loader['render'], RENDER_FIELDS - {'audio_cache_dir'}, 'loader.render')
        _keys(loader['rir_chunks'], RIR_CHUNKS, 'loader.rir_chunks')
        _keys(data['splits'], SPLITS, 'data.splits')
        _keys(loader['splits'], SPLITS, 'loader.splits')
        for split in SPLITS:
            split_data = self._data['splits'][split]
            if isinstance(split_data, dict):
                split_data.setdefault('rir_ranges', {})
                split_data.setdefault('trajectory_height_profile', None)
                split_data.setdefault('t60_curriculum', None)
                split_data.setdefault('rir_mix', [])
            _keys(split_data, split_fields, f'data.splits.{split}')
            _keys(loader['splits'][split], ('batch_size', 'shuffle', 'drop_last'), f'loader.splits.{split}')
        mics = np.asarray(data['mic_positions'], dtype=np.float32)
        if mics.ndim != 2 or mics.shape[1] != 3 or len(mics) < 2 or not np.isfinite(mics).all():
            raise ValueError('mic_positions must contain at least two finite [x,y,z] coordinates')
        self.mic_positions = mics.copy()
        self.mic_positions.setflags(write=False)
        self._configs = {}
        self._saved = {}
        for split in SPLITS:
            settings = dict(self._data['splits'][split])
            mode = settings.pop('mode')
            self._saved[split] = self.paths.archives.get(split)
            if mode not in ('otf', 'saved', 'trusted_legacy_wav'):
                raise ValueError(f'{split}: unknown dataset mode {mode!r}')
            if mode != 'otf' and self._saved[split] is None:
                raise ValueError(f'{split}: supply paths.archives.{split} for {mode} mode')
            rir = dict(rir_settings, **loader['rir_chunks'])
            RIRConfig(fs=data['scene']['fs'], **rir)
            self._configs[split] = DatasetConfig.for_split(
                split, data_root=self.paths.root, source_root=getattr(self.paths, split),
                noise_root=self.paths.noise, audio_cache_dir=self.paths.audio_cache,
                rir=rir, **data['scene'], **loader['render'], **settings)
            options = self.loader_settings(split)
            if split != 'train' and (options['shuffle'] or options['drop_last']):
                raise ValueError(f'{split} evaluation requires shuffle=false and drop_last=false')
            for key in ('shuffle', 'drop_last', 'pin_memory', 'persistent_workers', 'persistent_render_cache'):
                if not isinstance(options[key], bool):
                    raise ValueError(f'{key} must be a boolean')
            for key in ('batch_size', 'num_workers', 'prefetch_factor'):
                if type(options[key]) is not int or options[key] < int(key != 'num_workers'):
                    raise ValueError(f'{key} has invalid value {options[key]!r}')

    @staticmethod
    def presets():
        """List the packaged scene presets."""
        return tuple(sorted(p.stem for p in (CONFIGS / 'profiles').glob('*.json')))

    @classmethod
    def builtin(cls, name='default', *, paths=None):
        return cls(name, paths=paths)

    @classmethod
    def from_file(cls, path, *, paths=None):
        """Load a compact preset or a pair of scene/loader documents."""
        path = Path(path).expanduser().resolve()
        spec = _read(path)
        if paths is None and 'paths' in spec:
            paths = DataPaths.load(spec['paths'], base_dir=path.parent)
        if 'data' in spec:
            _keys({k: v for k, v in spec.items() if k not in RUN_FIELDS | {'paths'}},
                  ('data', 'loader'), str(path))
            return cls.from_files(path.parent / spec['data'], path.parent / spec['loader'], paths=paths,
                                  training=spec.get('training'), evaluation=spec.get('evaluation'))
        allowed = {'preset', 'renderer', 'scene', 'rir', 'splits', 'loader', 'mic_positions', 'paths'} | RUN_FIELDS
        if set(spec) - allowed:
            raise ValueError(f'Unknown plan fields {sorted(set(spec) - allowed)}')
        return cls(**{k: v for k, v in spec.items() if k != 'paths'}, paths=paths,
                   data_dir=path.parent, loader_dir=path.parent)

    @classmethod
    def from_files(cls, data_path, loader_path, *, paths=None, training=None, evaluation=None):
        data, loader = (Path(p).expanduser().resolve() for p in (data_path, loader_path))
        return cls(_read(data), _read(loader), data_dir=data.parent, loader_dir=loader.parent,
                   paths=paths, training=training, evaluation=evaluation)

    @classmethod
    def from_dicts(cls, data, loader, *, base_dir='.', paths=None, training=None, evaluation=None):
        return cls(data, loader, data_dir=base_dir, loader_dir=base_dir, paths=paths,
                   training=training, evaluation=evaluation)

    def documents(self):
        """Copy the portable scene and loader documents, independently of corpus locations."""
        return deepcopy(self._data), deepcopy(self._loader)

    def _manifest(self, split):
        root = Path(self._saved[split])
        manifest = _read(root / 'manifest.json')
        if manifest.get('format') != 'moving_data_v1' or not manifest.get('complete'):
            raise ValueError(f'Incomplete or unsupported saved manifest: {root}')
        config = DatasetConfig.from_dict(manifest['config'])
        actual_split = 'val' if config.split == 'dev' else config.split
        if actual_split != split:
            raise ValueError(f'{split} received saved split {config.split!r} in {root}')
        mics = np.asarray(manifest['mic_positions'])
        if mics.shape != self.mic_positions.shape or not np.allclose(mics, self.mic_positions, rtol=0, atol=1e-7):
            raise ValueError(f'{split}: saved mic positions/order differ from configured topology')
        # Reading a saved split uses the current loader's worker policy.
        return replace(config, count=manifest['count'], worker_start_method=self._configs[split].worker_start_method)

    def config(self, split):
        """Actual DatasetConfig, taking acoustic settings from the manifest in saved mode."""
        mode = self._data['splits'][split]['mode']
        if mode == 'saved':
            return self._manifest(split)
        if mode == 'trusted_legacy_wav':
            return self.dataset(split).config
        return deepcopy(self._configs[split])

    def dataset(self, split):
        """Open one split. Reading a saved split requires only its NPZ files and manifest."""
        mode = self._data['splits'][split]['mode']
        if mode == 'trusted_legacy_wav':
            return TrustedLegacyDataset(self._saved[split], self._configs[split], self.mic_positions, trusted=True)
        config = self.config(split)
        if mode == 'saved':
            saved = SavedDataset(self._saved[split])
            saved.config = config
            return saved
        if not config.synthetic_audio and self.paths.root is None:
            if getattr(self.paths, split) is None:
                raise ValueError(f'Supply paths.{split} for speech before opening the {split} loader')
            if any(config.noise_mode_probabilities[1:]) and self.paths.noise is None:
                raise ValueError('Supply paths.noise for directional noise')
        return make_dataset(config, mic_positions=self.mic_positions.copy())

    def loader_settings(self, split):
        options = {k:v for k,v in self._loader.items() if k not in ('render', 'rir_chunks', 'splits')}
        return dict(options, **self._loader['splits'][split])

    def loader(self, split, *, device=None, num_workers=None, batch_size=None, shuffle_seed=None):
        """Create a loader. Explicit call arguments apply only to this loader instance."""
        options = self.loader_settings(split)
        for key,value in {'device':device, 'num_workers':num_workers, 'batch_size':batch_size}.items():
            if value is not None:
                options[key] = value
        return make_loader(self.dataset(split), shuffle_seed=shuffle_seed, **options)

    def resolved(self):
        """JSON-serializable effective settings, including corpus paths and saved metadata."""
        return dict(mic_positions=self.mic_positions.tolist(), paths=self.paths.as_dict(),
                    training=deepcopy(self.training), evaluation=deepcopy(self.evaluation), splits={
            split:dict(mode=self._data['splits'][split]['mode'], saved_path=self._saved[split],
                       data=self.config(split).as_dict(), loader=self.loader_settings(split))
            for split in SPLITS
        })
