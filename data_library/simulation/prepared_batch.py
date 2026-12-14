"""CPU collation into fixed-capacity acoustic tensors and one shared storage.

DataLoader workers call :func:`pack_prepared_batch`; the parent renderer consumes
``batch.tensors`` without stacking every source chunk again. No CUDA allocation
occurs here. ``batch.recipes`` also exposes the original recipe interface as
NumPy views, so labels, saved-data generation and reference renderers remain
usable. Source padding is zero audio with finite geometry and explicit counts.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
import math
from numbers import Integral

import numpy as np
import torch


def rir_config_signature(config):
    """Identity of worker-side RIR latents. CUDA chunks and early polarity are applied in the parent."""
    if config is None:
        return None
    parent_only = {'memory_budget_mb', 'trajectory_chunk', 'path_chunk', 'hybrid_early_negative_probability'}
    return tuple((field.name, getattr(config, field.name)) for field in fields(config)
                 if field.name not in parent_only)


class PreparedBatch(Sequence):
    """A CPU acoustic batch whose large tensors share one storage handle.

    Only ``storage``, layout specifications and small metadata cross worker
    process boundaries. Tensor and NumPy views are rebuilt lazily in the parent;
    serializing those NumPy views would otherwise duplicate the audio payload.
    Returned recipe views keep the storage alive independently of this object.
    Treat packed tensors/recipe views as immutable; repack after changing a
    scene's seeds, geometry or acoustic parameters. The bound configuration
    signature lets the renderer reject or rebuild stale RIR host latents.
    """

    def __init__(self, storage, specs, metadata, rir_signature=None):
        self.storage = storage
        self.specs = specs
        self.metadata = metadata
        self.rir_config_signature = rir_signature
        self._tensors = None
        self._recipes = None

    @property
    def tensors(self):
        if self._tensors is None:
            self._tensors = {
                name: self.storage[offset:offset + size].view(dtype).reshape(shape)
                for name, (shape, dtype, offset, size) in self.specs.items()
            }
        return self._tensors

    @property
    def recipes(self):
        if self._recipes is None:
            values = {name: tensor.numpy() for name, tensor in self.tensors.items()}
            self._recipes = []
            for i, metadata in enumerate(self.metadata):
                recipe = dict(metadata)
                geom = dict(metadata['geometry'])
                speech_count = int(values['speech_counts'][i])
                directional_total = int(values['directional_totals'][i])
                recipe['dry_speech'] = values['speech'][i, :, :speech_count]
                recipe['source_vad'] = values['source_vad'][i, :, :speech_count]
                recipe['dry_directional'] = values['directional'][i, :, :directional_total]
                recipe['_prepared_white'] = values['white'][i]
                recipe['white_snr_db'] = values['white_snr_db'][i]
                recipe['directional_snr_db'] = values['directional_snr_db'][i]
                recipe['room_size'] = values['rooms'][i]
                recipe['absorption_weights'] = values['weights'][i]
                geom['source_positions'] = values['speech_positions'][i, :, :speech_count]
                geom['noise_positions'] = values['directional_positions'][i, :, :directional_total]
                geom['mic_positions'] = values['mic_positions'][i]
                geom['timestamps'] = values['timestamps']
                recipe['geometry'] = geom
                self._recipes.append(recipe)
        return self._recipes

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, key):
        return self.recipes[key]

    def __getstate__(self):
        return {'storage': self.storage, 'specs': self.specs, 'metadata': self.metadata,
                'rir_config_signature': self.rir_config_signature}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.rir_config_signature = state.get('rir_config_signature')
        self._tensors = None
        self._recipes = None

    def pin_memory(self):
        """Pin the one CPU allocation if a caller explicitly requests pinning."""
        return PreparedBatch(self.storage.pin_memory(), self.specs, self.metadata,
                             self.rir_config_signature)

    @property
    def nbytes(self):
        return self.storage.numel()


def _capacity(value, required, name):
    if value is None:
        return required
    if isinstance(value, bool) or not isinstance(value, Integral) or value < required:
        raise ValueError(f'{name} must be an integer >= the batch source count ({required})')
    return int(value)


def pack_prepared_batch(recipes, *, speech_capacity=None, directional_capacity=None,
                        share_memory=True, rir_config=None):
    """Collate prepared CPU recipes without changing their random realization.

    Pass capacities from the configured maximum source counts to keep source
    tensor shapes constant between batches. ``B`` follows the received batch,
    including the final short batch. ``N``, ``K``, ``M`` and the RIR clock must
    agree within a batch. ``share_memory=False`` avoids IPC allocation when the
    DataLoader uses zero workers. All large arrays use 64-byte aligned offsets.

    Tensor keys include ``speech [B,N,S]``, ``directional [B,N,D]``, their
    ``*_positions [B,K,S/D,3]``, ``mic_positions [B,K,M,3]``, ``white [B,N,M]``,
    ``speech_counts`` / ``directional_counts`` (active), ``directional_totals``
    (unmasked RNG source count), and ``*_distance_stats [B,S/D,2]`` (min/max).
    Native batched hybrid settings also prepare reflection and random-path
    latents in the CPU worker, stored as ``speech_rir_*`` / ``directional_rir_*``.
    Scene-model configurations pack only audio, geometry and shared metadata.
    """
    recipes = list(recipes)
    if not recipes:
        raise ValueError('pack_prepared_batch needs at least one recipe')
    b = len(recipes)
    first = recipes[0]
    n = len(first['dry_speech'])
    mic_shape = np.asarray(first['geometry']['mic_positions']).shape
    if len(mic_shape) != 3 or mic_shape[-1] != 3:
        raise ValueError('microphone positions must have shape [K,M,3]')
    k, m, _ = mic_shape
    times = np.asarray(first['geometry']['timestamps'])
    if times.shape != (k,) or not np.isfinite(times).all():
        raise ValueError('timestamps must be finite [K]')
    speech_counts = [np.asarray(r['dry_speech']).shape[1] for r in recipes]
    directional_totals = [np.asarray(r['dry_directional']).shape[1] for r in recipes]
    s = _capacity(speech_capacity, max(speech_counts), 'speech_capacity')
    d = _capacity(directional_capacity, max(directional_totals), 'directional_capacity')
    if min(n, k, m, s, d) < 1:
        raise ValueError('sample, knot, microphone and source dimensions must be positive')
    for recipe, sc, dc in zip(recipes, speech_counts, directional_totals):
        geom = recipe['geometry']
        expected = (
            (recipe['dry_speech'], (n, sc)), (recipe['source_vad'], (n, sc)),
            (recipe['dry_directional'], (n, dc)),
            (geom['source_positions'], (k, sc, 3)),
            (geom['noise_positions'], (k, dc, 3)),
            (geom['mic_positions'], (k, m, 3)),
            (recipe['white_snr_db'], (n,)), (recipe['directional_snr_db'], (n,)),
        )
        if any(np.shape(value) != shape for value, shape in expected):
            raise ValueError('prepared batches require matching N/K/M and consistent source axes')
        if not np.array_equal(times, geom['timestamps']):
            raise ValueError('prepared batches require one common RIR timestamp clock')

    # Preserve room/weight and timestamp precision used by the reference path.
    room_dtype = torch.from_numpy(np.asarray(first['room_size'])).dtype
    weight_dtype = torch.from_numpy(np.asarray(first['absorption_weights'])).dtype
    time_dtype = torch.from_numpy(times).dtype
    # Geometry also feeds labels, where downcasting changes reference DOAs.
    # The acoustic kernel performs its own float32 conversion independently.
    geometry_dtypes = {
        key: torch.from_numpy(np.asarray(first['geometry'][key])).dtype
        for key in ('source_positions', 'noise_positions', 'mic_positions')
    }
    layout = {
        'speech': ((b, n, s), torch.float32),
        'source_vad': ((b, n, s), torch.float32),
        'directional': ((b, n, d), torch.float32),
        'speech_positions': ((b, k, s, 3), geometry_dtypes['source_positions']),
        'directional_positions': ((b, k, d, 3), geometry_dtypes['noise_positions']),
        'mic_positions': ((b, k, m, 3), geometry_dtypes['mic_positions']),
        'white': ((b, n, m), torch.float32),
        'white_snr_db': ((b, n), torch.float32),
        'directional_snr_db': ((b, n), torch.float32),
        'rooms': ((b, 3), room_dtype), 'weights': ((b, 6), weight_dtype),
        't60': ((b,), torch.float64), 'seeds': ((b,), torch.int64),
        'noise_mode': ((b,), torch.int64), 'speech_counts': ((b,), torch.int64),
        'directional_counts': ((b,), torch.int64), 'directional_totals': ((b,), torch.int64),
        'timestamps': ((k,), time_dtype),
        'speech_distance_stats': ((b, s, 2), torch.float32),
        'directional_distance_stats': ((b, d, 2), torch.float32),
        'room_diagonal': ((b,), torch.float32),
    }
    host_prepared = {}
    prepare_hybrid_paths = (rir_config is not None and rir_config.backend == 'hybrid'
                            and not rir_config.needs_scene_renderer
                            and not any('rir_parameters' in recipe for recipe in recipes))
    if prepare_hybrid_paths:
        from .batch_rir import prepare_rir_host
        host_mics = np.stack([r['geometry']['mic_positions'] for r in recipes])
        host_rooms = np.stack([r['room_size'] for r in recipes])
        host_weights = np.stack([r['absorption_weights'] for r in recipes])
        host_t60 = np.asarray([r['t60'] for r in recipes], np.float64)
        for kind, capacity, totals, position_key in (
                ('speech', s, speech_counts, 'source_positions'),
                ('directional', d, directional_totals, 'noise_positions')):
            positions = np.empty((b, k, capacity, 3), np.float32)
            for i, recipe in enumerate(recipes):
                current = recipe['geometry'][position_key]
                positions[i] = current[:, :1]
                positions[i, :, :totals[i]] = current
            counts = np.asarray(totals, np.int64)
            if kind == 'directional':
                counts *= np.asarray([r['noise_mode'] in (1, 2) for r in recipes])
            seeds = [int(r['seed']) + (971 if kind == 'directional' else 0) for r in recipes]
            arrays = prepare_rir_host(positions, host_mics, host_rooms, host_t60, seeds,
                config=rir_config, absorption_weights=host_weights, source_counts=counts,
                total_sources=totals)
            for key, value in arrays.items():
                name = kind + '_rir_' + key
                value = np.asarray(value)
                host_prepared[name] = value
                layout[name] = (value.shape, torch.from_numpy(value).dtype)
    specs = {}
    total_bytes = 0
    for name, (shape, dtype) in layout.items():
        offset = (total_bytes + 63) // 64 * 64
        size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        specs[name] = (shape, dtype, offset, size)
        total_bytes = offset + size
    storage = torch.empty(total_bytes, dtype=torch.uint8)
    if share_memory:
        storage.share_memory_()
    batch = PreparedBatch(storage, specs, [], rir_config_signature(rir_config))
    tensors = batch.tensors
    values = {name: tensor.numpy() for name, tensor in tensors.items()}
    # Fill padding explicitly; recycled allocator/shared storage is never trusted.
    values['speech'].fill(0)
    values['source_vad'].fill(0)
    values['directional'].fill(0)
    values['white'].fill(0)
    values['timestamps'][:] = times
    for name, value in host_prepared.items():
        values[name][...] = value
    for i, (recipe, sc, dc) in enumerate(zip(recipes, speech_counts, directional_totals)):
        geom = recipe['geometry']
        values['speech'][i, :, :sc] = recipe['dry_speech']
        values['source_vad'][i, :, :sc] = recipe['source_vad']
        values['directional'][i, :, :dc] = recipe['dry_directional']
        # Geometry for padded sources is finite and inside the same room.
        values['speech_positions'][i] = np.asarray(geom['source_positions'])[:, :1]
        values['directional_positions'][i] = np.asarray(geom['noise_positions'])[:, :1]
        values['speech_positions'][i, :, :sc] = geom['source_positions']
        values['directional_positions'][i, :, :dc] = geom['noise_positions']
        values['mic_positions'][i] = geom['mic_positions']
        values['rooms'][i] = recipe['room_size']
        values['weights'][i] = recipe['absorption_weights']
        for key in ('t60', 'noise_mode', 'white_snr_db', 'directional_snr_db'):
            values[key][i] = recipe[key]
        values['seeds'][i] = recipe['seed']
        values['speech_counts'][i] = sc
        values['directional_totals'][i] = dc
        values['directional_counts'][i] = dc if recipe['noise_mode'] in (1, 2) else 0
        if recipe['noise_mode'] in (0, 1):
            if '_prepared_white' in recipe:
                values['white'][i] = recipe['_prepared_white']
            else:
                values['white'][i] = np.random.default_rng(recipe['seed'] + 173).standard_normal(
                    (n, m), dtype=np.float32)
        metadata = dict(recipe)
        for key in ('dry_speech', 'source_vad', 'dry_directional', '_prepared_white',
                    'white_snr_db', 'directional_snr_db', 'room_size', 'absorption_weights'):
            metadata.pop(key, None)
        metadata['geometry'] = dict(geom)
        for key in ('source_positions', 'noise_positions', 'mic_positions', 'timestamps'):
            metadata['geometry'].pop(key, None)
        batch.metadata.append(metadata)
    # Geometry reductions happen once in a CPU worker. They can replace the
    # GPU->CPU synchronization formerly needed to choose each RIR chunk length.
    mic = tensors['mic_positions'][:, :, None]
    for kind in ('speech', 'directional'):
        if not prepare_hybrid_paths:
            distances = torch.linalg.vector_norm(tensors[kind + '_positions'][:, :, :, None] - mic, dim=-1)
            tensors[kind + '_distance_stats'][..., 0] = distances.amin(dim=(1, 3))
            tensors[kind + '_distance_stats'][..., 1] = distances.amax(dim=(1, 3))
        else:
            tensors[kind + '_distance_stats'][..., 0] = tensors[kind + '_rir_distance_min']
            tensors[kind + '_distance_stats'][..., 1] = tensors[kind + '_rir_distance_max']
    tensors['room_diagonal'][:] = torch.linalg.vector_norm(tensors['rooms'].float(), dim=-1)
    return batch
