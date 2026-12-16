"""Small train/validation/test helpers for saved and on-the-fly datasets.

All workers perform CPU work. On-the-fly acoustic rendering and optional saved
batch transfers run in the parent process. Labels stay on CPU, matching the
original SRPDNN learner; audio follows the requested device.
"""
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .config import DatasetConfig
from .dataset import MovingDataset, ParentRenderLoader, sample_seed, _cpu_worker
from .storage import SavedDataset
from .legacy import TrustedLegacyDataset


def _positive_integer(value, name, allow_zero=False):
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _device(value):
    if value == 'auto':
        value = 'cuda' if torch.cuda.is_available() else 'cpu'
    result = torch.device(value)
    if result.type not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu, cuda[:index], or auto')
    if result.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable')
    return result


def make_dataset(spec, *, mic_positions=None, device='cpu'):
    """Construct a dataset from a DatasetConfig or a saved dataset directory.

    Existing MovingDataset/SavedDataset instances are accepted too. A supplied
    topology must match saved/existing data; it cannot reinterpret microphone
    channels. JSON configuration files should be read with
    ``DatasetConfig.from_json`` explicitly.
    """
    if isinstance(spec, DatasetConfig):
        return MovingDataset(spec, mic_positions=mic_positions, device=str(_device(device)))
    if isinstance(spec, (str, Path)):
        dataset = SavedDataset(spec)
    elif isinstance(spec, (MovingDataset, SavedDataset, TrustedLegacyDataset)):
        dataset = spec
    else:
        raise TypeError('dataset must be a DatasetConfig, saved directory, or dataset instance')
    if getattr(dataset, 'return_details', False):
        raise ValueError('training loaders require return_details=False')
    if mic_positions is not None:
        wanted = np.asarray(mic_positions, dtype=np.float32)
        if wanted.shape != dataset.local_mics.shape or not np.allclose(wanted, dataset.local_mics, rtol=0, atol=1e-7):
            raise ValueError('mic_positions does not match the dataset microphone topology')
    return dataset


class _SavedSampler(Sampler):
    def __init__(self, dataset, shuffle, shuffle_seed):
        self.dataset = dataset
        self.shuffle = bool(shuffle)
        self.shuffle_seed = shuffle_seed
        self.epoch = 0

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            base = self.dataset.config.seed if self.shuffle_seed is None else self.shuffle_seed
            seed = sample_seed(base, self.epoch, 0, 'sampler')
            np.random.default_rng(seed).shuffle(indices)
        return iter(indices.tolist())


class SavedLoader:
    """Epoch-seeded batching of saved samples with CPU-only workers."""
    def __init__(self, dataset, *, batch_size, num_workers, device, shuffle,
                 drop_last, pin_memory, prefetch_factor, persistent_workers=False, shuffle_seed=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = _device(device)
        self.sampler = _SavedSampler(dataset, shuffle, shuffle_seed)
        options = dict(
            batch_size=batch_size, num_workers=num_workers, sampler=self.sampler,
            drop_last=drop_last, pin_memory=pin_memory, worker_init_fn=_cpu_worker,
            generator=torch.Generator().manual_seed(dataset.config.seed),
        )
        if num_workers:
            options.update(multiprocessing_context=dataset.config.worker_start_method, prefetch_factor=prefetch_factor,
                           persistent_workers=persistent_workers)
        self._loader = DataLoader(dataset, **options)

    def __len__(self):
        return len(self._loader)

    def set_epoch(self, epoch):
        self.sampler.epoch = _positive_integer(epoch, 'epoch', allow_zero=True)

    def __iter__(self):
        for audio, labels in self._loader:
            yield audio.to(self.device, non_blocking=True), labels


    def close(self):
        iterator = self._loader._iterator
        if iterator is not None:
            iterator._shutdown_workers()
            self._loader._iterator = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()


def make_loader(spec, *, batch_size=1, num_workers=0, device='cpu', shuffle=False,
                drop_last=False, pin_memory=False, prefetch_factor=2,
                persistent_workers=False, persistent_render_cache=False, mic_positions=None, shuffle_seed=None):
    """Return one loader; CUDA rendering never occurs inside a worker.

    Training code calls ``loader.set_epoch(epoch)`` before each epoch. For
    validation/test use the defaults (no shuffle, no dropped final batch), or
    use ``build_loaders`` to enforce those defaults automatically.
    By default CPU workers stop and the RIR and overlap-add workspace is
    released after each pass. Both can be retained independently.
    """
    batch_size = _positive_integer(batch_size, 'batch_size')
    num_workers = _positive_integer(num_workers, 'num_workers', allow_zero=True)
    prefetch_factor = _positive_integer(prefetch_factor, 'prefetch_factor')
    if shuffle_seed is not None:
        shuffle_seed = _positive_integer(shuffle_seed, 'shuffle_seed', allow_zero=True)
    target_device = _device(device)
    dataset = make_dataset(spec, mic_positions=mic_positions)
    if isinstance(dataset, MovingDataset):
        loader = ParentRenderLoader(
            dataset, batch_size=batch_size, num_workers=num_workers, device=str(target_device),
            shuffle=shuffle, drop_last=drop_last, pin_memory=pin_memory,
            prefetch_factor=prefetch_factor, persistent_workers=persistent_workers,
            persistent_render_cache=persistent_render_cache, shuffle_seed=shuffle_seed,
        )
        # DataLoader worker seeding must not consume the model's global RNG.
        loader._loader.generator = torch.Generator().manual_seed(dataset.config.seed)
        return loader
    return SavedLoader(
        dataset, batch_size=batch_size, num_workers=num_workers, device=target_device,
        shuffle=shuffle, drop_last=drop_last, pin_memory=pin_memory,
        prefetch_factor=prefetch_factor, persistent_workers=persistent_workers, shuffle_seed=shuffle_seed,
    )


@dataclass
class SplitLoaders:
    """Optional train/val/test loaders; only train advances with set_epoch."""
    train: Optional[object] = None
    val: Optional[object] = None
    test: Optional[object] = None

    def set_epoch(self, epoch):
        epoch = _positive_integer(epoch, 'epoch', allow_zero=True)
        if self.train is not None:
            self.train.set_epoch(epoch)


def _triplet(value, name, allow_zero=False):
    if isinstance(value, Integral) and not isinstance(value, bool):
        values = (value, value, value)
    else:
        try:
            values = tuple(value)
        except TypeError as exc:
            raise ValueError(f'{name} must be an integer or a train/val/test triple') from exc
        if len(values) != 3:
            raise ValueError(f'{name} must contain exactly train/val/test values')
    return tuple(_positive_integer(v, name, allow_zero) for v in values)


def _validate_splits(datasets):
    reference = None
    reference_name = None
    for name, dataset in datasets.items():
        if dataset is None:
            continue
        cfg = dataset.config
        actual_split = 'val' if cfg.split == 'dev' else cfg.split
        if actual_split != name:
            raise ValueError(f'{name} loader received split={cfg.split!r}; use DatasetConfig.for_split({name!r})')
        signature = (cfg.fs, int(round(cfg.fs * cfg.duration)), cfg.max_sources,
                     cfg.directional_sources, cfg.segment_length, cfg.segment_step)
        if reference is None:
            reference, reference_name = (signature, dataset.local_mics), name
        elif signature != reference[0]:
            raise ValueError(f'{name} and {reference_name} have incompatible sample rate, duration, source slots, or segmentation')
        elif dataset.local_mics.shape != reference[1].shape or not np.allclose(dataset.local_mics, reference[1], rtol=0, atol=1e-7):
            raise ValueError(f'{name} and {reference_name} have different microphone topologies/order')


def build_loaders(*, train=None, val=None, test=None, batch_size=1, num_workers=0,
                  device='cpu', mic_positions=None, pin_memory=False,
                  prefetch_factor=2, persistent_workers=False, persistent_render_cache=False, train_drop_last=False):
    """Build compatible mixed saved/on-the-fly train/val/test loaders.

    Each split accepts a DatasetConfig or saved directory; omit unwanted splits.
    ``batch_size`` and ``num_workers`` accept one integer or a train/val/test
    triple. Train is shuffled reproducibly, val/test are fixed at epoch zero and
    keep every sample. Call ``result.set_epoch(epoch)`` before a training epoch.
    """
    if train is None and val is None and test is None:
        raise ValueError('provide at least one of train, val, or test')
    batches = _triplet(batch_size, 'batch_size')
    workers = _triplet(num_workers, 'num_workers', allow_zero=True)
    specs = dict(train=train, val=val, test=test)
    datasets = {name: make_dataset(spec, mic_positions=mic_positions) if spec is not None else None
                for name, spec in specs.items()}
    _validate_splits(datasets)
    loaders = {}
    for index, (name, dataset) in enumerate(datasets.items()):
        if dataset is None:
            loaders[name] = None
            continue
        if isinstance(dataset, MovingDataset):
            dataset.set_epoch(0)
        loaders[name] = make_loader(
            dataset, batch_size=batches[index], num_workers=workers[index], device=device,
            shuffle=name == 'train', drop_last=bool(train_drop_last) if name == 'train' else False,
            pin_memory=pin_memory, prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers, persistent_render_cache=persistent_render_cache,
        )
    return SplitLoaders(**loaders)
