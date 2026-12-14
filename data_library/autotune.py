"""Find the fastest measured CUDA OTF loader settings for a fixed acoustic workload."""
import argparse
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from itertools import product
import json
from math import lcm
import os
from pathlib import Path
from statistics import median
import tempfile

import torch

from . import __version__
from .simulation.audio_io import AudioCache
from .check_data import benchmark
from .simulation.loaders import _device, _positive_integer, make_loader
from .paths import DataPaths
from .plan import DataPlan, _path, _read
from .simulation.trajectory import BENCHMARK2


AXES = (
    'batch_size', 'scene_microbatch_size', 'scene_grouping', 'trajectory_chunk', 'path_chunk',
    'rir_scatter_backend', 'num_workers', 'recipe_transport', 'prefetch_factor',
    'render_prefetch_batches',
)


def request_plan(request, directory, paths=None):
    """Resolve one workload, including references relative to its request file."""
    allowed = {'preset', 'renderer', 'plan', 'paths', 'data_root', 'noise_root', 'mic_positions', 'scene', 'rir', 'train',
               'batch', 'device', 'renderer_model_reserve_mb', 'search'}
    if not isinstance(request, dict) or set(request) - allowed:
        raise ValueError(f'Tuning request accepts {sorted(allowed)}')
    if 'plan' in request and {'preset', 'renderer'} & request.keys():
        raise ValueError('Put preset and renderer in the referenced plan or in the tuning request')
    directory = Path(directory).resolve()
    if paths is None and 'paths' in request:
        paths = DataPaths.load(request['paths'], base_dir=directory)
    base = (DataPlan.from_file(_path(request['plan'], directory), paths=paths) if 'plan' in request
            else DataPlan(request.get('preset', 'hybrid_native_5s'), paths=paths, renderer=request.get('renderer')))
    data, loader = base.documents()
    train = dict(request.get('train', {}))
    legacy = {'root': request.get('data_root'), 'noise': request.get('noise_root'),
              'train': train.pop('source_root', None)}
    if paths is not None and any(value is not None for value in legacy.values()):
        raise ValueError('Use paths for all corpus locations in this request')
    locations = base.paths.as_dict() | DataPaths.load(legacy, base_dir=directory).as_dict()
    coordinates = request.get('mic_positions')
    if isinstance(coordinates, str):
        coordinates = (BENCHMARK2.tolist() if coordinates == 'benchmark2'
                       else _read(Path(_path(coordinates, directory))))
    if 'renderer_model_reserve_mb' in request:
        loader['render']['renderer_model_reserve_mb'] = request['renderer_model_reserve_mb']
    loader['device'] = request.get('device', loader['device'])
    plan = DataPlan(data, loader, paths=locations, mic_positions=coordinates,
                    scene=request.get('scene'), rir=request.get('rir'), splits={'train': train},
                    training=base.training, evaluation=base.evaluation)
    return plan


def search_space(request, data, loader, *, accumulation=1):
    """Keep scene count, acoustic controls and the full optimizer batch fixed."""
    initial = {key: loader['render'][key] for key in (
        'scene_microbatch_size', 'scene_grouping', 'rir_scatter_backend',
        'recipe_transport', 'render_prefetch_batches',
    )}
    initial.update(loader['rir_chunks'])
    initial.update({key: loader[key] for key in ('num_workers', 'prefetch_factor')})
    batch = request.get('batch', {})
    if not isinstance(batch, dict) or set(batch) - {'size', 'accumulate'}:
        raise ValueError('batch accepts size and accumulate')
    initial['batch_size'] = _positive_integer(batch.get('size', loader['splits']['train']['batch_size']),
                                             'batch.size')
    effective = initial['batch_size'] * _positive_integer(batch.get('accumulate', accumulation), 'batch.accumulate')
    initial = {key: initial[key] for key in AXES}
    train = data['splits']['train']
    backends = {data['rir']['backend']} | {variant.get('backend', data['rir']['backend'])
                                          for variant in train['rir_mix']}
    external = bool(backends & {'torchrir', 'gpurir'})
    search = request.get('search', {})
    if not isinstance(search, dict) or set(search) - set(AXES) - {
        'strategy', 'warmup_scenes', 'measure_scenes', 'repeats', 'epoch', 'cpu_threads'
    }:
        raise ValueError('Unknown tuning search fields')
    strategy = search.get('strategy', 'coordinate')
    if strategy not in ('coordinate', 'grid'):
        raise ValueError('search.strategy must be coordinate or grid')
    defaults = {
        'batch_size': [size for size in (2, 4, 8, 16) if effective % size == 0
                       and (not loader['splits']['train']['drop_last']
                            or train['count'] % size == train['count'] % initial['batch_size'])],
        'scene_microbatch_size': [1, 2, 4, 8] if 'hybrid' in backends else [],
        'scene_grouping': ['fft', 'input_order'] if (loader['render']['otf_mode'] == 'dynamic_otf' and 'hybrid' in backends) else [],
        'trajectory_chunk': [] if external else [16, 32, 50],
        'path_chunk': [] if external else [256, 512, 1024],
        'num_workers': [0, 2, 4, 6],
        'prefetch_factor': [1, 2],
        'rir_scatter_backend': ['auto', 'torch'] if 'hybrid' in backends else [],
        'recipe_transport': ['shared_memory', 'numpy'],
        'render_prefetch_batches': [0, 1],
    }
    axes = {}
    for key in AXES:
        values = search.get(key, defaults[key] if strategy == 'coordinate' else [])
        if not isinstance(values, list):
            raise ValueError(f'search.{key} must be an array')
        for value in values:
            if key in ('rir_scatter_backend', 'recipe_transport', 'scene_grouping'):
                bank = {
                    'rir_scatter_backend': ('auto', 'torch', 'triton'),
                    'recipe_transport': ('numpy', 'shared_memory'),
                    'scene_grouping': ('fft', 'input_order'),
                }[key]
                if value not in bank:
                    raise ValueError(f'search.{key} values must be in {bank}')
            else:
                _positive_integer(value, f'search.{key}', allow_zero=key in ('num_workers', 'render_prefetch_batches'))
                if key == 'render_prefetch_batches' and value > 2:
                    raise ValueError('search.render_prefetch_batches values must be in (0, 1, 2)')
        axes[key] = list(dict.fromkeys([initial[key], *values]))
    if any(effective % size for size in axes['batch_size']):
        raise ValueError('Every candidate batch_size must divide batch.size * batch.accumulate')
    if loader['splits']['train']['drop_last'] and len({train['count'] % size for size in axes['batch_size']}) != 1:
        raise ValueError('With drop_last, every candidate batch size must drop the same number of scenes')
    if external and (len(axes['trajectory_chunk']) > 1 or len(axes['path_chunk']) > 1):
        raise ValueError('Keep trajectory_chunk and path_chunk fixed when tuning external RIRs')
    return initial, effective, axes, strategy


def loader_for_trial(loader, candidate):
    trial = deepcopy(loader)
    trial['splits']['train']['batch_size'] = candidate['batch_size']
    for key in ('scene_microbatch_size', 'scene_grouping', 'rir_scatter_backend',
                'recipe_transport', 'render_prefetch_batches'):
        trial['render'][key] = candidate[key]
    for key in ('trajectory_chunk', 'path_chunk'):
        trial['rir_chunks'][key] = candidate[key]
    for key in ('num_workers', 'prefetch_factor'):
        trial[key] = candidate[key]
    return trial


def fresh_dataset(base, config):
    dataset = copy(base)
    dataset.config = config
    for name in ('speech', 'noise'):
        catalog = getattr(base, name)
        if catalog is not None:
            local = copy(catalog)
            local.bad_files = set()
            local.audio_cache = AudioCache(config.audio_cache_mb, config.audio_cache_dir)
            setattr(dataset, name, local)
    return dataset


def check_acoustics(dataset, candidate, recipes, batch_size, device):
    """Compare the same scenes without timing or rendering to disk."""
    with torch.inference_mode():
        max_difference = 0.
        for start in range(0, len(recipes), batch_size):
            group = recipes[start:start + batch_size]
            audio, candidate_labels = candidate.render_many(group, device=device)
            for i, recipe in enumerate(group):
                reference, labels = dataset.render_many([recipe], device=device)
                torch.testing.assert_close(audio[i], reference[0], rtol=1e-4, atol=2e-5)
                for key, value in labels.items():
                    torch.testing.assert_close(candidate_labels[key][i], value[0], rtol=0, atol=0, equal_nan=True)
                max_difference = max(max_difference, (audio[i] - reference[0]).abs().amax().item())
    return max_difference


def _measure(request, base, progress):
    data, loader = base.documents()
    accumulation = base.training.get('accumulate_loader_batches', 1)
    baseline, effective, axes, strategy = search_space(request, data, loader, accumulation=accumulation)
    device = torch.device('cuda', torch.cuda.current_device())
    dataset = base.dataset('train')
    settings = request.get('search', {})
    threads = _positive_integer(settings.get('cpu_threads', 2), 'search.cpu_threads')
    torch.set_num_threads(threads)
    block = lcm(*axes['batch_size'])
    curriculum = dataset.config.t60_curriculum
    epoch = _positive_integer(settings.get('epoch', curriculum['ramp_epochs'] if curriculum else 0),
                              'search.epoch', allow_zero=True)
    warmup = _positive_integer(settings.get('warmup_scenes', 16), 'search.warmup_scenes')
    warmup = ((warmup + block - 1) // block) * block
    measured = _positive_integer(settings.get('measure_scenes', 64), 'search.measure_scenes')
    measured = min(((measured + block - 1) // block) * block, (len(dataset) - warmup) // block * block)
    if measured <= 0:
        raise ValueError(f'Tune needs at least {warmup + block} train scenes for a shared probe')
    repeats = _positive_integer(settings.get('repeats', 1), 'search.repeats')
    trials = {}

    def measure(candidate):
        current = {**candidate, 'scene_microbatch_size': min(candidate['batch_size'], candidate['scene_microbatch_size'])}
        key = tuple(current[name] for name in AXES)
        if key in trials:
            return trials[key]
        config = loader_for_trial(loader, current)
        trial = DataPlan.from_dicts(data, config, paths=base.paths)
        size = current['batch_size']
        results = []
        row = {'settings': current, 'accumulate_loader_batches': effective // size}
        try:
            for _ in range(repeats):
                torch.cuda.empty_cache()
                probe = fresh_dataset(dataset, trial.config('train'))
                with make_loader(probe, **trial.loader_settings('train')) as batches:
                    result = benchmark(batches, device, warmup // size, measured // size, epoch)
                results.append(result)
            row.update(scenes_per_second=median(point['scenes_per_second'] for point in results),
                       peak_torch_allocated_mib=max(point['peak_torch_allocated_mib'] for point in results),
                       measurements=results)
        except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
            row.update(scenes_per_second=None, error=str(exc))
        except RuntimeError as exc:
            if 'DataLoader worker' not in str(exc):
                raise
            row.update(scenes_per_second=None, error=str(exc))
        trials[key] = row
        if progress is not None:
            progress(len(trials), row)
        return row

    def speed(row):
        return row['scenes_per_second'] or 0

    first = measure(baseline)
    if strategy == 'grid':
        for values in product(*(axes[key] for key in AXES)):
            measure(dict(zip(AXES, values)))
    else:
        batches = (measure({**baseline, 'batch_size': size, 'scene_microbatch_size': micro})
                   for size, micro in product(axes['batch_size'], axes['scene_microbatch_size']))
        best = max(batches, key=speed)
        for key in AXES[2:]:
            at = best['settings']
            best = max([best, *(measure({**at, key: value}) for value in axes[key])], key=speed)
    ranked = sorted((row for row in trials.values() if speed(row)), key=speed, reverse=True)
    if not ranked:
        errors = '; '.join(dict.fromkeys(row['error'] for row in trials.values()))
        raise MemoryError(f'No candidate fit the workload. {errors}')

    # Use a one-scene baseline for the numerical check even if the requested
    # baseline batch could not fit. The recipe order covers every mixed backend.
    count = min(len(dataset), max(4, 2 * len(dataset.config.rir_mix)))
    recipes = [dataset.prepare(i, epoch=epoch) for i in range(count)]
    reference = fresh_dataset(dataset, replace(dataset.config, scene_microbatch_size=1))
    for winner in ranked:
        config = loader_for_trial(loader, winner['settings'])
        selected = DataPlan.from_dicts(data, config, paths=base.paths, evaluation=base.evaluation,
                                      training={'accumulate_loader_batches': winner['accumulate_loader_batches']})
        probe = fresh_dataset(dataset, selected.config('train'))
        try:
            difference = check_acoustics(reference, probe, recipes, winner['settings']['batch_size'], device)
        except (AssertionError, MemoryError, torch.cuda.OutOfMemoryError) as exc:
            winner['acoustic_check_error'] = str(exc)
            continue
        break
    else:
        raise RuntimeError('No measured candidate preserved the reference audio and labels')

    report = {
        'version': __version__, 'device': str(device), 'gpu': torch.cuda.get_device_name(device),
        'torch': str(torch.__version__), 'strategy': strategy, 'cpu_threads': threads, 'epoch': epoch,
        'warmup_scenes': warmup, 'measured_scenes_per_trial': measured, 'repeats': repeats,
        'effective_optimizer_batch_size': effective, 'baseline': first, 'winner': winner, 'trials': list(trials.values()),
        'acoustic_check': {'scenes': count, 'max_waveform_abs_error': difference, 'labels_equal': True},
    }
    return TuningResult(selected, report)


@dataclass
class TuningResult:
    """Fastest verified plan among the measured candidates and its measurements."""
    plan: DataPlan
    report: dict

    @property
    def accumulate_loader_batches(self):
        return self.report['winner']['accumulate_loader_batches']


def tune_loader(request, *, batch=None, search=None, paths=None, output=None, progress=None):
    """Measure a DataPlan, a workload mapping or a JSON file.

    batch sets loader size and accumulation, search sets candidate values,
    and output optionally receives a reusable plan and its local measurements.
    """
    if isinstance(request, DataPlan):
        base = request if paths is None else DataPlan.from_dicts(
            *request.documents(), paths=paths, training=request.training, evaluation=request.evaluation)
        request = {}
    else:
        directory = Path.cwd()
        if isinstance(request, (str, Path)):
            source = Path(request).expanduser().resolve()
            request, directory = _read(source), source.parent
        base = request_plan(request, directory, paths)
    request = dict(request)
    for name, overrides in (('batch', batch), ('search', search)):
        if overrides is not None:
            request[name] = dict(request.get(name, {}), **overrides)
    if base.documents()[0]['splits']['train']['mode'] != 'otf':
        raise ValueError('CUDA tuning requires an OTF train split')
    if output is not None:
        output = Path(output).expanduser().resolve()
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError(f'Choose a new or empty tuning directory: {output}')
    previous_threads = torch.get_num_threads()
    try:
        device = _device(base.loader_settings('train')['device'])
        if device.type != 'cuda':
            raise ValueError('Tuning requires a CUDA device')
        with torch.cuda.device(device):
            result = _measure(request, base, progress)
    finally:
        torch.set_num_threads(previous_threads)
    if output is not None:
        write_result(output, result)
    return result


def write_result(output, result):
    data, loader = result.plan.documents()
    report = result.report
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rir-tuning-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'result'
        stage.mkdir()
        files = {
            'data.json': data, 'loader.json': loader,
            'plan.json': {'data': 'data.json', 'loader': 'loader.json', 'paths': 'paths.json',
                          'training': result.plan.training, 'evaluation': result.plan.evaluation},
            'paths.json': result.plan.paths.as_dict(relative_to=output),
            'training_overrides.json': {'accumulate_loader_batches': report['winner']['accumulate_loader_batches']},
            'report.json': report,
        }
        for name, value in files.items():
            (stage/name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(stage, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='JSON with the workload and search options')
    parser.add_argument('--output', type=Path, required=True, help='Write the chosen config and report here')
    parser.add_argument('--paths', type=Path, help='Optional separate corpus paths JSON')
    args = parser.parse_args(argv)
    source, output = args.config.resolve(), args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('Choose a new or empty output directory')

    def progress(index, row):
        rate = row['scenes_per_second']
        result = f'{rate:.2f} scenes/s' if rate is not None else row['error']
        print(f"Trial {index} {row['settings']} → {result}", flush=True)

    report = tune_loader(source, paths=args.paths, output=output, progress=progress).report
    print(f"Selected {report['winner']['scenes_per_second']:.2f} scenes/s. Config {output / 'plan.json'}")


if __name__ == '__main__':
    main()
