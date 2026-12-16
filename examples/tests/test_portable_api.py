import gc
import json
import multiprocessing as mp
import threading
from pathlib import Path

import pytest
import numpy as np

from data_library import DataPaths, DataPlan, DatasetConfig, RIRConfig, build_loaders, generate_saved
from data_library.autotune import TuningResult, request_plan, search_space, write_result
from examples.training.configuration import ROOT, apply_plan_options, load_data_plan, load_run


def test_paths_follow_the_file_that_declares_them(tmp_path, monkeypatch):
    config = tmp_path / 'config'
    locations = tmp_path / 'locations'
    config.mkdir()
    locations.mkdir()
    (locations / 'corpora.json').write_text(json.dumps({
        'train': ['one', 'two'], 'noise': 'noise', 'locata': 'locata',
    }))
    spec = config / 'plan.json'
    spec.write_text(json.dumps({'preset': 'hybrid_native', 'paths': '../locations/corpora.json'}))
    monkeypatch.chdir(config)
    plan = DataPlan.from_file(spec)
    assert plan.config('train').source_root == tuple(str(locations / d) for d in ('one', 'two'))
    assert plan.config('train').noise_root == str(locations / 'noise')
    assert plan.paths.locata == str(locations / 'locata')
    assert str(tmp_path) not in json.dumps(plan.documents())

    spec.write_text(json.dumps({'preset': 'hybrid_native', 'paths': 'absent.json'}))
    rebound = DataPlan.from_file(spec, paths=DataPaths(train='new', noise='bg'))
    assert rebound.config('train').source_root == str(config / 'new')
    assert rebound.config('train').noise_root == str(config / 'bg')


def test_locations_and_renderer_can_be_moved_separately(tmp_path):
    settings = DataPlan('simple_test')
    data, loader = settings.documents()
    data['splits']['val']['mode'] = 'saved'
    for name, doc in [('scene', data), ('runtime', loader),
                      ('paths', {'archives': {'val': 'archive'}, 'audio_cache': 'cache'}),
                      ('plan', {'data': 'scene.json', 'loader': 'runtime.json', 'paths': 'paths.json'})]:
        (tmp_path / (name + '.json')).write_text(json.dumps(doc))
    loaded = DataPlan.from_file(tmp_path / 'plan.json')
    assert loaded.paths.archives['val'] == str(tmp_path / 'archive')
    assert loaded.config('train').audio_cache_dir == str(tmp_path / 'cache')
    assert settings.config('val').count == 4


def test_real_speech_requires_only_the_split_being_used(tmp_path):
    with pytest.raises(ValueError, match='paths.train'):
        DataPlan().dataset('train')
    plan = DataPlan(paths={'val': tmp_path}, scene={'noise_mode_probabilities': [1., 0., 0.]})
    with pytest.raises(FileNotFoundError, match='No WAV'):
        plan.dataset('val')
    with pytest.raises(ValueError, match='paths.noise'):
        DataPlan(paths={'train': tmp_path}).dataset('train')


def test_tuning_reuses_user_plan_and_corpus_config(tmp_path):
    (tmp_path / 'p.json').write_text(json.dumps({'train': 'speech', 'noise': 'noise'}))
    (tmp_path / 'job.json').write_text(json.dumps({
        'preset': 'hybrid_native_5s', 'paths': 'p.json', 'scene': {'duration': 3.0},
    }))
    plan = request_plan({'plan': 'job.json', 'train': {'t60': [.3, .7]}}, tmp_path)
    assert plan.config('train').t60 == [.3, .7]
    assert plan.config('train').duration == 3.0
    assert Path(plan.config('train').source_root) == tmp_path / 'speech'
    assert plan.documents()[0]['splits']['train'].get('source_root') is None


def test_renderer_preset_precedence():
    for name in DatasetConfig.available_presets():
        plan = DataPlan('simple_test', renderer=name)
        assert plan.config('train').rir['backend'] == 'hybrid'
    plan = DataPlan('hybrid_native_5s', renderer='fastest_short', scene={'fixed_rir_seconds': .8},
                    loader={'render': {'source_chunk_size': 2}, 'num_workers': 3})
    cfg = plan.config('train')
    assert (cfg.otf_mode, cfg.fixed_rir_seconds, cfg.source_chunk_size) == ('tensor_otf', .8, 2)
    assert plan.loader_settings('val')['num_workers'] == 3


def test_expanded_plan_matches_preset_and_exposes_all_options():
    config = Path(__file__).resolve().parents[2] / 'data_library' / 'configs'
    full_doc = json.loads((config / 'plan_all.json').read_text())
    full = DataPlan.from_file(config / 'plan_all.json')
    preset = DataPlan.from_file(config / 'plan_all_preset.json')
    data, loader = full.documents()
    assert set(data['rir']) | set(loader['rir_chunks']) | {'fs'} == RIRConfig.__dataclass_fields__.keys()
    assert set(full_doc['paths']) == DataPaths.__dataclass_fields__.keys()
    assert full.paths == preset.paths
    np.testing.assert_array_equal(full.mic_positions, preset.mic_positions)
    for split in ('train', 'val', 'test'):
        first, second = (plan.config(split).as_dict() for plan in (full, preset))
        assert RIRConfig(**first.pop('rir')) == RIRConfig(**second.pop('rir'))
        assert first == second
        assert full.loader_settings(split) == preset.loader_settings(split)
    assert full.training == preset.training
    assert full.evaluation == preset.evaluation


def test_plan_controls_survive_tuning_export_and_training(tmp_path):
    base_file = tmp_path / 'custom.json'
    base_file.write_text(json.dumps({
        'preset': 'simple_test', 'training': {'accumulate_loader_batches': 3},
        'evaluation': {'datasets': ['simulated', 'locata']}, 'paths': {'locata': 'recordings'},
    }))
    plan = request_plan({'plan': 'custom.json'}, tmp_path)
    _, effective, _, _ = search_space({}, *plan.documents(), accumulation=plan.training['accumulate_loader_batches'])
    assert effective == 6
    result = TuningResult(plan, {'winner': {'accumulate_loader_batches': 3}})
    write_result(tmp_path / 'tuned', result)
    run = load_run(ROOT / 'configs/runs/simple_test.json')
    selected = load_data_plan(run, plan_file=tmp_path / 'tuned/plan.json')
    assert selected.loader_settings('train')['persistent_workers'] is False
    assert selected.loader_settings('train')['persistent_render_cache'] is False
    assert selected.config('train').worker_start_method == 'fork'
    resolved = apply_plan_options(run, selected)
    assert resolved['training']['accumulate_loader_batches'] == 3
    assert resolved['evaluation']['datasets'] == ['simulated', 'locata']
    assert resolved['evaluation']['locata']['root'] == str(tmp_path / 'recordings')
    assert run['training']['accumulate_loader_batches'] == 2


@pytest.mark.parametrize('settings', [
    {'training': {'accumulate_loader_batches': 0}},
    {'training': {'accumulate_loader_batches': True}},
    {'evaluation': {'datasets': ['simulated', 'simulated']}},
    {'evaluation': {'datasets': ['unknown']}},
    {'evaluation': {'datasets': 'locata'}},
])
def test_invalid_plan_example_options(settings):
    with pytest.raises(ValueError):
        DataPlan('simple_test', **settings)


@pytest.mark.parametrize('prefetch', [0, 1])
def test_render_cache_is_reused_within_pass_and_released_on_exit(prefetch):
    plan = DataPlan('simple_test', splits={'train': {'count': 4}}, loader={
        'device': 'cpu',
        'render': {'otf_mode': 'tensor_otf', 'fixed_reuse_buffers': True, 'render_prefetch_batches': prefetch},
    })
    with plan.loader('train') as loader:
        batches = iter(loader)
        first, _ = next(batches)
        workspace = loader.dataset._fixed_render_workspace
        assert workspace.retained_bytes > 0
        next(batches)
        assert loader.dataset._fixed_render_workspace is workspace
        assert next(batches, None) is None
        assert workspace.retained_bytes == 0
        assert loader.dataset._fixed_render_workspace is None
        batches = iter(loader)
        again, _ = next(batches)
        np.testing.assert_array_equal(first.numpy(), again.numpy())
        batches.close()
        assert loader.dataset._fixed_render_workspace is None


@pytest.mark.skipif('fork' not in mp.get_all_start_methods(), reason='fork unavailable')
@pytest.mark.parametrize('prefetch', [0, 1])
def test_fork_starts_before_render_thread_and_exits_each_pass(monkeypatch, prefetch):
    plan = DataPlan('simple_test', splits={'train': {'count': 4}}, loader={
        'device': 'cpu', 'num_workers': 2,
        'render': {'render_prefetch_batches': prefetch},
    })
    workers = []
    process = mp.get_context('fork').Process
    start = process.start

    def record_start(worker):
        assert threading.current_thread() is threading.main_thread()
        assert not any(t.name.startswith('moving-rir-render-') for t in threading.enumerate())
        start(worker)
        workers.append(worker)

    monkeypatch.setattr(process, 'start', record_start)
    with plan.loader('train') as loader:
        init_worker = loader._loader.worker_init_fn
        parent_frozen = gc.get_freeze_count()

        def check_child_gc(worker_id):
            init_worker(worker_id)
            assert gc.get_freeze_count() > parent_frozen
            gc.collect()

        loader._loader.worker_init_fn = check_child_gc
        for epoch in range(2):
            loader.set_epoch(epoch)
            assert len(list(loader)) == 2
            assert len(workers) == 2 * (epoch + 1)
            assert all(not worker.is_alive() for worker in workers)
            assert gc.get_freeze_count() == parent_frozen


def test_packaged_loader_defaults():
    configs = ROOT.parents[1] / 'data_library' / 'configs'
    fastest = configs / 'found_fastest_preset'
    paths = list(configs.glob('plan*.json')) + list(fastest.rglob('plan.json'))
    plans = [DataPlan.from_file(path) for path in paths]
    plans.extend(DataPlan(name) for name in DataPlan.presets())
    plans.extend(DataPlan('simple_test', renderer=name) for name in DatasetConfig.available_presets())
    for plan in plans:
        for split in ('train', 'val', 'test'):
            assert plan.loader_settings(split)['persistent_workers'] is False
            assert plan.loader_settings(split)['persistent_render_cache'] is False
            assert plan.config(split).worker_start_method == 'fork'
    for family in ('dynamic', 'fixed_0p6s'):
        for batch in (1, 2, 4, 8, 16, 32, 64):
            folder = fastest / family if batch == 64 else fastest / 'by_batch_size' / family / f'b{batch}'
            assert DataPlan.from_file(folder / 'plan.json').loader_settings('train')['batch_size'] == batch


def test_missing_loader_controls_use_release_defaults():
    data, loader = DataPlan('simple_test').documents()
    loader.pop('persistent_workers')
    loader.pop('persistent_render_cache')
    loader['render'].pop('worker_start_method')
    plan = DataPlan.from_dicts(data, loader)
    assert plan.config('val').worker_start_method == 'fork'
    for key in ('persistent_workers', 'persistent_render_cache'):
        assert plan.loader_settings('val')[key] is False
        with pytest.raises(ValueError, match=key):
            DataPlan('simple_test', loader={key: 'false'})


@pytest.mark.parametrize('method', mp.get_all_start_methods())
def test_explicit_worker_policy_and_cache_reuse(method):
    plan = DataPlan('simple_test', splits={'train': {'count': 2}}, loader={
        'device': 'cpu', 'num_workers': 1, 'persistent_workers': True, 'persistent_render_cache': True,
        'render': {'worker_start_method': method, 'otf_mode': 'tensor_otf', 'fixed_reuse_buffers': True},
    })
    with plan.loader('train') as loader:
        assert loader._loader.multiprocessing_context.get_start_method() == method
        list(loader)
        workspace = loader.dataset._fixed_render_workspace
        worker, = loader._loader._iterator._workers
        assert workspace.retained_bytes > 0 and worker.is_alive()
        list(loader)
        assert worker.is_alive() and loader.dataset._fixed_render_workspace is workspace
    assert not worker.is_alive()


def test_saved_loader_uses_current_worker_policy(tmp_path):
    plan = DataPlan('simple_test')
    with build_loaders(train=plan.config('train'), num_workers=0).train as batches:
        assert batches._loader.persistent_workers is False
        assert batches.persistent_render_cache is False
    generate_saved(plan.dataset('val'), tmp_path / 'val', count=1, device='cpu')
    saved = DataPlan('simple_test', paths={'archives': {'val': tmp_path / 'val'}},
                     splits={'val': {'mode': 'saved'}},
                     loader={'device': 'cpu', 'num_workers': 1, 'render': {'worker_start_method': 'spawn'}})
    with saved.loader('val') as batches:
        assert batches._loader.multiprocessing_context.get_start_method() == 'spawn'
        assert len(list(batches)) == 1
