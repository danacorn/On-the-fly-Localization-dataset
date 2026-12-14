import json
from pathlib import Path

import pytest
import numpy as np

from data_library import DataPaths, DataPlan, DatasetConfig, RIRConfig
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
