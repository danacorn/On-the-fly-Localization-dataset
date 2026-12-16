"""Regression tests for the config-driven example. Install the examples extra."""
import json

import numpy as np
import pytest
import soundfile as sf
import torch

from examples.training.configuration import ROOT, SECTIONS, load_run


def test_compile_mode_is_optional_and_validated(tmp_path):
    run = ROOT / 'configs/runs/default.json'
    spec = json.loads(run.read_text())
    for key in SECTIONS:
        spec[key] = str(run.parent / spec[key])
    training = json.loads((run.parent / spec['training']).read_text())
    cfg = tmp_path / 'training.json'
    spec['training'] = str(cfg)
    entry = tmp_path / 'run.json'
    entry.write_text(json.dumps(spec))
    training.pop('compile_mode')
    cfg.write_text(json.dumps(training))
    assert load_run(entry)['training']['compile_mode'] is None
    training['compile_mode'] = 'max-autotune-no-cudagraphs'
    cfg.write_text(json.dumps(training))
    assert load_run(entry)['training']['compile_mode'] == training['compile_mode']
    training['compile_mode'] = 'invalid'
    cfg.write_text(json.dumps(training))
    with pytest.raises(ValueError, match='compile_mode'):
        load_run(entry)


def test_locata_sorts_selected_inputs_by_effective_duration(tmp_path):
    pytest.importorskip('pandas')
    pytest.importorskip('tqdm')
    from examples.training.evaluation.locata import recordings

    def write(task, name, rate, seconds, silence=0):
        folder = tmp_path / 'eval' / f'task{task}' / name / 'benchmark2'
        folder.mkdir(parents=True)
        audio = np.full((int(rate * seconds), 2), 0.5, dtype='float32')
        audio[:int(rate * silence), 0] = 0
        sf.write(folder / 'audio_array_benchmark2.wav', audio, rate)

    write(1, 'a', 16000, 1)
    write(1, 'b', 8000, 1.5)
    write(1, 'excluded', 16000, 4)
    write(2, 'c', 16000, 2, silence=1.5)
    settings = dict(root=tmp_path, array='benchmark2', splits=['eval'], tasks=[1, 2],
                    recordings=[], max_recordings_per_task=2, trim_initial_silence=False, max_seconds=None)

    def order():
        return [meta['recording'] for meta, _ in recordings(settings, 16000)]

    assert order() == ['c', 'b', 'a']
    settings['trim_initial_silence'] = True
    assert order() == ['b', 'a', 'c']
    settings['max_seconds'] = 1
    assert order() == ['a', 'b', 'c']  # Equal lengths retain the original selection order.


def test_limited_simulation_releases_its_iterator_before_next_dataset():
    pytest.importorskip('pandas')
    pytest.importorskip('tqdm')
    from examples.training.evaluation.runner import _simulation_stream

    closed = []

    def batches():
        try:
            yield torch.zeros(2, 32, 2), dict(doa=torch.zeros(2, 1, 2, 1), vad_sources=torch.ones(2, 1, 1))
            pytest.fail('Read past the scene limit')
        finally:
            closed.append(True)

    def predict(audio):
        return dict(doa=torch.zeros(len(audio), 1, 1, 2), activity=torch.ones(len(audio), 1, 1))

    loader = batches()
    assert len(list(_simulation_stream(predict, loader, 1, torch.device('cpu')))) == 1
    assert closed
