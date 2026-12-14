"""Hybrid wall signs across reference, batched Torch and Triton rendering."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from data_library import DataPlan, RIRConfig, generate_rirs, generate_rirs_batch
from data_library.simulation.fused_scatter import resolve_scatter_backend


def test_hybrid_early_polarity_plan_and_direct_path():
    data, loader = DataPlan('simple_test').documents()
    data['rir'].update(backend='hybrid', hybrid_early_negative_probability=0.5)
    assert DataPlan.from_dicts(data, loader).config('train').rir['hybrid_early_negative_probability'] == 0.5
    with pytest.raises(ValueError, match='Hybrid'):
        RIRConfig(backend='fram', hybrid_early_negative_probability=0.5)

    cfg = RIRConfig(early_order=2, late_paths=24, common_jitter_samples=0)
    source = np.array([[[2.0, 1.0, 1.5]], [[2.1, 1.0, 1.5]]])
    mics = np.broadcast_to([[1.5, 2.0, 1.4], [1.55, 2.0, 1.4]], (2, 2, 3)).copy()
    args = (source, mics, [5.0, 4.0, 3.0], 0.4, 892)
    positive = generate_rirs(*args, config=cfg)
    negative = generate_rirs(*args, config=replace(cfg, hybrid_early_negative_probability=1.0))
    direct_and_late = generate_rirs(*args, config=replace(cfg, early_order=0))
    assert not torch.equal(negative, positive)
    torch.testing.assert_close((negative + positive) / 2, direct_and_late, atol=1e-8, rtol=0)
    torch.testing.assert_close(
        generate_rirs(*args, config=replace(cfg, direct_only=True, hybrid_early_negative_probability=1.0)),
        generate_rirs(*args, config=replace(cfg, direct_only=True)), atol=0, rtol=0,
    )


@pytest.mark.parametrize('probability', [0.37, 0.5, 1.0])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_early_polarity_uses_original_source_and_knot_indices(probability, device):
    if device == 'cuda' and (not torch.cuda.is_available() or resolve_scatter_backend('auto', 'cuda') != 'triton'):
        pytest.skip('CUDA Triton scatter required')
    scatter = 'triton' if device == 'cuda' else 'torch'
    src = np.array([[[[2.0, 1.0, 1.5], [3.2, 2.1, 1.6]]] * 19] * 2, dtype=np.float32)
    mics = np.broadcast_to([[1.5, 2.0, 1.4], [1.55, 2.0, 1.4], [1.59, 1.9, 1.49]], (2, 19, 3, 3)).copy()
    rooms, times, seeds = [[5, 4, 3], [6, 4, 3]], [0.4, 0.4], [39, (1 << 32) + 91]
    cfg = RIRConfig(early_order=2, late_paths=0, hybrid_early_negative_probability=probability)
    args = dict(fixed_length=4500, device=device, scatter_backend=scatter)
    result = generate_rirs_batch(src, mics, rooms, times, seeds, config=cfg, **args)
    chunked = generate_rirs_batch(
        src[:, :, 1:], mics, rooms, times, seeds, config=replace(cfg, trajectory_chunk=3, path_chunk=7),
        source_offsets=[1, 1], total_sources=[2, 2], **args,
    )
    if device == 'cuda':
        oracle = generate_rirs_batch(src, mics, rooms, times, seeds, config=cfg,
                                     **(args | {'scatter_backend': 'torch'}))
    else:
        oracle = torch.stack([
            generate_rirs(p, m, r, t, seed, config=cfg, fixed_length=4500)
            for p, m, r, t, seed in zip(src, mics, rooms, times, seeds)
        ])
    torch.testing.assert_close(result, oracle, atol=4e-8, rtol=0)
    torch.testing.assert_close(chunked, result[:, :, 1:], atol=4e-8, rtol=0)
    if probability == 0.37:
        # Static geometry isolates the random change across adjacent knots.
        assert not torch.equal(result[0, 0], result[0, 1])
