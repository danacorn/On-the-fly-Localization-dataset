"""Unit tests for fused Triton OLA (1.1), worker PreparedBatch in dynamic OTF (1.2),
and opt-in approximate convolution modes (2.2 FP16 cuFFT, 2.3 dual-rate late OLA).
"""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch

from data_library import DataPlan, DatasetConfig, dynamic_convolve_batch, make_dataset, make_loader
from data_library.simulation.batch_convolution import OLAWorkspace
from data_library.simulation.fused_ola import resolve_ola_backend


def _snr_db(reference, estimate):
    ref = reference.double()
    err = (reference - estimate).double()
    return float(10.0 * torch.log10(ref.square().sum() / err.square().sum().clamp_min(1e-30)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for Triton OLA tests')
@pytest.mark.parametrize('window', ['linear', 'hann'])
@pytest.mark.parametrize('chunk_size', [3, 16])
def test_fused_ola_matches_torch_reference_and_is_deterministic(window, chunk_size):
    assert resolve_ola_backend('auto', 'cuda', torch.float32) == 'triton'
    rng = np.random.default_rng(42)
    b, n, s, k, m, length = 3, 6400, 2, 9, 6, 1400
    x = torch.as_tensor(rng.standard_normal((b, n, s), dtype=np.float32) * 0.1, device='cuda')
    h = torch.as_tensor(rng.standard_normal((b, k, s, m, length), dtype=np.float32) * 0.02, device='cuda')
    knots = np.sort(np.r_[0.0, rng.uniform(0.02, n / 16000 - 0.02, k - 2), n / 16000])
    counts = [2, 1, 2]
    lengths = [1400, 550, 1100]
    common = dict(
        fs=16000, chunk_size=chunk_size, memory_budget_mb=1024.0,
        output_length=n + 200, window=window, source_counts=counts, rir_lengths=lengths,
    )
    ref = dynamic_convolve_batch(x, h, knots, ola_backend='torch', **common)
    ws = OLAWorkspace()
    out1 = dynamic_convolve_batch(x, h, knots, ola_backend='triton', workspace=ws, **common)
    out2 = dynamic_convolve_batch(x, h, knots, ola_backend='triton', workspace=ws, **common)
    torch.testing.assert_close(out1, ref, rtol=1e-4, atol=2e-5)
    assert torch.equal(out1, out2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for opt-in CUDA modes')
def test_optin_fp16_and_dual_rate_modes():
    rng = np.random.default_rng(7)
    b, n, s, k, m, length = 2, 16000, 2, 17, 4, 24000
    x = torch.as_tensor(rng.standard_normal((b, n, s), dtype=np.float32) * 0.15, device='cuda')
    t = torch.arange(length, device='cuda', dtype=torch.float32) / 16000.0
    env = torch.exp(-6.9 * t / 0.9)
    # Static RIR across knots: dual-rate coarse interpolation must be exact up to float32 roundoff.
    h_static = (torch.randn((b, 1, s, m, length), device='cuda') * env * 0.03).expand(b, k, s, m, length).contiguous()
    h_static[..., 80] += 0.25
    knots = np.linspace(0.0, n / 16000.0, k)
    kw = dict(fs=16000, chunk_size=17, memory_budget_mb=4096.0, output_length=n, window='hann')

    ref = dynamic_convolve_batch(x, h_static, knots, ola_backend='torch', **kw)
    half = dynamic_convolve_batch(x, h_static, knots, ola_backend='triton', precision='fp16', **kw)
    assert _snr_db(ref, half) > 48.0

    for stride in (2, 4):
        dual = dynamic_convolve_batch(
            x, h_static, knots, ola_backend='triton', late_ola_stride=stride, early_rir_seconds=0.1, **kw
        )
        torch.testing.assert_close(dual, ref, rtol=1e-4, atol=2e-5)
        dual_half = dynamic_convolve_batch(
            x, h_static, knots, ola_backend='triton', precision='fp16',
            late_ola_stride=stride, early_rir_seconds=0.1, **kw,
        )
        assert _snr_db(ref, dual_half) > 48.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for GPU loader parity')
def test_dynamic_otf_worker_prepared_batch_and_fft_grouping_parity():
    plan = DataPlan('simple_test')
    base_cfg = replace(
        plan.config('train'),
        count=6,
        otf_mode='dynamic_otf',
        conv_backend='vectorized',
        ola_window='hann',
        direct_render_mode='rir_ola',
        scene_microbatch_size=3,
        noise_mode_probabilities=(1 / 3, 1 / 3, 1 / 3),
    )
    ds_ref = make_dataset(replace(base_cfg, ola_backend='torch', recipe_transport='numpy', scene_grouping='input_order'))
    ds_fast = make_dataset(replace(base_cfg, ola_backend='auto', recipe_transport='shared_memory', scene_grouping='fft'))

    with make_loader(ds_ref, batch_size=6, num_workers=0, device='cuda', shuffle=False) as ref_loader:
        ref_audio, ref_gt = next(iter(ref_loader))
    with make_loader(ds_fast, batch_size=6, num_workers=2, device='cuda', shuffle=False) as fast_loader:
        fast_audio, fast_gt = next(iter(fast_loader))
        stats = fast_loader.last_render_stats

    assert stats['recipe_transport'] == 'prepared_tensor'
    assert stats['prepared_tensor_batch'] is True
    assert stats['ola_backend_actual'] == 'triton'
    torch.testing.assert_close(fast_audio, ref_audio, rtol=1e-4, atol=2e-5)
    for key, val in ref_gt.items():
        torch.testing.assert_close(fast_gt[key], val, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('bad_kwargs', [
    {'ola_backend': 'invalid'},
    {'conv_precision': 'bf16'},
    {'late_ola_stride': 0},
    {'late_ola_stride': True},
    {'early_rir_seconds': 0.0},
    {'early_rir_seconds': -0.1},
])
def test_invalid_convolution_config_options_rejected(bad_kwargs):
    with pytest.raises(ValueError):
        DatasetConfig(synthetic_audio=True, **bad_kwargs)
