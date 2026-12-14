"""Optional CUDA gather for the existing plane-wave diffuse carrier."""
from inspect import signature
import math

from .fused_scatter import triton

if triton is not None:
    import triton.language as tl

    _jit_options = {}
    if 'do_not_specialize_on_alignment' in signature(triton.jit).parameters:
        shape_args = ['LENGTH', 'WAVES', 'TILES']
        _jit_options = dict(do_not_specialize=shape_args, do_not_specialize_on_alignment=shape_args)

    @triton.jit(**_jit_options)
    def _plane_wave_sum(OUTPUT, SIGNAL, ORIGINS, WEIGHTS, LENGTH, WAVES, TILES, BLOCK: tl.constexpr):
        tile = tl.program_id(0)
        row = tile // TILES
        sample = (tile % TILES) * BLOCK + tl.arange(0, BLOCK)
        valid = sample < LENGTH
        total = tl.full((BLOCK,), 0., tl.float32)
        # One thread accumulates its taps in the same order as the Torch loop.
        for wave in range(WAVES):
            ray = row * WAVES + wave
            origin = tl.load(ORIGINS + ray)
            for tap in tl.static_range(9):
                weight = tl.load(WEIGHTS + 9 * ray + tap)
                sample_value = tl.load(SIGNAL + origin + sample + tap - 4, valid, 0.)
                total += sample_value * weight
        tl.store(OUTPUT + row * LENGTH + sample, total, valid)


def plane_wave_sum(signal, origins, weights, length):
    """Interpolate seeded noise with the original nine taps and sum each wave."""
    knots, microphones, waves = origins.shape
    output = weights.new_empty((knots, microphones, length))
    block = 256
    tiles = triton.cdiv(length, block)
    _plane_wave_sum[(tiles * knots * microphones,)](
        output, signal, origins, weights, length, waves, tiles, block, num_warps=4,
        enable_fp_fusion=False)
    return output.div_(math.sqrt(waves))
