"""Optional fused fractional RIR scatter with dynamic scene shapes.

The sinc tap count, launch tile, integer emissions and optional early sign mode
specialize. Scene count, source count, trajectory/path sizes, output lengths and strides are runtime values, avoiding
a compilation for each random room or T60. The native late path also fuses
image geometry and decay into the scatter. CPU and unsupported tensor types
use the explicit Torch backend through resolve_scatter_backend.
"""
from inspect import signature

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


def resolve_scatter_backend(requested='auto', device='cpu', dtype=torch.float32):
    """Resolve the fast backend while honoring PyTorch's determinism policy.

    Triton's floating-point atomic additions are not deterministic. Even in
    PyTorch's warn-only mode, ``auto`` delegates to Torch so its registered
    deterministic implementation (or its normal diagnostic) remains in charge.
    """
    if requested not in ('auto', 'torch', 'triton'):
        raise ValueError('scatter backend must be auto, torch, or triton')
    if torch.are_deterministic_algorithms_enabled():
        if requested == 'triton':
            raise RuntimeError(
                'Triton scatter uses nondeterministic floating-point atomic additions '
                'and cannot honor torch.use_deterministic_algorithms(True). '
                'Use scatter_backend="auto" or "torch" to follow the PyTorch policy.'
            )
        return 'torch'
    supported = torch.device(device).type == 'cuda' and dtype == torch.float32 and triton is not None
    if requested == 'triton' and not supported:
        raise ValueError('triton scatter requires installed Triton and CUDA float32 tensors')
    return 'triton' if supported and requested != 'torch' else 'torch'



if triton is not None:
    # These hints only limit JIT cache specialization. Older Triton versions
    # can compile the same kernel using their default specialization policy.
    _jit_options = {}
    if 'do_not_specialize_on_alignment' in signature(triton.jit).parameters:
        _shape_args = ['STRIDE_B', 'STRIDE_K', 'STRIDE_S', 'STRIDE_M', 'K', 'S', 'M', 'P']
        _early_args = [*_shape_args, 'FIRST_KNOT', 'FIRST_IMAGE', 'DIRECT_IMAGE', 'NEGATIVE_MAX']
        _jit_options = {
            'do_not_specialize': _early_args,
            'do_not_specialize_on_alignment': [
                'RIR', 'DELAYS', 'AMPLITUDES', 'LENGTHS', 'EMISSION', 'SOURCE_KEYS', 'IMAGE_KEYS', *_early_args,
            ],
        }

    @triton.jit
    def _scatter_sinc(RIR, base, delay, amp, length, path_valid, emission,
                      TAPS: tl.constexpr, TAP_BLOCK: tl.constexpr):
        center = libdevice.nearbyint(delay).to(tl.int32)
        tap = tl.arange(0, TAP_BLOCK)
        indices = center[:, None] + tap[None, :] - TAPS // 2
        delta = indices.to(tl.float32) - delay[:, None]
        pi_delta = 3.141592653589793 * delta
        sinc = tl.where(delta == 0., 1., tl.sin(pi_delta) / pi_delta)
        window = .5 + .5 * tl.cos(3.141592653589793 * delta / (TAPS // 2 + 1))
        kernel = tl.where(tap[None, :] < TAPS, sinc * window, 0.)
        normalization = tl.maximum(tl.sum(kernel, axis=1), 1.e-8)
        value = amp[:, None] * (kernel / normalization[:, None])
        # The emission clock stays integer until after the relative sinc taps.
        indices = indices.to(tl.int64) + emission[:, None]
        valid = path_valid[:, None] & (tap[None, :] < TAPS) & (indices >= 0) & (indices < length)
        tl.atomic_add(RIR + base[:, None] + indices, value, mask=valid, sem='relaxed')

    @triton.jit(**_jit_options)
    def _fractional_scatter(RIR, DELAYS, AMPLITUDES, LENGTHS, EMISSION, SOURCE_KEYS, IMAGE_KEYS,
                            STRIDE_B, STRIDE_K, STRIDE_S, STRIDE_M,
                            K, S, M, P, FIRST_KNOT, FIRST_IMAGE, DIRECT_IMAGE, NEGATIVE_MAX,
                            TAPS: tl.constexpr, TAP_BLOCK: tl.constexpr,
                            BLOCK: tl.constexpr, HAS_EMISSION: tl.constexpr, EARLY_POLARITY: tl.constexpr):
        scene = tl.program_id(1)
        flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        path_valid = flat < K*S*M*P
        absolute = scene*K*S*M*P + flat
        delay = tl.load(DELAYS + absolute, mask=path_valid, other=0.)
        amp = tl.load(AMPLITUDES + absolute, mask=path_valid, other=0.)
        if HAS_EMISSION:
            emission = tl.load(EMISSION + flat % P, mask=path_valid, other=0).to(tl.int64)
        else:
            emission = tl.full((BLOCK,), 0, tl.int64)
        row = flat // P
        knot = row // (S*M)
        source = (row // M) % S
        mic = row % M
        if EARLY_POLARITY:
            image = FIRST_IMAGE + flat % P
            key = tl.load(SOURCE_KEYS + scene*S + source, path_valid, 0).to(tl.uint32)
            image_key = tl.load(IMAGE_KEYS + image, path_valid, 0).to(tl.uint32)
            counter = (key ^ image_key ^ ((FIRST_KNOT + knot).to(tl.uint32) * 0x85EBCA77)
                       ^ (mic.to(tl.uint32) * 0x27D4EB2F))
            # Match early_negative_mask. Compute one sign per arrival before tap expansion.
            counter = (counter ^ (counter >> 16)) * 0x7FEB352D
            counter = (counter ^ (counter >> 15)) * 0x846CA68B
            counter = counter ^ (counter >> 16)
            flip = (image != DIRECT_IMAGE) & (counter <= NEGATIVE_MAX.to(tl.uint32))
            sign_bit = flip.to(tl.uint32) << 31
            amp = (amp.to(tl.uint32, bitcast=True) ^ sign_bit).to(tl.float32, bitcast=True)
        base = (scene.to(tl.int64)*STRIDE_B + knot.to(tl.int64)*STRIDE_K
                + source*STRIDE_S + mic*STRIDE_M)
        _scatter_sinc(RIR, base, delay, amp, tl.load(LENGTHS + scene),
                      path_valid, emission, TAPS, TAP_BLOCK)

    _late_options = {}
    if _jit_options:
        late_shape = [*_shape_args, 'SRC_STRIDE_B', 'SRC_STRIDE_K', 'MIC_STRIDE_B',
                      'MIC_STRIDE_K', 'TOTAL_PATHS', 'FIRST_PATH', 'SAMPLE_RATE']
        _late_options = dict(do_not_specialize=late_shape,
                             do_not_specialize_on_alignment=late_shape)

    @triton.jit(**_late_options)
    def _late_fractional_scatter(RIR, SOURCE, MICS, VIRTUAL, AMPLITUDE, NOMINAL, RATE,
                                 INITIAL, LENGTHS, STRIDE_B, STRIDE_K, STRIDE_S, STRIDE_M,
                                 SRC_STRIDE_B, SRC_STRIDE_K, MIC_STRIDE_B, MIC_STRIDE_K,
                                 K, S, M, P, TOTAL_PATHS, FIRST_PATH, INV_C, SAMPLE_RATE,
                                 TAPS: tl.constexpr, TAP_BLOCK: tl.constexpr,
                                 BLOCK: tl.constexpr):
        scene = tl.program_id(1)
        flat = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        path_valid = flat < K*S*M*P
        row = flat // P
        knot = row // (S*M)
        source = (row // M) % S
        mic = row % M
        ray = (scene*S + source)*TOTAL_PATHS + FIRST_PATH + flat % P
        src_base = scene*SRC_STRIDE_B + knot*SRC_STRIDE_K + source*3
        mic_base = scene*MIC_STRIDE_B + knot*MIC_STRIDE_K + mic*3
        distance2 = tl.full((BLOCK,), 0., tl.float32)
        # Match the CUDA three-coordinate reduction's (x + z) + y order.
        for component in tl.static_range(3):
            axis = (0, 2, 1)[component]
            image = tl.load(SOURCE + src_base + axis, path_valid, 0.)
            image += tl.load(VIRTUAL + 3*ray + axis, path_valid, 0.)
            displacement = image - tl.load(MICS + mic_base + axis, path_valid, 0.)
            distance2 += displacement*displacement
        initial = tl.load(INITIAL + scene*S + source, path_valid, 0.)
        delay = tl.sqrt_rn(distance2)*INV_C + initial*INV_C
        nominal = tl.load(NOMINAL + ray, path_valid, 0.)
        amplitude = tl.load(AMPLITUDE + ray, path_valid, 0.)
        amplitude *= libdevice.exp(-tl.load(RATE + scene)*(delay - nominal))
        base = (scene.to(tl.int64)*STRIDE_B + knot.to(tl.int64)*STRIDE_K
                + source*STRIDE_S + mic*STRIDE_M)
        _scatter_sinc(RIR, base, delay*SAMPLE_RATE, amplitude, tl.load(LENGTHS + scene),
                      path_valid, tl.full((BLOCK,), 0, tl.int64), TAPS, TAP_BLOCK)

def triton_add_paths_batch(rir, delays, amplitudes, taps, lengths, emission_samples=None, *, early_polarity=None):
    """Scatter normalized sinc paths, optionally at shared integer emissions[P].

    RIR construction passes no emission offsets. Samplewise direct rendering
    supplies emission sample indices separately from the fractional delay so
    late samples do not lose sub-sample TOA jitter through float32 addition.
    """
    resolve_scatter_backend('triton', rir.device, rir.dtype)
    if rir.shape[-1] >= 2**31 - taps:
        raise ValueError('Triton scatter supports sample indices below2**31; use scatter_backend=torch for larger supports')
    if delays.shape!=amplitudes.shape or delays.shape[:4]!=rir.shape[:4]:
        raise ValueError('Mismatched RIR/path shapes')
    if delays.dtype!=torch.float32 or amplitudes.dtype!=torch.float32:
        raise ValueError('Paths must be float32')
    if taps<1 or taps%2!=1:
        raise ValueError('taps must be positive and odd')
    delays=delays.contiguous();amplitudes=amplitudes.contiguous();lengths=lengths.contiguous()
    b,k,s,m,p=delays.shape
    if emission_samples is not None:
        if not torch.is_tensor(emission_samples) or emission_samples.shape!=(p,) or emission_samples.dtype not in (torch.int32,torch.int64):
            raise ValueError('emission_samples must be an integer tensor with one value per path')
        emission_samples=emission_samples.to(device=rir.device,dtype=torch.int64).contiguous()
    emission = lengths if emission_samples is None else emission_samples
    source_keys, image_keys, first_knot, first_image, direct_image, negative_max = (
        (lengths, lengths, 0, 0, 0, 0) if early_polarity is None else early_polarity
    )
    block = 128
    _fractional_scatter[(triton.cdiv(k*s*m*p, block), b)](
        rir, delays, amplitudes, lengths, emission, source_keys, image_keys,
        *rir.stride()[:4], k, s, m, p, first_knot, first_image, direct_image, negative_max,
        taps, triton.next_power_of_2(taps), block, emission_samples is not None, early_polarity is not None,
        num_warps=4, enable_fp_fusion=False,
    )


def triton_add_late_paths_batch(rir, source, mics, virtual, amplitude, nominal, rates,
                                initial, lengths, first, last, cfg):
    """Evaluate the seeded native late-image geometry and scatter in one launch."""
    resolve_scatter_backend('triton', rir.device, rir.dtype)
    if rir.shape[-1] >= 2**31 - cfg.fractional_taps:
        raise ValueError('Triton late scatter supports sample indices below 2**31')
    b, k, s, m, _ = rir.shape
    paths = last - first
    taps = cfg.fractional_taps
    block = 128
    _late_fractional_scatter[(triton.cdiv(k*s*m*paths, block), b)](
        rir, source, mics, virtual, amplitude, nominal, rates, initial, lengths,
        *rir.stride()[:4], *source.stride()[:2], *mics.stride()[:2],
        k, s, m, paths, amplitude.shape[-1], first, 1. / cfg.c, cfg.fs,
        taps, triton.next_power_of_2(taps), block, num_warps=4, enable_fp_fusion=False)
