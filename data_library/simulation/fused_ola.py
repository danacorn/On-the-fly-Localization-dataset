"""Fused window-gather, RIR pad, spectrum sum and overlap-add Triton kernels.

``window_blocks`` writes windowed, zero-padded FFT input blocks
``[B,Kc,S,nfft]`` in one pass. ``pad_rir_blocks`` zero-pads strided RIR slices
``[B,Kc,S,M,L]`` to ``[B,Kc,S,M,nfft]`` without pre-zeroing the entire output
buffer (and optionally masks per-scene ``lengths`` and scales/casts to fp16).
``sum_source_spectra_fused`` contracts ``xf[B,Kc,S,F]`` with ``hf[B,Kc,S,M,F]``
in one pass for both ``complex64`` and ``complex32`` without materializing
intermediate ``[B,Kc,M,F]`` source products. ``overlap_add`` gathers every knot
block overlapping an output tile and writes ``[B,N,M]`` directly with zero
atomics, so it is deterministic and needs no scatter buffers or final transpose.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def resolve_ola_backend(requested='auto', device='cpu', dtype=torch.float32):
    """``auto`` selects the fused kernels for CUDA float32 when Triton is installed."""
    if requested not in ('auto', 'torch', 'triton'):
        raise ValueError('ola_backend must be auto, torch or triton')
    supported = triton is not None and torch.device(device).type == 'cuda' and dtype == torch.float32
    if requested == 'triton' and not supported:
        raise ValueError('ola_backend=triton requires installed Triton and CUDA float32 tensors')
    return 'triton' if supported and requested != 'torch' else 'torch'


if triton is not None:
    @triton.jit
    def _window_kernel(X, START, WEIGHTS, INV_SCALE, OUT,
                       X_SB, X_SN, X_SS,
                       N, S, KC, W, NFFT,
                       BLOCK_W: tl.constexpr, S_BLOCK: tl.constexpr,
                       SCALE_MODE: tl.constexpr):
        row = tl.program_id(0)  # b * KC + chunk-local knot (gridDim.x <= 2^31-1)
        b = row // KC
        kk = row % KC
        w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        s = tl.arange(0, S_BLOCK)
        in_window = w < W
        sample = tl.minimum(tl.load(START + kk) + w, N - 1)
        weight = tl.load(WEIGHTS + kk * W + w, mask=in_window, other=0.)
        load_mask = in_window[:, None] & (s[None, :] < S)
        x_ptr = (X + b.to(tl.int64) * X_SB
                 + sample[:, None].to(tl.int64) * X_SN
                 + s[None, :].to(tl.int64) * X_SS)
        values = tl.load(x_ptr, mask=load_mask, other=0.).to(tl.float32)
        values = values * weight[:, None]
        if SCALE_MODE == 1:
            values = values * tl.load(INV_SCALE + b)
        elif SCALE_MODE == 2:
            values = values * tl.load(INV_SCALE + row)
        out = OUT + (row.to(tl.int64) * S + s[None, :]) * NFFT + w[:, None]
        tl.store(out, values.to(OUT.dtype.element_ty), mask=(w[:, None] < NFFT) & (s[None, :] < S))

    @triton.jit
    def _pad_rir_kernel(H, LENGTHS, INV_SCALE, OUT,
                        H_SB, H_SK, H_SS, H_SM, H_SL,
                        KC, S, M, L, NFFT,
                        BLOCK_T: tl.constexpr,
                        HAS_LENGTHS: tl.constexpr,
                        SCALE_MODE: tl.constexpr):
        row = tl.program_id(0)  # (((b * KC + kk) * S + s) * M + m) on gridDim.x
        t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
        in_fft = t < NFFT
        m = row % M
        rem = row // M
        s = rem % S
        bk = rem // S
        kk = bk % KC
        b = bk // KC

        limit = L
        if HAS_LENGTHS:
            limit = tl.minimum(L, tl.load(LENGTHS + b).to(tl.int32))
        in_rir = t < limit
        h_ptr = (H + b.to(tl.int64) * H_SB + kk.to(tl.int64) * H_SK
                 + s.to(tl.int64) * H_SS + m.to(tl.int64) * H_SM
                 + t.to(tl.int64) * H_SL)
        vals = tl.load(h_ptr, mask=in_rir, other=0.).to(tl.float32)
        if SCALE_MODE == 1:
            vals = vals * tl.load(INV_SCALE + b)
        elif SCALE_MODE == 2:
            vals = vals * tl.load(INV_SCALE + bk)
        out_ptr = OUT + row.to(tl.int64) * NFFT + t.to(tl.int64)
        tl.store(out_ptr, vals.to(OUT.dtype.element_ty), mask=in_fft)

    @triton.jit
    def _sum_spectra_kernel(XF, HF, YF,
                            S, M, F,
                            BLOCK_F: tl.constexpr,
                            S_CONST: tl.constexpr):
        row = tl.program_id(0)  # bk * M + m on gridDim.x
        bk = row // M
        m = row % M
        f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
        mask = f < F
        f2 = f.to(tl.int64) * 2

        acc_re = tl.zeros((BLOCK_F,), tl.float32)
        acc_im = tl.zeros((BLOCK_F,), tl.float32)
        xf_base = XF + bk.to(tl.int64) * S * (2 * F) + f2
        hf_base = HF + (bk.to(tl.int64) * S * M + m.to(tl.int64)) * (2 * F) + f2
        xf_step = 2 * F
        hf_step = M * (2 * F)

        if S_CONST > 0:
            for s in tl.static_range(S_CONST):
                xr = tl.load(xf_base + s * xf_step, mask=mask, other=0.).to(tl.float32)
                xi = tl.load(xf_base + s * xf_step + 1, mask=mask, other=0.).to(tl.float32)
                hr = tl.load(hf_base + s * hf_step, mask=mask, other=0.).to(tl.float32)
                hi = tl.load(hf_base + s * hf_step + 1, mask=mask, other=0.).to(tl.float32)
                acc_re += xr * hr - xi * hi
                acc_im += xr * hi + xi * hr
        else:
            for s in range(0, S):
                xr = tl.load(xf_base + s * xf_step, mask=mask, other=0.).to(tl.float32)
                xi = tl.load(xf_base + s * xf_step + 1, mask=mask, other=0.).to(tl.float32)
                hr = tl.load(hf_base + s * hf_step, mask=mask, other=0.).to(tl.float32)
                hi = tl.load(hf_base + s * hf_step + 1, mask=mask, other=0.).to(tl.float32)
                acc_re += xr * hr - xi * hi
                acc_im += xr * hi + xi * hr

        yf_base = YF + row.to(tl.int64) * (2 * F) + f2
        tl.store(yf_base, acc_re.to(YF.dtype.element_ty), mask=mask)
        tl.store(yf_base + 1, acc_im.to(YF.dtype.element_ty), mask=mask)

    @triton.jit
    def _overlap_add_kernel(Y, START, STOP, LENGTHS, SCALE, OUT, KC, M, NFFT, OUTLEN, OFFSET,
                            BLOCK_T: tl.constexpr, M_BLOCK: tl.constexpr,
                            SCALE_MODE: tl.constexpr, ACCUMULATE: tl.constexpr):
        b = tl.program_id(1)
        t0 = tl.program_id(0) * BLOCK_T
        t = t0 + tl.arange(0, BLOCK_T)
        m = tl.arange(0, M_BLOCK)
        t_valid = t < OUTLEN
        m_valid = m < M
        rir_length = tl.load(LENGTHS + b)
        acc = tl.zeros((BLOCK_T, M_BLOCK), tl.float32)
        if rir_length > 0:
            for kk in range(0, KC):
                begin = tl.load(START + kk)
                support = tl.minimum(tl.load(STOP + kk) - begin + rir_length - 1, NFFT)
                first = begin + OFFSET
                if (t0 + BLOCK_T > first) & (t0 < first + support):
                    j = t - first
                    mask = (j >= 0) & (j < support) & t_valid
                    pointer = Y + ((b.to(tl.int64) * KC + kk) * M + m[None, :]) * NFFT + j[:, None]
                    values = tl.load(pointer, mask=mask[:, None] & m_valid[None, :], other=0.).to(tl.float32)
                    if SCALE_MODE == 2:
                        values = values * tl.load(SCALE + b * KC + kk)
                    acc += values
        if SCALE_MODE == 1:
            acc = acc * tl.load(SCALE + b)
        out = OUT + (b.to(tl.int64) * OUTLEN + t[:, None]) * M + m[None, :]
        out_mask = t_valid[:, None] & m_valid[None, :]
        if ACCUMULATE:
            acc += tl.load(out, mask=out_mask, other=0.)
        tl.store(out, acc, mask=out_mask)


def _scale_mode(inv_scale, b, kc):
    if inv_scale is None:
        return 0
    if inv_scale.numel() == b:
        return 1
    if inv_scale.numel() == b * kc:
        return 2
    raise ValueError('scale tensor must have shape [B] or [B,Kc]')


def window_blocks(x, start, weights, nfft, inv_scale=None, dtype=torch.float32):
    """Return windowed blocks[B,Kc,S,nfft]; samples past each window are zero."""
    weights = weights.contiguous()
    start = start.contiguous()
    b, n, s = x.shape
    kc, width = weights.shape
    mode = _scale_mode(inv_scale, b, kc)
    out = torch.empty((b, kc, s, nfft), device=x.device, dtype=dtype)
    block = 256
    _window_kernel[(b * kc, triton.cdiv(nfft, block))](
        x, start, weights, x if inv_scale is None else inv_scale.contiguous(), out,
        *x.stride(), n, s, kc, width, nfft,
        BLOCK_W=block, S_BLOCK=max(2, triton.next_power_of_2(s)), SCALE_MODE=mode, num_warps=4)
    return out


def pad_rir_blocks(hblock, nfft, *, lengths=None, inv_scale=None, dtype=torch.float32):
    """Pad strided RIR slice [B,Kc,S,M,L] -> contiguous [B,Kc,S,M,nfft] in one pass."""
    b, kc, s, m, length = hblock.shape
    if (dtype == hblock.dtype and length == nfft and lengths is None
            and inv_scale is None and hblock.is_contiguous()):
        return hblock
    mode = _scale_mode(inv_scale, b, kc)
    out = torch.empty((b, kc, s, m, nfft), device=hblock.device, dtype=dtype)
    block = 256
    total_rows = b * kc * s * m
    _pad_rir_kernel[(total_rows, triton.cdiv(nfft, block))](
        hblock,
        out if lengths is None else lengths.contiguous(),
        out if inv_scale is None else inv_scale.contiguous(),
        out, *hblock.stride(), kc, s, m, length, nfft,
        BLOCK_T=block, HAS_LENGTHS=lengths is not None, SCALE_MODE=mode, num_warps=4)
    return out


def sum_source_spectra_fused(xf, hf):
    """Contract xf[B,Kc,S,F] and hf[B,Kc,S,M,F] -> yf[B,Kc,M,F] in one pass."""
    b, kc, s, m, f = hf.shape
    if s == 1:
        return hf.select(-3, 0) * xf
    xf_r = torch.view_as_real(xf.contiguous())
    hf_r = torch.view_as_real(hf.contiguous())
    yf = torch.empty((b, kc, m, f), device=hf.device, dtype=hf.dtype)
    yf_r = torch.view_as_real(yf)
    block = 256
    s_const = s if s <= 4 else 0
    _sum_spectra_kernel[(b * kc * m, triton.cdiv(f, block))](
        xf_r, hf_r, yf_r, s, m, f, BLOCK_F=block, S_CONST=s_const, num_warps=4)
    return yf


def overlap_add(output, y, start, stop, lengths, *, offset=0, scale=None, accumulate=True):
    """Add y[B,Kc,M,nfft] into output[B,N,M] at ``start + offset``."""
    y = y.contiguous()
    b, kc, m, nfft = y.shape
    outlen = output.shape[1]
    mode = _scale_mode(scale, b, kc)
    block = 128 if m > 8 else 256
    _overlap_add_kernel[(triton.cdiv(outlen, block), b)](
        y, start.contiguous(), stop.contiguous(), lengths.contiguous(),
        y if scale is None else scale.contiguous(), output, kc, m, nfft, outlen, int(offset),
        BLOCK_T=block, M_BLOCK=max(2, triton.next_power_of_2(m)),
        SCALE_MODE=mode, ACCUMULATE=accumulate, num_warps=4)
    return output
