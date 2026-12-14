"""Real scene-axis FFT OLA and fractional-delay direct rendering.

A scene microbatch is independent of the model's training batch. GPU kernels
carry an explicit B dimension; reductions never mix sources from different
scenes. Small timestamp/RNG metadata loops remain on the CPU. The sequential
implementations in acoustics.py are retained as references and native fallbacks.
"""
from __future__ import annotations

import math
import operator
import threading
import warnings
from collections import OrderedDict
import numpy as np
import torch

from .acoustics import RIRConfig, _add_paths, _sum_source_spectra
from .fused_ola import overlap_add, pad_rir_blocks, resolve_ola_backend, sum_source_spectra_fused, window_blocks

warnings.filterwarnings('ignore', message='ComplexHalf support is experimental')


def _integer_vector(value, batch, default, name, minimum=0, maximum=None):
    if value is None:
        out=np.full(batch,default,dtype=np.int64) if np.ndim(default)==0 else np.asarray(default,dtype=np.int64)
    else:
        if torch.is_tensor(value):value=value.detach().cpu().numpy()
        raw=np.asarray(value)
        if raw.shape!=(batch,) or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all() or np.any(raw!=np.floor(raw)):
            raise ValueError(f'{name} must contain one integer per scene')
        out=raw.astype(np.int64)
    if out.shape!=(batch,) or np.any(out<minimum) or (maximum is not None and np.any(out>maximum)):
        raise ValueError(f'invalid {name}')
    return out


def _fft_size(required,policy='pow2'):
    """Smallest FFT length >= required. ``smooth`` also allows 2^a*{9,10,12,14}/16."""
    size=1<<(required-1).bit_length()
    if policy=='smooth' and size>=16:
        size=min([size]+[size//16*c for c in (9,10,12,14) if size//16*c>=required])
    return size


def _window_plan(n,k,length,timestamps,fs,fft_sizes='pow2'):
    if torch.is_tensor(timestamps):timestamps=timestamps.detach().cpu().numpy()
    knots=np.asarray(timestamps,dtype=float)*fs
    if knots.shape!=(k,) or not np.isfinite(knots).all() or (k>1 and np.any(np.diff(knots)<=0)):
        raise ValueError('timestamps must be finite strictly increasing with one value per RIR')
    if knots[0]>1e-4 or knots[-1]<-1e-4 or knots[-1]>n+1:
        raise ValueError('RIR knots must start at or before zero and end within the recording')
    starts=np.asarray([0 if j==0 else max(0,int(math.floor(knots[j-1]))) for j in range(k)],np.int64)
    ends=np.asarray([n if j==k-1 else min(n,int(math.ceil(knots[j+1]))) for j in range(k)],np.int64)
    max_width=int((ends-starts).max())
    nfft=_fft_size(max_width+length-1,fft_sizes)
    return knots,starts,ends,max_width,nfft


def _ola_tensors(n,knots,starts,ends,max_width,nfft,device,dtype,window):
    """Build immutable gather/window plans, independent of scenes and sources."""
    k=len(knots)
    start=torch.as_tensor(starts,device=device,dtype=torch.long)
    stop=torch.as_tensor(ends,device=device,dtype=torch.long)
    previous=torch.as_tensor(np.r_[knots[0],knots[:-1]],device=device,dtype=dtype)
    following=torch.as_tensor(np.r_[knots[1:],knots[-1]],device=device,dtype=dtype)
    left_span=torch.as_tensor(np.r_[1.,np.diff(knots)],device=device,dtype=dtype)
    right_span=torch.as_tensor(np.r_[np.diff(knots),1.],device=device,dtype=dtype)
    samples=start[:,None]+torch.arange(max_width,device=device)[None]
    position=samples.to(dtype)
    ids=torch.arange(k,device=device)[:,None]
    left=((position-previous[:,None])/left_span[:,None]).clamp(0,1)
    right=((following[:,None]-position)/right_span[:,None]).clamp(0,1)
    left=torch.where(ids==0,1.,left);right=torch.where(ids==k-1,1.,right)
    weights=torch.minimum(left,right)
    del position,left,right
    if window=='hann':weights=.5-.5*torch.cos(math.pi*weights)
    weights=weights*(samples<stop[:,None])
    return start,stop,samples.clamp(0,n-1),weights,torch.arange(nfft,device=device)


class OLAWorkspace:
    """Bounded reusable OLA index/window plans for fixed-shape rendering.

    ``max_bytes`` caps retained tensor storage, not the convolution's working
    memory. Plans share across B/S/M and RIR lengths that use the same FFT size.
    CUDA streams have separate entries; immutable plans can also be used from
    multiple CPU threads. FFT buffers, RIRs and returned audio are never cached.

    The caller should subtract ``retained_bytes`` from its aggregate renderer
    budget before computing the next component budget. Current-plan storage is
    also covered by ``convolution_batch_memory``; this intentionally makes the
    accounting conservative. Pickling discards plans for safe worker spawning.
    """
    def __init__(self,max_bytes=32*2**20):
        try:
            if isinstance(max_bytes,bool):raise TypeError
            max_bytes=operator.index(max_bytes)
        except TypeError:
            raise ValueError('max_bytes must be a nonnegative integer') from None
        if max_bytes<0:raise ValueError('max_bytes must be a nonnegative integer')
        self._max_bytes=max_bytes
        self._plans=OrderedDict()
        self._retained_bytes=0
        self._hits=self._misses=self._evictions=self._bypasses=0
        self._lock=threading.Lock()

    @property
    def max_bytes(self):
        return self._max_bytes

    @property
    def retained_bytes(self):
        with self._lock:return self._retained_bytes

    @property
    def stats(self):
        with self._lock:
            return dict(hits=self._hits,misses=self._misses,evictions=self._evictions,
                        bypasses=self._bypasses,entries=len(self._plans),
                        retained_bytes=self._retained_bytes,max_bytes=self.max_bytes)

    def clear(self,*,reset_stats=False):
        with self._lock:
            self._plans.clear();self._retained_bytes=0
            if reset_stats:self._hits=self._misses=self._evictions=self._bypasses=0

    def __getstate__(self):
        return {'max_bytes':self.max_bytes}

    def __setstate__(self,state):
        self.__init__(**state)

    def _get_plan(self,n,knots,starts,ends,max_width,nfft,device,dtype,window):
        stream=torch.cuda.current_stream(device).cuda_stream if device.type=='cuda' else None
        key=(n,len(knots),nfft,knots.tobytes(),device.type,device.index,stream,dtype,window,
             torch.is_inference_mode_enabled())
        element=torch.empty((),dtype=dtype).element_size()
        size=len(knots)*(16+max_width*(8+element))+8*nfft
        with self._lock:
            if key in self._plans:
                self._hits+=1
                plan,size=self._plans.pop(key);self._plans[key]=(plan,size)
                return plan
            self._misses+=1
            if size<=self.max_bytes:
                while self._retained_bytes+size>self.max_bytes:
                    _,(_,old_size)=self._plans.popitem(last=False)
                    self._retained_bytes-=old_size;self._evictions+=1
                plan=_ola_tensors(n,knots,starts,ends,max_width,nfft,device,dtype,window)
                self._plans[key]=(plan,size);self._retained_bytes+=size
                return plan
            self._bypasses+=1
        return _ola_tensors(n,knots,starts,ends,max_width,nfft,device,dtype,window)


def convolution_batch_memory(signals_shape,rirs_shape,timestamps,fs=16000,*,
                             output_length=None,dtype=torch.float32,chunk_size=4,
                             fused=False,precision='fp32',fft_sizes='pow2'):
    """Conservative aggregate-B resident/workspace byte estimates.

    Resident bytes include padded RIRs, input/masked input and both output
    layouts alive during the final contiguous transpose. They do
    not include a training model, other live renderer components, CUDA context,
    allocator cache or backend FFT plans. A caller must subtract other live
    components from its total renderer budget before passing a local budget.
    ``fused`` estimates the Triton gather/overlap-add path, which has no
    scatter index/value buffers; ``precision='fp16'`` halves FFT buffers.
    """
    b,n,s=map(int,signals_shape);bh,k,sh,m,length=map(int,rirs_shape)
    if b!=bh or s!=sh or min(b,n,s,k,m,length)<1:
        raise ValueError('expected signal[B,N,S] and RIR[B,K,S,M,L]')
    if fs<=0 or int(chunk_size)!=chunk_size or chunk_size<1:
        raise ValueError('fs and chunk_size must be positive')
    _,_,_,width,nfft=_window_plan(n,k,length,timestamps,fs,fft_sizes)
    outlen=n+length-1 if output_length is None else int(output_length)
    element=torch.empty((),dtype=dtype).element_size()
    resident=element*(b*k*s*m*length+2*b*n*s+2*b*m*outlen)+k*width*(8+4*element)
    if not fused:
        # Padded h masking + real/complex FFT buffers/products, overlap scatter,
        # and shared timestamp windows. Deliberately conservative for cuFFT.
        per_knot=element*b*nfft*(4*s*m+3*s+4*m)
        per_knot+=b*width*(2*s*element+16)+width*48+nfft*(8+b*element*m)
    elif precision=='fp16':
        # Scaled half RIR pad + spectrum, blocks + spectrum, product, cuFFT workspace and inverse.
        per_knot=2*b*nfft*(5*s*m+3*s+5*m)+width*48+8*nfft
    else:
        # Padded RIR + spectrum coexisting during r2c, cuFFT workspace, product and inverse.
        per_knot=element*b*nfft*(4*s*m+3*s+4*m)+width*48+8*nfft
    return dict(resident_bytes=int(resident),per_knot_bytes=int(per_knot),
                minimum_peak_bytes=int(resident+per_knot),
                requested_peak_bytes=int(resident+min(k,int(chunk_size))*per_knot),
                nfft=nfft,max_width=width)


def _ola_pass(output,x,h,times,lengths,*,offset,budget,fresh,fs,chunk_size,window,workspace,
              backend,precision,mask,fft_sizes,x_peak=None):
    """Add one emission-windowed OLA convolution into ``output``.

    The Torch reference accumulates into [B,M,Nout] by scatter. The fused
    backend accumulates directly into [B,Nout,M]. ``offset`` delays the
    convolution result, used by the late tail of dual-rate OLA.
    """
    b,n,s=x.shape;_,k,_,m,length=h.shape
    fused=backend=='triton'
    outlen=output.shape[1] if fused else output.shape[2]
    plan=convolution_batch_memory(x.shape,h.shape,times,fs,output_length=outlen,dtype=x.dtype,
        chunk_size=chunk_size,fused=fused,precision=precision,fft_sizes=fft_sizes)
    available=budget-plan['resident_bytes']
    if available<plan['per_knot_bytes']:
        raise MemoryError(f"batched convolution needs about {(budget-available+plan['per_knot_bytes'])/2**20:.1f} MiB for B={b}, including resident RIRs; reduce scene microbatch/source chunk or raise budget")
    chunk=min(k,chunk_size,max(1,available//plan['per_knot_bytes']))
    knots,starts,ends,max_width,nfft=_window_plan(n,k,length,times,fs,fft_sizes)
    dev=x.device
    need_mask=mask and bool(np.any(lengths!=length))
    length_mask=None
    if not fused and need_mask:
        length_mask=torch.arange(length,device=dev)[None,:]<torch.as_tensor(lengths,device=dev)[:,None]
    valid_lengths=torch.as_tensor(lengths,device=dev)
    # Windows are common to every scene (~2N padded values for regular knots).
    # Irregular-clock construction workspace remains in the memory estimate.
    build=_ola_tensors if workspace is None else workspace._get_plan
    start,stop,all_samples,all_weights,convolution_index=build(
        n,knots,starts,ends,max_width,nfft,dev,x.dtype,window)
    inv_xs=inv_hs=pair_scale=None
    if fused and precision=='fp16':
        xp=(x.abs().amax(dim=(1,2)) if x_peak is None else x_peak).clamp_min(1e-20)
        hp=h.abs().amax(dim=(1,2,3,4)).clamp_min(1e-20)
        hl1=(h.abs().mean(dim=-1).amax(dim=(1,2,3))*length).clamp_min(1e-20)
        xs=xp*max(4.,max_width/256.)*max(1.,s*.5)
        hs=torch.maximum(hp*2.,hl1/64.)
        inv_xs=1./xs;inv_hs=1./hs;pair_scale=xs*hs
    pad_lengths=valid_lengths if need_mask else None
    for first in range(0,k,chunk):
        last=min(first+chunk,k);sl=slice(first,last)
        hblock=h[:,sl]
        if not fused:
            if length_mask is not None:hblock=hblock*length_mask[:,None,None,None,:]
            samples=all_samples[sl];weights=all_weights[sl]
            # Advanced indexing yields [B,Kchunk,W,S]; scene B stays explicit.
            blocks=(x[:,samples]*weights[None,...,None]).permute(0,1,3,2).contiguous()
            xf=torch.fft.rfft(blocks,nfft);hf=torch.fft.rfft(hblock,nfft)
            y=torch.fft.irfft(_sum_source_spectra(xf,hf),nfft)
            indices=start[sl,None]+offset+convolution_index[None]
            valid=(indices[None]<outlen)&(convolution_index[None,None]<(stop[sl]-start[sl])[None,:,None]+valid_lengths[:,None,None]-1)
            values=torch.where(valid[:,:,None],y,0.).permute(0,2,1,3).reshape(b,m,-1)
            indices=indices.remainder(outlen).reshape(1,1,-1).expand(b,m,-1)
            output.scatter_add_(2,indices,values)
            del blocks,hblock,xf,hf,y,values,indices,valid
            continue
        fft_dtype=torch.float16 if precision=='fp16' else torch.float32
        blocks=window_blocks(x,start[sl],all_weights[sl],nfft,inv_xs,fft_dtype)
        xf=torch.fft.rfft(blocks,nfft)
        del blocks
        hpad=pad_rir_blocks(hblock,nfft,lengths=pad_lengths,inv_scale=inv_hs,dtype=fft_dtype)
        del hblock
        hf=torch.fft.rfft(hpad,nfft)
        del hpad
        spectrum=sum_source_spectra_fused(xf,hf)
        del xf,hf
        y=torch.fft.irfft(spectrum,nfft)
        del spectrum
        overlap_add(output,y,start[sl],stop[sl],valid_lengths,offset=offset,scale=pair_scale,
                    accumulate=not (fresh and first==0))
        del y


def _ola_segmented_pass(output,x,h,times,lengths,*,offset,budget,fresh,fs,chunk_size,window,
                        workspace,backend,precision,mask,x_peak=None):
    """Keep cuFFT within single-pass shared-memory sizes via exact RIR partitioning."""
    b,k,s,m,length=h.shape
    _,_,_,max_width,_=_window_plan(x.shape[1],k,1,times,fs,'pow2')
    max_nfft=16384 if (backend=='triton' and precision=='fp16' and max_width<8192) else 32768
    if backend!='triton' or max_width>=max_nfft//2 or max_width+length-1<=max_nfft:
        _ola_pass(output,x,h,times,lengths,offset=offset,budget=budget,fresh=fresh,fs=fs,
                  chunk_size=chunk_size,window=window,workspace=workspace,backend=backend,
                  precision=precision,mask=mask,fft_sizes='pow2',x_peak=x_peak)
        return
    seg_cap=max_nfft-max_width+1
    element=h.element_size()
    for start_tap in range(0,length,seg_cap):
        stop_tap=min(length,start_tap+seg_cap)
        seg_len=stop_tap-start_tap
        seg_lengths=np.clip(lengths-start_tap,0,seg_len)
        if not np.any(seg_lengths>0) and not (fresh and start_tap==0):
            break
        other_rir_bytes=element*b*k*s*m*(length-seg_len)
        _ola_pass(output,x,h[...,start_tap:stop_tap],times,seg_lengths,offset=offset+start_tap,
                  budget=budget-other_rir_bytes,fresh=(fresh and start_tap==0),fs=fs,
                  chunk_size=chunk_size,window=window,workspace=workspace,backend=backend,
                  precision=precision,mask=mask,fft_sizes='pow2',x_peak=x_peak)


def dynamic_convolve_batch(signals,rirs,timestamps,fs=16000,*,chunk_size=4,
                           memory_budget_mb=512.,output_length=None,window='linear',
                           source_counts=None,rir_lengths=None,validate=True,workspace=None,
                           rir_padding_is_zero=False,ola_backend='auto',precision='fp32',
                           late_ola_stride=1,early_rir_seconds=.1):
    """Batched emission-time normalized linear/Hann OLA, returning [B,Nout,M].

    signals[B,N,S] and rirs[B,K,S,M,L] may pad source and RIR-length axes.
    ``source_counts[B]`` and ``rir_lengths[B]`` mask padding without changing
    each original scene's clock or support. GPU FFT/reduction/overlap-add
    operate on all B scenes together. ``chunk_size`` bounds simultaneously
    processed knot windows; the budget covers the whole B microbatch.

    ``validate=False`` skips full finite scans only; shape/budget/metadata
    checks remain. It is for internally generated, already validated arrays.
    Optional ``OLAWorkspace`` reuses immutable window/index plans within its
    own retained-memory cap. Every call still returns independently owned audio.
    ``rir_padding_is_zero=True`` accepts the caller's guarantee that every tap
    outside ``rir_lengths`` is already zero. The original support still masks
    FFT roundoff before overlap-add.

    ``ola_backend``: ``auto`` uses the fused, deterministic Triton window/
    overlap-add kernels for CUDA float32 and the Torch scatter reference
    otherwise. Both give the same float32 result up to summation order.

    Approximate, opt-in modes (defaults are exact):

    * ``precision='fp16'`` runs the FFTs in float16/complex32 with per-block
      L2 scaling (fused backend only). Expect roughly 50-60 dB SNR to fp32.
    * ``late_ola_stride=r>1`` splits every RIR at ``early_rir_seconds``. The
      early part is convolved at all K knots with a short FFT; the late tail
      is interpolated between every r-th knot (always keeping the first and
      last), delayed by the split point and convolved with wider windows.

    Native rectangular gpuRIR is intentionally not disguised as batched OLA.
    """
    if window not in ('linear','hann'):
        raise ValueError('batch convolution supports linear or hann windows')
    if workspace is not None and not isinstance(workspace,OLAWorkspace):
        raise TypeError('workspace must be an OLAWorkspace or None')
    h=torch.as_tensor(rirs);x=torch.as_tensor(signals,device=h.device,dtype=h.dtype)
    if x.ndim!=3 or h.ndim!=5 or x.shape[0]!=h.shape[0] or x.shape[2]!=h.shape[2]:
        raise ValueError('expected signal[B,N,S] and RIR[B,K,S,M,L]')
    if x.dtype not in (torch.float32,torch.float64):
        raise ValueError('convolution requires float32 or float64')
    if min(x.shape)<1 or min(h.shape)<1 or not math.isfinite(fs) or fs<=0 or int(chunk_size)!=chunk_size or chunk_size<1 or not math.isfinite(memory_budget_mb) or memory_budget_mb<=0:
        raise ValueError('nonempty inputs and positive fs/chunk_size/memory budget required')
    if validate and (not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(h).all())):
        raise ValueError('convolution input contains NaN or Inf')
    b,n,s=x.shape;_,k,_,m,length=h.shape
    counts=_integer_vector(source_counts,b,s,'source_counts',maximum=s)
    lengths=_integer_vector(rir_lengths,b,length,'rir_lengths',minimum=1,maximum=length)
    outlen=n+length-1 if output_length is None else int(output_length)
    if (output_length is not None and int(output_length)!=output_length) or outlen<1 or outlen>n+length-1:
        raise ValueError('output_length must lie in 1..N+L-1')
    backend=resolve_ola_backend(ola_backend,h.device,x.dtype)
    if precision not in ('fp32','fp16'):
        raise ValueError('precision must be fp32 or fp16')
    if precision=='fp16' and backend!='triton':
        raise ValueError('precision=fp16 requires the fused CUDA float32 OLA backend')
    if isinstance(late_ola_stride,bool) or int(late_ola_stride)!=late_ola_stride or late_ola_stride<1:
        raise ValueError('late_ola_stride must be a positive integer')
    if isinstance(early_rir_seconds,bool) or not math.isfinite(early_rir_seconds) or early_rir_seconds<=0:
        raise ValueError('early_rir_seconds must be finite and positive')
    # Validates the clock and the full-length plan before any allocation.
    convolution_batch_memory(x.shape,h.shape,timestamps,fs,output_length=outlen,dtype=x.dtype,chunk_size=chunk_size)
    dev=x.device
    if np.any(counts!=s):
        source_mask=torch.arange(s,device=dev)[None,:]<torch.as_tensor(counts,device=dev)[:,None]
        x=x*source_mask[:,None,:]
    times=timestamps.detach().cpu().numpy() if torch.is_tensor(timestamps) else np.asarray(timestamps)
    budget=int(memory_budget_mb*1024**2)
    options=dict(fs=fs,chunk_size=int(chunk_size),window=window,workspace=workspace,backend=backend,
                 precision=precision,mask=not rir_padding_is_zero)
    output=x.new_empty((b,outlen,m)) if backend=='triton' else x.new_zeros((b,m,outlen))
    early=max(1,round(early_rir_seconds*fs))
    coarse=list(range(0,k,int(late_ola_stride)))
    if coarse[-1]!=k-1:coarse.append(k-1)
    x_peak=x.abs().amax(dim=(1,2)) if backend=='triton' and precision=='fp16' else None
    if len(coarse)==k or length<=early:
        _ola_segmented_pass(output,x,h,times,lengths,offset=0,budget=budget,fresh=True,x_peak=x_peak,**options)
    else:
        element=h.element_size()
        _ola_segmented_pass(output,x,h[...,:early],times,np.minimum(lengths,early),offset=0,fresh=True,
                  budget=budget-element*b*k*s*m*(length-early),x_peak=x_peak,**options)
        late=h[:,coarse,...,early:]
        if backend!='triton' and not rir_padding_is_zero and np.any(lengths<=early):
            late=late.clone()
            late[torch.as_tensor(lengths<=early,device=dev)]=0
        late_lengths=np.maximum(lengths-early,0 if backend=='triton' else 1)
        _ola_segmented_pass(output,x,late,times[coarse],late_lengths,offset=early,fresh=False,
                  budget=budget-h.numel()*element,x_peak=x_peak,**options)
        del late
    return output if backend=='triton' else output.transpose(1,2).contiguous()


def direct_batch_memory(signals_shape,source_shape,microphone_shape,output_length,*,
                        fractional_taps=9,sample_chunk=4096,scatter_backend='torch'):
    """Aggregate-B output/workspace, including final source sum/layout copies."""
    b,n,s=map(int,signals_shape);_,k,_,_=map(int,source_shape);_,_,m,_=map(int,microphone_shape)
    # The source-resolved buffer, reduced [B,M,N] tensor and returned contiguous
    # [B,N,M] tensor coexist. A tiny sample_chunk cannot cover these with its
    # temporary-workspace allowance, so reserve them independently of chunking.
    resident=(b*(s+2)*m*int(output_length)+b*n*s+b*k*s*3+b*k*m*3+4*b*k*s*m)*4
    if scatter_backend not in ('torch','triton'):
        raise ValueError('memory estimate requires resolved scatter_backend torch or triton')
    per_sample=b*s*m*(128 if scatter_backend=='triton' else fractional_taps*32+64)
    return dict(resident_bytes=resident,per_sample_bytes=per_sample,
                minimum_peak_bytes=resident+per_sample,
                requested_peak_bytes=resident+min(n,int(sample_chunk))*per_sample)


@torch.no_grad()
def render_direct_batch(signals,source_positions,mic_positions,timestamps,*,seeds,
                        config:RIRConfig|None=None,device='cpu',sample_chunk=4096,
                        output_length=None,source_counts=None,source_offsets=None,
                        total_sources=None,validate=True,scatter_backend='auto'):
    """Continuous fractional-delay direct rendering on a true scene B axis.

    Same emission-time model, topology-bound jitter, source RNG offsets and
    normalized sinc as ``render_direct``. All geometry/interpolation/scatter
    kernels are batched; only the original-size per-scene latent RNG metadata
    is prepared on CPU. Independent scenes cannot share power or signal sums.
    scatter_backend=auto selects the optional fused Triton CUDA float32 kernel;
    torch is always available as an explicit reference. Integer emission offsets
    are applied after fractional sinc weights, preserving late-clip TOA precision.
    """
    from .batch_rir import _jitter_batch, _seeds
    from .fused_scatter import resolve_scatter_backend, triton_add_paths_batch
    cfg=config or RIRConfig()
    src=torch.as_tensor(source_positions,dtype=torch.float32,device=device)
    mic=torch.as_tensor(mic_positions,dtype=torch.float32,device=device)
    x=torch.as_tensor(signals,dtype=torch.float32,device=device)
    if x.ndim!=3 or src.ndim!=4 or mic.ndim!=4 or src.shape[:2]!=mic.shape[:2] or src.shape[0]!=x.shape[0] or src.shape[2]!=x.shape[2] or src.shape[-1]!=3 or mic.shape[-1]!=3:
        raise ValueError('expected signal[B,N,S], source[B,K,S,3], microphone[B,K,M,3]')
    if min(src.shape)<1 or min(mic.shape)<1 or min(x.shape)<1:
        raise ValueError('direct render requires nonempty signals and geometry')
    if validate and (not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(src).all()) or not bool(torch.isfinite(mic).all())):
        raise ValueError('direct render requires finite signal and geometry')
    if int(sample_chunk)!=sample_chunk or sample_chunk<1:
        raise ValueError('sample_chunk must be a positive integer')
    b,n,s=x.shape;k=src.shape[1];m=mic.shape[2]
    counts=_integer_vector(source_counts,b,s,'source_counts',maximum=s)
    offsets=_integer_vector(source_offsets,b,0,'source_offsets')
    totals=_integer_vector(total_sources,b,counts,'total_sources')
    if np.any(offsets+counts>totals):raise ValueError('source offsets and counts must fit total_sources')
    seed_values=_seeds(seeds,b)
    knots,_,_,_,_=_window_plan(n,k,1,timestamps,cfg.fs)
    times=torch.as_tensor(knots,dtype=torch.float64,device=device)
    active=(torch.arange(s,device=device)[None,:]<torch.as_tensor(counts,device=device)[:,None])[:,None,:,None]
    distance=torch.linalg.vector_norm(src[:,:,:,None]-mic[:,:,None],dim=-1)
    if bool(((distance<.01)&active).any()):raise ValueError('source-microphone separation must be at least1cm')
    distance=torch.where(active,distance,1.)
    # A CPU copy of only the first pose is enough for the topology bound.
    host_mic=(mic[:,0].detach().cpu().numpy() if torch.is_tensor(mic_positions) else np.asarray(mic_positions,dtype=np.float32))
    diff,common=_jitter_batch(src,mic,seed_values,cfg,counts,offsets,totals,mic_positions_host=host_mic)
    delays=distance*cfg.fs/cfg.c+common+cfg.direct_jitter_fraction*diff
    if bool(((delays<0)&active).any()):raise ValueError('TOA augmentation makes direct arrivals negative; reduce jitter')
    if k>1 and bool((((delays[:,1:]-delays[:,:-1])+(times[1:]-times[:-1])[None,:,None,None]<=0)&active).any()):
        raise ValueError('arrival times must increase; source motion must be subsonic')
    gains=torch.where(active,1/(4*math.pi*distance),0.)
    max_delays=torch.where(active,delays,0.).amax(dim=(1,2,3))
    full_lengths=n+torch.ceil(max_delays).long()+cfg.fractional_taps
    full=int(full_lengths.max().cpu())
    outlen=full if output_length is None else int(output_length)
    if (output_length is not None and int(output_length)!=output_length) or outlen<1 or outlen>full:
        raise ValueError('output_length must fit direct arrival support')
    scatter=resolve_scatter_backend(scatter_backend,device,x.dtype)
    estimate=direct_batch_memory(x.shape,src.shape,mic.shape,outlen,fractional_taps=cfg.fractional_taps,sample_chunk=sample_chunk,scatter_backend=scatter)
    available=int(cfg.memory_budget_mb*2**20)-estimate['resident_bytes']
    if available<estimate['per_sample_bytes']:
        raise MemoryError(f"batched direct rendering needs at least {estimate['minimum_peak_bytes']/2**20:.1f}MiB for B={b}")
    chunk=min(int(sample_chunk),max(1,available//estimate['per_sample_bytes']))
    out=x.new_zeros((b,s,m,outlen))
    output_lengths=torch.full((b,),outlen,device=device,dtype=torch.long) if scatter=='triton' else None
    for start in range(0,n,chunk):
        stop=min(start+chunk,n);t=torch.arange(start,stop,device=device,dtype=torch.float64)
        if k==1:
            d=delays[:,0,:,:,None].expand(b,s,m,stop-start)
            gain=gains[:,0,:,:,None].expand_as(d)
        else:
            hi=torch.searchsorted(times,t).clamp(1,k-1);lo=hi-1
            w=((t-times[lo])/(times[hi]-times[lo])).clamp(0,1).to(x.dtype)
            d=torch.lerp(delays[:,lo],delays[:,hi],w[None,:,None,None]).permute(0,2,3,1)
            gain=torch.lerp(gains[:,lo],gains[:,hi],w[None,:,None,None]).permute(0,2,3,1)
        amplitude=x[:,start:stop].transpose(1,2)[:,:,None,:]*gain
        if scatter=='triton':
            triton_add_paths_batch(out[:,None],d[:,None],amplitude[:,None],cfg.fractional_taps,output_lengths,emission_samples=t.long())
        else:
            _add_paths(out,d,amplitude,cfg.fractional_taps,emission_samples=t.long()[None,None,None])
    return out.sum(1).transpose(1,2).contiguous()
