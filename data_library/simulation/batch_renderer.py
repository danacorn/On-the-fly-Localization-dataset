"""Bounded scene-axis rendering for the training loader.

RIR, FFT OLA, optional direct delays, SNR and mixture reductions carry B. Small
CPU loops pack independent recipes and labels; they do not render each scene.
The old single-scene render remains a reference and explicit native fallback.
"""
from __future__ import annotations

from dataclasses import replace
import copy
import math
import os
import numpy as np
import torch
from torch.utils.data import get_worker_info
from torch.utils.data._utils.collate import default_collate

from .acoustics import RIRConfig
from .batch_rir import generate_rirs_batch, resolve_scatter_backend
from .batch_convolution import OLAWorkspace, _fft_size, _window_plan, dynamic_convolve_batch, render_direct_batch, convolution_batch_memory
from .fused_ola import resolve_ola_backend


def _renderer_signature(cfg):
    return (cfg.otf_mode,getattr(cfg,'parallel_level',3),cfg.source_chunk_size,
            getattr(cfg,'tensor_fixed_capacity',True),cfg.scene_microbatch_size)


def configure_renderer(dataset):
    """Choose dispatch functions once; the acoustic inner loops use direct calls.

    Levels bound both RIR and convolution axes: 1=M/K, 2=M/K/S, 3=M/K/S/B.
    Existing source/trajectory/convolution chunks and scene memory limits remain
    upper bounds, so requesting level 3 never promises unbounded allocation.
    """
    cfg=dataset.config;tensor=cfg.otf_mode=='tensor_otf'
    level=getattr(cfg,'parallel_level',3)
    dataset._render_inputs_impl=_PreparedInputs if tensor else _RecipeInputs
    dataset._render_select_impl=_select_prepared if tensor else _select_recipes
    dataset._render_prepare_impl=_ensure_prepared if tensor else _list_recipes
    dataset._render_groups_impl=_singleton_groups if level<3 else _groups
    dataset._render_source_chunk=1 if level==1 else cfg.source_chunk_size
    dataset._renderer_signature=_renderer_signature(cfg)


def _select_recipes(recipes,indices):return [recipes[i] for i in indices]


def _list_recipes(recipes,dataset):return list(recipes)


class _PreparedGroup:
    def __init__(self,batch,indices):
        self.recipes=[batch[i] for i in indices]
        selection=slice(indices[0],indices[-1]+1) if indices==list(range(indices[0],indices[-1]+1)) else indices
        self.tensors={name:value if name=='timestamps' else value[selection]
                      for name,value in batch.tensors.items()}
    def __len__(self):return len(self.recipes)
    def __getitem__(self,index):return self.recipes[index]


def _select_prepared(recipes,indices):return _PreparedGroup(recipes,indices)


def _ensure_prepared(recipes,dataset=None):
    from .prepared_batch import PreparedBatch,pack_prepared_batch,rir_config_signature
    cfg=dataset.config
    rir_cfg=RIRConfig(**dict(cfg.rir,fs=cfg.fs))
    if isinstance(recipes,PreparedBatch) and recipes.rir_config_signature==rir_config_signature(rir_cfg):return recipes
    return pack_prepared_batch(recipes,
        speech_capacity=max(cfg.sources) if cfg.tensor_fixed_capacity else None,
        directional_capacity=cfg.directional_sources if cfg.tensor_fixed_capacity else None,
        share_memory=False,rir_config=rir_cfg)


def _singleton_groups(recipes,cfg,rir_cfg):
    for index in range(len(recipes)):yield [index]


class _RecipeInputs:
    def __init__(self,recipes,device):
        self.recipes=recipes;self.resident_bytes=0
        self.mic=np.stack([r['geometry']['mic_positions'] for r in recipes]).astype(np.float32,copy=False)
        self.rooms=np.stack([r['room_size'] for r in recipes])
        self.t60=np.asarray([r['t60'] for r in recipes])
        self.weights=np.stack([r['absorption_weights'] for r in recipes])
        self.times=recipes[0]['geometry']['timestamps']
        self.speech_width=max(r['dry_speech'].shape[1] for r in recipes)
    def sources(self,start,chunk,directional=False):
        packed=_pack_sources(self.recipes,start,chunk,directional)
        return None if packed is None else (*packed,None)
    def white(self,b,n,m,active):
        result=np.zeros((b,n,m),np.float32)
        for j,r in enumerate(self.recipes):
            if active[j]:
                result[j]=r['_prepared_white'] if '_prepared_white' in r else np.random.default_rng(r['seed']+173).standard_normal((n,m),dtype=np.float32)
        return result
    def snr(self,kind):return np.stack([r[kind+'_snr_db'] for r in self.recipes])


class _PreparedInputs:
    _source_fields={'distance_min','distance_max','jitter_base','jitter_phase','jitter_common',
                    'late_virtual','late_amplitude','late_nominal','late_radius'}
    def __init__(self,recipes,device):
        self.tensors=recipes.tensors
        t=self.tensors
        self.mic=t['mic_positions'];self.rooms=t['rooms'];self.t60=t['t60']
        self.weights=t['weights'];self.times=t['timestamps']
        self.speech_width=t['speech'].shape[-1]
        # Copy each dry batch once. Direct targets and reverberation then reuse
        # the same device view, including repeated source chunks.
        self.signals={key:t[key].to(device=device) for key in ('speech','directional')}
        self.resident_bytes=sum(v.numel()*v.element_size() for v in self.signals.values())
    def sources(self,start,chunk,directional=False):
        kind='directional' if directional else 'speech';t=self.tensors
        counts=t[kind+'_counts'].numpy()
        totals=t['directional_totals' if directional else 'speech_counts'].numpy()
        offsets=np.minimum(start,totals)
        actual=np.maximum(0,np.minimum(chunk,counts-start))
        if not actual.any():return None
        width=min(chunk,t[kind].shape[-1]-start)
        sl=slice(start,start+width)
        prefix=kind+'_rir_'
        host={key[len(prefix):]:value[:,sl] if key[len(prefix):] in self._source_fields else value
              for key,value in t.items() if key.startswith(prefix)}
        return (self.signals[kind][...,sl],t[kind+'_positions'][:,:,sl],
                actual,offsets,totals,host or None)
    def white(self,b,n,m,active):return self.tensors['white']
    def snr(self,kind):return self.tensors[kind+'_snr_db']


class FixedRenderWorkspace:
    """One reusable flat RIR allocation plus bounded immutable OLA plans.

    Owned by one dataset, process and CUDA stream. The dataset serializes render
    calls; no cached tensor escapes as returned audio or enters a worker pickle.
    The configured cap covers retained storage, not all transient FFT memory.
    """
    def __init__(self,max_bytes,device):
        self.max_bytes=int(max_bytes)
        dev=torch.device(device)
        stream=torch.cuda.current_stream(dev).cuda_stream if dev.type=='cuda' else None
        self.owner=(os.getpid(),str(dev),stream,torch.is_inference_mode_enabled())
        self.ola=OLAWorkspace(min(32*2**20,self.max_bytes//8))
        self.rir=None;self.rir_hits=0;self.rir_misses=0;self.resets=0

    @property
    def rir_capacity_bytes(self):
        return 0 if self.rir is None else self.rir.numel()*self.rir.element_size()

    @property
    def retained_bytes(self):return self.rir_capacity_bytes+self.ola.retained_bytes

    @property
    def stats(self):
        return dict(rir_capacity_bytes=self.rir_capacity_bytes,ola_retained_bytes=self.ola.retained_bytes,
                    retained_bytes=self.retained_bytes,max_bytes=self.max_bytes,rir_hits=self.rir_hits,
                    rir_misses=self.rir_misses,resets=self.resets,ola=self.ola.stats)

    def clear(self):
        self.rir=None;self.ola.clear();self.resets+=1

    def acquire(self,shape,device,available_bytes):
        count=math.prod(shape);size=count*4
        cap=min(self.max_bytes-self.ola.max_bytes,int(available_bytes))
        # A large stale allocation must not prevent a smaller group from fitting.
        if self.rir_capacity_bytes>cap:self.rir=None
        if size>cap:
            self.rir=None;self.rir_misses+=1
            return None
        if self.rir is not None and self.rir.numel()>=count:self.rir_hits+=1
        else:
            self.rir=None
            self.rir=torch.empty(count,device=device,dtype=torch.float32)
            self.rir_misses+=1
        return self.rir[:count].view(shape)


def _workspace(dataset,dev,supported):
    cfg=dataset.config
    enabled=(cfg.otf_mode in ('fixed_otf','tensor_otf') and cfg.fixed_reuse_buffers and cfg.fixed_workspace_mb>0
             and supported and cfg.scene_render_mode=='batched')
    previous=getattr(dataset,'_fixed_render_workspace',None)
    if not enabled:
        if previous is not None:previous.clear()
        dataset._fixed_render_workspace=None
        return None
    stream=torch.cuda.current_stream(dev).cuda_stream if dev.type=='cuda' else None
    owner=(os.getpid(),str(dev),stream,torch.is_inference_mode_enabled())
    cap=int(cfg.fixed_workspace_mb*2**20)
    if previous is None or previous.owner!=owner or previous.max_bytes!=cap:
        if previous is not None:previous.clear()
        previous=FixedRenderWorkspace(cap,dev);dataset._fixed_render_workspace=previous
    return previous


def active_power_batch(signal,frame=512):
    """Exactly the legacy active-frame rule, independently for every scene."""
    x=torch.as_tensor(signal)
    if x.ndim!=3:raise ValueError('active_power_batch expects [B,N,M]')
    b,n,m=x.shape
    if n<frame:return x.square().mean((1,2))
    power=x[:,:n//frame*frame].reshape(b,-1,frame,m).square().mean(2)
    mask=power>power.amax(1,keepdim=True)*.01
    return ((power*mask).sum(1)/mask.sum(1).clamp_min(1)).mean(1)


def scale_noise_batch(noise,reference,target_db,active):
    """Per-scene active power/SNR; inactive components remain exactly zero."""
    active=torch.as_tensor(active,device=noise.device,dtype=torch.bool)
    p=active_power_batch(reference);q=active_power_batch(noise)
    valid=torch.isfinite(p)&torch.isfinite(q)&(p>0)&(q>0)
    if not bool((valid|~active).all()):
        raise ValueError('SNR scaling needs finite, nonzero signal and active noise in each scene')
    db=torch.as_tensor(target_db,device=noise.device,dtype=noise.dtype)
    gain=torch.sqrt(p/q.clamp_min(torch.finfo(noise.dtype).tiny))[:,None]*torch.pow(10.,-db/20.)
    # Mask gains before multiplication, including empty/inactive references.
    gain=torch.where(active[:,None],gain,torch.zeros_like(gain))
    return noise*gain[:,:,None]


def _length_bound(recipe,rir_cfg,direct=False):
    """Cheap CPU bound for grouping only; kernels compute exact valid lengths."""
    geom=recipe['geometry'];src=geom['source_positions'];mic=geom['mic_positions']
    distance=np.linalg.norm(src[:,:,None,:]-mic[:,None,:,:],axis=-1).max()
    tail=0. if direct or recipe['t60']==0 else recipe['t60']*rir_cfg.tail_db/60
    pad=0. if direct or recipe['t60']==0 else np.linalg.norm(recipe['room_size'])/rir_cfg.c
    return math.ceil((distance/rir_cfg.c+tail+pad)*rir_cfg.fs)+rir_cfg.fractional_taps+math.ceil(rir_cfg.common_jitter_samples)+4


def _groups(recipes,cfg,rir_cfg):
    if hasattr(recipes,'tensors'):
        t=recipes.tensors;b_total=len(recipes)
        if cfg.otf_mode!='dynamic_otf':
            for first in range(0,b_total,cfg.scene_microbatch_size):
                yield list(range(first,min(b_total,first+cfg.scene_microbatch_size)))
            return
        n=int(t['speech'].shape[1]);k=int(t['mic_positions'].shape[1]);m=int(t['mic_positions'].shape[2])
        times=t['timestamps'].numpy()
        base_key=(n,(k,m),times.dtype.str,times.tobytes())
        counts_np=t['speech_counts'].numpy()
        dstats=t['speech_distance_stats'][...,1].numpy()
        active_s=np.arange(dstats.shape[1])[None,:]<counts_np[:,None]
        max_dist=np.where(active_s,dstats,0.).max(axis=1)
        t60_np=t['t60'].numpy()
        diag_np=np.linalg.norm(t['rooms'].numpy(),axis=-1)
        _,_,_,max_width,_=_window_plan(n,k,1,times,cfg.fs)
        pad_extra=rir_cfg.fractional_taps+math.ceil(rir_cfg.common_jitter_samples)+4
        groups={}
        for index in range(b_total):
            t60_i=float(t60_np[index])
            tail=0. if t60_i==0 else t60_i*rir_cfg.tail_db/60
            pad=0. if t60_i==0 else float(diag_np[index])/rir_cfg.c
            length=math.ceil((float(max_dist[index])/rir_cfg.c+tail+pad)*rir_cfg.fs)+pad_extra
            key=(*base_key,_fft_size(max_width+length-1)) if cfg.scene_grouping=='fft' else base_key
            groups.setdefault(key,[]).append((index,length))
        for entries in groups.values():
            if cfg.scene_grouping=='fft':entries.sort(key=lambda item:item[1],reverse=True)
            for first in range(0,len(entries),cfg.scene_microbatch_size):
                yield [item[0] for item in entries[first:first+cfg.scene_microbatch_size]]
        return
    groups={}
    for index,recipe in enumerate(recipes):
        geom=recipe['geometry'];n=len(recipe['dry_speech']);times=np.asarray(geom['timestamps'])
        key=(n,geom['mic_positions'].shape[:2],times.dtype.str,times.tobytes())
        length=max(1,round(cfg.fixed_rir_seconds*cfg.fs)) if cfg.otf_mode!='dynamic_otf' else _length_bound(recipe,rir_cfg)
        if cfg.scene_grouping=='fft' and cfg.otf_mode=='dynamic_otf':
            k=len(times);s=min(cfg.source_chunk_size,recipe['dry_speech'].shape[1]);m=geom['mic_positions'].shape[1]
            fft=convolution_batch_memory((1,n,s),(1,k,s,m,length),times,cfg.fs,output_length=n,chunk_size=cfg.conv_chunk_size)['nfft']
            key=(*key,fft)
        groups.setdefault(key,[]).append((index,length))
    for entries in groups.values():
        if cfg.scene_grouping=='fft' and cfg.otf_mode=='dynamic_otf':entries.sort(key=lambda item:item[1],reverse=True)
        for first in range(0,len(entries),cfg.scene_microbatch_size):
            yield [item[0] for item in entries[first:first+cfg.scene_microbatch_size]]


def _pack_sources(recipes,start,chunk,directional=False):
    b=len(recipes);n=len(recipes[0]['dry_speech']);k=len(recipes[0]['geometry']['timestamps'])
    key='noise_positions' if directional else 'source_positions'
    signal_key='dry_directional' if directional else 'dry_speech'
    totals=np.asarray([r[signal_key].shape[1] for r in recipes],np.int64)
    offsets=np.minimum(start,totals)
    counts=np.maximum(0,np.minimum(chunk,totals-start))
    if directional:
        counts*=np.asarray([r['noise_mode'] in (1,2) for r in recipes],np.int64)
    width=int(counts.max(initial=0))
    if not width:return None
    positions=np.empty((b,k,width,3),np.float32)
    signals=np.zeros((b,n,width),np.float32)
    for j,r in enumerate(recipes):
        # Valid geometry in padding avoids spurious negative/outside-room TOAs;
        # explicit counts still make all padded signals/RIRs exactly zero.
        positions[j]=r['geometry'][key][:,:1]
        count=int(counts[j])
        if count:
            positions[j,:,:count]=r['geometry'][key][:,start:start+count]
            signals[j,:,:count]=r[signal_key][:,start:start+count]
    return signals,positions,counts,offsets,totals


def _render_group(dataset,recipes,device,budget_mb,retained_bytes,workspace=None):
    cfg=dataset.config;rir_cfg=RIRConfig(**dict(cfg.rir,fs=cfg.fs))
    is_prepared=hasattr(recipes,'tensors')
    b=len(recipes);n=int(recipes.tensors['speech'].shape[1]) if is_prepared else len(recipes[0]['dry_speech']);m=len(dataset.local_mics)
    # Conservative non-acoustic residency: clean/direct/noise/mixture, scaling
    # temporaries, and the caller's full training-batch output. Component
    # routines separately budget their input/output/FFT/scatter allocations.
    inputs=(_PreparedInputs if is_prepared else _RecipeInputs)(recipes,device)
    fixed=retained_bytes+8*b*n*m*4+inputs.resident_bytes
    limit=int(budget_mb*2**20)
    component_cap=int(rir_cfg.memory_budget_mb*2**20)
    def available(other=0,borrowed_bytes=0):
        cached=0 if workspace is None else max(0,workspace.rir_capacity_bytes-borrowed_bytes)+workspace.ola.retained_bytes
        value=min(component_cap,limit-fixed-int(other)-cached)
        if value<=0:raise MemoryError('scene budget cannot hold waveform/mixing buffers')
        return value/2**20
    available()
    mic=inputs.mic;rooms=inputs.rooms;t60=inputs.t60
    weights=inputs.weights;times=inputs.times
    clean=torch.zeros((b,n,m),device=device,dtype=torch.float32);direct=torch.zeros_like(clean)
    directional=torch.zeros_like(clean)

    def synthesize(packed,seeds,need_direct):
        signals,positions,counts,offsets,totals,prepared_host=packed
        length=max(1,round(cfg.fixed_rir_seconds*cfg.fs)) if cfg.otf_mode!='dynamic_otf' else None
        component_mic, component_rooms, component_t60, component_weights = mic, rooms, t60, weights
        selected = None
        if length is None and device.type == 'cuda' and cfg.direct_render_mode == 'rir_ola' and not need_direct:
            # White-only rows have no directional signal or RIR. Keep them out
            # of both the late scatter and the large FFT and restore zeros below.
            rows = np.flatnonzero(counts)
            if len(rows) != b:
                selected = rows
                rows_cpu = torch.as_tensor(rows, dtype=torch.long)
                signals = signals[rows_cpu.to(signals.device)] if torch.is_tensor(signals) else signals[rows]
                positions = positions[rows_cpu] if torch.is_tensor(positions) else positions[rows]
                counts, offsets, totals = counts[rows], offsets[rows], totals[rows]
                seeds = [seeds[i] for i in rows]
                component_mic = mic[rows_cpu] if torch.is_tensor(mic) else mic[rows]
                component_rooms = rooms[rows_cpu] if torch.is_tensor(rooms) else rooms[rows]
                component_t60 = t60[rows_cpu] if torch.is_tensor(t60) else t60[rows]
                component_weights = weights[rows_cpu] if torch.is_tensor(weights) else weights[rows]
                if prepared_host is not None:
                    prepared_host = {
                        hk: (hv[rows_cpu] if torch.is_tensor(hv) else hv[rows])
                        for hk, hv in prepared_host.items()
                    }
        out=None
        if workspace is not None:
            shape=(b,positions.shape[1],positions.shape[2],m,length)
            out=workspace.acquire(shape,device,min(component_cap,limit-fixed-workspace.ola.retained_bytes))
        borrowed=0 if out is None else out.numel()*out.element_size()
        h,lengths=generate_rirs_batch(positions,component_mic,component_rooms,component_t60,seeds,
            config=replace(rir_cfg,memory_budget_mb=available(borrowed_bytes=borrowed)),device=device,
            absorption_weights=component_weights,source_counts=counts,source_offsets=offsets,
            total_sources=totals,return_lengths=True,scatter_backend=cfg.rir_scatter_backend,
            fixed_length=length,out=out,prepared_host=prepared_host)
        del out
        plans=None if workspace is None else workspace.ola
        conv_opts=dict(ola_backend=cfg.ola_backend,precision=cfg.conv_precision,
            late_ola_stride=cfg.late_ola_stride,early_rir_seconds=cfg.early_rir_seconds)
        # A full-RIR noise observation does not use a separate direct target.
        # Avoid computing and discarding that target as the old path did.
        if cfg.direct_render_mode=='rir_ola' and not need_direct:
            wet=dynamic_convolve_batch(signals,h,times,cfg.fs,chunk_size=cfg.conv_chunk_size,
                memory_budget_mb=available(borrowed_bytes=borrowed),output_length=n,window=cfg.ola_window,
                source_counts=counts,rir_lengths=None if length is not None else lengths,validate=False,workspace=plans,
                rir_padding_is_zero=True,**conv_opts)
            if selected is not None:
                index = torch.as_tensor(selected, device=device)
                wet = wet.new_zeros((b,n,m)).index_copy_(0, index, wet)
            return wet,None
        hbytes=h.numel()*h.element_size()
        hd,direct_lengths=generate_rirs_batch(positions,mic,rooms,t60,seeds,
            config=replace(rir_cfg,direct_only=True,memory_budget_mb=available(hbytes,borrowed)),device=device,
            absorption_weights=weights,source_counts=counts,source_offsets=offsets,
            total_sources=totals,return_lengths=True,scatter_backend=cfg.rir_scatter_backend,
            prepared_host=prepared_host)
        if cfg.direct_render_mode=='rir_ola':
            hdbytes=hd.numel()*hd.element_size()
            wet=dynamic_convolve_batch(signals,h,times,cfg.fs,chunk_size=cfg.conv_chunk_size,
                memory_budget_mb=available(hdbytes,borrowed),output_length=n,window=cfg.ola_window,
                source_counts=counts,rir_lengths=None if length is not None else lengths,validate=False,workspace=plans,
                rir_padding_is_zero=True,**conv_opts)
            del h
            # Keep direct-path SNR reference exact in fp32 / full knot rate.
            dp=dynamic_convolve_batch(signals,hd,times,cfg.fs,chunk_size=cfg.conv_chunk_size,
                memory_budget_mb=available(wet.numel()*wet.element_size()),output_length=n,window=cfg.ola_window,
                source_counts=counts,rir_lengths=direct_lengths,validate=False,workspace=plans,
                rir_padding_is_zero=True,ola_backend=cfg.ola_backend)
            return wet,dp
        prefix=min(h.shape[-1],hd.shape[-1]);h[...,:prefix]-=hd[...,:prefix]
        del hd
        dp=render_direct_batch(signals,positions,mic,times,seeds=seeds,
            config=replace(rir_cfg,memory_budget_mb=available(hbytes,borrowed)),device=device,
            sample_chunk=cfg.direct_sample_chunk,output_length=n,source_counts=counts,
            source_offsets=offsets,total_sources=totals,validate=False,scatter_backend=cfg.rir_scatter_backend)
        wet=dynamic_convolve_batch(signals,h,times,cfg.fs,chunk_size=cfg.conv_chunk_size,
            memory_budget_mb=available(dp.numel()*dp.element_size(),borrowed),output_length=n,window=cfg.ola_window,
            source_counts=counts,rir_lengths=None if length is not None else lengths,validate=False,workspace=plans,
            rir_padding_is_zero=True,**conv_opts)
        wet+=dp
        return wet,dp

    speech_max=inputs.speech_width
    seeds=recipes.tensors['seeds'].tolist() if is_prepared else [int(r['seed']) for r in recipes]
    source_chunk=dataset._render_source_chunk
    for start in range(0,speech_max,source_chunk):
        packed=inputs.sources(start,source_chunk)
        if packed is None:continue
        wet,dp=synthesize(packed,seeds,True)
        clean+=wet;direct+=dp
        del wet,dp,packed
    if is_prepared:
        modes=recipes.tensors['noise_mode'].numpy()
        white_active=(modes==0)|(modes==1)
        noise_active=(modes==1)|(modes==2)
    else:
        white_active=np.asarray([r['noise_mode'] in (0,1) for r in recipes])
        noise_active=np.asarray([r['noise_mode'] in (1,2) for r in recipes])
    white_cpu=inputs.white(b,n,m,white_active)
    white=torch.as_tensor(white_cpu,device=device)
    if np.any(white_active):
        white=scale_noise_batch(white,direct,inputs.snr('white'),white_active)
    if np.any(noise_active):
        noise_seeds=[seed+971 for seed in seeds]
        for start in range(0,cfg.directional_sources,source_chunk):
            packed=inputs.sources(start,source_chunk,directional=True)
            if packed is None:continue
            wet,unused=synthesize(packed,noise_seeds,False)
            directional+=wet
            del wet,unused,packed
        directional=scale_noise_batch(directional,direct,inputs.snr('directional'),noise_active)
    mixture=clean+white+directional
    gain=torch.clamp(cfg.peak_limit/mixture.abs().amax((1,2)).clamp_min(1e-12),max=1.)
    mixture*=gain[:,None,None]
    return mixture


@torch.no_grad()
def render_many(dataset,recipes,device=None,*,tensor_output=True,return_stats=False,retained_output_bytes=0):
    """Render recipes in real scene microbatches and restore their input order.

    ``scene_memory_budget_mb`` bounds renderer-owned live tensor/workspace
    estimates, excluding a model, CUDA context, cached allocator blocks and FFT
    plans. A component may impose its smaller ``rir.memory_budget_mb`` limit.
    Memory preflight failures split B recursively without changing acoustics.
    Dynamic mode preserves natural tails; fixed mode explicitly pads/crops the
    full RIR to fixed_rir_seconds. Memory fallback never changes that choice.
    """
    from .dataset import _recipe_labels
    cfg=dataset.config;dev=torch.device(device or dataset.device)
    # Configs are immutable, but callers historically replace dataset.config.
    # Rebind outside all acoustic loops when that explicit configuration changes.
    if getattr(dataset,'_renderer_signature',None)!=_renderer_signature(cfg):configure_renderer(dataset)
    if cfg.otf_mode=='tensor_otf' or hasattr(recipes,'tensors'):
        recipes=_ensure_prepared(recipes,dataset)
    else:
        recipes=list(recipes)
    if not recipes:raise ValueError('render_many needs at least one recipe')
    if dev.type=='cuda' and get_worker_info() is not None:
        raise RuntimeError('CUDA scene rendering belongs in the parent, never a DataLoader worker')
    if dev.type=='cuda' and dev.index is None:dev=torch.device('cuda',torch.cuda.current_device())
    is_prepared=hasattr(recipes,'tensors')
    m=len(dataset.local_mics)
    if is_prepared:
        n=int(recipes.tensors['speech'].shape[1])
        meta_entries=recipes.metadata
    else:
        n=len(recipes[0]['dry_speech'])
        if any(len(r['dry_speech'])!=n for r in recipes):
            raise ValueError('a collated training batch requires equal recording lengths')
        meta_entries=recipes
    if isinstance(retained_output_bytes,bool) or int(retained_output_bytes)!=retained_output_bytes or retained_output_bytes<0:
        raise ValueError('retained_output_bytes must be a nonnegative integer')
    retained_output_bytes=int(retained_output_bytes)
    rir_cfg=RIRConfig(**dict(cfg.rir,fs=cfg.fs))
    varies_by_scene = bool(cfg.rir_ranges) or any('rir_parameters' in recipe for recipe in meta_entries)
    supported = not varies_by_scene and rir_cfg.backend == 'hybrid' and not rir_cfg.needs_scene_renderer and cfg.conv_backend == 'vectorized'
    workspace=_workspace(dataset,dev,supported)
    budget=float(cfg.scene_memory_budget_mb)
    if dev.type=='cuda':
        free,_=torch.cuda.mem_get_info(dev)
        cached=max(0,torch.cuda.memory_reserved(dev)-torch.cuda.memory_allocated(dev))
        owned=0 if workspace is None else workspace.retained_bytes
        usable=free+cached+owned-cfg.renderer_model_reserve_mb*2**20
        budget=min(budget,.9*usable/2**20)
    if budget<=0:raise MemoryError('renderer_model_reserve_mb leaves no available acoustic allocation budget')
    stats=dict(requested_scene_microbatch_size=cfg.scene_microbatch_size,
        acoustic_backend=rir_cfg.backend,late_policy=rir_cfg.late_policy,
        otf_mode=cfg.otf_mode,parallel_level=getattr(cfg,'parallel_level',3),
        parallel_axes={1:['microphones','trajectory'],2:['microphones','trajectory','sources'],3:['microphones','trajectory','sources','scenes']}[getattr(cfg,'parallel_level',3)],
        effective_source_chunk_size=dataset._render_source_chunk,
        prepared_tensor_batch=is_prepared,
        fixed_rir_samples=max(1,round(cfg.fixed_rir_seconds*cfg.fs)) if cfg.otf_mode!='dynamic_otf' else None,
        workspace=None if workspace is None else workspace.stats,
        effective_grouping='fixed_length' if cfg.otf_mode!='dynamic_otf' else cfg.scene_grouping,
        scene_memory_budget_mb=cfg.scene_memory_budget_mb,scene_render_mode=cfg.scene_render_mode,grouping=cfg.scene_grouping,
        renderer_model_reserve_mb=cfg.renderer_model_reserve_mb,retained_output_bytes=retained_output_bytes,
        effective_scene_memory_budget_mb=budget,
        rir_scatter_backend_requested=cfg.rir_scatter_backend,rir_scatter_backend_actual='torch_reference',
        ola_backend_requested=cfg.ola_backend,ola_backend_actual='torch_reference',
        conv_precision=cfg.conv_precision,late_ola_stride=cfg.late_ola_stride,early_rir_seconds=cfg.early_rir_seconds,
        actual_microbatch_sizes=[],input_indices_per_group=[],memory_splits=[],workspace_retries=[],
        fallback_reason=None,cpu_prepared_label_count=sum('_prepared_labels' in r for r in meta_entries),
        cpu_prepared_white_count=int((recipes.tensors['noise_mode']!=2).sum()) if is_prepared else sum('_prepared_white' in r for r in recipes))
    # Explicitly preserve native/loop reference behavior. This path is reported
    # rather than calling a Python scene loop and describing it as GPU batching.
    if cfg.scene_render_mode=='sequential' or not supported:
        stats['fallback_reason']='scene_render_mode=sequential' if cfg.scene_render_mode=='sequential' else f'{rir_cfg.backend}/{rir_cfg.late_policy}/{cfg.conv_backend} uses the single-scene reference renderer'
        if varies_by_scene:
            stats['fallback_reason'] = 'per-scene RIR parameters use the single-scene renderer'
        stats['parallel_axes'] = ['microphones', 'trajectory']
        if dataset._render_source_chunk > 1:
            stats['parallel_axes'].append('sources')
        # Apply the same aggregate envelope to the reference route: its
        # component limit must leave space for accumulated batch waveforms.
        fixed=(len(recipes)+8)*n*m*4+retained_output_bytes
        available=budget-fixed/2**20
        if available<=0:
            raise MemoryError('scene_memory_budget_mb cannot hold reference waveform buffers')
        reference=copy.copy(dataset)
        chunk = cfg.source_chunk_size if rir_cfg.backend in ('gpurir', 'torchrir') else dataset._render_source_chunk
        reference.config=replace(cfg,source_chunk_size=chunk,
                                 rir=dict(cfg.rir,memory_budget_mb=min(rir_cfg.memory_budget_mb,available)))
        values=[reference.render(r,device=dev,tensor_output=True) for r in recipes]
        audio=torch.stack([v[0] for v in values]);gt=default_collate([v[1] for v in values])
        stats['actual_microbatch_sizes']=[1]*len(recipes)
        stats['input_indices_per_group']=[[i] for i in range(len(recipes))]
        dataset.last_render_stats=stats
        output=(audio if tensor_output else audio.cpu().numpy(),gt)
        return (*output,stats) if return_stats else output
    stats['rir_scatter_backend_actual']=resolve_scatter_backend(cfg.rir_scatter_backend,dev)
    stats['ola_backend_actual']=resolve_ola_backend(cfg.ola_backend,dev)
    select_fn=_select_prepared if is_prepared else _select_recipes
    retained_bytes=len(recipes)*n*m*4+retained_output_bytes
    if retained_bytes>=budget*2**20:
        raise MemoryError(f'Full batch waveform output requires {retained_bytes/2**20:.1f} MiB before RIR/workspace; scene_memory_budget_mb={budget:g} cannot hold it. Reduce the training batch or raise the scene budget.')
    output=torch.empty((len(recipes),n,m),device=dev,dtype=torch.float32)
    stats['effective_scene_memory_budget_mb']=budget
    def run(indices,cache_retry=False):
        failure=None;out_of_memory=False
        had_cache=workspace is not None and workspace.retained_bytes>0
        try:
            value=_render_group(dataset,select_fn(recipes,indices),dev,budget,retained_bytes,workspace)
        except (MemoryError,torch.cuda.OutOfMemoryError) as exc:
            failure=str(exc);out_of_memory=isinstance(exc,torch.cuda.OutOfMemoryError)
        if failure is not None:
            if workspace is not None:workspace.clear()
            if out_of_memory and dev.type=='cuda':torch.cuda.empty_cache()
            if had_cache and not cache_retry:
                # A user may lower the budget between batches. Discard an old
                # oversized buffer before reducing B or rejecting one scene.
                stats['workspace_retries'].append(dict(indices=indices,reason=failure))
                return run(indices,cache_retry=True)
            if len(indices)==1:
                raise MemoryError(f'One scene cannot fit scene_memory_budget_mb={budget:g}; reduce source/trajectory/path/convolution chunks or raise budget. {failure}')
            stats['memory_splits'].append(dict(indices=indices,reason=failure,actual_cuda_oom=out_of_memory))
            middle=len(indices)//2;run(indices[:middle]);run(indices[middle:]);return
        output[torch.as_tensor(indices,device=dev)]=value
        stats['actual_microbatch_sizes'].append(len(indices));stats['input_indices_per_group'].append(indices)
    try:
        for indices in dataset._render_groups_impl(recipes,cfg,rir_cfg):
            run(indices)
    finally:
        # Break the recursive closure's cycle so it cannot retain GPU audio until cyclic GC.
        del run
    if not bool(torch.isfinite(output).all()):raise FloatingPointError('Nonfinite batched microphone signal')
    if is_prepared and all('_prepared_labels' in m for m in meta_entries):
        labels=[m['_prepared_labels'] for m in meta_entries]
    else:
        labels=[r['_prepared_labels'] if '_prepared_labels' in r else _recipe_labels(r,cfg,rir_cfg.c) for r in recipes]
    stats['workspace']=None if workspace is None else workspace.stats
    gt=default_collate(labels);dataset.last_render_stats=stats
    result=(output if tensor_output else output.cpu().numpy(),gt)
    return (*result,stats) if return_stats else result


def render_mixed(dataset, recipes, *, device, tensor_output, return_stats, retained_output_bytes):
    """Dispatch homogeneous groups to existing kernels and restore batch order."""
    recipes = list(recipes)
    if not recipes:
        raise ValueError('render_many needs at least one recipe')
    if (isinstance(retained_output_bytes, bool) or int(retained_output_bytes) != retained_output_bytes
            or retained_output_bytes < 0):
        raise ValueError('retained_output_bytes must be a nonnegative integer')
    groups = {}
    for i, recipe in enumerate(recipes):
        groups.setdefault(dataset._mix_variant(recipe), []).append(i)
    audio, labels = None, {}
    audio_bytes = len(recipes) * len(recipes[0]['dry_speech']) * len(dataset.local_mics) * 4
    reports = []
    for variant, indices in groups.items():
        renderer = dataset._mix_renderer(variant)
        wave, gt, stats = renderer.render_many(
            (recipes[i] for i in indices), device=device, return_stats=True,
            retained_output_bytes=retained_output_bytes + audio_bytes)
        if audio is None:
            audio = wave.new_empty((len(recipes), *wave.shape[1:]))
            labels = {name: value.new_empty((len(recipes), *value.shape[1:])) for name, value in gt.items()}
        audio[indices] = wave
        for name, value in gt.items():
            labels[name][indices] = value
        reports.append(dict(stats, variant=variant, scene_indices=indices))
        del wave, gt
    stats = dict(reports[0], acoustic_backend='mixed', late_policy=None, variants=reports,
                 retained_output_bytes=int(retained_output_bytes),
                 actual_microbatch_sizes=[n for group in reports for n in group['actual_microbatch_sizes']],
                 input_indices_per_group=[[group['scene_indices'][i] for i in row]
                                          for group in reports for row in group['input_indices_per_group']],
                 memory_splits=[split for group in reports for split in group['memory_splits']],
                 workspace_retries=[retry for group in reports for retry in group['workspace_retries']],
                 fallback_reason=next((group['fallback_reason'] for group in reports if group['fallback_reason']), None),
                 rir_scatter_backend_actual='+'.join(sorted({group['rir_scatter_backend_actual'] for group in reports})),
                 cpu_prepared_label_count=sum(group['cpu_prepared_label_count'] for group in reports),
                 cpu_prepared_white_count=sum(group['cpu_prepared_white_count'] for group in reports))
    stats.pop('variant')
    stats.pop('scene_indices')
    dataset.last_render_stats = stats
    result = (audio if tensor_output else audio.cpu().numpy(), labels)
    return (*result, stats) if return_stats else result
