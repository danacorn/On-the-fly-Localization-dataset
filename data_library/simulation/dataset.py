"""Deterministic CPU scene preparation and parent-process Torch acoustic rendering."""
from dataclasses import replace
from copy import copy
from pathlib import Path
from functools import lru_cache, partial
import gc
import hashlib
import math
import os
import threading
import warnings
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.utils.data import Dataset, DataLoader, Sampler, get_worker_info
from torch.utils.data._utils.collate import default_collate
from .config import DatasetConfig
from .audio_io import AudioCache, crop_pieces
from .trajectory import BENCHMARK2, make_trajectories, receiver_labels, segment_labels


def sample_seed(seed, epoch, index, split='train'):
    """Stable across processes, worker counts, Python hash seeds, and scheduling."""
    split_id=int.from_bytes(hashlib.blake2b(split.encode(),digest_size=4).digest(),'little')
    return int(np.random.SeedSequence([int(seed),int(epoch),int(index),split_id]).generate_state(1,dtype=np.uint64)[0] % np.uint64(2**63-1))


def _sample_rir_parameters(seed, ranges):
    """Independent named streams keep a draw stable if another control is added."""
    values = {}
    for key, (low, high) in ranges.items():
        key_id = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), 'little')
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1123, key_id]))
        values[key] = float(rng.uniform(low, high))
    return values


@lru_cache(maxsize=12)
def _read_audio(path,fs):
    audio,rate=sf.read(path,dtype='float32',always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('empty or nonfinite audio')
    with np.errstate(over='ignore', invalid='ignore'):
        audio=audio.mean(axis=1,dtype=np.float32)
    if not np.isfinite(audio).all():
        raise ValueError('nonfinite audio after channel downmix')
    if rate!=fs:
        g=math.gcd(int(rate),int(fs))
        with np.errstate(over='ignore', invalid='ignore'):
            audio=resample_poly(audio,fs//g,rate//g).astype(np.float32)
        if not np.isfinite(audio).all():
            raise ValueError('nonfinite audio after resampling')
    with np.errstate(over='ignore', invalid='ignore'):
        audio=audio-audio.mean(dtype=np.float64)
    if not np.isfinite(audio).all() or np.max(np.abs(audio))>np.finfo(np.float32).max:
        raise ValueError('nonfinite or float32-out-of-range audio after DC removal')
    if np.mean(audio.astype(np.float64)**2)<1e-12:
        raise ValueError('silent audio')
    audio.setflags(write=False)
    return audio


def _vad(audio,fs):
    import webrtcvad
    if fs not in (8000,16000,32000,48000):
        raise ValueError('WebRTC VAD requires 8,16,32 or 48 kHz')
    width=fs//100;count=len(audio)//width
    pcm=(np.clip(audio,-1,1)*32767).astype(np.int16)
    for mode in (3,2,1):
        engine=webrtcvad.Vad(mode)
        flags=np.zeros(len(audio),np.float32)
        for i in range(count):
            flags[i*width:(i+1)*width]=engine.is_speech(pcm[i*width:(i+1)*width].tobytes(),fs)
        if flags.mean()>=.66:
            break
    return flags


class AudioCatalog:
    def __init__(self,root,fs,speech=False,*,cache_mb=128,cache_dir=None):
        roots = root if isinstance(root, (tuple, list)) else (root,)
        self.root=', '.join(map(str, roots));self.fs=fs;self.speech=speech;self.bad_files=set()
        self.audio_cache=AudioCache(cache_mb,cache_dir)
        paths = set()
        for root in dict.fromkeys(Path(path).resolve() if len(roots) > 1 else Path(path) for path in roots):
            if not root.is_dir():
                raise FileNotFoundError(f'Audio directory does not exist: {root}')
            files = {p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.wav', '.flac', '.ogg')}
            if not files:
                raise FileNotFoundError(f'No WAV/FLAC/OGG audio found in {root}')
            paths.update(str(p.resolve() if len(roots) > 1 and p.is_symlink() else p) for p in files)
        self.files = sorted(paths)
        self.speakers={}
        for p in self.files:
            key=Path(p).stem.split('-')[0]
            self.speakers.setdefault(key,[]).append(p)
        self.speaker_ids=sorted(self.speakers)

    def read(self,path):
        # Always attempt the selected path: bad-file cache must not change RNG or
        # sample selection according to worker history.
        try:
            return self.audio_cache.get(path,self.fs,getattr(_read_audio,'__wrapped__',_read_audio))
        except (RuntimeError,ValueError,OSError) as exc:
            if path not in self.bad_files:
                warnings.warn(f'Excluding invalid audio {path}: {exc}',RuntimeWarning)
                self.bad_files.add(path)
            return None

    def segment(self,rng,n,retries=64,speaker=None):
        paths=self.files if speaker is None else self.speakers[speaker]
        selected=[];pieces=[];total=0
        start=int(rng.integers(len(paths)))
        for attempt in range(retries):
            path=paths[(start+attempt)%len(paths)]
            audio=self.read(path)
            if audio is None:
                continue
            pieces.append(audio);selected.append(path);total+=len(audio)
            if total>=n:
                offset=int(rng.integers(0,total-n+1))
                return crop_pieces(pieces,offset,n),selected
        raise RuntimeError(f'No sufficient valid audio after {retries} attempts in {self.root}')


def active_power(signal,frame=512):
    """Legacy SNR reference: mean power of frames above 1% of each mic peak."""
    x=torch.as_tensor(signal)
    if x.ndim==1:x=x[:,None]
    if len(x)<frame:return x.square().mean()
    power=x[:len(x)//frame*frame].reshape(-1,frame,x.shape[1]).square().mean(1)
    mask=power>power.amax(0,keepdim=True)*.01
    return ((power*mask).sum(0)/mask.sum(0).clamp_min(1)).mean()


def _snr_envelope(rng,n,fs,limits,variation,period):
    base=float(rng.uniform(*limits))
    knots=np.arange(0,n/fs+period,period)
    if not variation and n > 0 and fs > 0 and period > 0:
        # Interpolation adds positive zero in float64 before casting, including for a signed-zero base.
        return base, np.full(n, base + 0.0, dtype=np.float32)
    deviations=rng.uniform(-variation,variation,len(knots)) if variation else np.zeros(len(knots))
    # Cosine transitions yield continuous gain and derivative at each control knot.
    times=np.arange(n)/fs;idx=np.minimum((times/period).astype(int),len(knots)-2)
    u=(times-knots[idx])/period;w=.5-.5*np.cos(np.pi*u)
    return base,(base+(1-w)*deviations[idx]+w*deviations[idx+1]).astype(np.float32)


def scale_noise(noise,reference,target_db):
    """Fixed SNR is exact under active_power; varying SNR controls smooth gain.

    With varying target_db, power is calibrated before the time-varying envelope.
    Actual block SNR also depends on speech/noise activity; diagnostics report it.
    """
    p=active_power(reference)
    q=active_power(noise)
    if not torch.isfinite(p) or p<=0 or not torch.isfinite(q) or q<=0:
        raise ValueError('SNR scaling needs finite, nonzero signal and noise')
    db=torch.as_tensor(target_db,device=noise.device,dtype=noise.dtype)
    gain=torch.sqrt(p/q)*torch.pow(10.,-db/20.)
    return noise*gain[:,None]


def _recipe_labels(recipe, cfg, speed_of_sound, *, dense=False):
    """Geometry/VAD labels, independent of rendering and safe in CPU workers."""
    geom=recipe['geometry'];n=len(recipe['dry_speech']);s=recipe['dry_speech'].shape[1]
    mode=recipe['noise_mode']
    doa,receiver_vad=receiver_labels(geom,geom['source_positions'],recipe['source_vad'],cfg.fs,speed_of_sound)
    label_doa,label_vad=segment_labels(doa,receiver_vad,cfg.segment_length,cfg.segment_step,cfg.max_sources)
    noise_vad=np.zeros((n,cfg.directional_sources),np.float32)
    if mode in (1,2):
        width=max(1,cfg.fs//100)
        peak_energy=np.max(recipe['dry_directional']**2,axis=0)
        threshold=np.maximum(1e-12,peak_energy*1e-4)
        full=n//width
        if full:
            framed=recipe['dry_directional'][:full*width].reshape(full,width,cfg.directional_sources)
            energy=np.mean(framed**2,axis=1)
            noise_vad[:full*width]=np.repeat(energy>threshold,width,axis=0)
        if full*width<n:
            energy=np.mean(recipe['dry_directional'][full*width:]**2,axis=0)
            noise_vad[full*width:]=(energy>threshold)
    noise_doa,noise_receiver_vad=receiver_labels(geom,geom['noise_positions'],noise_vad,cfg.fs,speed_of_sound)
    nd,nv=segment_labels(noise_doa,noise_receiver_vad,cfg.segment_length,cfg.segment_step,cfg.directional_sources)
    starts=np.arange(0,n-cfg.segment_length+1,cfg.segment_step)
    gt=dict(doa=label_doa,vad_sources=label_vad,noise_doa=nd,noise_vad_sources=nv,
            white_snr_db=np.asarray([recipe['white_snr_db'][i:i+cfg.segment_length].mean() for i in starts],np.float32),
            directional_snr_db=np.asarray([recipe['directional_snr_db'][i:i+cfg.segment_length].mean() for i in starts],np.float32),
            noise_mode=np.int64(mode),num_sources=np.int64(s),t60_s=np.float32(recipe['t60']),
            noise_exists=np.full(cfg.directional_sources,mode in (1,2),dtype=np.bool_))
    return (gt, doa, receiver_vad, noise_doa) if dense else gt


class MovingDataset(Dataset):
    def __init__(self,config=None,mic_positions=None,device='cpu',return_details=False):
        self.config=config or DatasetConfig();self.device=str(device);self.return_details=return_details;self.epoch=0
        self._fixed_render_workspace=None;self._fixed_render_lock=threading.RLock()
        self._mix_renderers = {}
        backend=self.config.rir.get('backend','hybrid')
        if backend in ('gpurir', 'torchrir') and not self.config.rir_mix and self.config.source_chunk_size<max(max(self.config.sources),self.config.directional_sources):
            raise ValueError(f'{backend} requires source_chunk_size >= all speech/directional sources')
        self.local_mics=np.asarray(BENCHMARK2 if mic_positions is None else mic_positions,dtype=np.float32)
        if self.local_mics.ndim!=2 or self.local_mics.shape[1]!=3 or len(self.local_mics)<2 or not np.isfinite(self.local_mics).all():
            raise ValueError('mic_positions must be finite [microphones,3], at least two microphones')
        self.mic_positions=self.local_mics
        self.speech=None if self.config.synthetic_audio else AudioCatalog(self.config.source_root,self.config.fs,True,cache_mb=self.config.audio_cache_mb,cache_dir=self.config.audio_cache_dir)
        use_directional=sum(self.config.noise_mode_probabilities[1:])>0
        self.noise=None if self.config.synthetic_audio or not use_directional else AudioCatalog(self.config.noise_root,self.config.fs,cache_mb=self.config.audio_cache_mb,cache_dir=self.config.audio_cache_dir)
        if self.speech is not None and len(self.speech.speaker_ids)<max(self.config.sources):
            raise ValueError('Corpus has fewer distinct speakers than requested sources')
        from .batch_renderer import configure_renderer
        configure_renderer(self)

    def __len__(self):return self.config.count
    def set_epoch(self,epoch):self.epoch=int(epoch)

    def __getstate__(self):
        state=dict(self.__dict__)
        # Spawned recipe workers never receive parent CUDA buffers or locks.
        state.pop('_fixed_render_workspace',None);state.pop('_fixed_render_lock',None)
        state.pop('_mix_renderers', None)
        return state

    def __setstate__(self,state):
        self.__dict__.update(state)
        self._fixed_render_workspace=None;self._fixed_render_lock=threading.RLock()
        self._mix_renderers = {}
        from .batch_renderer import configure_renderer
        configure_renderer(self)

    def clear_render_cache(self):
        """Release this dataset's fixed RIR buffer and cached OLA plans."""
        with self._fixed_render_lock:
            if self._fixed_render_workspace is not None:self._fixed_render_workspace.clear()
            self._fixed_render_workspace=None
            for _, renderer in self._mix_renderers.values():
                renderer.clear_render_cache()

    def prepare(self,index,epoch=None):
        cfg=self.config;epoch=self.epoch if epoch is None else int(epoch)
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        seed=sample_seed(cfg.seed,epoch,index,cfg.split);rng=np.random.default_rng(seed)
        n=int(round(cfg.fs*cfg.duration));s=int(rng.choice(cfg.sources));mode=int(rng.choice(3,p=cfg.noise_mode_probabilities))
        # Always sample the latent directional trajectory, even in white-only
        # scenes; mode-only changes can then reuse identical speech geometry.
        room=rng.uniform(cfg.room_min,cfg.room_max);t60=float(rng.uniform(*cfg.t60_at_epoch(epoch)))
        absorption=rng.uniform(cfg.abs_weights_min,cfg.abs_weights_max)
        geometry=make_trajectories(rng,cfg,self.local_mics,room,s,cfg.directional_sources)
        dry=np.zeros((n,s),np.float32);vad=np.zeros_like(dry);files=[]
        speakers=list(rng.choice(self.speech.speaker_ids,s,replace=False)) if self.speech else [str(i) for i in range(s)]
        for source in range(s):
            for attempt in range(cfg.max_audio_retries):
                if cfg.synthetic_audio:
                    speech=rng.standard_normal(n).astype(np.float32)*.07
                    flags=np.ones(n,np.float32);paths=['synthetic:test-only']
                else:
                    speech,paths=self.speech.segment(rng,n,cfg.max_audio_retries,speakers[source]);flags=_vad(speech,cfg.fs)
                if cfg.split=='train' and s>1 and rng.random()<cfg.activity_dropout_probability:
                    width=int(rng.uniform(0,min(cfg.activity_dropout_max_seconds,cfg.duration*.8))*cfg.fs)
                    begin=int(rng.integers(0,max(1,n-width+1)));speech[begin:begin+width]=0;flags[begin:begin+width]=0
                if cfg.clean_silence:speech*=flags
                if np.mean(speech.astype(np.float64)**2)>1e-12 and np.any(flags):
                    break
            else:raise RuntimeError('Unable to obtain nonempty voiced speech')
            dry[:,source]=speech*10**(rng.uniform(*cfg.source_gain_db)/20);vad[:,source]=flags;files.append(paths)
        directional=np.zeros((n,cfg.directional_sources),np.float32);noise_files=[]
        if mode in (1,2):
            for source in range(cfg.directional_sources):
                if cfg.synthetic_audio:
                    audio=rng.standard_normal(n).astype(np.float32)*.1;paths=['synthetic:test-only']
                else:audio,paths=self.noise.segment(rng,n,cfg.max_audio_retries)
                directional[:,source]=audio;noise_files.append(paths)
        white_variation, directional_variation = cfg.noise_pair(cfg.snr_time_variation_db)
        white_period, directional_period = cfg.noise_pair(cfg.snr_control_period)
        white_base, white_db = _snr_envelope(rng, n, cfg.fs, cfg.white_snr, white_variation, white_period)
        directional_base, directional_db = _snr_envelope(rng, n, cfg.fs, cfg.directional_snr, directional_variation, directional_period)
        recipe = dict(index=index,epoch=epoch,seed=seed,room_size=room,t60=t60,absorption_weights=absorption,
                    geometry=geometry,dry_speech=dry,source_vad=vad,dry_directional=directional,noise_mode=mode,
                    white_snr_db=white_db,directional_snr_db=directional_db,white_snr_base=white_base,
                    directional_snr_base=directional_base,speaker_ids=speakers,speech_files=files,noise_files=noise_files)
        if cfg.rir_ranges:
            recipe['rir_parameters'] = _sample_rir_parameters(seed, cfg.rir_ranges)
        return recipe

    def _mix_variant(self, recipe):
        # Each consecutive full block samples all variants once. Rotate the
        # assignment by epoch without consuming any of the scene's RNG draws.
        return (recipe['index'] + recipe['epoch']) % len(self.config.rir_mix)

    def _mix_renderer(self, index):
        with self._fixed_render_lock:
            cached = self._mix_renderers.get(index)
            if cached is None or cached[0] is not self.config:
                renderer = copy(self)
                renderer.config = replace(self.config, rir=self.config.rir | self.config.rir_mix[index], rir_mix=())
                cached = self._mix_renderers[index] = (self.config, renderer)
            return cached[1]

    @torch.no_grad()
    def render(self,recipe,device=None,return_details=False,tensor_output=False):
        if self.config.rir_mix:
            return self._mix_renderer(self._mix_variant(recipe)).render(
                recipe, device, return_details=return_details, tensor_output=tensor_output)
        from .acoustics import RIRConfig, generate_rirs, dynamic_convolve, render_direct, require_seeded_gpurir
        cfg=self.config;dev=torch.device(device or self.device)
        if dev.type=='cuda' and get_worker_info() is not None:
            raise RuntimeError('CUDA rendering belongs in ParentRenderLoader, never a DataLoader worker')
        parameters = recipe.get('rir_parameters')
        if parameters is None and cfg.rir_ranges:
            parameters = _sample_rir_parameters(recipe['seed'], cfg.rir_ranges)
            recipe = dict(recipe, rir_parameters=parameters)
        rir_cfg=RIRConfig(**dict(cfg.rir | (parameters or {}), fs=cfg.fs))
        if rir_cfg.backend == 'gpurir':
            require_seeded_gpurir()
        geom=recipe['geometry'];n=len(recipe['dry_speech']);s=recipe['dry_speech'].shape[1]
        # Positional calls keep backend adapters independent of parameter names.
        def rirs(positions,config=rir_cfg,seed=recipe['seed'],source_offset=0,total_sources=None):
            length = None
            if cfg.otf_mode in ('fixed_otf', 'tensor_otf') and not config.direct_only:
                length = max(1, round(cfg.fs * cfg.fixed_rir_seconds))
            return generate_rirs(positions, geom['mic_positions'], recipe['room_size'], recipe['t60'],
                                 seed, config=config, device=dev, absorption_weights=recipe['absorption_weights'],
                                 source_offset=source_offset, total_sources=total_sources, fixed_length=length)
        def convolve(signals,h):
            return dynamic_convolve(torch.as_tensor(signals,device=dev),h,geom['timestamps'],cfg.fs,
                                    chunk_size=cfg.conv_chunk_size,memory_budget_mb=rir_cfg.memory_budget_mb,output_length=n,
                                    window=cfg.ola_window, backend=cfg.conv_backend)
        def render_components(signals,positions,h,hd,seed,source_offset=0,total_sources=None,preserve_rir=False):
            if cfg.direct_render_mode=='rir_ola':
                return convolve(signals,h),convolve(signals,hd)
            dp=render_direct(signals,positions,geom['mic_positions'],geom['timestamps'],
                seed=seed,config=rir_cfg,device=dev,sample_chunk=cfg.direct_sample_chunk,
                output_length=n,source_offset=source_offset,total_sources=total_sources)
            # Keep the RIR inspection arrays unchanged without duplicating a long
            # reverberant tail: only the short direct-support prefix needs saving.
            length=min(h.shape[-1],hd.shape[-1])
            saved_prefix=h[...,:length].clone() if preserve_rir else None
            h[...,:length]-=hd[...,:length]
            try:
                rendered=convolve(signals,h)+dp
            finally:
                if saved_prefix is not None:h[...,:length].copy_(saved_prefix)
            return rendered,dp
        if return_details:
            h=rirs(geom['source_positions'])
            hd=rirs(geom['source_positions'],replace(rir_cfg,direct_only=True))
            clean,direct=render_components(recipe['dry_speech'],geom['source_positions'],h,hd,
                recipe['seed'],total_sources=s,preserve_rir=True)
        else:
            clean=torch.zeros((n,len(self.local_mics)),device=dev,dtype=torch.float32)
            direct=torch.zeros_like(clean)
            for start in range(0,s,cfg.source_chunk_size):
                end=min(start+cfg.source_chunk_size,s)
                positions=geom['source_positions'][:,start:end]
                h=rirs(positions,source_offset=start,total_sources=s)
                hd=rirs(positions,replace(rir_cfg,direct_only=True),source_offset=start,total_sources=s)
                wet,dp=render_components(recipe['dry_speech'][:,start:end],positions,h,hd,
                    recipe['seed'],source_offset=start,total_sources=s)
                clean+=wet;direct+=dp
                del h,hd,wet,dp
        white=torch.zeros_like(clean);directional=torch.zeros_like(clean);mode=recipe['noise_mode']
        if mode in (0,1):
            # CPU RNG ensures identical white noise across CPU/CUDA runs.
            rng=np.random.default_rng(recipe['seed']+173)
            white=scale_noise(torch.as_tensor(rng.standard_normal(clean.shape,dtype=np.float32),device=dev),direct,recipe['white_snr_db'])
        hn=None
        if mode in (1,2):
            noise_seed=recipe['seed']+971
            if return_details:
                hn=rirs(geom['noise_positions'],seed=noise_seed)
                hnd=rirs(geom['noise_positions'],replace(rir_cfg,direct_only=True),seed=noise_seed)
                directional,_=render_components(recipe['dry_directional'],geom['noise_positions'],hn,hnd,
                    noise_seed,total_sources=cfg.directional_sources,preserve_rir=True)
                del hnd
            else:
                for start in range(0,cfg.directional_sources,cfg.source_chunk_size):
                    end=min(start+cfg.source_chunk_size,cfg.directional_sources)
                    positions=geom['noise_positions'][:,start:end]
                    hn=rirs(positions,seed=noise_seed,source_offset=start,total_sources=cfg.directional_sources)
                    signals=recipe['dry_directional'][:,start:end]
                    if cfg.direct_render_mode=='rir_ola':
                        # Noise SNR is referenced to direct speech. Only the wet noise is mixed.
                        wet=convolve(signals,hn)
                    else:
                        hnd=rirs(positions,replace(rir_cfg,direct_only=True),seed=noise_seed,
                            source_offset=start,total_sources=cfg.directional_sources)
                        wet,_=render_components(signals,positions,hn,hnd,
                            noise_seed,source_offset=start,total_sources=cfg.directional_sources)
                        del hnd
                    directional+=wet
                    del hn,wet
            directional=scale_noise(directional,direct,recipe['directional_snr_db'])
        mixture=clean+white+directional
        # One common gain preserves all component identities and both SNRs.
        gain=torch.clamp(cfg.peak_limit/mixture.abs().amax().clamp_min(1e-12),max=1.)
        mixture=mixture*gain
        if return_details:
            clean=clean*gain;direct=direct*gain;white=white*gain;directional=directional*gain
        if not torch.isfinite(mixture).all():raise FloatingPointError('Nonfinite microphone signal')
        if not return_details and '_prepared_labels' in recipe:
            gt=recipe['_prepared_labels']
        else:
            gt,doa,receiver_vad,noise_doa=_recipe_labels(recipe,cfg,rir_cfg.c,dense=True)
        if not return_details:
            return (mixture if tensor_output else mixture.cpu().numpy()),gt
        def arr(value):return value.detach().cpu().numpy() if torch.is_tensor(value) else value
        source_images=[];direct_images=[]
        for i in range(s):
            wet,dp=render_components(recipe['dry_speech'][:,i:i+1],geom['source_positions'][:,i:i+1],
                h[:,i:i+1],hd[:,i:i+1],recipe['seed'],source_offset=i,total_sources=s,preserve_rir=True)
            source_images.append(wet*gain)
            direct_images.append(dp*gain)
        p=active_power(direct)
        def measured(noise):
            q=active_power(noise)
            return float(10*torch.log10(p/q)) if q>0 else None
        details=dict(recipe=recipe,config=cfg.as_dict(),geometry=geom,local_mics=self.local_mics,
            rir=arr(h),direct_rir=arr(hd),noise_rir=arr(hn) if hn is not None else None,
            clean=arr(clean),direct=arr(direct),white_noise=arr(white),directional_noise=arr(directional),
            source_images=arr(torch.stack(source_images,-1)),direct_images=arr(torch.stack(direct_images,-1)),
            sample_doa=doa,sample_vad=receiver_vad,noise_sample_doa=noise_doa,
            gain=float(gain),measured_white_snr_db=measured(white),measured_directional_snr_db=measured(directional))
        return arr(mixture),gt,details

    @torch.no_grad()
    def render_many(self,recipes,device=None,*,tensor_output=True,return_stats=False,retained_output_bytes=0):
        """Render a training batch with bounded, genuinely batched scene kernels.

        The model batch and scene_microbatch_size are independent. See
        last_render_stats for actual groups and explicit backend/memory fallbacks.
        """
        from .batch_renderer import render_many
        with self._fixed_render_lock:
            if self.config.rir_mix:
                from .batch_renderer import render_mixed
                return render_mixed(self, recipes, device=device, tensor_output=tensor_output,
                                    return_stats=return_stats, retained_output_bytes=retained_output_bytes)
            return render_many(self,recipes,device=device,tensor_output=tensor_output,
                               return_stats=return_stats,retained_output_bytes=retained_output_bytes)

    def __getitem__(self,index):
        return self.render(self.prepare(index),return_details=self.return_details)


class _Recipes(Dataset):
    def __init__(self,dataset):self.dataset=dataset
    def __len__(self):return len(self.dataset)
    def __getitem__(self,key):
        epoch,index=key
        recipe=self.dataset.prepare(index,epoch=epoch)
        cfg=self.dataset.config
        if cfg.precompute_labels:
            recipe['_prepared_labels']=_recipe_labels(recipe,cfg,float(cfg.rir.get('c',343.0)))
        if cfg.precompute_white_noise and recipe['noise_mode'] in (0,1):
            rng=np.random.default_rng(recipe['seed']+173)
            shape=(len(recipe['dry_speech']),len(self.dataset.local_mics))
            recipe['_prepared_white']=rng.standard_normal(shape,dtype=np.float32)
        return recipe

class _EpochSampler(Sampler):
    def __init__(self,dataset,shuffle,shuffle_seed=None):
        self.dataset=dataset;self.shuffle=shuffle;self.shuffle_seed=shuffle_seed
        self.cancelled=False
    def __len__(self):return len(self.dataset)
    def __iter__(self):
        indices=np.arange(len(self.dataset));epoch=self.dataset.epoch
        self.cancelled=False
        if self.shuffle:
            seed=self.dataset.config.seed if self.shuffle_seed is None else self.shuffle_seed
            np.random.default_rng(sample_seed(seed,epoch,0,'sampler')).shuffle(indices)
        for i in indices:
            if self.cancelled:break
            yield epoch,int(i)

def _identity(batch):return batch


def _share_recipe_batch(batch):
    """Worker-only transport: one shared storage handle for all large arrays.

    Arrays start at 64-byte aligned offsets; small metadata and nested prepared
    labels retain their existing structure. Original recipe arrays are read
    only while packing. One storage avoids per-array file-descriptor transfers.
    """
    packed=[dict(recipe) for recipe in batch];specs=[];size=0
    for index,recipe in enumerate(batch):
        for key,value in recipe.items():
            if (isinstance(value,np.ndarray) and value.nbytes>=64*1024
                    and value.dtype.kind in 'buifc' and value.dtype.isnative):
                offset=(size+63)//64*64
                specs.append((index,key,value.shape,value.dtype.str,offset,value.nbytes))
                packed[index][key]=None
                size=offset+value.nbytes
    storage=torch.empty(size,dtype=torch.uint8).share_memory_()
    raw=storage.numpy()
    for index,key,shape,dtype,offset,nbytes in specs:
        value=np.ascontiguousarray(batch[index][key])
        raw[offset:offset+nbytes]=value.view(np.uint8).reshape(-1)
    return packed,storage,specs


def _restore_recipe_batch(batch):
    """Restore zero-copy NumPy views whose base chain owns shared Tensor storage."""
    recipes,storage,specs=batch
    if not torch.is_tensor(storage) or storage.device.type!='cpu' or storage.dtype!=torch.uint8:
        raise TypeError('Shared recipe storage must be a CPU uint8 tensor')
    raw=storage.numpy()
    for index,key,shape,dtype,offset,nbytes in specs:
        # The NumPy base chain retains raw's Tensor owner after the transport
        # container is released, including asynchronous parent-render prefetch.
        recipes[index][key]=raw[offset:offset+nbytes].view(np.dtype(dtype)).reshape(shape)
    return recipes


def _use_prepared_batch(config, num_workers):
    """Worker-side PreparedBatch + RIR host latents for batched hybrid OTF."""
    if config.otf_mode == 'tensor_otf':
        return True
    if (not num_workers or config.recipe_transport != 'shared_memory'
            or config.rir_mix or config.rir_ranges
            or config.scene_render_mode != 'batched'
            or config.conv_backend != 'vectorized'):
        return False
    from .acoustics import RIRConfig
    rir_cfg = RIRConfig(**dict(config.rir, fs=config.fs))
    return rir_cfg.backend == 'hybrid' and not rir_cfg.needs_scene_renderer


def _recipe_transport(config, num_workers):
    """Bind packing/restoration once, for both OTF and saved generation."""
    if _use_prepared_batch(config, num_workers):
        from .prepared_batch import pack_prepared_batch
        from .acoustics import RIRConfig
        pack = partial(pack_prepared_batch,
            speech_capacity=max(config.sources) if config.tensor_fixed_capacity else None,
            directional_capacity=config.directional_sources if config.tensor_fixed_capacity else None,
            share_memory=bool(num_workers),rir_config=RIRConfig(**dict(config.rir,fs=config.fs)))
        return 'prepared_tensor', pack, _identity
    transport = config.recipe_transport if num_workers else 'numpy'
    if transport == 'shared_memory':
        return transport, _share_recipe_batch, _restore_recipe_batch
    return transport, _identity, _identity


_WORKER_THREAD_LIMIT = None

def _cpu_worker(worker_id):
    global _WORKER_THREAD_LIMIT
    info=get_worker_info()
    wrapped=info.dataset if info is not None else None
    dataset=getattr(wrapped,'dataset',wrapped)
    cfg=getattr(dataset,'config',None)
    if getattr(cfg, 'worker_start_method', None) == 'fork':
        # Keep inherited LLVM/Triton objects out of child GC. New worker objects still collect.
        gc.freeze()
    threads=getattr(cfg,'worker_cpu_threads',1)
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    _WORKER_THREAD_LIMIT=threadpool_limits(limits=threads)

class ParentRenderLoader:
    """CPU workers prepare audio; one parent CUDA context renders bounded scenes.

    Training batch and simultaneous acoustic scene count are independent.
    scene_microbatch_size and scene_memory_budget_mb bound real batched RIR,
    convolution and direct rendering; source/path/trajectory chunks bound work
    within each group. CPU recipes optionally include geometry labels/noise.
    """
    def __init__(self,dataset,batch_size=1,num_workers=0,device='cuda',shuffle=False,pin_memory=False,
                 drop_last=False,prefetch_factor=2,persistent_workers=False,shuffle_seed=None,
                 persistent_render_cache=False,**kwargs):
        if kwargs:raise TypeError(f'Unknown loader options: {sorted(kwargs)}; scene controls belong in DatasetConfig')
        if not isinstance(persistent_render_cache, bool):
            raise ValueError('persistent_render_cache must be a boolean')
        self.persistent_render_cache = persistent_render_cache
        self.dataset=dataset;self.batch_size=batch_size;self.device=device;self.num_workers=num_workers
        self.pin_memory=pin_memory;self.drop_last=drop_last
        self.last_render_stats=None;self._prefetch_state=None
        self._sync_iterator = None
        self.recipe_transport,collate,self._restore_batch=_recipe_transport(dataset.config,num_workers)
        options=dict(batch_size=batch_size,num_workers=num_workers,drop_last=drop_last,
                     sampler=_EpochSampler(dataset,shuffle,shuffle_seed),
                     collate_fn=collate,
                     generator=torch.Generator().manual_seed(dataset.config.seed),
                     worker_init_fn=_cpu_worker)
        if num_workers:
            os.environ.setdefault('MKL_SERVICE_FORCE_INTEL','1')
            options.update(prefetch_factor=prefetch_factor,persistent_workers=persistent_workers,multiprocessing_context=dataset.config.worker_start_method)
        self._loader=DataLoader(_Recipes(dataset),**options)

    def __len__(self):return len(self._loader)
    def set_epoch(self,epoch):
        self._close_prefetch()
        self.dataset.set_epoch(epoch)

    def _render_recipe_batch(self,recipes,retained_output_bytes=0):
        recipes=self._restore_batch(recipes)
        audio,gt,stats=self.dataset.render_many(recipes,device=self.device,tensor_output=True,
            return_stats=True,retained_output_bytes=retained_output_bytes)
        stats=dict(stats,recipe_transport=self.recipe_transport)
        if self.pin_memory and torch.cuda.is_available():
            gt={key:value.pin_memory() for key,value in gt.items()}
            if audio.device.type=='cpu':audio=audio.pin_memory()
        return audio,gt,stats

    def _synchronous(self):
        self._close_prefetch()
        iterator=iter(self._loader)
        self._sync_iterator = iterator
        try:
            for recipes in iterator:
                audio,gt,stats=self._render_recipe_batch(recipes)
                self.last_render_stats=stats
                yield audio,gt
        except GeneratorExit:
            self._stop_recipe_workers(iterator)
            raise
        except BaseException:
            self._stop_recipe_workers(iterator,drain=False)
            raise
        finally:
            self._sync_iterator = None

    def _prefetched(self):
        self._close_prefetch()
        # Start CPU workers on the caller's thread before starting the render thread.
        state=_RenderPrefetch(self,self.dataset.config.render_prefetch_batches,iter(self._loader))
        self._prefetch_state=state
        state.start()
        completed=False
        try:
            while True:
                item=state.take()
                if item is None:
                    completed=True;break
                audio,gt,stats,event=item
                if event is not None:
                    stream=torch.cuda.current_stream(torch.device(self.device))
                    stream.wait_event(event)
                    audio.record_stream(stream)
                self.last_render_stats=stats
                yield audio,gt
        finally:
            state.close(cancel=not completed)
            if self._prefetch_state is state:self._prefetch_state=None

    def __iter__(self):
        try:
            if self.dataset.config.render_prefetch_batches:
                yield from self._prefetched()
            else:
                yield from self._synchronous()
        finally:
            if not self.persistent_render_cache:
                self.dataset.clear_render_cache()

    def _close_prefetch(self):
        state=getattr(self,'_prefetch_state',None)
        if state is not None:
            state.close(cancel=True)
            self._prefetch_state=None

    def close(self):
        """Stop the render producer and persistent CPU workers owned by this loader."""
        self._close_prefetch()
        # PyTorch only stores its iterator when persistent_workers is enabled.
        iterator = self._sync_iterator if self._sync_iterator is not None else self._loader._iterator
        if iterator is not None:
            self._stop_recipe_workers(iterator)
            self._sync_iterator = None
        if not self.persistent_render_cache:
            self.dataset.clear_render_cache()

    def _stop_recipe_workers(self,iterator,*,drain=True):
        if not self.num_workers or getattr(iterator,'_shutdown',False):
            return
        try:
            if drain:
                # Accept in-flight shared-memory recipes before the workers
                # disconnect their result queues. The sampler stops refilling.
                self._loader.sampler.cancelled=True
                for _ in iterator:
                    pass
        finally:
            iterator._shutdown_workers()
            if self._loader._iterator is iterator:self._loader._iterator=None

    def __enter__(self):return self
    def __exit__(self,*unused):self.close()


class _RenderPrefetch:
    """One parent producer thread; CPU DataLoader workers never touch CUDA.

    A semaphore counts queued plus in-flight batches, not only queue entries.
    Cancellation waits for the in-flight decode/render to reach a safe boundary;
    it cannot interrupt a CUDA kernel or a filesystem read in the middle.
    """
    def __init__(self,loader,depth,iterator):
        import queue
        import threading
        self.loader=loader;self.depth=depth
        self.queue=queue.Queue(maxsize=depth+1)  # one spare control/exception slot
        self.slots=threading.Semaphore(depth)
        self.stop=threading.Event();self.finished=threading.Event()
        self.lock=threading.Lock();self.queued_bytes=0;self.iterator=iterator
        self.stream=None;self.closed=False;self.exhausted=False;self.failed=False
        self.thread=threading.Thread(target=self._produce,name=f'moving-rir-render-{id(self):x}',daemon=True)

    def start(self):self.thread.start()

    def _produce(self):
        import contextlib
        dev=torch.device(self.loader.device)
        try:
            if dev.type=='cuda':
                with torch.cuda.device(dev):self.stream=torch.cuda.Stream(device=dev)
            context=torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()
            with context:
                while not self.stop.is_set():
                    if not self.slots.acquire(timeout=.1):continue
                    if self.stop.is_set():self.slots.release();break
                    try:recipes=next(self.iterator)
                    except StopIteration:
                        self.slots.release();self.exhausted=True;self.queue.put(('end',None));break
                    if self.stop.is_set():self.slots.release();break
                    with self.lock:retained=self.queued_bytes
                    audio,gt,stats=self.loader._render_recipe_batch(recipes,retained)
                    event=None
                    if self.stream is not None:
                        event=torch.cuda.Event()
                        event.record(self.stream)
                    stats=dict(stats,render_prefetch_batches=self.depth,
                               producer_stream='cuda' if self.stream is not None else 'cpu_thread')
                    if self.stop.is_set():
                        self.slots.release();del audio,gt;break
                    size=audio.numel()*audio.element_size()
                    with self.lock:self.queued_bytes+=size
                    self.queue.put(('batch',(audio,gt,stats,event,size)))
        except BaseException as error:
            self.failed=True
            if not self.stop.is_set():self.queue.put(('error',error))
        finally:self.finished.set()

    def take(self):
        import queue
        while True:
            try:kind,value=self.queue.get(timeout=.1)
            except queue.Empty:
                if self.finished.is_set() or self.stop.is_set():return None
                continue
            if kind=='end':return None
            if kind=='error':raise value
            audio,gt,stats,event,size=value
            with self.lock:self.queued_bytes-=size
            self.slots.release()
            return audio,gt,stats,event

    def close(self,cancel=True):
        import queue
        if self.closed:return
        self.stop.set();self.slots.release()
        # The producer may be reading the worker result queue in next().
        # Closing the queue concurrently can strand that read.
        self.thread.join(timeout=15.)
        if self.thread.is_alive():
            raise RuntimeError('Render prefetch is still finishing an in-flight decode/render; close again after it completes before starting another iterator')
        if cancel and not self.exhausted and self.iterator is not None and self.loader.num_workers:
            self.loader._stop_recipe_workers(self.iterator,drain=not self.failed)
        if self.stream is not None:self.stream.synchronize()
        while True:
            try:self.queue.get_nowait()
            except queue.Empty:break
        with self.lock:self.queued_bytes=0
        self.closed=True
