"""Lossless compact training files, optional diagnostics, and legacy export."""
from dataclasses import asdict
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
import math
from pathlib import Path
import json
import hashlib
import platform
import torch
import os
import pickle
import tempfile
import numpy as np
import soundfile as sf
from torch.utils.data import Dataset


def _atomic_json(path,value):
    path=Path(path)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,prefix='.',suffix='.tmp',delete=False) as f:
        tmp=Path(f.name);json.dump(value,f,indent=2)
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def _atomic_npz(path,values,compressed=True):
    path=Path(path)
    with tempfile.NamedTemporaryFile('wb',dir=path.parent,prefix='.',suffix='.tmp',delete=False) as f:
        tmp=Path(f.name)
        try:
            (np.savez_compressed if compressed else np.savez)(f,**values)
        except BaseException:
            tmp.unlink(missing_ok=True);raise
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def _jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_jsonable(v) for v in value]
    return value


def _saved_values(recipe,audio,gt,details=None):
    # Own each queued sample buffer. A view into a whole B-scene array would
    # retain B times the memory recorded by the writer queue's byte bound.
    metadata={k:v for k,v in recipe.items() if k not in
        ('dry_speech','source_vad','dry_directional','white_snr_db','directional_snr_db')
        and not k.startswith('_prepared_')}
    values=dict(audio=np.array(audio,dtype=np.float32,copy=True),
                metadata=np.asarray(json.dumps(_jsonable(metadata))))
    values.update({f'gt_{key}':np.array(value,copy=True) for key,value in gt.items()})
    if details is not None:
        for key in ('clean','direct','white_noise','directional_noise','source_images','direct_images','sample_doa','sample_vad','noise_sample_doa'):
            values['detail_'+key]=np.array(details[key],copy=True)
        values['detail_dry_speech']=np.array(recipe['dry_speech'],copy=True)
        values['detail_dry_directional']=np.array(recipe['dry_directional'],copy=True)
        values['detail_white_snr_db']=np.array(recipe['white_snr_db'],copy=True)
        values['detail_directional_snr_db']=np.array(recipe['directional_snr_db'],copy=True)
        values['detail_gain']=np.asarray(details['gain'])
    return values


def generate_saved(dataset,path,count=None,include_details=False,compressed=True,*,
                   batch_size=None,num_workers=0,writer_workers=0,max_pending_mb=256.,
                   device=None,prefetch_factor=2):
    """Write lossless float32 audio/labels using bounded scene and I/O parallelism.

    Compact generation uses render_many and the dataset's scene microbatch and
    VRAM settings. batch_size controls recipe batching; num_workers controls CPU
    audio/geometry/label preparation. writer_workers>0 overlaps NPZ compression
    and atomic disk writes with rendering. max_pending_mb bounds queued array
    payloads (excluding the current render batch, Python overhead and compression
    workspace); each queued sample owns its arrays. Detailed diagnostic exports
    retain the single-scene reference renderer explicitly.

    Output must be empty. The ordered manifest commits only successfully written
    files; an exception leaves complete=False for inspection instead of silently
    publishing a partial dataset. Lossless storage preserves the selected
    renderer's float32 output exactly; it does not quantize acoustic samples.
    """
    from torch.utils.data import DataLoader
    from .dataset import _Recipes, _cpu_worker, _recipe_transport
    if count is None:count=len(dataset)
    if isinstance(count,bool) or not isinstance(count,Integral) or not 0<=count<=len(dataset):
        raise ValueError('count must be an integer in [0,len(dataset)]')
    count=int(count)
    batch_size=dataset.config.scene_microbatch_size if batch_size is None else batch_size
    for name,value,minimum in [('batch_size',batch_size,1),('num_workers',num_workers,0),
                               ('writer_workers',writer_workers,0),('prefetch_factor',prefetch_factor,1)]:
        if isinstance(value,bool) or not isinstance(value,Integral) or value<minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    if not math.isfinite(max_pending_mb) or max_pending_mb<=0:
        raise ValueError('max_pending_mb must be finite and positive')
    transport,collate,restore=_recipe_transport(dataset.config,num_workers)
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()):raise FileExistsError(f'Output must be empty: {path}')
    manifest=dict(format='moving_data_v1',config=dataset.config.as_dict(),epoch=dataset.epoch,
                  mic_positions=dataset.local_mics.tolist(),count=0,complete=False,files=[],
                  waveform_dtype='float32',compression='deflate' if compressed else 'none',
                  include_details=bool(include_details),
                  generation=dict(batch_size=int(batch_size),cpu_workers=int(num_workers),
                      recipe_transport=transport,
                      writer_workers=int(writer_workers),max_pending_mb=float(max_pending_mb),
                      renderer='sequential_details' if include_details else dataset.config.scene_render_mode,
                      scene_microbatch_size=dataset.config.scene_microbatch_size,
                      actual_scene_group_counts={},render_fallback_counts={},rir_scatter_backend_counts={},
                      memory_split_count=0,writer_peak_pending_mb=0.),
                  runtime={'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                           'cuda':torch.version.cuda},
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(Path(__file__).parent.glob('*.py'))})
    _atomic_json(path/'manifest.json',manifest)
    options=dict(batch_size=int(batch_size),num_workers=int(num_workers),
        sampler=[(dataset.epoch,index) for index in range(count)],
        collate_fn=collate,
        generator=torch.Generator().manual_seed(dataset.config.seed),
        worker_init_fn=_cpu_worker)
    if num_workers:
        options.update(multiprocessing_context=dataset.config.worker_start_method,prefetch_factor=int(prefetch_factor),persistent_workers=True)
    loader=DataLoader(_Recipes(dataset),**options);iterator=None
    pending=deque();pending_bytes=0;peak_bytes=0;max_bytes=int(max_pending_mb*2**20)
    groups=Counter();fallbacks=Counter();scatter_backends=Counter();pool=ThreadPoolExecutor(max_workers=int(writer_workers)) if writer_workers else None
    def commit(name):
        manifest['files'].append(name);manifest['count']+=1
        if manifest['count']%128==0:_atomic_json(path/'manifest.json',manifest)
    def drain_one():
        nonlocal pending_bytes
        future,name,size=pending.popleft();future.result();pending_bytes-=size;commit(name)
    def submit(index,values):
        nonlocal pending_bytes,peak_bytes
        name=f'{index:08d}.npz'
        if pool is None:
            _atomic_npz(path/name,values,compressed);commit(name);return
        size=sum(value.nbytes for value in values.values())
        if size>max_bytes:
            raise MemoryError(f'One saved sample needs {size/2**20:.2f} MiB of queued arrays; raise max_pending_mb={max_pending_mb:g}')
        while pending and (pending_bytes+size>max_bytes or len(pending)>=2*writer_workers):drain_one()
        future=pool.submit(_atomic_npz,path/name,values,compressed)
        pending.append((future,name,size));pending_bytes+=size;peak_bytes=max(peak_bytes,pending_bytes)
    try:
        iterator=iter(loader)
        for recipes in iterator:
            recipes=restore(recipes)
            if include_details:
                for recipe in recipes:
                    audio,gt,details=dataset.render(recipe,device=device,return_details=True)
                    submit(recipe['index'],_saved_values(recipe,audio,gt,details))
                    groups[1]+=1
            else:
                audio,labels,stats=dataset.render_many(recipes,device=device,tensor_output=False,return_stats=True)
                groups.update(stats['actual_microbatch_sizes'])
                if stats['fallback_reason']:fallbacks[stats['fallback_reason']]+=1
                scatter_backends[stats['rir_scatter_backend_actual']]+=1
                manifest['generation']['memory_split_count']+=len(stats['memory_splits'])
                for offset,recipe in enumerate(recipes):
                    gt={key:value[offset].numpy() for key,value in labels.items()}
                    submit(recipe['index'],_saved_values(recipe,audio[offset],gt))
        while pending:drain_one()
    except BaseException:
        # Writers may have completed later files, but only the committed prefix
        # is advertised; SavedDataset rejects this incomplete manifest.
        _atomic_json(path/'manifest.json',manifest)
        raise
    finally:
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
        if iterator is not None and num_workers:iterator._shutdown_workers()
    manifest['generation']['actual_scene_group_counts']={str(k):int(v) for k,v in sorted(groups.items())}
    manifest['generation']['render_fallback_counts']=dict(fallbacks)
    manifest['generation']['rir_scatter_backend_counts']=dict(scatter_backends)
    manifest['generation']['writer_peak_pending_mb']=peak_bytes/2**20
    manifest['complete']=True
    _atomic_json(path/'manifest.json',manifest)
    return manifest


class SavedDataset(Dataset):
    def __init__(self,path,dataset_sz=None,return_details=False):
        self.path=Path(path);self.return_details=return_details
        self.manifest=json.loads((self.path/'manifest.json').read_text())
        if self.manifest.get('format')!='moving_data_v1':raise ValueError('Unsupported saved dataset format')
        if not self.manifest.get('complete'):raise ValueError('Incomplete dataset generation; inspect manifest before reuse')
        self.files=self.manifest['files']
        if self.manifest.get('count')!=len(self.files) or len(set(self.files))!=len(self.files):
            raise ValueError('Manifest count/filenames are inconsistent')
        if any(Path(name).name!=name or not name.endswith('.npz') for name in self.files):
            raise ValueError('Manifest filenames must be local .npz basenames')
        if self.manifest.get('waveform_dtype')!='float32':
            raise ValueError('Saved audio must use lossless float32')
        from .config import DatasetConfig
        self.config=DatasetConfig.from_dict(self.manifest['config'])
        self.local_mics=np.asarray(self.manifest['mic_positions'],np.float32)
        if self.local_mics.ndim!=2 or self.local_mics.shape[1]!=3 or not np.isfinite(self.local_mics).all():
            raise ValueError('Invalid saved microphone geometry')
        if dataset_sz is not None:self.files=self.files[:int(dataset_sz)]
        if any(not (self.path/name).is_file() for name in self.files):raise FileNotFoundError('Manifest references missing sample')
    def __len__(self):return len(self.files)
    def __getitem__(self,index):
        with np.load(self.path/self.files[index],allow_pickle=False) as stored:
            audio=stored['audio'];gt={key[3:]:stored[key] for key in stored.files if key.startswith('gt_')}
            n=int(round(self.config.duration*self.config.fs))
            frames=(n-self.config.segment_length)//self.config.segment_step+1
            if audio.dtype!=np.float32 or audio.shape!=(n,len(self.local_mics)) or not np.isfinite(audio).all():
                raise ValueError('Invalid saved audio dtype, shape, or finite values')
            expected={'doa':(frames,2,self.config.max_sources),'vad_sources':(frames,self.config.max_sources),
                      'noise_doa':(frames,2,self.config.directional_sources),
                      'noise_vad_sources':(frames,self.config.directional_sources),
                      'white_snr_db':(frames,),'directional_snr_db':(frames,)}
            for key,shape in expected.items():
                value=gt.get(key)
                if value is None or value.dtype!=np.float32 or value.shape!=shape or not np.isfinite(value).all():
                    raise ValueError(f'Invalid saved label {key}')
            if any(np.any((gt[key]<0)|(gt[key]>1)) for key in ('vad_sources','noise_vad_sources')):
                raise ValueError('Saved activity labels must be in [0,1]')
            if self.return_details:
                details={key[7:]:stored[key] for key in stored.files if key.startswith('detail_')}
                details['metadata']=json.loads(str(stored['metadata']))
                return audio,gt,details
        return audio,gt


def export_legacy(dataset,path,count=None):
    """FLOAT WAV + old trusted pickle-dictionary .npz for unchanged FixMicSigDataset.

    This export intentionally follows the existing misleading .npz naming: the
    sidecar is a Python pickle, not a NumPy archive. New SavedDataset files never
    use pickle. Do not load third-party legacy sidecars you do not trust.
    """
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()):raise FileExistsError(f'Output must be empty: {path}')
    count=len(dataset) if count is None else int(count)
    if not 0<=count<=len(dataset):raise ValueError('invalid count')
    for index in range(count):
        audio,gt,d=dataset.render(dataset.prepare(index),return_details=True)
        r=d['recipe'];g=d['geometry']
        scene=dict(fs=dataset.config.fs,sample_count=len(audio),DOA=d['sample_doa'],
            mic_vad_sources=d['sample_vad'],source_vad=r['source_vad'],room_sz=r['room_size'],T60=r['t60'],
            timestamps=g['timestamps'],traj_pts=g['source_positions'].transpose(0,2,1),
            mic_pos=g['mic_positions'],array_centers=g['array_centers'],array_rotations=g['rotations'],
            source_signal=d['direct_images'][:,0,:],dp_mic_signals_sources=d['direct_images'],
            noisy_each_spk=d['source_images'],additive_noise=d['white_noise']+d['directional_noise'],
            source_observation_version=2,source_signal_kind='direct_path_reference_mic',reference_mic=0,
            noise_doa=d['noise_sample_doa'],noise_mode=r['noise_mode'],seed=r['seed'],
            white_snr_db=r['white_snr_base'],directional_snr_db=r['directional_snr_base'])
        sf.write(path/f'{index:08d}.wav',audio,dataset.config.fs,subtype='FLOAT')
        with open(path/f'{index:08d}.npz','wb') as f:pickle.dump(scene,f,protocol=pickle.HIGHEST_PROTOCOL)
    return dict(format='legacy_float_wav_pickle',count=count,path=str(path))
