"""Bounded decoded-audio cache and optional lossless SSD cache of dry inputs.

Only validated, fully preprocessed mono dry audio in its original numeric dtype is cached. RIRs,
rendered scenes, random crops and labels are never cached here. Cache contents
therefore cannot change a scene's seed or stochastic acoustic simulation.
"""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings

import numpy as np
import scipy
import soundfile as sf


class AudioCache:
    def __init__(self, memory_mb=128, directory=None):
        self.capacity=int(float(memory_mb)*2**20)
        self.directory=None if directory is None else str(Path(directory).expanduser().resolve())
        self.entries=OrderedDict();self.bytes=0;self.disk_writes_disabled=False
        self.stats={'memory_hits':0,'disk_hits':0,'decoded_files':0,'invalid_cache_files':0,'write_errors':0}

    def __getstate__(self):
        # Spawned workers must not inherit/pickle an already warmed PCM cache.
        return dict(capacity=self.capacity,directory=self.directory,entries=OrderedDict(),bytes=0,disk_writes_disabled=False,
                    stats={'memory_hits':0,'disk_hits':0,'decoded_files':0,'invalid_cache_files':0,'write_errors':0})

    @staticmethod
    def fingerprint(path, fs):
        path=Path(path).expanduser().resolve();stat=path.stat()
        fields=(str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,int(fs),
                'mono-native-dtype-resample-globalDC-v1',np.__version__,scipy.__version__,sf.__version__,sf.__libsndfile_version__)
        return hashlib.sha256(json.dumps(fields,separators=(',',':')).encode()).hexdigest()

    @staticmethod
    def valid(array):
        return (array.ndim==1 and len(array)>0 and array.dtype in (np.dtype(np.float32),np.dtype(np.float64)) and
                bool(np.isfinite(array).all()) and float(np.max(np.abs(array)))<=float(np.finfo(np.float32).max) and
                float(np.mean(array.astype(np.float64)**2))>=1e-12)

    def get(self,path,fs,decode):
        key=self.fingerprint(path,fs)
        if key in self.entries:
            self.stats['memory_hits']+=1
            self.entries.move_to_end(key)
            return self.entries[key]
        cached=None;destination=None
        if self.directory is not None:
            destination=Path(self.directory)/key[:2]/(key+'.npy')
            if destination.is_file():
                try:
                    candidate=np.load(destination,mmap_mode='r',allow_pickle=False)
                    if not self.valid(candidate):raise ValueError('invalid cached PCM')
                    cached=candidate;self.stats['disk_hits']+=1
                except (OSError,ValueError,EOFError):
                    self.stats['invalid_cache_files']+=1
        if cached is None:
            # decode performs full source-file checks, channel downmix, resample,
            # global DC removal and silence rejection exactly as the reference.
            cached=decode(path,fs);self.stats['decoded_files']+=1
            if destination is not None and not self.disk_writes_disabled:
                temp=None
                try:
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    fd,temp=tempfile.mkstemp(prefix='.pcm-',suffix='.npy',dir=destination.parent)
                    with os.fdopen(fd,'wb') as stream:np.save(stream,cached,allow_pickle=False)
                    os.replace(temp,destination)
                    # Atomic replacement prevents readers observing partial PCM.
                    cached=np.load(destination,mmap_mode='r',allow_pickle=False)
                except OSError as exc:
                    # A full/read-only cache disk is not invalid source audio.
                    self.stats['write_errors']+=1;self.disk_writes_disabled=True
                    warnings.warn(f'Audio cache writes disabled: {exc}. Valid audio decoding continues.',RuntimeWarning)
                finally:
                    if temp is not None and os.path.exists(temp):os.unlink(temp)
        cached.setflags(write=False)
        if cached.nbytes<=self.capacity:
            while self.entries and self.bytes+cached.nbytes>self.capacity:
                _,old=self.entries.popitem(last=False);self.bytes-=old.nbytes
            self.entries[key]=cached;self.bytes+=cached.nbytes
        return cached


def crop_pieces(pieces,offset,length):
    """Copy only the chosen crop; bitwise equivalent to concatenate()[slice]."""
    output=np.empty(length,dtype=np.result_type(*(piece.dtype for piece in pieces)))
    cursor=0;written=0
    for piece in pieces:
        left=max(offset-cursor,0);right=min(offset+length-cursor,len(piece))
        if right>left:
            count=right-left;output[written:written+count]=piece[left:right];written+=count
        cursor+=len(piece)
        if written==length:break
    if written!=length:raise ValueError('Crop extends beyond available audio')
    return output


class InputCacheWarmError(RuntimeError):
    """Input warming failed; ``report`` contains completed work and errors."""
    def __init__(self,message,report):
        super().__init__(message)
        self.report=report


def _available_memory_bytes():
    """Linux reclaimable memory estimate; fail instead of guessing headroom."""
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('Linux /proc/meminfo MemAvailable is required for input warming')


def warm_input_cache(datasets,max_gib=32,reserve_gib=12,workers=2,progress=None):
    """Opt in to reading required original files into the OS page cache.

    Accept a MovingDataset or iterable of datasets. Only the union of their
    existing speech/noise catalogs is read, in (device,inode,path) order. Files
    are read as binary bytes into one reusable 1 MiB buffer per thread; there is
    no audio decoding, signal/RIR cache, SSD copy, RNG use or source-file write.

    Before opening any input, total unique-inode bytes must fit both max_gib and
    Linux MemAvailable minus reserve_gib. This is a preflight check, not memory
    locking or a guarantee that the OS retains pages. Other processes may use
    memory or evict pages afterwards. Inode order is not a physical-block map.

    At most ``workers`` reads are submitted/in flight. ``progress``, if provided,
    receives a JSON-compatible status at start, every five seconds, and finish.
    It executes in the caller thread. Return stats include separate inventory,
    reading and total startup times. On failure InputCacheWarmError.report keeps
    partial byte/file counts and explicit errors; no partial success is hidden.
    This helper is never invoked automatically by datasets or loaders.
    """
    import math
    from numbers import Integral
    import stat
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED

    if isinstance(workers,bool) or not isinstance(workers,Integral) or workers<1:
        raise ValueError('workers must be a positive integer')
    if (isinstance(max_gib,bool) or not math.isfinite(max_gib) or max_gib<=0 or
            isinstance(reserve_gib,bool) or not math.isfinite(reserve_gib) or reserve_gib<0):
        raise ValueError('max_gib must be finite/positive and reserve_gib finite/nonnegative')
    if progress is not None and not callable(progress):raise TypeError('progress must be callable or None')
    started=time.perf_counter();max_bytes=int(max_gib*2**30);reserve_bytes=int(reserve_gib*2**30)
    items=[datasets] if hasattr(datasets,'speech') or hasattr(datasets,'noise') else list(datasets)
    paths=set()
    for dataset in items:
        if not hasattr(dataset,'speech') or not hasattr(dataset,'noise'):
            raise TypeError('warm_input_cache expects MovingDataset instances with speech/noise catalogs')
        for catalog in (dataset.speech,dataset.noise):
            if catalog is not None:paths.update(os.path.abspath(os.path.expanduser(os.fspath(p))) for p in catalog.files)
    report=dict(status='inventory',datasets=len(items),selected_paths=len(paths),files_total=len(paths),inventory_files_scanned=0,
        total_bytes=0,bytes_read=0,files_completed=0,files_cancelled=0,errors=[],workers=int(workers),
        buffer_bytes_per_worker=2**20,max_gib=float(max_gib),reserve_gib=float(reserve_gib),
        max_bytes=max_bytes,reserve_bytes=reserve_bytes,ordering='device,inode,path',
        inventory_seconds=None,read_seconds=0.,elapsed_seconds=0.,
        cache_kind='original-input OS page cache',pages_locked=False,retention_guaranteed=False,
        note='Logical bytes read/discarded; does not measure physical disk traffic. Source files and RNG states are unchanged.')

    def emit():
        report['elapsed_seconds']=time.perf_counter()-started
        if progress is not None:
            progress({key:report[key] for key in ('status','files_total','files_completed','files_cancelled',
                       'inventory_files_scanned','total_bytes','bytes_read','elapsed_seconds')} | {'errors':len(report['errors'])})

    def fail(message):
        report['status']='failed';emit()
        raise InputCacheWarmError(message,report)

    unique={};last_inventory_progress=time.perf_counter();emit()
    for path in sorted(paths):
        try:
            info=os.stat(path)
            if not stat.S_ISREG(info.st_mode):raise OSError('Input is not a regular file')
            key=(info.st_dev,info.st_ino)
            if key not in unique:
                unique[key]=dict(path=path,device=info.st_dev,inode=info.st_ino,size=info.st_size,
                    mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
        except OSError as error:
            report['errors'].append(dict(path=path,stage='stat',error=str(error)))
        report['inventory_files_scanned']+=1
        if time.perf_counter()-last_inventory_progress>=5:
            emit();last_inventory_progress=time.perf_counter()
    entries=sorted(unique.values(),key=lambda item:(item['device'],item['inode'],item['path']))
    report.update(files_total=len(entries),total_bytes=sum(item['size'] for item in entries),
        hardlink_aliases_removed=len(paths)-len(entries)-len(report['errors']),
        inventory_seconds=time.perf_counter()-started,
        inventory_sha256=hashlib.sha256(json.dumps(entries,separators=(',',':')).encode()).hexdigest())
    if report['errors']:fail('Cannot inventory every required input; no input file was opened')
    try:available=_available_memory_bytes()
    except (OSError,ValueError,RuntimeError) as error:
        report['errors'].append(dict(stage='memory_preflight',error=str(error)))
        fail('Cannot verify MemAvailable; no input file was opened')
    report.update(mem_available_before_bytes=available,
                  admissible_input_bytes=max(0,min(max_bytes,available-reserve_bytes)))
    if report['total_bytes']>max_bytes or report['total_bytes']>available-reserve_bytes:
        message=(f"Input working set {report['total_bytes']/2**30:.3f} GiB exceeds warming budget: "
                 f"max_gib={max_gib:g}, MemAvailable={available/2**30:.3f} GiB, reserve_gib={reserve_gib:g}. "
                 'No input file was opened; choose a smaller dataset set or explicit budget.')
        report['errors'].append(dict(stage='memory_preflight',error=message));fail(message)

    lock=threading.Lock();local=threading.local();stop=threading.Event();read_started=time.perf_counter()
    report['status']='reading';emit()

    def unchanged(info,entry):
        return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)==(
            entry['device'],entry['inode'],entry['size'],entry['mtime_ns'],entry['ctime_ns'])

    def read_one(entry):
        count=0
        if stop.is_set():return dict(status='cancelled',path=entry['path'])
        if not hasattr(local,'buffer'):local.buffer=bytearray(report['buffer_bytes_per_worker'])
        try:
            with open(entry['path'],'rb',buffering=0) as stream:
                if not unchanged(os.fstat(stream.fileno()),entry):raise OSError('Input changed after inventory')
                while not stop.is_set():
                    size=stream.readinto(local.buffer)
                    if not size:break
                    count+=size
                    with lock:report['bytes_read']+=size
                if stop.is_set():return dict(status='cancelled',path=entry['path'])
                if count!=entry['size'] or not unchanged(os.fstat(stream.fileno()),entry):
                    raise OSError('Input size/metadata changed while reading')
            return dict(status='complete',path=entry['path'])
        except (OSError,ValueError) as error:
            stop.set()
            return dict(status='failed',path=entry['path'],stage='read',bytes_read=count,error=str(error))

    next_entry=iter(entries);pending={};last_progress=time.perf_counter()
    with ThreadPoolExecutor(max_workers=int(workers),thread_name_prefix='moving-rir-input-warm') as pool:
        def fill():
            while len(pending)<workers and not stop.is_set():
                entry=next(next_entry,None)
                if entry is None:break
                pending[pool.submit(read_one,entry)]=entry
        fill()
        while pending:
            done,_=wait(pending,timeout=max(.01,5.-(time.perf_counter()-last_progress)),return_when=FIRST_COMPLETED)
            for future in done:
                entry=pending.pop(future)
                try:result=future.result()
                except Exception as error:
                    stop.set();result=dict(status='failed',path=entry['path'],stage='read',error=repr(error))
                if result['status']=='complete':report['files_completed']+=1
                elif result['status']=='cancelled':report['files_cancelled']+=1
                else:report['errors'].append(result)
            if time.perf_counter()-last_progress>=5:
                emit();last_progress=time.perf_counter()
            fill()
    report['read_seconds']=time.perf_counter()-read_started
    report['read_mib_per_second']=report['bytes_read']/2**20/max(report['read_seconds'],1e-12)
    report['files_not_completed']=report['files_total']-report['files_completed']
    try:report['mem_available_after_bytes']=_available_memory_bytes()
    except (OSError,ValueError,RuntimeError):report['mem_available_after_bytes']=None
    if report['errors']:fail('Input cache warming failed; see exception.report for read errors and partial progress')
    report['status']='complete';emit()
    return report
