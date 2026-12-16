"""Read annotated LOCATA recordings in their moving array's local frame."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import soundfile as sf
import torch

from data_library import segment_labels


def recording_paths(settings):
    """Apply task, recording and count filters without opening any audio."""
    location = settings['root']
    if not location:
        raise ValueError('Supply paths.locata for the directory containing dev/ and eval/')
    root = Path(location).expanduser()
    array = settings['array']
    selected = set(settings['recordings'])
    limit = settings['max_recordings_per_task']
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('max_recordings_per_task must be null or a positive integer')
    result = []
    for split in settings['splits']:
        for task in settings['tasks']:
            folder = root / split / f'task{task}'
            files = sorted(folder.glob(f'*/{array}/audio_array_{array}.wav'))
            if selected:
                files = [p for p in files if p.parent.parent.name in selected]
            if not files:
                raise FileNotFoundError(f'No selected {array} recordings in {folder}')
            for wav in files[:limit]:
                recording = wav.parent.parent.name
                result.append((dict(id=f'{split}_task{task}_{recording}', split=split,
                                    task=int(task), recording=recording), wav))
    if not result:
        raise ValueError('No LOCATA splits/tasks selected')
    return result


def recordings(settings, sample_rate=None):
    """Keep the selected set intact and process the longest inputs first."""
    files = recording_paths(settings)
    files.sort(key=lambda item: _duration(item[1], settings, sample_rate), reverse=True)
    return files


def _sample_count(available, rate, settings):
    seconds = settings['max_seconds']
    return available if seconds is None else min(available, round(rate * seconds))


def _duration(wav, settings, sample_rate):
    info = sf.info(wav)
    rate = sample_rate or info.samplerate
    if settings['trim_initial_silence']:
        # The trim point depends on channel 0 after resampling.
        audio, start = _read_audio(wav, rate, trim=True, first_channel=True)
        count = len(audio) - start
    else:
        count = (info.frames * rate + info.samplerate - 1) // info.samplerate
    return _sample_count(count, rate, settings) / rate


def _read_audio(wav, sample_rate, trim, *, first_channel=False):
    audio, original_rate = sf.read(wav, dtype='float32', always_2d=True)
    if first_channel:
        audio = audio[:, :1]
    if original_rate != sample_rate:
        factor = np.gcd(original_rate, sample_rate)
        audio = resample_poly(audio, sample_rate//factor, original_rate//factor, axis=0).astype(np.float32)
    start = 0
    if trim:
        hits = np.flatnonzero(audio[:,0] > 0.15*audio[:,0].max())
        start = int(hits[0]) if len(hits) else 0
    return audio, start


def _coordinates(table):
    return table[['x', 'y', 'z']].to_numpy(dtype=np.float64)


def load_recording(wav, settings, sample_rate, segment_length, segment_step, microphone_count):
    array = settings['array']
    directory = wav.parent
    audio, start = _read_audio(wav, sample_rate, settings['trim_initial_silence'])
    if audio.shape[1] != microphone_count:
        raise ValueError(f'{wav} has {audio.shape[1]} channels, model expects {microphone_count}')
    count = _sample_count(len(audio) - start, sample_rate, settings)
    if count < segment_length:
        raise ValueError(f'{wav}: chosen interval must include a complete frame of {segment_length} samples')
    audio = audio[start:start+count]
    times = (np.arange(count)+start)/sample_rate
    timing = pd.read_csv(directory/'required_time.txt', sep='\t')
    stamps = (timing.hour*3600 + timing.minute*60 + timing.second).to_numpy(dtype=float)
    stamps = stamps - stamps[0]
    if (np.diff(stamps) < 0).any():
        raise ValueError(f'Nonmonotonic LOCATA clock at {directory}')
    annotation = pd.read_csv(directory/f'position_array_{array}.txt', sep='\t')
    pos = _coordinates(annotation)
    if len(pos) != len(stamps):
        raise ValueError(f'Array positions and timestamps differ at {directory}')
    axes = [f'rotation_{i}{j}' for i in range(1,4) for j in range(1,4)]
    rotation = annotation[axes].to_numpy().reshape(-1,3,3)
    source_files = sorted(directory.glob('position_source_*.txt'))
    if not source_files:
        raise FileNotFoundError(f'LOCATA ground-truth source positions missing at {directory}')
    directions, activities = [], []
    for file in source_files:
        name = file.stem.removeprefix('position_source_')
        src = _coordinates(pd.read_csv(file, sep='\t'))
        if len(src) != len(pos):
            raise ValueError(f'Position/time mismatch in {file}')
        local = np.einsum('ti,tij->tj',src-pos,rotation)
        x,y,z = (np.interp(times, stamps,local[:,axis]) for axis in range(3))
        directions.append(np.stack([np.arctan2(np.hypot(x,y),z),np.arctan2(y,x)],axis=1))
        vad = pd.read_csv(directory/f'VAD_{array}_{name}.txt',sep='\t')['VAD'].to_numpy(dtype=np.float32)
        rate = sf.info(directory/f'audio_source_{name}.wav').samplerate
        # LOCATA reference loader takes the previous VAD annotation at a boundary.
        indices = np.searchsorted(np.arange(len(vad))/rate, times, side='left')-1
        activities.append(vad[np.clip(indices,0,len(vad)-1)])
    doa,vad = segment_labels(np.stack(directions,axis=-1), np.stack(activities,axis=-1),
                             segment_length,segment_step,len(source_files))
    return torch.from_numpy(audio), dict(doa=torch.from_numpy(doa)[None],
                                         vad_sources=torch.from_numpy(vad)[None]), start/sample_rate


def predict_recording(predict, audio, sample_rate, segment_length, segment_step, window_seconds, device):
    """Tile by whole frame hops. Include tail GT frames once; pad the final input."""
    samples = len(audio)
    size = samples if window_seconds is None else round(window_seconds*sample_rate)
    if size < segment_length:
        raise ValueError('locata.window_seconds must include at least one model frame')
    frames_per_call = 1+(size-segment_length)//segment_step
    total = 1+(samples-segment_length)//segment_step
    directions, activities = [], []
    for frame in range(0,total,frames_per_call):
        begin = frame*segment_step
        window = audio[begin:begin+size]
        if len(window) < size:
            window = torch.nn.functional.pad(window,(0,0,0,size-len(window)))
        prediction = predict(window[None].to(device))
        valid = min(frames_per_call,total-frame)
        if prediction['doa'].shape[:2] != (1,frames_per_call):
            raise ValueError(f'LOCATA input {size} samples requires {frames_per_call} output frames, '
                             f'got {prediction["doa"].shape}')
        directions.append(prediction['doa'][:,:valid].detach().cpu())
        activities.append(prediction['activity'][:,:valid].detach().cpu())
        del prediction
    return dict(doa=torch.cat(directions,dim=1),activity=torch.cat(activities,dim=1))
