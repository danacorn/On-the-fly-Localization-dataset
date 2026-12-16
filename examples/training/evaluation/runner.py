"""Calibrate simulated and real activity thresholds on their respective development sets."""
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from ..engine import progress, release_cuda_cache
from .locata import load_recording, predict_recording, recording_paths, recordings
from .metrics import ThresholdSweep, as_array, make_validation_sweep, targets
from .visualization import save_visualizations


def _simulation_stream(predict, loader, limit, device):
    if loader is None:
        raise ValueError('Simulated evaluation requires a test DataLoader')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('simulated.limit must be null or a positive integer')
    seen = 0
    batches = iter(loader)
    for audio, labels in batches:
        count = len(audio) if limit is None else min(len(audio),limit-seen)
        prediction = predict(audio[:count].to(device))
        doa, activity = targets(labels)
        pred = as_array(prediction['doa'])
        prob = as_array(prediction['activity'])
        if len(pred) != count or len(prob) != count:
            raise ValueError('Prediction batch dimension does not match waveform batch')
        for i in range(count):
            meta = dict(id=f'scene_{seen:07d}')
            for field in ('num_sources','noise_mode','t60_s','white_snr_db','directional_snr_db'):
                if field in labels:
                    val = float(as_array(labels[field][i]).mean())
                    if np.isfinite(val):
                        meta[field] = int(val) if field in ('num_sources','noise_mode') else val
            yield meta, pred[i], prob[i], doa[i], activity[i], 0.
            seen += 1
        if limit is not None and seen >= limit:
            # A limited test can otherwise leave the lazy loader suspended into LOCATA.
            if hasattr(batches, 'close'):
                batches.close()
            break


def _locata_stream(predict, files, cfg, sample_rate, length, step, mics, device, desc):
    for meta, wav in progress(files, desc, unit='recording'):
        audio, labels, start = load_recording(wav,cfg,sample_rate,length,step,mics)
        prediction = predict_recording(predict,audio,sample_rate,length,step,cfg['window_seconds'],device)
        gt, occupancy = targets(labels)
        meta = dict(meta, num_sources=int(gt.shape[2]))
        yield (meta, as_array(prediction['doa'][0]), as_array(prediction['activity'][0]),
               gt[0], occupancy[0], start)


def locata_dev_settings(settings):
    # A requested eval recording name may not exist in the development split.
    return dict(settings, splits=['dev'], recordings=[], max_recordings_per_task=None)


def calibration_spec(settings):
    return dict(settings['validation'], objective='max_f1')


def calibrate_stream(stream, spec):
    sweep = ThresholdSweep(**spec)
    for _, p, pv, g, gv, _ in stream:
        sweep.update(p[None], pv[None], g[None], gv[None])
    return sweep.result()


def calibrate_locata_dev(predict, config, *, device, sample_rate, segment_length,
                         segment_step, microphone_count, desc='LOCATA dev'):
    settings = locata_dev_settings(config['locata'])
    files = recordings(settings, sample_rate)
    stream = _locata_stream(predict, files, settings, sample_rate, segment_length,
                            segment_step, microphone_count, device, desc)
    selection = calibrate_stream(stream, calibration_spec(config))
    release_cuda_cache(device)
    return selection, [meta['id'] for meta, _ in files]


def _save_json(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def _check_visualization(options):
    for key in ('save_predictions','frame_stride','fps','dpi','point_size'):
        lower = 0 if key == 'save_predictions' else 1
        if type(options[key]) != int or options[key] < lower:
            raise ValueError(f'visualization.{key} must be an integer >= {lower}')
    for key in ('azimuth_limits','colatitude_limits'):
        limits = np.asarray(options[key])
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[1]<=limits[0]:
            raise ValueError(f'visualization.{key} must be [low,high] in degrees')


def check_config(config, *, check_locata_files=False, check_locata_dev=False):
    """Validate settings before training; optionally check annotation resources too."""
    sections = {
        'validation': {'thresholds','gt_threshold','angle_gate_deg','objective'},
        'test': {'threshold','gt_threshold','angle_gate_deg'},
        'simulated': {'limit'},
        'locata': {'root','array','splits','tasks','recordings','max_recordings_per_task',
                   'trim_initial_silence','max_seconds','window_seconds'},
        'visualization': {'save_predictions','plots','gif','frame_stride','fps','dpi','point_size',
                          'show_inactive','azimuth_limits','colatitude_limits'},
    }
    if set(config) != set(sections) | {'datasets'}:
        raise ValueError(f'Evaluation sections must be {sorted(set(sections) | {"datasets"})}')
    for section, required in sections.items():
        optional = {'best_validation_preview'} if section == 'visualization' else set()
        actual = set(config[section])
        if required-actual or actual-required-optional:
            raise ValueError(f'evaluation.{section}: missing {sorted(required-actual)}, '
                             f'unknown {sorted(actual-required-optional)}')
    names = config['datasets']
    if not isinstance(names,list) or not names or len(names) != len(set(names)) or set(names)-{'simulated','locata'}:
        raise ValueError('evaluation.datasets must select simulated, locata, or both once each')
    make_validation_sweep(config)
    test = config['test']
    operating_point = 0.5 if test['threshold'] is None else test['threshold']
    ThresholdSweep([operating_point], test['gt_threshold'], test['angle_gate_deg'])
    viz = config['visualization']
    _check_visualization(viz)
    if viz.get('best_validation_preview') and not viz['save_predictions']:
        raise ValueError('best_validation_preview requires visualization.save_predictions >= 1')
    for key in ('plots','gif','show_inactive','best_validation_preview'):
        if key in viz and type(viz[key]) is not bool:
            raise ValueError(f'visualization.{key} must be boolean')
    loc = config['locata']
    for key, options in [('tasks',set(range(1,7))), ('splits',{'dev','eval'})]:
        values = loc[key]
        if not isinstance(values,list) or not values or len(set(values))!=len(values) or set(values)-options:
            raise ValueError(f'locata.{key} must be a list of unique values from {sorted(options)}')
    if not isinstance(loc['recordings'],list) or not all(isinstance(x,str) and x for x in loc['recordings']):
        raise ValueError('locata.recordings must be a list of recording names; [] selects all')
    if not isinstance(loc['array'],str) or not loc['array'] or Path(loc['array']).name != loc['array']:
        raise ValueError('locata.array must be an array directory name')
    if type(loc['trim_initial_silence']) is not bool:
        raise ValueError('locata.trim_initial_silence must be boolean')
    for value in (config['simulated']['limit'], loc['max_recordings_per_task']):
        if value is not None and (type(value) != int or value < 1):
            raise ValueError('Sample and recording limits must be null or positive integers')
    for key in ('window_seconds','max_seconds'):
        val = loc[key]
        if val is not None and (type(val) not in (int,float) or not np.isfinite(val) or val <= 0):
            raise ValueError(f'locata.{key} must be null or positive seconds')
    check_target = check_locata_files and 'locata' in names
    if check_target or check_locata_dev:
        checked = {wav for _, wav in recording_paths(loc)} if check_target else set()
        if check_locata_dev or test['threshold'] is None:
            checked.update(wav for _, wav in recording_paths(locata_dev_settings(loc)))
        for wav in checked:
            folder = wav.parent
            source_list = sorted(folder.glob('position_source_*.txt'))
            if not source_list:
                raise FileNotFoundError(f'No annotated sources in {folder}')
            required = [folder/'required_time.txt',folder/f'position_array_{loc["array"]}.txt']
            for source in source_list:
                tag = source.stem.removeprefix('position_source_')
                required += [folder/f'VAD_{loc["array"]}_{tag}.txt',folder/f'audio_source_{tag}.wav']
            for file in required:
                if not file.is_file():
                    raise FileNotFoundError(f'Missing LOCATA annotation: {file}')


@torch.inference_mode()
def evaluate(predict, simulated_loader, config, output_dir, *, device, sample_rate,
             segment_length, segment_step, microphone_count, selected_threshold=None,
             best_checkpoint=False, simulated_validation_loader=None):
    """Write test metrics and a bounded set of predictions for the visualization notebook.

    predict receives waveform [B,N,M] and returns {'doa':[B,T,S,2], 'activity':[B,T,S]}.
    Caller sets model.eval() and chooses its microbatch size. Validation selects the
    operating point before test inference. Outputs commit as a unit in output_dir.
    """
    check_config(config)
    fixed = config['test']['threshold']
    metric_args = dict(gt_threshold=config['test']['gt_threshold'], angle_gate_deg=config['test']['angle_gate_deg'])
    spec = calibration_spec(config)
    names = config['datasets']
    options = config['visualization']
    files = recordings(config['locata'], sample_rate) if 'locata' in names else []
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True,exist_ok=True)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f'Evaluation output already exists: {output_dir}; choose a new output directory')
    reports = {}
    with tempfile.TemporaryDirectory(prefix='.evaluation-',dir=output_dir.parent) as temporary:
        stage = Path(temporary)/'result'
        stage.mkdir()
        for name in names:
            directory = stage/name
            directory.mkdir()
            calibration = None
            if fixed is not None:
                threshold, source = fixed, 'fixed_test_config'
            elif name == 'simulated' and selected_threshold is not None:
                threshold, source = selected_threshold, 'simulated_val_max_f1'
                calibration = dict(spec, split='val', method='checkpoint')
            else:
                if name == 'simulated':
                    if simulated_validation_loader is None:
                        raise ValueError('Simulated evaluation needs a max-F1 threshold or a simulated validation loader')
                    stream = _simulation_stream(predict, simulated_validation_loader, None, device)
                    source, split = 'simulated_val_max_f1', 'val'
                    selection = calibrate_stream(stream, spec)
                    release_cuda_cache(device)
                else:
                    selection, dev_ids = calibrate_locata_dev(
                        predict, config, device=device, sample_rate=sample_rate,
                        segment_length=segment_length, segment_step=segment_step,
                        microphone_count=microphone_count)
                    source, split = 'locata_dev_max_f1', 'dev'
                threshold = selection['threshold']
                calibration = dict(spec, split=split, method='sweep', scores=selection)
                if name == 'locata':
                    calibration['recordings'] = dev_ids
            metric_args['thresholds'] = [threshold]
            stream = (_simulation_stream(predict,simulated_loader,config['simulated']['limit'],device)
                      if name=='simulated' else
                      _locata_stream(predict,files,config['locata'],sample_rate,segment_length,
                                     segment_step,microphone_count,device,'LOCATA test'))
            totals = ThresholdSweep(**metric_args)
            rows = []
            for idx,(meta,p,pv,g,gv,start) in enumerate(stream):
                scene = ThresholdSweep(**metric_args)
                scene.update(p[None],pv[None],g[None],gv[None])
                totals.sums += scene.sums
                totals.scenes += scene.scenes
                totals.frames += scene.frames
                rows.append(dict(**meta,frames=scene.frames,**scene.result()['metrics']))
                if idx >= options['save_predictions']:
                    continue
                folder = directory/'predictions'
                folder.mkdir(exist_ok=True)
                path = folder/meta['id']
                center = (segment_length-1)/2
                record = dict(pred_doa=p,pred_activity=pv,gt_doa=g,gt_activity=gv,
                              time_s=start+(np.arange(scene.frames)*segment_step+center)/sample_rate,
                              threshold=float(threshold),gt_threshold=float(metric_args['gt_threshold']))
                np.savez_compressed(path.with_suffix('.npz'),**record)
                if options['plots'] or (options['gif'] and best_checkpoint):
                    save_visualizations(record,options,path,best_checkpoint)
            release_cuda_cache(device)
            summary = totals.result()
            summary['threshold_source'] = source
            summary['calibration'] = calibration
            summary['gif_eligible_best_checkpoint'] = bool(best_checkpoint)
            _save_json(directory/'metrics.json',summary)
            keys = dict.fromkeys(key for row in rows for key in row)
            with (directory/'per_recording.csv').open('w',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
            reports[name] = summary
        _save_json(stage/'summary.json',reports)
        # Same-filesystem rename prevents partial evaluation directories after failure.
        os.replace(stage,output_dir)
    return reports
