"""Compose one run, train with microbatches, and evaluate the selected checkpoint."""
import argparse
from contextlib import ExitStack, closing, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from importlib import import_module
import json
import math
import os
from pathlib import Path
import random
import tempfile


from .configuration import ROOT, apply_plan_options, load_run, load_data_plan


def configure(t):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import numpy as np
    import torch
    torch.set_num_threads(t['cpu_threads'])
    random.seed(t['seed'])
    np.random.seed(t['seed'])
    torch.manual_seed(t['seed'])
    torch.backends.cudnn.deterministic = t['deterministic']
    torch.backends.cudnn.benchmark = not t['deterministic']
    torch.backends.cuda.matmul.allow_tf32 = t['allow_tf32']
    torch.backends.cudnn.allow_tf32 = t['allow_tf32']
    device = t['device']
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    if device.type != 'cuda' and t['precision'] == 'fp16':
        raise ValueError('fp16 training requires CUDA')
    return device


def factory(section, context):
    module, name = section['factory'].split(':', 1)
    if module.startswith(('models.', 'losses.')):
        module = f'{__package__}.{module}'
    return getattr(import_module(module), name)(context=context, **section['kwargs'])


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def save_history(path, records):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open('w', encoding='utf-8') as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def save_weights(path, payload):
    import torch
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(payload, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def model_context(plan, split):
    data = plan.config(split)
    return {'fs': data.fs, 'segment_length': data.segment_length, 'segment_step': data.segment_step,
            'microphone_count': len(plan.mic_positions), 'mic_positions': plan.mic_positions.tolist(),
            'max_sources': data.max_sources}


def fit(cfg, model, ctx, plan, device, root, wb, *, signature, resume):
    import torch
    from .engine import predictor, release_cuda_cache, train_epoch, validate
    from .evaluation import make_validation_sweep
    from .evaluation.runner import calibrate_locata_dev, calibration_spec
    from .training_controls import ModelEMA, epoch_rates, random_state, restore_random_state

    t = cfg['training']
    rates = epoch_rates(t)
    criterion = factory(cfg['loss'], dict(ctx, model_kwargs=cfg['model']['kwargs'])).to(device)
    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(params, lr=t['learning_rate'], weight_decay=t['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=t['precision']=='fp16')
    ema = ModelEMA(model, t['ema_decay']) if t['ema_decay'] is not None else None
    if ema is not None:
        optimizer.register_step_post_hook(ema.update)
        if t['compile_mode']:
            ema.model.compile(mode=t['compile_mode'])
    start_epoch, best, history = 0, None, []
    if resume:
        state = torch.load(root/'state.pt', map_location='cpu', weights_only=True)
        if state['format'] == 1:
            # Earlier checkpoints always ran eagerly and omitted compile_mode.
            state['signature']['training'].setdefault('compile_mode', None)
        if state['format'] != 1 or state['signature'] != signature:
            raise ValueError('Resume requires the original model, data, evaluation and training settings')
        start_epoch, best, history = state['latest']['epoch'], state['best'], state['history']
        model.load_state_dict(state['model'])
        criterion.load_state_dict(state['criterion'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        if ema is not None:
            ema.model.load_state_dict(state['latest']['model'])
        restore_random_state(state['random_state'], device)
        # Recover derived artifacts if the previous process stopped immediately
        # after the atomic state write.
        save_weights(root/'latest.pt', state['latest'])
        save_weights(root/'best.pt', best)
        save_history(root/'history.jsonl', history)
        del state
    if start_epoch == t['epochs']:
        return
    with plan.loader('train', shuffle_seed=t['shuffle_seed']) as train, plan.loader('val') as val:
        for epoch in range(start_epoch, t['epochs']):
            train.set_epoch(epoch)
            for group in optimizer.param_groups:
                group['lr'] = rates[epoch]
            label = f"Epoch {epoch + 1}/{t['epochs']}"
            training = train_epoch(model, criterion, train, optimizer, scaler, t, device, desc=f'{label} train')
            release_cuda_cache(device)
            training['learning_rate'] = rates[epoch]
            selected_model = ema.evaluation_model(model) if ema is not None else model
            settings = cfg['evaluation']
            validation = validate(selected_model, criterion, val, t, device, make_validation_sweep(settings),
                                  desc=f'{label} validation')
            release_cuda_cache(device)
            selection = validation
            record = dict(epoch=epoch+1, train=training, validation=validation,
                          validation_source=t['validation_source'])
            if t['validation_source'] == 'locata_dev':
                selection, dev_ids = calibrate_locata_dev(
                    predictor(selected_model, t, device), settings, device=device, desc=f'{label} LOCATA dev',
                    sample_rate=ctx['fs'], segment_length=ctx['segment_length'],
                    segment_step=ctx['segment_step'], microphone_count=ctx['microphone_count'])
                record['locata_dev'] = dict(selection, recordings=dev_ids)
            score = selection['score']
            if score is None or not math.isfinite(score):
                raise ValueError('No finite validation selection score; check active ground truth and objective')
            improved = best is None or score < best['score']
            sim_threshold = max(validation['sweep'], key=lambda point: point['F1'])['threshold']
            validation['max_f1_threshold'] = sim_threshold
            record['best'] = improved
            weights = selected_model.state_dict()
            for name, tensor in weights.items():
                if isinstance(tensor, torch.Tensor):
                    weights[name] = tensor.detach().to('cpu', copy=True)
            payload = dict(epoch=epoch+1, model=weights, model_config=cfg['model'], context=ctx,
                           threshold=selection['threshold'], score=score, is_best=improved,
                           validation_source=t['validation_source'], weights='ema' if ema is not None else 'raw',
                           simulated_f1_threshold=sim_threshold,
                           simulated_calibration=calibration_spec(settings))
            if t['validation_source'] == 'locata_dev':
                payload['locata_calibration'] = dict(calibration_spec(settings), split='dev',
                                                     window_seconds=settings['locata']['window_seconds'],
                                                     recordings=dev_ids)
            if improved:
                best = payload
            # Store built-in numeric types for the weights-only state loader.
            history.append(json.loads(json.dumps(record, allow_nan=False)))
            save_weights(root/'state.pt', dict(format=1, signature=signature, model=model.state_dict(),
                         criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                         scaler=scaler.state_dict(), random_state=random_state(device),
                         latest=payload, best=best, history=history))
            if improved:
                save_weights(root/'best.pt', best)
            save_weights(root/'latest.pt', payload)
            save_history(root/'history.jsonl', history)
            print(f"Epoch {epoch+1}: loss={training['loss']:.5f}, lr={rates[epoch]:.6g}, "
                  f"{t['validation_source']}={score:.4f}, threshold={selection['threshold']:.3f}, "
                  f"updates={training['optimizer_steps']}", flush=True)
            if wb is not None:
                sweep_rows = validation['sweep']
                import wandb
                sweep_table = wandb.Table(columns=list(sweep_rows[0]),
                                          data=[list(row.values()) for row in sweep_rows])
                wb.log({'epoch':epoch+1, 'validation/sweep_table':sweep_table,
                        **{'validation/'+k:v for k,v in validation['metrics'].items() if v is not None}, **{'train/'+k:v for k,v in training.items()},
                        'validation/score':validation['score'],'validation/threshold':validation['threshold'],
                        'validation/loss':validation['loss'],
                        'selection/score':score, 'selection/threshold':selection['threshold'],
                        **{f"validation/sweep/{row['threshold']}":row['score'] for row in validation['sweep']}})


def run(cfg, plan, *, resume=False, init_checkpoint=None):
    import torch
    from .engine import predictor, progress, release_cuda_cache
    from .evaluation import check_config, evaluate
    cfg = apply_plan_options(cfg, plan)
    t = cfg['training']
    device = configure(t)
    mode = cfg['mode']
    testing_only = mode == 'test'
    if (testing_only and (resume or init_checkpoint is not None)) or (resume and init_checkpoint is not None):
        raise ValueError('--resume and --init-checkpoint are mutually exclusive training options')
    root = Path(cfg['output_root']) / cfg['name']
    if cfg['checkpoint'] and not testing_only:
        raise ValueError('checkpoint selects an existing run for test mode; use null when training')
    checkpoint = Path(cfg['checkpoint']) if cfg['checkpoint'] else root/'best.pt'
    if testing_only and not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    if resume and not (root/'state.pt').is_file():
        raise FileNotFoundError(f'No epoch state to resume in {root}')
    # A run owns its output directory. Re-testing writes a new evaluation record.
    dest = root/('test-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')) if testing_only else root
    split = 'test' if testing_only and 'simulated' in cfg['evaluation']['datasets'] else 'train'
    # LOCATA-only testing can restore the model and its geometry without a simulated split.
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True) if testing_only else None
    ctx = payload['context'] if testing_only else model_context(plan, split)
    model_spec = payload['model_config'] if testing_only else cfg['model']
    if testing_only and split == 'test':
        planned = model_context(plan, split)
        if any(planned[k] != ctx[k] for k in ('fs','segment_length','segment_step','mic_positions')):
            raise ValueError('Evaluation geometry or label clock differs from the checkpoint')
    check_config(cfg['evaluation'], check_locata_files=mode != 'train',
                 check_locata_dev=not testing_only and t['validation_source'] == 'locata_dev')
    if not isinstance(ctx['max_sources'], int) or ctx['max_sources'] < 1:
        raise ValueError('Data source capacity must be a positive integer')
    if not testing_only:
        for split_name in ('val','test') if mode=='train_test' and 'simulated' in cfg['evaluation']['datasets'] else ('val',):
            other = model_context(plan, split_name)
            if any(ctx[k] != other[k] for k in ('fs','segment_length','segment_step','mic_positions')) or other['max_sources'] > ctx['max_sources']:
                raise ValueError(f'{split_name} must use the model geometry, label clock and supported number of sources')
    from .training_controls import initialize_xavier
    fixed_init = not testing_only and t['initialization_seed'] is not None
    with torch.random.fork_rng(devices=[]) if fixed_init else nullcontext():
        if fixed_init:
            # The factory constructs a CPU model. Keep the CUDA training RNG
            # and the CPU RNG outside the initialization scope unchanged.
            torch.random.default_generator.manual_seed(t['initialization_seed'])
        model = factory(model_spec, ctx)
        if not testing_only and t['initialization'] == 'xavier':
            with torch.no_grad():
                initialize_xavier(model)
    model = model.to(device)
    if testing_only:
        model.load_state_dict(payload['model'])
    if init_checkpoint is not None:
        initial = torch.load(init_checkpoint, map_location='cpu', weights_only=True)
        if initial['model_config'] != model_spec or initial['context'] != ctx:
            raise ValueError('Initial checkpoint requires the same model configuration, geometry and label clock')
        model.load_state_dict(initial['model'])
    if t['compile_mode']:
        # In-place torch.compile keeps checkpoint keys compatible with eager models.
        model.compile(mode=t['compile_mode'])
    dest.mkdir(parents=True, exist_ok=resume)
    snapshot = dict(cfg, effective_model=model_spec, model_context=ctx, effective_device=str(device))
    if init_checkpoint is not None:
        snapshot['initial_checkpoint'] = str(Path(init_checkpoint).resolve())
    used = set()
    if not testing_only:
        used.update(('train','val'))
    if mode != 'train' and 'simulated' in cfg['evaluation']['datasets']:
        used.add('test')
    # A separate test run can supply a different validation corpus, even at the same path.
    recalculate_sim = (testing_only and 'simulated' in cfg['evaluation']['datasets']
                       and cfg['evaluation']['test']['threshold'] is None)
    if recalculate_sim:
        other = model_context(plan, 'val')
        if any(ctx[k] != other[k] for k in ('fs','segment_length','segment_step','mic_positions')) or other['max_sources'] > ctx['max_sources']:
            raise ValueError('Simulated calibration data are incompatible with the checkpoint')
        used.add('val')
    snapshot['effective_splits'] = {part: {'dataset':plan.config(part).as_dict(),
                                          'loader':plan.loader_settings(part)} for part in sorted(used)}
    with ExitStack() as stack:
        if not testing_only:
            from filelock import FileLock, Timeout
            try:
                stack.enter_context(FileLock(root/'.training.lock', timeout=0))
            except Timeout as exc:
                raise RuntimeError(f'Another process is training in {root}') from exc
        if not resume:
            save_json(dest/'resolved.json', snapshot)
        wb = None
        log_config = cfg['logging']
        if log_config['mode'] != 'disabled':
            import wandb
            wb = wandb.init(project=log_config['project'], entity=log_config['entity'], mode=log_config['mode'],
                            config=snapshot, name=cfg['name'], dir=str(dest))
            stack.callback(wb.finish)
        if not testing_only:
            signature = {k: snapshot[k] for k in ('training', 'loss', 'evaluation', 'effective_model',
                                                 'model_context', 'effective_device')}
            signature['data'] = {split: snapshot['effective_splits'][split] for split in ('train','val')}
            fit(cfg, model, ctx, plan, device, root, wb,
                signature=json.loads(json.dumps(signature)), resume=resume)
            release_cuda_cache(device)  # Optimizer and optional EMA weights are now out of scope.
            preview = cfg['evaluation']['visualization'].get('best_validation_preview', False)
            if mode == 'train' and not preview:
                return dest
            checkpoint = root/'best.pt'
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model.load_state_dict(payload['model'])
            if preview and not (dest/'best_validation_preview'/'summary.json').is_file():
                settings = deepcopy(cfg['evaluation'])
                settings['datasets'] = ['simulated']
                settings['simulated']['limit'] = settings['visualization']['save_predictions']
                settings['test'] = dict(threshold=None, gt_threshold=settings['validation']['gt_threshold'],
                                        angle_gate_deg=settings['validation']['angle_gate_deg'])
                model.eval()
                with plan.loader('val') as preview_loader:
                    evaluate(predictor(model, t, device), preview_loader, settings, dest/'best_validation_preview',
                             device=device, sample_rate=ctx['fs'], segment_length=ctx['segment_length'],
                             segment_step=ctx['segment_step'], microphone_count=ctx['microphone_count'],
                             selected_threshold=payload['simulated_f1_threshold'], best_checkpoint=True)
            if mode == 'train':
                return dest
            if resume and (dest/'test_result.json').is_file():
                return dest
        model.eval()
        settings = cfg['evaluation']
        # Finish the validation pass and release its OTF workers and render buffers before opening test.
        def batches(split):
            with plan.loader(split) as loader:
                limit = settings['simulated']['limit'] if split == 'test' else None
                total = len(loader) if limit is None else min(len(loader), math.ceil(limit / loader.batch_size))
                with progress(loader, f'Simulated {split}', total=total) as bar:
                    yield from bar

        test_loader = stack.enter_context(closing(batches('test'))) if 'simulated' in settings['datasets'] else None
        val_loader = stack.enter_context(closing(batches('val'))) if recalculate_sim else None
        output = dest / 'evaluation'
        if resume and (output/'summary.json').is_file():
            results = json.loads((output/'summary.json').read_text())
        else:
            results = evaluate(predictor(model, t, device), test_loader, settings, output,
                               device=device, sample_rate=ctx['fs'], segment_length=ctx['segment_length'],
                               segment_step=ctx['segment_step'], microphone_count=ctx['microphone_count'],
                               selected_threshold=None if recalculate_sim else payload.get('simulated_f1_threshold'),
                               best_checkpoint=payload['is_best'], simulated_validation_loader=val_loader)
        save_json(dest/'test_result.json', {'checkpoint':str(checkpoint.resolve()),'epoch':payload['epoch'],
                                           'validation_threshold':payload.get('threshold'),
                                           'thresholds_by_dataset':{k:v['threshold'] for k,v in results.items()},
                                           'datasets':results})
        if wb is not None:
            wb.summary['evaluation'] = results
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/runs/default.json')
    parser.add_argument('--plan', type=Path, help='Use this data plan for the example')
    parser.add_argument('--paths', type=Path, help='Optional corpus paths JSON')
    parser.add_argument('--output', type=Path, help='Write example results under this directory')
    parser.add_argument('--show', action='store_true', help='Print the resolved configuration and exit')
    parser.add_argument('--mode', choices=['train','test','train_test'], help='Explicit override of run.mode')
    parser.add_argument('--checkpoint', type=Path, help='Explicit path for test mode, relative to working directory')
    training = parser.add_mutually_exclusive_group()
    training.add_argument('--resume', action='store_true', help='Resume the latest completed epoch of the same run')
    training.add_argument('--init-checkpoint', type=Path, help='Start a new run from compatible best.pt or latest.pt weights')
    args = parser.parse_args()
    cfg = load_run(args.config)
    if args.mode is not None:
        cfg['mode'] = args.mode
    if args.checkpoint is not None:
        cfg['checkpoint'] = str(args.checkpoint.resolve())
    if args.output is not None:
        cfg['output_root'] = str(args.output.resolve())
    plan = load_data_plan(cfg, paths=args.paths, plan_file=args.plan)
    if args.show:
        cfg = apply_plan_options(cfg, plan)
        from .evaluation import check_config
        check_config(cfg['evaluation'])
        print(json.dumps({**cfg,'resolved_data_plan':plan.resolved()}, indent=2))
        return
    print('Output:', run(cfg, plan, resume=args.resume, init_checkpoint=args.init_checkpoint))


if __name__ == '__main__':
    main()
