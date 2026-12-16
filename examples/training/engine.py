"""A loader batch can contain many model microbatches and several loader batches can form one update."""
import math
from time import perf_counter
import torch
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm


def release_cuda_cache(device):
    """Return unused allocator blocks only after a phase's local tensors are gone."""
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def progress(items, desc, *, unit='batch', total=None):
    return tqdm(items, desc=desc, unit=unit, total=total, dynamic_ncols=True,
                mininterval=0.5, miniters=1, disable=None, leave=False)


def epoch_batches(loader, desc, loss_sum):
    """Show the running per-scene loss without synchronizing CUDA on every batch."""
    with progress(loader, desc) as bar:
        if bar.disable:
            yield from loader
            return
        if loss_sum.is_cuda:
            snapshot = torch.empty((), dtype=loss_sum.dtype, pin_memory=True)
            ready = torch.cuda.Event()
        seen = pending = 0
        next_update = perf_counter()
        for index, (audio, labels) in enumerate(bar, 1):
            yield audio, labels
            seen += len(audio)
            if pending and ready.query():
                bar.set_postfix(loss=f'{snapshot.item() / pending:.5f}', refresh=False)
                pending = 0
            now = perf_counter()
            if index == len(loader) or (not loss_sum.is_cuda and now >= next_update):
                bar.set_postfix(loss=f'{loss_sum.item() / seen:.5f}', refresh=False)
                next_update = now + bar.mininterval
            elif loss_sum.is_cuda and not pending and now >= next_update:
                snapshot.copy_(loss_sum, non_blocking=True)
                ready.record()
                pending = seen
                next_update = now + bar.mininterval


def pieces(audio, labels, size, device):
    for start in range(0, len(audio), size):
        section = slice(start, start + size)
        target = {key: value[section].to(device, non_blocking=True)
                  for key, value in labels.items() if torch.is_tensor(value) and value.shape[:1] == (len(audio),)}
        yield audio[section].to(device, non_blocking=True), target


def per_batch_sum(value, count):
    if value.ndim == 0:
        return value.float() * count  # Custom scalar contract: arithmetic mean over scenes.
    if value.shape != (count,):
        raise ValueError('loss must return [B] or a scalar mean over B scenes')
    return value.float().sum()


def autocast(device, precision):
    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]
    return torch.autocast(device.type, dtype=dtype, enabled=precision != 'fp32')


def train_epoch(model, criterion, loader, optimizer, scaler, config, device, *, desc='Train'):
    model.train()
    criterion.train()
    optimizer.zero_grad(set_to_none=True)
    start = perf_counter()
    samples = updates = pending_samples = 0
    total_loss = torch.zeros((), device=device)
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    for batch_no, (audio, labels) in enumerate(epoch_batches(loader, desc, total_loss), 1):
        for waveform, target in pieces(audio, labels, config['microbatch_size'], device):
            with autocast(device, config['precision']):
                loss_sum = per_batch_sum(criterion(model(waveform), target), len(waveform))
            scaler.scale(loss_sum).backward()
            total_loss += loss_sum.detach()
            pending_samples += len(waveform)
        if batch_no % config['accumulate_loader_batches'] == 0 or batch_no == len(loader):
            scaler.unscale_(optimizer)
            gradients = [p.grad for p in parameters if p.grad is not None]
            if not gradients:
                raise RuntimeError('Loss produced no parameter gradients')
            torch._foreach_mul_(gradients, 1 / pending_samples)
            if config['clip_grad_norm'] is not None:
                clip_grad_norm_(parameters, config['clip_grad_norm'],
                                error_if_nonfinite=not scaler.is_enabled())
            previous_scale = scaler.get_scale() if scaler.is_enabled() else 1
            scaler.step(optimizer)
            scaler.update()
            updates += int(not scaler.is_enabled() or scaler.get_scale() >= previous_scale)
            optimizer.zero_grad(set_to_none=True)
            samples += pending_samples
            pending_samples = 0
    if not samples:
        raise ValueError('Training loader yielded no examples; check count, batch size and drop_last')
    loss = total_loss.item() / samples
    if not math.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss')
    elapsed = perf_counter() - start
    return {'loss': loss, 'scenes': samples, 'optimizer_steps': updates,
            'epoch_seconds': elapsed, 'scenes_per_second': samples / elapsed}


def decoded(model, output):
    # For models with internal representations such as IPD, implement decode(raw_output).
    return model.decode(output) if hasattr(model, 'decode') else output


@torch.inference_mode()
def validate(model, criterion, loader, config, device, sweep, *, desc='Validation'):
    model.eval()
    criterion.eval()
    total = torch.zeros((), device=device)
    count = 0
    for audio, labels in epoch_batches(loader, desc, total):
        for wave, target in pieces(audio, labels, config['eval_microbatch_size'], device):
            with autocast(device, config['precision']):
                output = model(wave)
                total += per_batch_sum(criterion(output, target), len(wave))
            sweep.update_batch(decoded(model, output), target)
            count += len(wave)
    if not count:
        raise ValueError('Validation loader yielded no scenes')
    result = sweep.result()
    result['loss'] = total.item() / count
    if not math.isfinite(result['loss']):
        raise FloatingPointError('Nonfinite validation loss')
    return result


def predictor(model, config, device):
    @torch.inference_mode()
    def predict(audio):
        result = {'doa': [], 'activity': []}
        for wave in audio.split(config['eval_microbatch_size']):
            with autocast(device, config['precision']):
                output = model(wave.to(device, non_blocking=True))
            values = decoded(model, output)
            for key in result:
                result[key].append(values[key].float())
        return {key: torch.cat(parts) for key, parts in result.items()}
    return predict
