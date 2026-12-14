"""Inspect the resolved settings, benchmark the real loader, or generate a compact saved split."""
import argparse
import json
from pathlib import Path
import time

import torch

from .simulation.dataset import MovingDataset
from .simulation.loaders import _device, make_loader
from .plan import DataPlan, SPLITS
from .simulation.storage import generate_saved


def benchmark(loader, device, warmup, steps, epoch):
    if warmup < 0 or steps < 1 or warmup >= len(loader):
        raise ValueError(f'{len(loader)} batches available; need at least one batch after warmup')
    if epoch:
        loader.set_epoch(epoch)
    use_cuda = device.type == 'cuda'
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    iterator = iter(loader)
    try:
        for _ in range(warmup):
            next(iterator)
        if use_cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        scenes = 0
        batches = min(steps, len(loader) - warmup)
        for _ in range(batches):
            audio, labels = next(iterator)
            scenes += audio.shape[0]
        if use_cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak_allocated = torch.cuda.max_memory_allocated(device)/2**20 if use_cuda else None
        peak_reserved = torch.cuda.max_memory_reserved(device)/2**20 if use_cuda else None
        last_batch_finite = bool(torch.isfinite(audio).all()) and all(
            bool(torch.isfinite(value).all()) for value in labels.values() if value.is_floating_point())
        if not last_batch_finite:
            raise FloatingPointError('The last measured batch contained a nonfinite audio or label tensor')
        return dict(
            device=str(device), epoch=epoch, warmup_batches=warmup,
            startup_and_warmup_seconds=started-start, measured_batches=batches,
            measured_scenes=scenes, seconds=elapsed,
            ms_per_batch=1000*elapsed/batches, scenes_per_second=scenes/elapsed,
            peak_torch_allocated_mib=peak_allocated,
            peak_torch_reserved_mib=peak_reserved,
            audio_shape=list(audio.shape), label_shapes={key:list(value.shape) for key,value in labels.items()},
            last_batch_finite=last_batch_finite, last_render=getattr(loader, 'last_render_stats', None))
    finally:
        # Finish the generator first (particularly the producer's CUDA event queue).
        if hasattr(iterator, 'close'):
            iterator.close()
        loader.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Top-level JSON. Built-in default when omitted.')
    parser.add_argument('--paths', type=Path, help='Optional corpus paths JSON')
    parser.add_argument('--split', choices=SPLITS, default='train')
    parser.add_argument('--show-config', action='store_true', help='Print effective settings and exit')
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--epoch', type=int, default=0)
    parser.add_argument('--device', help='Override cpu, cuda[:N], or auto for this measurement')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--cpu-threads', type=int, default=2, help='Parent torch CPU threads (worker threads come from the loader preset)')
    parser.add_argument('--generate', type=Path, help='Render this OTF split into an empty directory')
    parser.add_argument('--count', type=int, help='Number of saved scenes (default: full configured split)')
    parser.add_argument('--writer-workers', type=int, default=2, help='Compression and write threads')
    parser.add_argument('--report', type=Path, help='Also write JSON output here')
    args = parser.parse_args(argv)
    if args.cpu_threads < 1 or args.epoch < 0:
        parser.error('--cpu-threads must be positive and --epoch nonnegative')
    if args.split != 'train' and args.epoch != 0:
        parser.error('evaluation uses epoch zero')
    if args.count is not None and args.generate is None:
        parser.error('--count applies to --generate')
    torch.set_num_threads(args.cpu_threads)
    plan = DataPlan.from_file(args.config, paths=args.paths) if args.config else DataPlan(paths=args.paths)
    split = args.split
    opts = plan.loader_settings(split)
    for name,value in [('device', args.device), ('num_workers', args.workers), ('batch_size', args.batch_size)]:
        if value is not None:
            opts[name] = value
    if args.show_config and args.generate is not None:
        parser.error('select --show-config or --generate')
    if args.show_config:
        report = plan.resolved()
        report['splits'][split]['loader'] = opts
    else:
        device = _device(opts['device'])
        dataset = plan.dataset(split)
        if args.generate is not None:
            if not isinstance(dataset, MovingDataset):
                parser.error('--generate requires an OTF split')
            dataset.set_epoch(args.epoch)
            manifest = generate_saved(
                dataset, args.generate, count=args.count, batch_size=opts['batch_size'],
                num_workers=opts['num_workers'], writer_workers=args.writer_workers,
                prefetch_factor=opts['prefetch_factor'], device=str(device))
            report = dict(path=str(args.generate.resolve()), count=manifest['count'],
                          generation=manifest['generation'], complete=manifest['complete'])
        else:
            report = benchmark(make_loader(dataset, **opts), device, args.warmup, args.steps, args.epoch)
        report.update(split=split, dataset=dataset.config.as_dict(), loader=opts, cpu_threads=args.cpu_threads)
    output = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
