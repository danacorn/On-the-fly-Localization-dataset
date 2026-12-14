"""Time complete moving RIR banks and a common Hann convolution on a saved recipe.

The historical fixed_recipe.npz contains the original trajectory, array, dry
speech and wall weights. Outputs are timings and input hashes only. Optional
reference implementations are loaded from installed packages or explicit paths.
"""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from data_library import DataPlan, RIRConfig, generate_rirs
from data_library import dynamic_convolve
from .benchmark_acoustics import profiles


def external_module(name, path):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_recipe(path, knots):
    if path is None:
        count = 50 if knots is None else knots
        if count < 2:
            raise ValueError("--knots must be at least 2")
        time = np.linspace(0., 5., count)
        room = np.array([8., 6., 3.84], dtype="float32")
        offsets = np.array([[1.2, .8, .1], [-1.2, -.8, -.2], [.1, -1.4, .3]])
        src = np.broadcast_to(room/2+offsets, (count,3,3)).copy()
        src[:,:,1] += .5 * np.sin(time[:,None] + np.arange(3))
        mic = room/2 + DataPlan.builtin().mic_positions[None,:,:]
        mic = np.repeat(mic,count,axis=0)
        mic[:,:,0] += .25 * np.sin(time)[:,None]
        audio = np.random.default_rng(17).normal(size=(80000,3)).astype("float32")
        return dict(time=time, src=src.astype("float32"), mic=mic.astype("float32"),
                    room=room, weights=np.ones(6,dtype="float32"), audio=audio,
                    indices=list(range(count)))
    with np.load(path, allow_pickle=False) as archive:
        time = archive["geometry__timestamps"]
        if knots is None:
            indices = np.arange(len(time))
        else:
            if not 2 <= knots <= len(time):
                raise ValueError("--knots must be 2..number of recorded knots")
            indices = np.linspace(0, len(time)-1, knots).round().astype(int)
        return dict(time=time[indices], src=archive["geometry__source_positions"][indices],
                    mic=archive["geometry__mic_positions"][indices], room=archive["room_size"],
                    weights=archive["absorption_weights"], audio=archive["dry_speech"],
                    indices=indices.tolist())


def release_configs():
    configs = profiles()
    for name in ("fram_native", "fram_early_diffuse", "hybrid_diffuse"):
        cfg = DataPlan.builtin(name).config("train")
        configs[name] = RIRConfig(fs=cfg.fs, **cfg.rir)
    for backend in ("gpurir", "torchrir"):
        configs[backend] = RIRConfig(backend=backend)
    return configs


ARCHIVES = ("archive_original", "archive_signed_x16", "archive_signed_x256",
            "archive_fractional")


def archived_generator(name, directory, device, fs, t60, recipe):
    from_original = name == "archive_original"
    if from_original and device.type != "cpu":
        raise ValueError("archive_original implements CPU/Numpy only; use --device cpu")
    filename = "FRAM_RIR.py" if from_original else "FRAM_RIR_fast.py"
    module = external_module("benchmark_" + name, directory / filename)
    kwargs = dict(n_image=(1024,1025), a=-1., b=1., tau=.1)
    room, src, mic = (recipe[k] for k in ("room", "src", "mic"))
    if from_original:
        def render():
            paths = [torch.from_numpy(module.FRAM_RIR(b, fs, t60, room, a, **kwargs)[0])
                     for a,b in zip(src,mic)]
            return torch.stack(paths).transpose(1,2).contiguous()
    else:
        ratio_root = 16 if name == "archive_signed_x256" else 4
        cls = module.FRAM_RIR_GPU_Fractional if name == "archive_fractional" else module.FRAM_RIR_GPU
        simulator = cls(upsample_range=(ratio_root,ratio_root), device=device, sample_rate=fs)
        def render():
            room_t, src_t, mic_t = (torch.as_tensor(x, device=device) for x in (room,src,mic))
            paths = [simulator.FRAM_RIR(b, fs, t60, room_t, a, **kwargs)[0] for a,b in zip(src_t,mic_t)]
            return torch.stack(paths).transpose(1,2).contiguous()
    return render, dict(implementation=str(directory / filename), sha256=sha(directory / filename),
                        parameters=kwargs, upsample=64 if from_original else
                        (None if name == "archive_fractional" else ratio_root**2))


def make_generator(name, args, device, recipe, configs):
    if name in ARCHIVES:
        return archived_generator(name, args.archive, device, args.fs, args.t60, recipe)
    module = None
    if name == "previous_hybrid":
        module = external_module("benchmark_previous_acoustics", args.previous / "src/moving_rir/acoustics.py")
        cfg = module.RIRConfig(fs=args.fs)
    else:
        cfg = configs[name]
    cfg = replace(cfg, fs=args.fs, trajectory_chunk=args.trajectory_chunk,
                  path_chunk=args.path_chunk, memory_budget_mb=args.memory_mb)
    generate = module.generate_rirs if module else generate_rirs
    def render():
        return generate(recipe["src"], recipe["mic"], recipe["room"], args.t60, args.seed,
                        config=cfg, device=device, absorption_weights=recipe["weights"])
    return render, dict(config=asdict(cfg), implementation=generate.__module__)


def timed_run(name, render, args, dev, recipe, audio):
    records = []
    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    for i in range(args.warmup+args.repeats):
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        sync()
        start = perf_counter()
        h = render()
        sync()
        after_rir = perf_counter()
        length = h.shape[-1]
        if args.common_samples > length:
            h = torch.nn.functional.pad(h, (0, args.common_samples-length))
        else:
            h = h[..., :args.common_samples].contiguous()
        sync()
        after_resize = perf_counter()
        y = dynamic_convolve(audio,h,recipe["time"],args.fs,backend="vectorized",window="hann",
                             chunk_size=args.ola_chunk, output_length=len(audio))
        sync()
        end = perf_counter()
        if h.shape[:-1] != (len(recipe["time"]), audio.shape[1], recipe["mic"].shape[1]):
            raise RuntimeError(f"{name}: unexpected bank shape {h.shape}")
        if not torch.isfinite(h).all() or not torch.isfinite(y).all() or y.abs().max() == 0:
            raise RuntimeError(f"{name}: nonfinite or silent result")
        if i >= args.warmup:
            records.append(dict(rir=1000*(after_rir-start), resize=1000*(after_resize-after_rir),
                                ola=1000*(end-after_resize), total=1000*(end-start)))
        del y,h
    return dict(natural_samples=int(length), timings_ms=records,
                median_ms={k:float(np.median([r[k] for r in records])) for k in records[0]},
                total_range_ms=[float(fn([r["total"] for r in records])) for fn in (np.min,np.max)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe",type=Path,help="Saved fixed_recipe.npz; omitting it uses deterministic synthetic inputs.")
    p.add_argument("--archive", type=Path, help="Optional directory of archived implementations")
    p.add_argument("--previous", type=Path, help="Optional previous source distribution")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--models",nargs="+",help="profiles from .benchmark_acoustics, DataPlan names, reference/archived names")
    p.add_argument("--device",default="cpu"); p.add_argument("--threads",type=int,default=2)
    p.add_argument("--warmup",type=int,default=1); p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--t60",type=float,default=.6); p.add_argument("--fs",type=int,default=16000,choices=(16000,))
    p.add_argument("--seed",type=int,default=17); p.add_argument("--common-samples",type=int,default=13744)
    p.add_argument("--trajectory-chunk",type=int,default=8); p.add_argument("--path-chunk",type=int,default=96)
    p.add_argument("--memory-mb",type=int,default=1024); p.add_argument("--ola-chunk",type=int,default=8)
    p.add_argument("--knots",type=int,help="Optional equispaced subset; full duration and audio stay unchanged.")
    args=p.parse_args()
    if min(args.threads,args.repeats,args.common_samples,args.trajectory_chunk,args.path_chunk,args.ola_chunk)<1 or args.warmup<0:
        p.error("positive thread, chunk, sample and repeat counts required; warmup must be nonnegative")
    configs=release_configs()
    names = args.models or list(configs)
    if "previous_hybrid" in names and args.previous is None:
        p.error("previous_hybrid requires --previous")
    if set(names).intersection(ARCHIVES) and args.archive is None:
        p.error("archived implementations require --archive")
    unknown=set(names)-set(configs)-set(ARCHIVES)-{"previous_hybrid"}
    if unknown: p.error(f"unknown models: {sorted(unknown)}")
    torch.set_num_threads(args.threads)
    dev=torch.device(args.device)
    recipe=read_recipe(args.recipe,args.knots)
    audio=torch.as_tensor(recipe["audio"],dtype=torch.float32,device=dev)
    rows={}
    info=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
              device=str(dev), torch=torch.__version__, python=sys.version.split()[0],
              platform=platform.platform(), gpu=torch.cuda.get_device_name(dev) if dev.type=="cuda" else None,
              affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              recipe_sha256=sha(args.recipe) if args.recipe else None,
              input_kind="saved" if args.recipe else "synthetic", indices=recipe["indices"],
              sources=recipe["src"].shape[1], microphones=recipe["mic"].shape[1],
              audio_samples=len(audio), room=recipe["room"].tolist(), rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for name in names:
        if name=="gpurir" and dev.type!="cuda":
            rows[name]=dict(skipped="gpuRIR native requires CUDA")
        elif name=="archive_original" and dev.type!="cpu":
            rows[name]=dict(skipped="published FRAM_RIR.py requires CPU")
        else:
            try:
                render, desc=make_generator(name,args,dev,recipe,configs)
                with torch.inference_mode():
                    rows[name]=dict(**desc,**timed_run(name,render,args,dev,recipe,audio))
            except (ImportError,FileNotFoundError) as exc:
                rows[name]=dict(skipped=str(exc))
            print(name,rows[name].get("median_ms",rows[name]),flush=True)
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
        tmp.replace(args.output)


if __name__=="__main__":
    main()
