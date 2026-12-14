"""Time the public single-scene RIR and moving convolution APIs on fixed inputs."""
import argparse
import json
import platform
from dataclasses import replace
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from data_library import DataPlan, RIRConfig, generate_rirs
from data_library import dynamic_convolve


def profiles():
    base = RIRConfig()
    fram = replace(base, backend="fram", fram_images=(1024, 1024))
    return {
        "hybrid-native": base,
        "hybrid-iid": replace(base, hybrid_late_sampling="iid", hybrid_late_paths_min=512),
        "hybrid-logistic": replace(base, late_policy="gpu_diffuse"),
        "hybrid-gaussian": replace(base, late_policy="torch_diffuse"),
        "hybrid-covered": replace(base, late_policy="torch_diffuse", hybrid_early_coverage="to_handoff"),
        "fram-native": fram,
        "fram-focused": replace(fram, fram_sampling="early_focused", late_policy="gpu_diffuse"),
        "fram-anchored": replace(fram, fram_early="wall_anchored", fram_sampling="early_focused",
                                  wall_jitter_samples=.25, late_policy="torch_diffuse"),
    }


def measure(device="cpu", repeats=3, knots=21, seconds=2., t60=.45, names=None):
    """One warm-up per variant, synchronized stage timings and peak allocations."""
    if repeats < 1 or knots < 2 or seconds <= 0 or t60 <= 0:
        raise ValueError("Use repeats>=1, knots>=2 and positive seconds/T60")
    dev = torch.device(device)
    cfgs = profiles()
    times = np.linspace(0, seconds, knots)
    room = np.array([8., 6., 3.84])
    source = np.empty((knots, 2, 3))
    source[:,0] = room/2 + np.column_stack((1.2+0*times, 1.5*np.cos(np.pi*times/seconds), 0*times))
    source[:,1] = room/2 + np.column_stack((-1.1+0*times, times/seconds-.5, .2+0*times))
    mic = np.broadcast_to(room/2+DataPlan.builtin().mic_positions, (knots,12,3)).copy()
    x = torch.as_tensor(np.random.default_rng(17).normal(size=(round(seconds*16000),2)),
                        dtype=torch.float32, device=dev)
    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    rows=[]
    for name in cfgs if names is None else names:
        config = cfgs[name]
        stats=[]
        for run in range(1+repeats):
            sync()
            if dev.type == "cuda":
                start_mem=torch.cuda.memory_allocated(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            begin=perf_counter()
            h=generate_rirs(source,mic,room,t60,17,config=config,device=dev)
            sync()
            middle=perf_counter()
            y=dynamic_convolve(x,h,times,16000,backend="vectorized",window="hann",
                               output_length=len(x))
            sync()
            end=perf_counter()
            extra=(torch.cuda.max_memory_allocated(dev)-start_mem)/2**20 if dev.type=="cuda" else None
            if not torch.isfinite(y).all() or not y.abs().max()>0:
                raise RuntimeError(f"{name}: invalid output")
            if run:
                stats.append((1000*(middle-begin),1000*(end-middle),1000*(end-begin),extra))
            del y,h
        rows.append(dict(model=name, rir_ms=round(median(v[0] for v in stats),2),
                         ola_ms=round(median(v[1] for v in stats),2),
                         total_ms=round(median(v[2] for v in stats),2),
                         peak_alloc_MiB=round(max(v[3] for v in stats),2) if dev.type=="cuda" else None))
    return dict(device=str(dev), hardware=torch.cuda.get_device_name(dev) if dev.type=="cuda" else platform.machine(),
                torch=str(torch.__version__), threads=torch.get_num_threads(), knots=knots, seconds=seconds,
                t60=t60, sources=2, microphones=12, measured_repeats=repeats, rows=rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--knots",type=int,default=21)
    ap.add_argument("--seconds",type=float,default=2.)
    ap.add_argument("--t60",type=float,default=.45)
    ap.add_argument("--models",nargs="+",default=None)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    print(json.dumps(measure(args.device,args.repeats,args.knots,args.seconds,args.t60,args.models),indent=2))
