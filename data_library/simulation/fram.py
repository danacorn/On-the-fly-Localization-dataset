"""Trajectory-stable signed FRAM image cloud for the single-scene renderer.

Image radius/reflectance follow the archived FRAM_RIR_GPU. This implementation
uses the common renderer's fractional-delay filter and 1/(4*pi*d) pressure
scale. Each source keeps its initially closest microphone as its reference,
avoiding position jumps when the nearest microphone changes along a trajectory.
"""

import math
import numpy as np
import torch


def add_fram_images(output, src, mic, room, distance, earliest_wall, direct_delay,
                    diff, common, cfg, t60, seed, source_offset, prefix_seconds):
    from .acoustics import _add_paths

    # Numerically stable form of sqrt(1 - (1-exp(-0.16*R/T60))**2).
    room_factor = 1.0 / (2 * sum(1 / float(side) for side in room))
    x = .16 * room_factor / t60
    log_beta = -.5*x + .5*math.log(2 - math.exp(-x))
    if log_beta == 0:
        raise ValueError("FRAM wall coefficient rounded to unity at this T60")
    nmax = (math.log(cfg.c*t60) - math.log(1000)) / log_beta
    count_rng = np.random.default_rng(np.random.SeedSequence([seed, 470]))
    count = int(count_rng.integers(cfg.fram_images[0], cfg.fram_images[1]+1))
    energy_ref = cfg.fram_energy_reference_images
    count_scale = math.sqrt(energy_ref/count) if energy_ref is not None else 1.0
    mic_count = mic.shape[1]
    # Budget for the K,M,P,taps scatter workspace in addition to the output.
    remaining = int(cfg.memory_budget_mb*1024**2) - output.numel()*output.element_size()
    # Budget direction, gain-perturbation and polarity latents on the device.
    remaining -= count*(5+mic_count)*4
    cost = mic_count * (cfg.fractional_taps*40 + 96)
    if remaining < cost:
        raise MemoryError("FRAM memory budget cannot fit one path across the microphones")
    kchunk = min(cfg.trajectory_chunk, len(src), remaining//cost)
    pchunk = min(cfg.path_chunk, count, remaining//(kchunk*cost))
    for s in range(src.shape[1]):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 471, source_offset+s]))
        # Latents are sampled once per trajectory, independent of chunk sizes.
        u = torch.as_tensor(rng.random(count), device=src.device, dtype=src.dtype)
        az = rng.uniform(-math.pi, math.pi, count)
        if cfg.fram_direction_sampling == "legacy":
            el = rng.uniform(-math.pi/2, math.pi/2, count)
            # The archived signed GPU class samples cos(el) >= 0.
            dirs = np.stack((np.sin(el)*np.cos(az), np.sin(el)*np.sin(az), np.cos(el)), 1)
        else:
            z = rng.uniform(-1, 1, count)
            rxy = np.sqrt(np.maximum(0., 1-z*z))
            dirs = np.stack((rxy*np.cos(az), rxy*np.sin(az), z), 1)
        dirs = torch.as_tensor(dirs, device=src.device, dtype=src.dtype)
        perturb = torch.as_tensor(rng.uniform(cfg.fram_a, cfg.fram_b, count), device=src.device, dtype=src.dtype)
        nch = mic_count if cfg.fram_polarity == 'per_mic' else 1
        sign = np.ones((nch,count), np.float32)
        if cfg.fram_polarity != 'positive':
            sign[rng.random((nch,count)) < cfg.fram_negative_probability] = -1
        sign = torch.as_tensor(sign, device=src.device)

        near = int(distance[0,s].argmin())
        origin = mic[:,near]
        dnear = distance[:,s,near]
        aperture = (mic-origin[:,None]).norm(dim=-1)
        # FRAM radius CDF is quadratic between dnear and c*T60-dnear.
        span = (cfg.c*t60-2*dnear).clamp_min(1e-6)
        # A very short T60/widely separated source leaves no image range.
        # Render no random images at those knots; direct/anchors remain valid.
        if earliest_wall is None:
            low = dnear
        else:
            # Conservative support from the reference microphone. Guaranteed
            # behind first jittered wall arrival at every mic by triangle inequality.
            low = ((earliest_wall[:,s]/cfg.fs)*cfg.c + aperture).amax(dim=1)
            low = torch.maximum(low, dnear)
        hi = dnear + span
        if cfg.fram_sampling == 'early_focused':
            hi = torch.minimum(hi, prefix_seconds[s]*cfg.c + aperture.amax(dim=1))
        f0 = ((low-dnear)/span).clamp(0,1).square()
        f1 = ((hi-dnear)/span).clamp(0,1).square()
        mass = (f1-f0).clamp_min(0)
        mass = torch.where(cfg.c*t60 > 2*dnear, mass, 0.)
        # Importance correction preserves the expected sum of squared image
        # gains when resampling a conditional radius range. No per-frame AGC.
        mass_scale = mass.sqrt() * count_scale
        # Cap the distribution once for the whole trajectory, before clipping n.
        # Keep log-space scale for strong stress settings.
        qmax = max(1.,cfg.c*t60/float(dnear.min())-1)
        width = max(abs(cfg.fram_a), abs(cfg.fram_b))
        log_scale = 0.
        if cfg.fram_gain_budget_db is not None and width > 0:
            max_n = cfg.fram_gain_budget_db/(abs(log_beta)*20/math.log(10))
            log_scale = min(0., math.log(max(max_n,1e-300)/width)-cfg.fram_tau*math.log(qmax))
        displacement = (src[:,s]-origin) - (src[0,s]-origin[0])
        for ki in range(0, len(src), kchunk):
            kc = slice(ki, ki+kchunk)
            for pi in range(0,count,pchunk):
                pc = slice(pi, pi+pchunk)
                rad = dnear[kc,None] + span[kc,None]*torch.sqrt(f0[kc,None] + mass[kc,None]*u[None,pc])
                # Follow source motion smoothly even on an equal-distance arc.
                # Bound the bearing displacement below half the radius so that
                # normalizing never flips an image at a zero vector.
                shift = displacement[kc,None,:]
                shift = shift / (1 + 2*shift.norm(dim=-1,keepdim=True)/rad[:,:,None])
                bearing = torch.nn.functional.normalize(rad[:,:,None]*dirs[pc]+shift, dim=-1)
                images = origin[kc,None,:] + rad[:,:,None]*bearing
                image_d = torch.linalg.vector_norm(images[:,None] - mic[kc,:,None], dim=-1).clamp_min(.01)
                rho = rad.double()/dnear[kc,None].double()
                delta = perturb[pc].double()*torch.exp((cfg.fram_tau*rho.log()+log_scale).clamp(max=500))
                if cfg.fram_gain_budget_db == 0:
                    delta.zero_()
                n = (1 + image_d/(cfg.c*t60)*(nmax-1) + delta[:,None,:]).clamp_min(1.)
                gain = torch.exp(n*log_beta).to(src.dtype) / (4*math.pi*image_d)
                gain *= mass_scale[kc,None,None]*sign[None,:,pc]
                delay = image_d*(cfg.fs/cfg.c) + common[:,s:s+1,:].reshape(1,1) + cfg.early_jitter_fraction*diff[kc,s,:,None]
                # Preserve causal ordering even for mics other than the reference.
                floor = direct_delay[kc,s,:,None] if earliest_wall is None else earliest_wall[kc,s,:,None]
                delay = torch.maximum(delay, floor + .01)
                _add_paths(output[kc,s], delay, gain, cfg.fractional_taps)
