"""Acoustic inspection and audition for the scene explorer's RIR Lab."""
from __future__ import annotations

from base64 import b64encode
from collections import OrderedDict
from dataclasses import asdict
from functools import lru_cache
from io import BytesIO
import json
from math import comb, gcd
from time import perf_counter
from uuid import uuid4

import numpy as np
import soundfile as sf
from scipy import fft, signal
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
import torch

from data_library import DataPlan, DatasetConfig, RIRConfig, dynamic_convolve_batch, generate_rirs
from data_library.simulation.batch_convolution import resolve_ola_backend
from data_library.simulation.diagnostics import schroeder_decay, unit_vectors
from data_library.simulation.trajectory import BENCHMARK2, make_trajectories

from .scene import HERE, choose_device

FS = 16000
BUNDLED_SPEECH = HERE / "assets" / "84-121123-0004.flac"
PRESETS = {
    "hybrid_native": "Hybrid native",
    "hybrid_diffuse": "Hybrid diffuse",
    "fram_native": "FRAM native",
    "fram_early_diffuse": "FRAM early diffuse",
    "fram_plane_waves": "FRAM plane waves",
    "gpurir": "gpuRIR",
    "torchrir": "torchRIR",
}


def sound(data):
    stream = BytesIO()
    sf.write(stream, data, FS, format="WAV", subtype="PCM_16")
    return b64encode(stream.getvalue()).decode("ascii")


def speech_clip(source):
    with sf.SoundFile(source) as file:
        rate = file.samplerate
        data = file.read(frames=12 * rate, always_2d=True, dtype="float32").mean(axis=1)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Choose a nonempty WAV, FLAC or OGG file.")
    if rate != FS:
        divisor = gcd(FS, rate)
        data = signal.resample_poly(data, FS // divisor, rate // divisor)
    data -= data.mean()
    peak = float(np.abs(data).max())
    if peak < 1e-7:
        raise ValueError("The selected audio is silent.")
    return np.asarray(data * (0.9 / peak), dtype=np.float32)


def coordinates(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape {shape} and finite coordinates.")
    return array


def scene_parameters(spec):
    room = coordinates(spec["room"], (3,), "Room")
    if np.any((room < 0.7) | (room > 40)):
        raise ValueError("Each room dimension must be between 0.7 and 40 metres.")
    mics = np.asarray(spec["mics"], dtype=np.float64)
    if mics.ndim != 2 or mics.shape[1] != 3 or not 2 <= len(mics) <= 24 or not np.isfinite(mics).all():
        raise ValueError("An array needs 2–24 finite [x, y, z] microphone coordinates.")
    if len(np.unique(mics, axis=0)) != len(mics):
        raise ValueError("Microphone coordinates must be distinct.")
    c = spec.get("rir", {})
    if "fs" in c and c["fs"] != FS:
        raise ValueError("The lab operates at 16 kHz.")
    config = RIRConfig(**dict(c, fs=FS))
    t60 = float(spec["t60"])
    fixed = float(spec.get("fixed_seconds", 0))
    if not 0 <= t60 <= 3 or not 0 <= fixed <= 3:
        raise ValueError("T60 and RIR horizon must lie within 0–3 seconds.")
    seed = spec["seed"]
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("The seed must be an integer between 0 and 2³²−1.")
    walls = coordinates(spec.get("walls", [1] * 6), (6,), "Wall weights")
    if np.any(walls <= 0):
        raise ValueError("All six wall weights must be positive.")
    return room, mics, config, t60, fixed, seed, walls


def acoustic_key(spec, include_pose):
    fields = ("room", "mics", "rir", "walls", "t60", "fixed_seconds", "seed")
    if include_pose:
        fields += ("pose",)
    return json.dumps({key: spec.get(key) for key in fields}, sort_keys=True, separators=(",", ":"))


def geometry(poses, mics):
    count = len(poses)
    source = coordinates([p["source"] for p in poses], (count, 3), "Source")
    center = coordinates([p["center"] for p in poses], (count, 3), "Array centre")
    rpy = coordinates([p["rpy"] for p in poses], (count, 3), "Array orientation")
    rotations = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
    receivers = center[:, None] + np.einsum("kij,mj->kmi", rotations, mics)
    return source, center, rotations, receivers


@lru_cache(maxsize=1)
def steering_grid():
    az = np.arange(-180, 180, 5)
    el = np.arange(-90, 91, 5)
    theta, phi = np.meshgrid(np.deg2rad(90 - el), np.deg2rad(az), indexing="ij")
    return az, el, unit_vectors(np.column_stack((theta.ravel(), phi.ravel())))


def encoded_grid(response):
    low = float(response.min())
    span = float(response.max()) - low
    quantized = np.rint(255 * (response - low) / max(span, 1e-12)).astype(np.uint8)
    return b64encode(quantized.tobytes()).decode("ascii")


def direction(vector):
    x, y, z = vector / max(np.linalg.norm(vector), 1e-16)
    return [float(np.degrees(np.arctan2(y, x))), float(np.degrees(np.arcsin(np.clip(z, -1, 1))))]


def phat_response(samples, mics, c, band, pair, *, impulse, frame_mask=None):
    """Compute the signed pair GCC and the matched far-field SRP map."""
    first, second = np.triu_indices(len(mics), 1)
    baseline = mics[first] - mics[second]
    rank = int(np.linalg.matrix_rank(baseline))
    oversample = 4
    if impulse:
        nfft = 1 << (max(len(samples), 1024) - 1).bit_length()
        spectrum = fft.rfft(samples.T, n=nfft)
        cross = spectrum[first] * spectrum[second].conj()
        cross /= np.maximum(np.abs(cross), 1e-15)
    else:
        nfft = 1024
        padded = np.pad(samples, ((0, max(0, nfft - len(samples))), (0, 0)))
        _, _, spectrum = signal.stft(padded.T, FS, nperseg=nfft, noverlap=768,
                                     boundary=None, padded=False)
        power = np.mean(np.abs(spectrum) ** 2, axis=(0, 1))
        active = power > max(1e-11, float(power.max()) * 0.01) if frame_mask is None else frame_mask
        if not np.any(active):
            return None, active
        cross = spectrum[first, :, :][:, :, active] * spectrum[second, :, :][:, :, active].conj()
        cross /= np.maximum(np.abs(cross), 1e-15)
        cross = cross.mean(axis=-1)
        frame_mask = active

    frequency = fft.rfftfreq(nfft, 1 / FS)
    use = (frequency >= band[0]) & (frequency <= band[1]) & (frequency > 0)
    if not use.any():
        raise ValueError("This frequency band contains no FFT bins. Widen the band.")
    cross[:, ~use] = 0
    if not np.any(np.abs(cross) > 1e-8):
        return None, frame_mask
    cross[:, -1] *= 0.5  # the original Nyquist bin becomes an interior bin after zero padding
    size = nfft * oversample
    gcc = fft.irfft(cross, n=size, axis=-1)
    az, el, unit = steering_grid()
    with threadpool_limits(limits=1, user_api="blas"):
        delay_indices = np.rint((-baseline @ unit.T / c) * (FS * oversample)).astype(np.intp)
    srp = np.take_along_axis(gcc, delay_indices % size, axis=1).sum(axis=0)
    best = np.unravel_index(int(srp.argmax()), (len(el), len(az)))
    srp_doa = [int(az[best[1]]), int(el[best[0]])]

    max_lags = np.maximum(1, np.floor(np.linalg.norm(baseline, axis=1) / c * FS * oversample).astype(int))
    peak_delays = np.empty(len(baseline))
    for i, max_lag in enumerate(max_lags):
        lags = np.arange(-max_lag, max_lag + 1)
        peak_delays[i] = lags[np.argmax(gcc[i, lags % size])] / (FS * oversample)
    gcc_doa = None
    if rank == 3:
        vec = np.linalg.lstsq(-baseline / c, peak_delays, rcond=None)[0]
        if np.linalg.norm(vec) > 1e-8:
            gcc_doa = direction(vec)
    lo, hi = sorted(pair)
    pair_index = int(np.flatnonzero((first == lo) & (second == hi))[0])
    sign = 1 if pair[0] == lo else -1
    peak = float(sign * peak_delays[pair_index] * 1000)
    visible = max(4, int(np.ceil(max_lags[pair_index] * 1.45)))
    lag = np.arange(-visible, visible + 1)
    curve = gcc[pair_index, sign * lag % size]
    # Transmit only the visible physical neighbourhood, with a fixed plotting budget.
    take = np.linspace(0, len(curve) - 1, min(481, len(curve))).round().astype(int)
    return {
        "srp": srp_doa, "gcc": gcc_doa, "map": encoded_grid(srp),
        "curve": np.column_stack((lag[take] * 1000 / (FS * oversample), curve[take])).round(6).tolist(),
        "peak_ms": peak, "rank": rank,
    }, frame_mask


def impulse_plot(h):
    power = np.cumsum(h.astype(np.float64)[::-1] ** 2)[::-1]
    normalized = 10 * np.log10(np.maximum(power / max(float(power[0]), 1e-30), 1e-15))
    traces = {}
    for label, size in (("early", round(0.05 * FS)), ("full", len(h))):
        n = max(1, min(size, len(h)))
        indices = np.linspace(0, n, min(n, 650) + 1, dtype=int)
        lows = np.minimum.reduceat(h[:n], indices[:-1])
        highs = np.maximum.reduceat(h[:n], indices[:-1])
        traces[label] = np.column_stack((
            (indices[:-1] + indices[1:] - 1) * 500 / FS, lows, highs,
        )).round(7).tolist()
    ix = np.linspace(0, len(h) - 1, min(500, len(h)), dtype=int)
    decay = np.column_stack((ix * 1000 / FS, normalized[ix])).round(3).tolist()
    meta = schroeder_decay(h, FS)
    return {"traces": traces, "decay": decay, "length_ms": len(h) * 1000 / FS,
            "peak": float(np.abs(h).max()), "samples": len(h),
            "t20": meta["t20"] if np.isfinite(meta["t20"]) else None}


def angular_delta(a, b):
    aa, ea = np.deg2rad(a)
    ab, eb = np.deg2rad(b)
    return float(np.degrees(np.arccos(np.clip(
        np.sin(ea) * np.sin(eb) + np.cos(ea) * np.cos(eb) * np.cos(aa - ab), -1, 1,
    ))))


class RIRLab:
    """Keep a bounded RIR cache and a few clips for interactive comparisons."""

    def __init__(self, device):
        self.device = torch.device(choose_device(device))
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.fp16 = (self.device.type == "cuda"
                     and resolve_ola_backend("auto", self.device, torch.float32) == "triton")
        self.demo = speech_clip(BUNDLED_SPEECH)
        self.snapshots = OrderedDict()
        self.clips = OrderedDict()
        self.renders = OrderedDict()

    def defaults(self):
        presets = {}
        for name, title in PRESETS.items():
            data = DataPlan.builtin(name).config("train")
            presets[name] = {"title": title, "rir": asdict(RIRConfig(**dict(data.rir, fs=FS)))}
        return {"presets": presets, "benchmark2": BENCHMARK2.tolist(), "fp16": self.fp16,
                "device": str(self.device), "sample_rate": FS}

    def upload(self, payload):
        try:
            data = speech_clip(BytesIO(payload))
        except (ValueError, RuntimeError) as error:
            raise ValueError("Could not decode a nonempty WAV, FLAC or OGG clip.") from error
        ident = uuid4().hex
        self.clips[ident] = data
        if len(self.clips) > 4:
            self.clips.popitem(last=False)
        return {"id": ident, "duration": len(data) / FS}

    def response(self, parameters, poses):
        room, mics, config, t60, fixed, seed, walls = parameters
        source, center, rotation, receivers = geometry(poses, mics)
        h = generate_rirs(source[:, None], receivers, room, t60, seed, config=config, device=self.device,
                          absorption_weights=walls, fixed_length=round(fixed * FS) if fixed else None)
        return h, (source, center, rotation, receivers)

    def snapshot(self, spec, parameters):
        key = acoustic_key(spec, include_pose=True)
        existing = self.snapshots.get(key)
        if existing is not None:
            self.snapshots.move_to_end(key)
            return existing
        h, pose = self.response(parameters, [spec["pose"]])
        value = h[0, 0].T.contiguous().cpu().numpy(), pose
        self.snapshots[key] = value
        if len(self.snapshots) > 6:
            self.snapshots.popitem(last=False)
        return value

    def preview(self, spec):
        start = perf_counter()
        config = scene_parameters(spec)
        _, mics, rir, t60, _, _, _ = config
        ref = int(spec["reference"])
        other = int(spec["comparison"])
        if not 0 <= ref < len(mics) or not 0 <= other < len(mics) or ref == other:
            raise ValueError("Choose two different microphones within the array.")
        band = coordinates(spec["band"], (2,), "Frequency range")
        if not 0 <= band[0] < band[1] <= FS / 2:
            raise ValueError("Frequency range must satisfy 0 ≤ low < high ≤ 8,000 Hz.")

        h, (source, centers, rotations, receivers) = self.snapshot(spec, config)
        delta = source[0] - centers[0]
        truth = direction(rotations[0].T @ delta)
        distances = np.linalg.norm(source[0] - receivers[0], axis=-1)
        result = {"truth": truth, "tof_ms": float(distances[ref] / rir.c * 1000),
                  "baseline_ms": float(np.linalg.norm(mics[ref] - mics[other]) / rir.c * 1000),
                  "lag_ms": float((distances[ref] - distances[other]) / rir.c * 1000),
                  "rir": impulse_plot(h[:, ref])}
        if rir.backend == "hybrid" and rir.hybrid_early_coverage == "order":
            order = rir.early_order
            total = sum(2**d * comb(3, d) * comb(order, d) for d in range(min(3, order) + 1))
            result["early_images"] = total - 1 if t60 > 0 and not rir.direct_only else 0
        if rir.backend == "hybrid" and rir.late_policy == "native":
            result["late_paths"] = rir.late_path_count(t60) if t60 > 0 and not rir.direct_only else 0

        render_id = spec.get("render_id")
        compare = None
        if not render_id:
            baseline, _ = phat_response(h, mics, rir.c, band, (ref, other), impulse=True)
        else:
            if render_id not in self.renders:
                raise ValueError("The audio preview expired. Play the scene again to analyze speech.")
            wet, half, moving, data_samples, key = self.renders[render_id]
            if key != acoustic_key(spec, include_pose=not moving):
                raise ValueError("Play again to analyze speech with the current acoustics.")
            if moving:
                offset = float(spec["time"])
                if not np.isfinite(offset):
                    raise ValueError("Invalid playhead time.")
                arrival = round((offset + np.linalg.norm(delta) / rir.c) * FS)
                start_ix, end_ix = max(0, arrival - 1920), min(len(wet), arrival + 1920)
                wet = wet[start_ix:end_ix] if start_ix < end_ix else np.zeros((1, len(mics)), np.float32)
                if half is not None:
                    half = half[start_ix:end_ix] if start_ix < end_ix else np.zeros_like(wet)
            else:
                wet = wet[:data_samples]
                if half is not None:
                    half = half[:data_samples]
            baseline, mask = phat_response(wet, mics, rir.c, band, (ref, other), impulse=False)
            if half is not None and baseline is not None:
                compare, _ = phat_response(half, mics, rir.c, band, (ref, other), impulse=False, frame_mask=mask)
        result.update(baseline=baseline, half=compare, latency_ms=round((perf_counter() - start) * 1000, 1))
        if baseline is not None:
            result["srp_error"] = angular_delta(truth, baseline["srp"])
            if compare is not None:
                result["srp_error_half"] = angular_delta(truth, compare["srp"])
                result["srp_shift"] = angular_delta(baseline["srp"], compare["srp"])
        return result

    def random_paths(self, spec):
        room, mics, _, _, _, _, _ = scene_parameters(spec)
        duration = float(spec["duration"])
        source_speed, array_speed = coordinates(spec["speeds"], (2,), "Motion speeds")
        if not 0.25 <= duration <= 12 or not (0 <= source_speed <= 10 and 0 <= array_speed <= 10):
            raise ValueError("Motion requires 0.25–12 seconds and speeds of 0–10 m/s.")
        cfg = DatasetConfig(duration=duration, trajectory_points=36, static_probability=0,
                            source_max_speed=source_speed, array_max_speed=array_speed,
                            array_rotating=False, random_initial_orientation=False,
                            source_state="mobile", trajectory_types=("bezier",))
        rng = np.random.default_rng(int(spec["path_seed"]))
        paths = make_trajectories(rng, cfg, mics, room, source_count=1, noise_count=0)
        return {"source": paths["source_positions"][:, 0].round(4).tolist(),
                "array": paths["array_centers"].round(4).tolist()}

    @torch.no_grad()
    def render(self, spec):
        parameters = scene_parameters(spec)
        _, mics, _, _, _, _, _ = parameters
        pref = spec.get("audio", {})
        clip_id = pref.get("clip", "demo")
        if clip_id != "demo" and clip_id not in self.clips:
            raise ValueError("The uploaded speech clip expired. Choose the file again.")
        clip = self.demo if clip_id == "demo" else self.clips[clip_id]
        compare = bool(pref.get("fp16"))
        if compare and not self.fp16:
            raise ValueError("FP16 convolution needs the CUDA Triton OLA backend.")
        ref = int(spec["reference"])
        if not 0 <= ref < len(mics):
            raise ValueError("Choose a reference microphone within the array.")
        moving = bool(pref.get("motion"))
        if moving:
            poses = spec["poses"]
            if not 2 <= len(poses) <= 241:
                raise ValueError("Motion playback needs 2–241 RIR knots.")
            times = coordinates(spec["times"], (len(poses),), "RIR times")
            duration = float(times[-1])
            if not (times[0] == 0 and 0.25 <= duration <= 12 and np.all(np.diff(times) > 0)):
                raise ValueError("Motion needs increasing RIR knot times over 0.25–12 seconds.")
            n = round(duration * FS)
            if n > len(clip):
                # Keep the moving audition audible when the path outlasts the selected utterance.
                clip = np.tile(clip, (n + len(clip) - 1) // len(clip))[:n]
            else:
                clip = clip[:n]
            h, _ = self.response(parameters, poses)
        else:
            times = np.zeros(1)
            cached, _ = self.snapshot(spec, parameters)
            h = torch.as_tensor(cached.T.copy(), device=self.device)[None, None]
        window = pref.get("window", "hann")
        stride = int(pref.get("late_stride", 1))
        if window not in ("linear", "hann") or not 1 <= stride <= 12:
            raise ValueError("Choose Hann or linear OLA and a late stride of 1–12.")

        dry = np.array(clip, copy=True)
        fade = min(round(0.018 * FS), len(dry) // 2)
        if fade > 1:
            ramp = np.linspace(0, 1, fade)
            dry[:fade] *= ramp
            dry[-fade:] *= ramp[::-1]
        x = torch.as_tensor(dry, device=self.device)[None, :, None]
        options = {"window": window, "chunk_size": 8, "memory_budget_mb": 1024,
                   "late_ola_stride": stride, "ola_backend": "triton" if compare else "auto"}
        wet = dynamic_convolve_batch(x, h[None], times, FS, **options)[0].cpu().numpy()
        half = None
        metrics = None
        if compare:
            half = dynamic_convolve_batch(x, h[None], times, FS, precision="fp16", **options)[0].cpu().numpy()
            reference_channel, test_channel = wet[:, ref].astype(float), half[:, ref].astype(float)
            noise = test_channel - reference_channel
            reference_power = max(float(np.linalg.norm(reference_channel)), 1e-12)
            residual_power = max(float(np.linalg.norm(noise)), 1e-12)
            metrics = {"snr_db": float(20 * np.log10(reference_power / residual_power)),
                       "max_abs": float(np.abs(noise).max())}
        ident = uuid4().hex
        self.renders[ident] = wet, half, moving, len(dry), acoustic_key(spec, include_pose=not moving)
        if len(self.renders) > 4:
            self.renders.popitem(last=False)

        reference_wave = wet[:, ref]
        half_wave = half[:, ref] if half is not None else None
        wet_peak = max(np.abs(reference_wave).max(),
                       np.abs(half_wave).max() if half_wave is not None else 0, 1e-8)
        gain = 0.90 / wet_peak
        audio = {"fp32": sound(reference_wave * gain), "dry": sound(dry)}
        if half_wave is not None:
            audio["fp16"] = sound(half_wave * gain)
        return {"id": ident, "audio": audio, "motion_duration": len(dry) / FS, "metrics": metrics}
