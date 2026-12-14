"""Render an inspectable scene with the same acoustics and labels as the dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfilt
from scipy.spatial.transform import Rotation

from data_library import DataPlan, DatasetConfig, MovingDataset
from data_library.simulation.dataset import _read_audio, _vad
from data_library.simulation.trajectory import resample_geometry

HERE = Path(__file__).resolve().parent
SPEECH_COLORS = ("#64eadc", "#b7a2ff", "#ff977e", "#79acf9", "#ed9fd5")


def local_path(value, base):
    return (base / Path(value).expanduser()).resolve()


def load_settings(path):
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("The scene configuration must be a JSON object.")
    return settings


def choose_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def read_clips(clips, root, samples, fs):
    speech = np.zeros((samples, len(clips)), np.float32)
    vad = np.zeros_like(speech)
    for speaker, parts in enumerate(clips):
        for part in parts:
            audio = _read_audio(str(local_path(part["file"], root)), fs)
            offset = round(float(part.get("offset", 0)) * fs)
            start = round(float(part["start"]) * fs)
            end = min(len(audio), offset + round(float(part.get("duration", len(audio) / fs)) * fs))
            if not (0 <= offset < end and 0 <= start < samples):
                raise ValueError(f"Clip placement or crop is outside the recording: {part['file']}")
            excerpt = audio[offset:end][: samples - start].copy()
            voiced = _vad(excerpt, fs)
            if not voiced.any():
                raise ValueError(f"No speech detected in {part['file']}")
            excerpt *= (0.085 * 10 ** (float(part.get("gain_db", 0)) / 20)
                        / np.sqrt(np.mean(excerpt[voiced > 0] ** 2)))
            fade = min(round(0.018 * fs), len(excerpt) // 2)
            if fade > 1:
                ramp = np.linspace(0, 1, fade)
                excerpt[:fade] *= ramp
                excerpt[-fade:] *= ramp[::-1]
            sl = slice(start, start + len(excerpt))
            speech[sl, speaker] += excerpt
            vad[sl, speaker] = np.maximum(vad[sl, speaker], voiced)
    return speech, vad


def directional_audio(samples, fs, seed, path=None):
    if path is not None:
        audio = _read_audio(str(path), fs)
        if len(audio) < samples:
            # Alternate direction at joins so a short sample does not click at the wrap.
            audio = np.concatenate((audio, audio[::-1]))
        return np.resize(audio, samples).astype(np.float32)
    rng = np.random.default_rng(seed)
    t = np.arange(samples) / fs
    band = butter(2, [150, 1700], btype="bandpass", fs=fs, output="sos")
    air = sosfilt(band, rng.standard_normal(samples))
    flutter = 0.58 + 0.27 * np.sin(2 * np.pi * 0.4 * t) + 0.13 * np.sin(2 * np.pi * 1.7 * t)
    fan = 0.18 * np.sin(2 * np.pi * 92 * t) + 0.06 * np.sin(2 * np.pi * 184 * t)
    return (air * flutter + fan).astype(np.float32)


def waypoint_geometry(geometry, keyframes, room, mics):
    """Use authored waypoint positions on the same RIR knots as a sampled scene."""
    knots = geometry["timestamps"]
    if len(knots) < 2:
        raise ValueError("Waypoints need at least two RIR knots.")
    progress = knots / knots[-1]

    def path(name, shape):
        values = np.asarray(keyframes[name], dtype=float)
        if values.ndim != len(shape) + 1 or values.shape[1:] != shape or len(values) < 2:
            raise ValueError(f"Invalid {name} waypoint shape; expected at least two frames of {shape}.")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} waypoints must be finite.")
        return PchipInterpolator(np.linspace(0, 1, len(values)), values, axis=0)(progress)

    center = path("array_xyz", (3,))
    euler = path("array_rpy_deg", (3,))
    rotations = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
    source = path("speech_xyz", geometry["source_positions"].shape[1:])
    noise = path("noise_xyz", geometry["noise_positions"].shape[1:])
    receivers = center[:, None] + np.einsum("kij,mj->kmi", rotations, mics)
    for points in (source, noise, receivers):
        if np.any(points <= 0) or np.any(points >= room):
            raise ValueError("All authored paths must stay inside the room.")
    return dict(geometry, array_centers=center, rotations=rotations, mic_positions=receivers,
                source_positions=source, noise_positions=noise)


def prepare(settings, base, device):
    index, epoch = int(settings.get("index", 0)), int(settings.get("epoch", 0))
    if settings.get("plan"):
        plan = DataPlan.from_file(local_path(settings["plan"], base))
        dataset = plan.dataset(settings.get("split", "train"))
        if not isinstance(dataset, MovingDataset):
            raise ValueError("Use an on-the-fly DataPlan split so geometry and audio stems are available.")
        return dataset, dataset.prepare(index, epoch), choose_device(device)

    scene = dict(settings.get("scene", {}))
    clips = settings.get("speech_tracks")
    if clips is not None:
        if not 1 <= len(clips) <= 5 or any(not parts for parts in clips):
            raise ValueError("Provide one to five nonempty speech tracks.")
        scene.update(sources=[len(clips)], synthetic_audio=True)
    elif scene.get("source_root"):
        root = scene["source_root"]
        scene["source_root"] = ([str(local_path(path, base)) for path in root]
                                if isinstance(root, list) else str(local_path(root, base)))

    noise_path = local_path(settings["noise_path"], base) if settings.get("noise_path") else None
    use_noise_corpus = noise_path is not None and noise_path.is_dir() and clips is None
    if use_noise_corpus:
        scene["noise_root"] = str(noise_path)
    elif noise_path is not None and not noise_path.is_file():
        raise ValueError("Supply an audio file or a noise folder with a speech corpus.")
    if "source_root" not in scene and not scene.get("synthetic_audio"):
        raise ValueError("Set a speech corpus folder, select an OTF DataPlan, or provide speech tracks.")

    defaults = dict(duration=8.0, sources=(3,), room_min=(8, 6, 3), room_max=(8, 6, 3),
                    t60=(0.45, 0.45), directional_snr=(12, 12), rir_rate_hz=10,
                    array_max_speed=0.55, array_max_rotation_deg_s=35, static_probability=0,
                    activity_dropout_probability=0, clean_silence=False,
                    ola_window="hann", conv_backend="vectorized", direct_render_mode="rir_ola",
                    rir={"backend": "hybrid", "late_policy": "native", "memory_budget_mb": 768})
    config = DatasetConfig(**(defaults | scene | {
        "directional_sources": 1,
        "noise_mode_probabilities": (0, 0, 1) if use_noise_corpus else (1, 0, 0),
    }))
    dataset = MovingDataset(config, mic_positions=settings.get("mic_positions"), device=device)
    recipe = dataset.prepare(index, epoch)
    n = len(recipe["dry_speech"])
    if clips is not None:
        audio_root = local_path(settings.get("audio_root", "."), base)
        recipe["dry_speech"], recipe["source_vad"] = read_clips(clips, audio_root, n, config.fs)
    if not use_noise_corpus:
        recipe["dry_directional"] = directional_audio(n, config.fs, recipe["seed"] + 67, noise_path)[:, None]
        recipe["noise_mode"] = 2
    if settings.get("waypoints") is not None:
        recipe["geometry"] = waypoint_geometry(
            recipe["geometry"], settings["waypoints"], recipe["room_size"], dataset.local_mics,
        )
    return dataset, recipe, device


def levels(audio, times, fs):
    width = max(1, round(0.035 * fs))
    values = []
    for t in times:
        start = min(len(audio) - 1, max(0, round(t * fs) - width // 2))
        block = audio[start:start + width]
        values.append(np.sqrt(np.mean(block ** 2)))
    return np.round(np.asarray(values), 5).tolist()


def waveform(audio, bins=150):
    return [round(float(np.max(np.abs(block), initial=0)), 4) for block in np.array_split(audio, bins)]


def pose_data(details, recipe, fs, duration):
    geometry = resample_geometry(details["geometry"], rir_rate_hz=30, duration=duration)
    times = geometry["timestamps"]
    samples = np.clip(np.rint(times * fs).astype(int), 0, len(details["sample_doa"]) - 1)

    def angles(values, i, vad=None):
        polar, az = values[samples, :, i].T
        v = np.zeros(len(samples)) if vad is None else vad[samples, i]
        return np.round(np.column_stack((np.rad2deg(az), 90 - np.rad2deg(polar), v)), 3).tolist()

    def pos(values):
        return np.round(values, 4).tolist()

    sources = []
    for i in range(recipe["dry_speech"].shape[1]):
        sources.append({
            "name": f"Speaker {i + 1:02}", "short": f"{i + 1:02}", "kind": "speech",
            "track": f"speaker-{i + 1}", "color": SPEECH_COLORS[i % len(SPEECH_COLORS)],
            "positions": pos(geometry["source_positions"][:, i]),
            "labels": angles(details["sample_doa"], i, details["sample_vad"]),
        })
    if recipe["noise_mode"] in (1, 2):
        count = geometry["noise_positions"].shape[1]
        for i in range(count):
            title = "Moving noise" if count == 1 else f"Moving noise {i + 1:02}"
            sources.append({
                "name": title, "short": "N" if count == 1 else f"N{i + 1}", "kind": "noise",
                "track": "noise", "color": "#ffc772", "positions": pos(geometry["noise_positions"][:, i]),
                "labels": angles(details["noise_sample_doa"], i),
            })
    return times, sources, {
        "positions": pos(geometry["array_centers"]), "mics": pos(geometry["mic_positions"]),
        "forward": pos(geometry["rotations"][:, :, 0]),
    }


def playlist(settings, duration, track_names):
    custom = settings.get("chapters")
    if custom is None:
        names = ["mix", *[name for name in track_names if name.startswith("speaker-")]]
        custom = [{"start": duration * i / len(names), "track": name} for i, name in enumerate(names)]
    if not custom or float(custom[0]["start"]) != 0:
        raise ValueError("Chapters must start at 0 seconds.")
    previous = -1
    result = []
    for chapter in custom:
        t, track = float(chapter["start"]), chapter["track"]
        if not previous < t < duration or track not in {"mix", *track_names}:
            raise ValueError("Chapters must use available tracks in increasing time order within the scene.")
        result.append({"start": t, "track": track})
        previous = t
    return result


def program_audio(chapters, stereo, fs):
    out = np.zeros_like(stereo["mix"])
    for i, chapter in enumerate(chapters):
        start = round(chapter["start"] * fs)
        end = round(chapters[i + 1]["start"] * fs) if i + 1 < len(chapters) else len(out)
        # Audition the already rendered stems. Each section gets short, click-free fades.
        segment = stereo[chapter["track"]][start:end].copy()
        if chapter["track"].startswith("speaker-"):
            mix_peak = np.max(np.abs(stereo["mix"]))
            peak = np.max(np.abs(segment), initial=0)
            segment *= min(2.0, max(1.0, 0.80 * mix_peak / max(peak, 1e-7)))
        fade = min(round(0.075 * fs), len(segment) // 2)
        if fade > 1:
            ramp = np.sin(np.linspace(0, np.pi / 2, fade))[:, None]
            segment[:fade] *= ramp
            segment[-fade:] *= ramp[::-1]
        out[start:end] = segment
    peak = np.max(np.abs(out), initial=0)
    return out * min(1.0, 0.84 / max(peak, 1e-7))


def render(settings, base, output, *, device="auto", export_audio=True):
    dev = choose_device(device)
    if dev == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    dataset, recipe, dev = prepare(settings, base, dev)
    cfg = dataset.config
    mixed, _, details = dataset.render(recipe, device=dev, return_details=True)
    duration = len(mixed) / cfg.fs
    times, sources, array = pose_data(details, recipe, cfg.fs, cfg.duration)
    mics = dataset.local_mics
    separations = np.linalg.norm(mics[:, None] - mics[None], axis=-1)
    np.fill_diagonal(separations, -1)
    first, second = np.unravel_index(separations.argmax(), separations.shape)
    pair = sorted([int(first), int(second)], key=lambda i: -mics[i, 1])
    wet = details["source_images"]
    stereo = {f"speaker-{i + 1}": wet[:, pair, i] for i in range(wet.shape[-1])}
    stereo["noise"] = details["directional_noise"][:, pair] + details["white_noise"][:, pair]
    stereo["mix"] = mixed[:, pair]
    peak = max(float(np.max(np.abs(audio))) for audio in stereo.values())
    playback_gain = 0.94 / max(peak, 1e-6)
    stereo = {name: audio * playback_gain for name, audio in stereo.items()}
    chapters = playlist(settings, duration, stereo.keys())

    output.mkdir(parents=True, exist_ok=True)
    tracks = {}
    for name, audio in stereo.items():
        filename = f"{name}.wav"
        sf.write(output / filename, audio, cfg.fs, subtype="PCM_16")
        tracks[name] = {"file": filename, "levels": levels(audio, times, cfg.fs), "waveform": waveform(audio)}
    if export_audio:
        sf.write(output / "array-mix.wav", mixed, cfg.fs, subtype="PCM_24")
        sf.write(output / "program.wav", program_audio(chapters, stereo, cfg.fs), cfg.fs, subtype="PCM_16")

    metadata = {
        "duration": duration, "room": recipe["room_size"].tolist(), "t60": recipe["t60"],
        "directional_snr": details["measured_directional_snr_db"],
        "sample_rate": cfg.fs, "microphones": len(mics), "stereo_mics": [i + 1 for i in pair],
        "rir": details["config"]["rir"]["backend"], "times": np.round(times, 5).tolist(),
        "sources": sources, "array": array, "tracks": tracks, "chapters": chapters,
        "credits": settings.get("credits", []), "credit_lines": settings.get("credit_lines", []),
        "array_audio": "array-mix.wav" if export_audio else None,
        "program_audio": "program.wav" if export_audio else None,
    }
    (output / "scene.json").write_text(json.dumps(metadata, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "scene.example.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--audio-root", type=Path, help="Override the root of authored speech clips")
    parser.add_argument("--plan", type=Path, help="Render one sample from an existing OTF DataPlan")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--epoch", type=int)
    args = parser.parse_args()
    config = args.config.resolve()
    settings = load_settings(config)
    for key in ("audio_root", "plan", "split", "index", "epoch"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = str(value.resolve()) if isinstance(value, Path) else value
    result = render(settings, config.parent, args.output, device=args.device)
    print(f"Rendered {result['duration']:.2f} s, {result['microphones']} microphones, "
          f"T60={result['t60']:.2f} s into {args.output.resolve()}")


if __name__ == "__main__":
    main()
