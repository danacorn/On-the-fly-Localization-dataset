# Step-by-Step Guide: Build a Custom Preset, Tune for Your GPU, and Train

This guide walks through the full workflow from experimental specification to PyTorch training without modifying any library code:

1. **Part 1 — Build & Auto-Tune a Preset for Your Experiment and Hardware**
2. **Part 2 — Load the Preset and Integrate It Into a PyTorch Training Loop**

For the complete dictionary of every JSON field, see [`data_library/configs/README.md`](../data_library/configs/README.md) and [`data_library/configs/plan_all.json`](../data_library/configs/plan_all.json).

---

## Part 1: Build & Auto-Tune Your Own Preset

### Step 1 — Configure Corpus Paths (`config/paths.json`)

Create a `config/` directory in your project and copy [`data_library/configs/paths.json`](../data_library/configs/paths.json) into `config/paths.json`. Point it to your local audio directories (LibriSpeech, DNS noise, and optionally LOCATA):

```json
{
  "train": [
    "/path/to/LibriSpeech/train-clean-100",
    "/path/to/LibriSpeech/train-clean-360"
  ],
  "val": "/path/to/LibriSpeech/dev-clean",
  "test": "/path/to/LibriSpeech/test-clean",
  "noise": "/path/to/DNS-Challenge/datasets/noise",
  "locata": "/path/to/LOCATA"
}
```

*Paths are kept separate from acoustic/loader configs so you can share your experiment JSON across machines or publish it alongside a paper without leaking private server paths.*

---

### Step 2 — Declare Your Acoustic & Experimental Protocol (`config/my_experiment.json`)

Start from [`plan_all_preset.json`](../data_library/configs/plan_all_preset.json) (compact) or [`plan_all.json`](../data_library/configs/plan_all.json) (every inline field exposed). List the exact experimental parameters you report in a paper or benchmark:

```json
{
  "preset": "hybrid_native_5s",
  "renderer": "dynamic_otf",
  "paths": "paths.json",
  "mic_positions": [
    [-0.03,  0.03, 0.0],
    [ 0.03,  0.03, 0.0],
    [ 0.03, -0.03, 0.0],
    [-0.03, -0.03, 0.0]
  ],
  "scene": {
    "fs": 16000,
    "duration": 4.0,
    "sources": [1, 2, 3],
    "max_sources": 3,
    "directional_sources": 1,
    "room_min": [4.0, 4.0, 2.5],
    "room_max": [10.0, 8.0, 5.0],
    "abs_weights_min": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    "abs_weights_max": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "noise_mode_probabilities": [0.3333333333333333, 0.3333333333333333, 0.3333333333333333],
    "snr_time_variation_db": [0.0, 0.0],
    "trajectory_points": 40,
    "source_state": "mobile",
    "trajectory_types": ["bezier", "sinusoid", "linear"],
    "static_probability": 0.2,
    "source_max_speed": 1.5,
    "array_moving": true,
    "array_rotating": true,
    "array_max_speed": 0.35,
    "array_max_rotation_deg_s": 20.0,
    "activity_dropout_probability": 0.2,
    "ola_window": "hann",
    "direct_render_mode": "rir_ola"
  },
  "rir": {
    "backend": "hybrid",
    "late_policy": "native",
    "early_order": 2,
    "late_paths": 1024,
    "direct_jitter_fraction": 0.5,
    "common_jitter_samples": 0.1
  },
  "splits": {
    "train": {
      "mode": "otf",
      "count": 20000,
      "seed": 100,
      "t60": [0.2, 1.2],
      "white_snr": [-5.0, 20.0],
      "directional_snr": [-5.0, 20.0]
    },
    "val": {
      "mode": "otf",
      "count": 500,
      "seed": 102,
      "t60": [0.2, 1.2],
      "white_snr": [-5.0, 20.0],
      "directional_snr": [-5.0, 20.0]
    },
    "test": {
      "mode": "otf",
      "count": 1000,
      "seed": 101,
      "t60": [0.2, 1.5],
      "white_snr": [-10.0, 20.0],
      "directional_snr": [-10.0, 20.0]
    }
  },
  "loader": {
    "device": "cuda:0",
    "num_workers": 6,
    "pin_memory": true,
    "prefetch_factor": 2,
    "persistent_workers": false,
    "persistent_render_cache": false,
    "render": {
      "worker_start_method": "fork",
      "otf_mode": "dynamic_otf",
      "scene_grouping": "fft",
      "scene_microbatch_size": 8,
      "scene_memory_budget_mb": 6144,
      "renderer_model_reserve_mb": 4096,
      "source_chunk_size": 3,
      "conv_chunk_size": 40,
      "recipe_transport": "shared_memory",
      "render_prefetch_batches": 0
    },
    "rir_chunks": {
      "memory_budget_mb": 4096,
      "trajectory_chunk": 40,
      "path_chunk": 512
    },
    "splits": {
      "train": { "batch_size": 16, "shuffle": true, "drop_last": false },
      "val":   { "batch_size": 4,  "shuffle": false, "drop_last": false },
      "test":  { "batch_size": 4,  "shuffle": false, "drop_last": false }
    }
  },
  "training": {
    "accumulate_loader_batches": 2
  },
  "evaluation": {
    "datasets": ["simulated"]
  }
}
```

#### Checklist of Key Experimental & Hardware Knobs

| Category | Fields to Set | Practical Guidance |
| --- | --- | --- |
| **VRAM Budget for RIR & Renderer** | `loader.render.scene_memory_budget_mb`, `loader.rir_chunks.memory_budget_mb`, `loader.render.renderer_model_reserve_mb` | Reserve VRAM for your neural network + optimizer via `renderer_model_reserve_mb` (e.g. `4096`–`8192` MiB on a 24 GiB GPU, `2048`–`4096` MiB on a 12 GiB GPU). If a microbatch exceeds budget, the renderer automatically halves `scene_microbatch_size` without altering acoustics. |
| **Microphone Array** | `mic_positions` (`[M, 3]` in meters) | Any `M >= 2` geometry (linear, circular, planar, spherical, or omit to use the default 12-mic LOCATA Benchmark2 array). |
| **Speech & Sources** | `scene.fs`, `scene.duration`, `scene.sources`, `scene.max_sources`, `scene.directional_sources` | Set `max_sources >= max(sources)`. Label shapes automatically pad to `max_sources`. |
| **Room & Acoustics** | `scene.room_min/max`, `scene.abs_weights_min/max`, `splits.*.t60`, `splits.*.white_snr`, `splits.*.directional_snr` | Equal endpoints fix a condition (e.g. `"t60": [0.5, 0.5]`, `"white_snr": [10.0, 10.0]`). |
| **RIR Length Mode** | `loader.render.otf_mode`, `scene.fixed_rir_seconds` | `"dynamic_otf"` keeps exact natural tails (recommended default). `"tensor_otf"` + `"fixed_rir_seconds": 0.6` or `1.2` trades tail truncation for higher throughput. |
| **Optional Opt-in Speedups** | `loader.render.conv_precision`, `loader.render.late_ola_stride`, `loader.render.early_rir_seconds` | Default is exact `"fp32"` and `late_ola_stride=1`. Audition `"fp16"` or `late_ola_stride=2/4` in [`notebooks/speed_and_quality_comparison.ipynb`](../notebooks/speed_and_quality_comparison.ipynb) before enabling. |

#### Recommended Starting VRAM Budgets by GPU Size (Training + OTF Together)

| GPU VRAM | `renderer_model_reserve_mb` | `scene_memory_budget_mb` | `rir_chunks.memory_budget_mb` | Suggested `scene_microbatch_size` |
| ---: | ---: | ---: | ---: | ---: |
| **8 GiB** | 2048–3072 | 3072 | 2048 | 2–4 |
| **12 GiB** | 3072–4096 | 5120 | 4096 | 4–8 |
| **16 GiB** | 4096–6144 | 8192 | 6144 | 8–16 |
| **24 GiB** | 4096–8192 | 12288–16384 | 10240–14336 | 16–32 |

---

### Step 3 — Validate Your Experiment Config Before Tuning

Verify every resolved setting and confirm your corpus paths and GPU memory fit cleanly:

```bash
python -m data_library.check_data --config config/my_experiment.json --show-config
python -m data_library.check_data --config config/my_experiment.json --warmup 2 --steps 5
```

This prints the exact throughput (`scenes/s`, `ms/batch`), peak allocated/reserved GPU VRAM, and `last_render_stats` (confirming `ola_backend_actual="triton"`, `rir_scatter_backend_actual="triton"`, `prepared_tensor_batch=True`, and `memory_splits=[]`).

---

### Step 4 — Auto-Tune Your Preset for Your Target GPU (`autotune`)

Create a short tuning request JSON (`config/my_tuning.json`) that references your `my_experiment.json`. `autotune` holds all acoustic/experimental settings and your effective optimizer batch size strictly constant while searching execution knobs (`batch_size`, `scene_microbatch_size`, `scene_grouping`, `trajectory_chunk`, `path_chunk`, `rir_scatter_backend`, `num_workers`, `recipe_transport`, `prefetch_factor`, `render_prefetch_batches`) and verifying waveform/label equivalence against the single-scene reference (`rtol=1e-4, atol=2e-5`):

#### Option A — Fix a Specific Loader Batch Size (e.g., `batch_size = 16`)

```json
{
  "plan": "my_experiment.json",
  "renderer_model_reserve_mb": 4096,
  "batch": { "size": 16, "accumulate": 1 },
  "search": {
    "strategy": "coordinate",
    "batch_size": [16],
    "scene_microbatch_size": [4, 8, 16],
    "scene_grouping": ["fft", "input_order"],
    "trajectory_chunk": [25, 40],
    "path_chunk": [512, 1024],
    "num_workers": [2, 4, 6, 8],
    "prefetch_factor": [1, 2],
    "render_prefetch_batches": [0, 1],
    "warmup_scenes": 32,
    "measure_scenes": 128,
    "repeats": 2
  }
}
```

#### Option B — Let `autotune` Choose Both Loader Batch Size and Gradient Accumulation (Fixed Effective Batch = 32)

```json
{
  "plan": "my_experiment.json",
  "renderer_model_reserve_mb": 4096,
  "batch": { "size": 8, "accumulate": 4 },
  "search": {
    "strategy": "coordinate",
    "batch_size": [4, 8, 16, 32],
    "scene_microbatch_size": [4, 8, 16],
    "num_workers": [4, 6, 8],
    "warmup_scenes": 32,
    "measure_scenes": 128,
    "repeats": 2
  }
}
```

Run the tuner:

```bash
python -m data_library.autotune --config config/my_tuning.json --output tuned/my_gpu_b16
```

Or invoke it from Python:

```python
from data_library import tune_loader

if __name__ == "__main__":
    result = tune_loader("config/my_tuning.json", output="tuned/my_gpu_b16")
    print("Winner speed (scenes/s):", result.report["winner"]["scenes_per_second"])
    print("Recommended accumulate_loader_batches:", result.accumulate_loader_batches)
```

**What gets written into `tuned/my_gpu_b16/`:**
* `plan.json` — Entry-point plan linking `data.json`, `loader.json`, `paths.json`, `training`, and `evaluation`.
* `data.json` & `loader.json` — Portable acoustic and tuned runtime documents (zero corpus paths inside).
* `paths.json` — Relative corpus paths (can be overridden on another machine with `DataPlan.from_file(..., paths=...)`).
* `training_overrides.json` — Contains `{"accumulate_loader_batches": ...}` matching your target effective batch size.
* `report.json` — Full timing logs, peak VRAM, and `acoustic_check` (`max_waveform_abs_error` and `labels_equal: true`).

> **Shortcut for RTX 4090 users:** Pre-tuned verified presets for the standard 5 s, 12-mic benchmark—both overall fastest (`batch_size=64`) and per-batch-size (`1, 2, 4, 8, 16, 32`) for `dynamic` and `fixed_0p6s`—are already saved in [`data_library/configs/found_fastest_preset/`](../data_library/configs/found_fastest_preset/README.md).

---

## Part 2: Load Your Preset and Use It in a PyTorch Training Loop

### Step 1 — Load the Tuned Plan (or Any Pre-Tuned Preset)

```python
from data_library import DataPlan

# Option 1: Load your newly auto-tuned preset
plan = DataPlan.from_file("tuned/my_gpu_b16/plan.json", paths="config/paths.json")

# Option 2: Load a pre-tuned RTX 4090 preset for a specific batch size (e.g. batch_size=16)
# plan = DataPlan.from_file(
#     "data_library/configs/found_fastest_preset/by_batch_size/dynamic/b16/plan.json",
#     paths="config/paths.json",
# )

accum_steps = plan.training.get("accumulate_loader_batches", 1)
mic_positions = plan.mic_positions  # [M, 3] float32 numpy array (meters)
```

### Step 2 — Drop Into Your PyTorch Training Loop

Choose `loader.render.worker_start_method` for your environment. The Linux default is `fork`. Use `spawn` on Windows or macOS. If the parent already runs threads or CUDA, prefer `spawn` or `forkserver` where supported. Guard the entry point with `if __name__ == "__main__":` and use a `with` block to close the loader even when a loop ends early.

```python
import torch
from data_library import DataPlan


def train():
    plan = DataPlan.from_file("tuned/my_gpu_b16/plan.json", paths="config/paths.json")
    accum_steps = plan.training.get("accumulate_loader_batches", 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_your_model(num_mics=len(plan.mic_positions)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    with plan.loader("train", device=device) as train_loader, \
         plan.loader("val", device=device) as val_loader:

        for epoch in range(50):
            # Required every epoch: advances deterministic scene seeds, shuffle order,
            # and t60_curriculum (if configured).
            train_loader.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)

            for step, (audio, labels) in enumerate(train_loader, start=1):
                # audio: float32 [B, N, M] — already rendered on `device` (no CPU->GPU copy needed)
                # labels: dict of CPU tensors (pinned if pin_memory=True)
                doa = labels["doa"].to(device, non_blocking=True)            # [B, T, 2, S] (colatitude, azimuth)
                vad = labels["vad_sources"].to(device, non_blocking=True)    # [B, T, S]    (receiver-aligned VAD)
                num_sources = labels["num_sources"].to(device, non_blocking=True)  # [B]

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred = model(audio)
                    loss = compute_your_loss(pred, doa, vad, num_sources) / accum_steps

                scaler.scale(loss).backward()

                if step % accum_steps == 0 or step == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                if epoch == 0 and step == 1:
                    # Inspect active backends, microbatch grouping, and any memory splits
                    print("Render stats:", train_loader.last_render_stats)

            # Deterministic validation (shuffle=False, fixed val seed)
            val_loader.set_epoch(0)
            model.eval()
            with torch.no_grad():
                for audio, labels in val_loader:
                    pred = model(audio)
                    # ... compute validation metrics ...


if __name__ == "__main__":
    train()
```

### Step 3 — Inspect Returned Batch Shapes & Labels

Every loader batch yields `(audio, labels)`:

| Key | Shape & Dtype | Description |
| --- | --- | --- |
| `audio` | `float32 [B, N, M]` | Rendered multichannel mixture on `device`, peak-limited to `scene.peak_limit`. |
| `labels["doa"]` | `float32 [B, T, 2, S]` | Array-local source DOA in radians: index `0` = colatitude from `+z` (`[0, π]`), index `1` = azimuth from `+x` toward `+y` (`[-π, π]`). Padded/inactive sources are `NaN`. |
| `labels["vad_sources"]` | `float32 [B, T, S]` | Receiver-aligned voice activity fraction (`[0, 1]`) per label segment (`segment_length`, `segment_step`). |
| `labels["noise_doa"]` | `float32 [B, T, 2, D]` | Array-local directional noise DOA in radians. |
| `labels["noise_vad_sources"]` | `float32 [B, T, D]` | Receiver-aligned directional noise activity per segment. |
| `labels["white_snr_db"]` | `float32 [B, T]` | Segment-mean target white sensor noise SNR (dB). |
| `labels["directional_snr_db"]` | `float32 [B, T]` | Segment-mean target directional noise SNR (dB). |
| `labels["noise_mode"]` | `int64 [B]` | `0` = white only, `1` = white + directional, `2` = directional only. |
| `labels["num_sources"]` | `int64 [B]` | Active speech source count in each scene. |
| `labels["t60_s"]` | `float32 [B]` | Sampled room $T_{60}$ (seconds). |
| `labels["noise_exists"]` | `bool [B, D]` | Whether directional noise is active in each scene. |

### Step 4 — Optional: Freeze a Deterministic Saved Test Archive & Run the Included Example

For repeatable evaluation across multiple models or ablation runs, you can materialize the `val` or `test` split once as lossless `float32` `.npz` files with a SHA-256 manifest:

```python
from data_library import DataPlan, generate_saved_dataset

if __name__ == "__main__":
    plan = DataPlan.from_file("tuned/my_gpu_b16/plan.json", paths="config/paths.json")
    generate_saved_dataset(plan.dataset("test"), "datasets/saved_test_set", device="cuda", num_workers=4)
```

Then switch `"splits": {"test": {"mode": "saved"}}` and add `"archives": {"test": "datasets/saved_test_set"}` to `paths.json`—the exact same `plan.loader("test")` code reads the frozen archive transparently.

To test a complete working training & evaluation script (SpatialGRU + simulated & LOCATA evaluation) out of the box, see [`examples/training/README.md`](../examples/training/README.md):

```bash
python -m pip install ".[examples]"
python -m examples.training.run --plan tuned/my_gpu_b16/plan.json
```
