# RTX 4090 Tuned Fastest OTF Presets

Verified CUDA on-the-fly (OTF) plans measured on an **NVIDIA GeForce RTX 4090 (24 GiB)** for `5.0 s`, `16 kHz`, `12`-microphone moving-source and moving/rotating-array scenes (`sources=[1, 2]`, `T60=[0.2, 1.3] s`, `trajectory_points=50`, `ola_window="hann"`, `direct_render_mode="rir_ola"`, LibriSpeech `train-clean-100 + 360` + DNS noise).

Every lossless preset below was checked against the single-scene `torch` reference renderer (`max_abs_diff <= 3.0e-8`, bit-identical DOA/VAD labels). Full trial logs and mode sweeps live in [`summary.json`](summary.json).

## Directory Layout

* [`dynamic/plan.json`](dynamic/plan.json) — Overall fastest **natural-length RIR** (`dynamic_otf`, `scene_grouping="fft"`, worker `PreparedBatch`, fused Triton OLA): **244.2–249.8 scenes/s** at `batch_size=64` (up from `188.5 scenes/s` baseline).
* [`fixed_0p6s/plan.json`](fixed_0p6s/plan.json) — Overall fastest **fixed 0.6 s RIR horizon** (`tensor_otf`, reusable workspace, fused Triton OLA): **349.6–384.5 scenes/s** at `batch_size=64` (up from `294.4 scenes/s` baseline).
* `by_batch_size/dynamic/b{1,2,4,8,16,32}/plan.json` — Fastest verified natural-length preset for each common training batch size.
* `by_batch_size/fixed_0p6s/b{1,2,4,8,16,32}/plan.json` — Fastest verified 0.6 s fixed-horizon preset for each common training batch size.

## Per-Batch-Size Summary (RTX 4090)

| Batch Size | `dynamic` Lossless (sc/s) | `dynamic` Opt-in `2.2+2.3` (sc/s) | `dynamic` Winner Settings (`g / workers / rpf / group`) | `fixed_0p6s` Lossless (sc/s) | `fixed_0p6s` Opt-in `2.2+2.3` (sc/s) |
| ---: | ---: | ---: | --- | ---: | ---: |
| **1** | 112.3–114.0 | 102.0 | `g=1, w=4, rpf=1, input_order` | 131.5 | 121.7 |
| **2** | 131.9–136.9 | 129.3 | `g=2, w=4, rpf=0, input_order` | 135.5 | — |
| **4** | 162.6–173.2 | **198.0** | `g=4, w=6, rpf=1, input_order` | 190.1–196.5 | 189.6 |
| **8** | 199.4–205.6 | **203.6** (`2.3`) | `g=8, w=6, rpf=1, input_order` | 204.0 | — |
| **16** | 201.8–208.2 | **231.0** | `g=16, w=8, rpf=0, input_order` | 275.2–275.9 | 241.8 |
| **32** | 193.4–207.8 | **216.2** | `g=16, w=8, rpf=0, fft` | 339.2–344.9 | **352.6** |
| **64** | **244.2–249.8** | **270.4** | `g=32, w=8, rpf=0, fft` | **349.6–384.5** | **399.3** |

(`g` = `scene_microbatch_size`, `w` = `num_workers`, `rpf` = `render_prefetch_batches`.)

## Loading a Preset on Any Machine

All 14 plans use `persistent_workers=false`, `persistent_render_cache=false` and `render.worker_start_method="fork"` in their own `loader.json`. Choose `spawn` on Windows or macOS, or `spawn` or `forkserver` where supported for multithreaded parents. The benchmark tables and measurement files retain the original runs with `spawn` and persistent workers.

Pass your local `paths.json` (or a `DataPaths` mapping) when loading any preset directory so corpus locations match your filesystem:

```python
from data_library import DataPlan

plan = DataPlan.from_file(
    "data_library/configs/found_fastest_preset/by_batch_size/dynamic/b16/plan.json",
    paths="config/paths.json",
)
with plan.loader("train") as batches:
    batches.set_epoch(0)
    audio, labels = next(iter(batches))
```

When training a large model concurrently on the same GPU, set `loader.render.renderer_model_reserve_mb` (for example `2048`–`4096`) in `loader.json` so the renderer reserves VRAM headroom for model activations and optimizer state.

## Opt-in Approximate Acceleration Modes

All presets above default to **exact `fp32` full-rate convolution** (`conv_precision="fp32"`, `late_ola_stride=1`). You can opt into two approximate modes in `loader.render` (auditioned and visualized in [`notebooks/speed_and_quality_comparison.ipynb`](../../../notebooks/speed_and_quality_comparison.ipynb)):

* **FP16 cuFFT (`"conv_precision": "fp16"`)**: Runs block-scaled `float16`/`complex32` FFTs with single-pass RIR segmentation (`~52 dB` waveform SNR, ~50% lower FFT VRAM) while keeping direct-path SNR calibration in exact `fp32`.
* **Dual-Rate Late OLA (`"late_ola_stride": 2` or `4`, `"early_rir_seconds": 0.12`)**: Convolves direct + early reflections (`0–120 ms`) at all `K` trajectory knots and interpolates the diffuse late tail (`>120 ms`) across every `r`-th knot.
