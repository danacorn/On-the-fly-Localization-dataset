# On-the-fly Batch-Parallel Multichannel Moving-Source & Array Dataloader for PyTorch

A PyTorch data library for generating **moving multi-speaker, moving & rotating microphone-array spatial audio** on the fly during training—complete with receiver-aligned array-local **DOA** and **VAD** labels, deterministic epoch-reproducible seeds, bounded GPU memory budgeting, and automatic per-hardware preset tuning.

---

## Highlights

* **True 4-Axis GPU Parallelism (`M × K × S × B`):** Renders batched multi-microphone RIRs and emission-time overlap-add (OLA) convolution across microphones (`M`), trajectory knots (`K`), sources (`S`), and independent rooms/scenes (`B`) in a single parent CUDA context—while CPU workers handle audio decoding, WebRTC VAD, trajectories, labels, and shared-memory `PreparedBatch` host latents.
* **Deterministic Fused Triton Kernels:** Fused fractional windowed-sinc RIR scatter (`_fractional_scatter`, `_late_fractional_scatter`) and zero-atomic fused OLA (`window_blocks`, `pad_rir_blocks`, `sum_source_spectra_fused`, `overlap_add`) match the float32 PyTorch reference within `max_abs_diff <= 3e-8` (`>136 dB` SNR) with bit-identical labels.
* **Multiple Acoustic Backends & OTF Modes:** Built-in **`hybrid`** (exact shoebox ISM early reflections + stratified virtual late paths or calibrated diffuse tails), built-in **`fram`** (FRA-RIR-inspired random virtual images), and optional adapters for **`gpuRIR`** and **`torchRIR`**, supporting natural-length (`dynamic_otf` with `scene_grouping="fft"`), fixed-horizon (`fixed_otf`, `tensor_otf`), and opt-in approximate acceleration (`conv_precision="fp16"`, `late_ola_stride` dual-rate OLA).
* **Zero-Code Custom Presets & GPU Auto-Tuning:** Declare your own paper/experiment settings (VRAM budget, microphone array coordinates, clip duration, speaker counts, room/$T_{60}$/SNR ranges, trajectories) in JSON and let `data_library.autotune` measure, numerically verify, and export the fastest loader preset for your GPU.
* **Interactive Listening & Diagnostics Notebooks:** Inspect RIRs, Schroeder decay curves, audio mixtures, boosted residuals, STFT differences, and 12-mic 3D SRP-PHAT localization directly in JupyterLab.

---

## Quick Start

### 1. Install & Verify Without a Corpus

Install from this repository (Python `>= 3.10`, PyTorch with CUDA recommended):

```bash
python -m pip install .
python -m data_library.simple_test
```

Alternatively, copy `data_library/` directly into your project and install [`data_library/requirements.txt`](data_library/requirements.txt).

### 2. Run With Your Own Speech & Noise Corpora

Copy [`data_library/configs/plan_all_preset.json`](data_library/configs/plan_all_preset.json) and [`data_library/configs/paths.json`](data_library/configs/paths.json) into `config/`, set your local LibriSpeech / DNS noise paths in `config/paths.json`, and load batches in PyTorch:

```python
from data_library import DataPlan

if __name__ == "__main__":
    plan = DataPlan.from_file("config/plan_all_preset.json")
    with plan.loader("train") as batches:
        batches.set_epoch(0)
        audio, labels = next(iter(batches))
        # audio: float32 [B, N, M] on CUDA (or CPU)
        doa, vad = labels["doa"], labels["vad_sources"]
```

### Worker and cache settings

All presets default to `persistent_workers: false` and `persistent_render_cache: false`. Each pass stops its CPU workers and releases reusable rendering buffers at the end. You can enable either setting independently.

Choose `loader.render.worker_start_method` for your platform. The default is `fork` for Linux. Use `spawn` on Windows or macOS, or `spawn` or `forkserver` where supported if the parent already has threads or CUDA running. Set `num_workers` to `0` to run without worker processes. [Loader settings](data_library/configs/README.md)

### Optional SpatialGRU example

Set the `plan` path in [the run config](examples/training/configs/runs/default.json). From the repository root, install the example dependencies and start training.

```bash
python -m pip install ".[examples]"
python -m examples.training.run
```

The example validates each epoch and tests the best checkpoint. It shows terminal progress, releases unused CUDA memory between phases and processes LOCATA recordings longest first. [Configure LOCATA and optional torch.compile](examples/training/README.md)

---

## Browser demos

**Scene Explorer** lets you listen to moving scenes and solo individual speakers. **RIR Lab** lets you see and hear changes to impulse responses as you adjust the room, then save settings for reuse.

## Scene Explorer
[![Scene Explorer showing moving speakers, trajectories and DOA/VAD](assets/scene-explorer-demo.gif)](assets/scene-explorer-demo.gif) 

## RIR Lab
[![RIR Lab showing the room plan and live reference-microphone impulse response](assets/rir-lab-srp-gcc-demo_2.gif)](assets/rir-lab-srp-gcc-demo_2.gif) 

Run `python -m examples.scene_demo.serve` from the repository root. [Setup and usage](examples/scene_demo/README.md)

---

## Documentation & Guides

| Guide | What You Will Find |
| --- | --- |
| **[Step-by-Step Preset Builder, GPU Auto-Tuning & Training Guide](docs/CUSTOM_PRESET_AND_TRAINING_GUIDE.md)** | Declare your own VRAM budget, mic array, clip length, speaker count, room/$T_{60}$/SNR ranges, auto-tune for your GPU, and wire the resulting preset into a PyTorch training loop. |
| **[RIR Backends & OTF Architecture](docs/ARCHITECTURE_AND_BACKENDS.md)** | How `hybrid`, `fram`, `gpurir`, and `torchrir` work acoustically, and how `dynamic_otf`, `fixed_otf`, `tensor_otf`, `scene_grouping="fft"`, worker `PreparedBatch`, fused Triton OLA, and opt-in FP16 / dual-rate OLA work under the hood. |
| **[Configuration Reference](data_library/configs/README.md)** | Complete dictionary of every field in [`plan_all.json`](data_library/configs/plan_all.json), [`plan_all_preset.json`](data_library/configs/plan_all_preset.json), [`plan.json`](data_library/configs/plan.json), and renderer presets. |
| **[Pre-Tuned RTX 4090 Presets (Batch Sizes 1–64)](data_library/configs/found_fastest_preset/README.md)** | Ready-to-use verified plans for natural-length (`dynamic`) and fixed-horizon (`fixed_0p6s`) OTF across batch sizes `1, 2, 4, 8, 16, 32, 64`. |
| **[Interactive Notebooks](notebooks/README.md)** | Listen to generated moving scenes, compare RIR backends (`hybrid`, `fram`, optional `gpuRIR`/`torchRIR`), explore RIR augmentations, and audition lossless vs. opt-in FP16 / dual-rate OLA modes. |
| **[SpatialGRU Training & LOCATA Example](examples/training/README.md)** | End-to-end training example with gradient accumulation and simulated / LOCATA evaluation. |
| **[Optional External RIR Backends](data_library/simulation/external/README.md)** | Setup instructions for optional `gpuRIR` (seeded CUDA binding) and `torchRIR` (v3.0.1) adapters. |

---

## Reference Benchmarks (RTX 4090)

**Test environment:** Single **NVIDIA GeForce RTX 4090 (24 GiB)**, PyTorch `2.14.0+cu130`, Triton `3.8.0`, CPU recipe workers (`spawn`), **5.0 s**, **16 kHz**, **12-microphone** moving & rotating array, **1–2 moving speakers** + directional/sensor noise, $T_{60} \in [0.2, 1.3]\text{ s}$, `50` RIR trajectory knots, `ola_window="hann"`, `direct_render_mode="rir_ola"`, LibriSpeech (`train-clean-100 + 360`) + DNS noise.

All lossless entries below pass `check_acoustics` against the single-scene `torch` reference (`max_abs_diff <= 3e-8`, bit-identical DOA/VAD labels). Full trial reports are stored in [`data_library/configs/found_fastest_preset/summary.json`](data_library/configs/found_fastest_preset/summary.json).

| Loader Batch Size | `dynamic_otf` Lossless (scenes/s) | `dynamic_otf` Opt-in `FP16 + Dual-Rate r=4` (scenes/s) | `fixed_0p6s` (`tensor_otf`) Lossless (scenes/s) | Pre-Tuned Preset (`dynamic` / `fixed_0p6s`) |
| ---: | ---: | ---: | ---: | --- |
| **1** | 112.3–114.0 | 102.0 | 131.5 | [`dynamic/b1`](data_library/configs/found_fastest_preset/by_batch_size/dynamic/b1/plan.json) · [`fixed_0p6s/b1`](data_library/configs/found_fastest_preset/by_batch_size/fixed_0p6s/b1/plan.json) |
| **2** | 131.9–136.9 | 129.3 | 135.5 | [`dynamic/b2`](data_library/configs/found_fastest_preset/by_batch_size/dynamic/b2/plan.json) · [`fixed_0p6s/b2`](data_library/configs/found_fastest_preset/by_batch_size/fixed_0p6s/b2/plan.json) |
| **4** | 162.6–173.2 | 198.0 | 196.5 | [`dynamic/b4`](data_library/configs/found_fastest_preset/by_batch_size/dynamic/b4/plan.json) · [`fixed_0p6s/b4`](data_library/configs/found_fastest_preset/by_batch_size/fixed_0p6s/b4/plan.json) |
| **8** | 199.4–205.6 | 203.6 *(Dual-Rate)* | 204.0 | [`dynamic/b8`](data_library/configs/found_fastest_preset/by_batch_size/dynamic/b8/plan.json) · [`fixed_0p6s/b8`](data_library/configs/found_fastest_preset/by_batch_size/fixed_0p6s/b8/plan.json) |
| **16** | 201.8–208.2 | 231.0 | 275.2 | [`dynamic/b16`](data_library/configs/found_fastest_preset/by_batch_size/dynamic/b16/plan.json) · [`fixed_0p6s/b16`](data_library/configs/found_fastest_preset/by_batch_size/fixed_0p6s/b16/plan.json) |
| **32** | 193.4–207.8 | 216.2 | 339.2–344.9 | [`dynamic/b32`](data_library/configs/found_fastest_preset/by_batch_size/dynamic/b32/plan.json) · [`fixed_0p6s/b32`](data_library/configs/found_fastest_preset/by_batch_size/fixed_0p6s/b32/plan.json) |
| **64** *(peak)* | **244.2–249.8** | **270.4** | **349.6–384.5** *(399.3 opt-in)* | [`dynamic`](data_library/configs/found_fastest_preset/dynamic/plan.json) · [`fixed_0p6s`](data_library/configs/found_fastest_preset/fixed_0p6s/plan.json) |

*Performance depends on GPU architecture, VRAM, CPU cores, storage speed, clip duration, microphone count, and $T_{60}$ range. Run `python -m data_library.autotune` to tune for your own hardware and workload.*

*In fixed_0p6s mode, \(T_{60}\) is still sampled randomly, and each RIR is truncated or zero-padded to a fixed length of 0.6 seconds.*

---

## Notebooks

Install notebook extras (`python -m pip install ".[notebooks]"`) and open `notebooks/` in JupyterLab:

* [`notebooks/data_tutorial.ipynb`](notebooks/data_tutorial.ipynb) — Hear mixtures and separated components, inspect moving trajectories and DOA/VAD labels, and compare OTF vs. saved datasets.
* [`notebooks/acoustic_models_listening.ipynb`](notebooks/acoustic_models_listening.ipynb) — Compare `hybrid` and `fram` (and optional external `gpuRIR`/`torchRIR`) on matched moving geometry, early/late transitions, and Schroeder decay curves.
* [`notebooks/rir_augmentation_lab.ipynb`](notebooks/rir_augmentation_lab.ipynb) — Explore FRAM gain/polarity controls, Hybrid wall reflections, $T_{60}$-scaled path density, and per-scene `rir_ranges`.
* [`notebooks/speed_and_quality_comparison.ipynb`](notebooks/speed_and_quality_comparison.ipynb) — Compare RTX 4090 batch scaling, audition A/B audio and `+24 dB` boosted residuals for lossless vs. opt-in FP16 / dual-rate OLA, and verify STFT differences, moving RMS envelopes, and 12-mic 3D SRP-PHAT DOA tracking.

---

## Acknowledgments, References & Third-Party Licenses

This codebase builds on, draws substantial inspiration from, and interoperates with the following open-source projects, papers, and public speech/spatial-audio corpora. **All third-party datasets and optional external RIR simulators must be obtained separately and remain governed by their respective upstream licenses.**

### Acoustic Simulation & Spatial Audio References

* **icoDOA** — Heavily inspired the moving-source spatial audio data-generation workflow, trajectory/label framing, and DOA training/evaluation setup:
  > D. Diaz-Guerra, A. Miguel, and J. R. Beltran, *"Direction of Arrival Estimation of Sound Sources Using Icosahedral CNNs,"* IEEE/ACM Transactions on Audio, Speech, and Language Processing (TASLP), 2023. ([GitHub: `DavidDiazGuerra/icoDOA`](https://github.com/DavidDiazGuerra/icoDOA))
* **gpuRIR** — Heavily inspired our GPU shoebox ISM formulation, diffuse-tail handling, and moving-trajectory rendering design, and supported as an optional external backend adapter:
  > D. Diaz-Guerra, A. Miguel, and J. R. Beltran, *"gpuRIR: A python library for room impulse response simulation with GPU acceleration,"* Multimedia Tools and Applications, vol. 80, pp. 5653–5671, 2021. ([GitHub: `DavidDiazGuerra/gpuRIR`](https://github.com/DavidDiazGuerra/gpuRIR))
* **FRA-RIR** — Our built-in `fram` backend closely references the Fast Random Approximation mechanism for multi-channel room impulse responses:
  > Y. Luo and J. Yu, *"FRA-RIR: Fast Random Approximation of the Image-source Method,"* Proc. INTERSPEECH, 2023. ([GitHub: `yluo42/FRA-RIR`](https://github.com/yluo42/FRA-RIR))
* **torchRIR** — Referenced for PyTorch-native ISM + Gaussian diffuse-tail simulation and supported as an optional external backend adapter (v3.0.1):
  > `torchrir` — PyTorch Room Impulse Response Simulation Toolkit. ([GitHub: `taishi-n/torchrir`](https://github.com/taishi-n/torchrir) / [PyPI](https://pypi.org/project/torchrir/))

### Benchmarks & Public Audio Corpora

* **LOCATA Challenge** — Default 12-microphone array geometry (`BENCHMARK2`) and real-world moving-source/moving-array evaluation benchmark:
  > C. Evers, H. W. Löllmann, H. Mellmann, A. Schmidt, H. Barfuss, P. A. Naylor, and W. Kellermann, *"The LOCATA Challenge: Acoustic Source Localization and Tracking,"* IEEE/ACM Transactions on Audio, Speech, and Language Processing, vol. 28, pp. 1620–1643, 2020. ([LOCATA Dataset](https://www.locata.lms.tf.fau.de/))
* **LibriSpeech** — Default clean speech corpus (`train-clean-100`, `train-clean-360`, `dev-clean`, `test-clean`; CC BY 4.0):
  > V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, *"Librispeech: An ASR corpus based on public domain audio books,"* Proc. IEEE ICASSP, 2015. ([OpenSLR SLR12](https://www.openslr.org/12/))
* **DNS Challenge** — Default directional/environmental noise corpus:
  > C. K. A. Reddy et al., *"The INTERSPEECH 2020 Deep Noise Suppression Challenge: Datasets, Subjective Testing Framework, and Challenge Results,"* Proc. INTERSPEECH, 2020. ([GitHub: `microsoft/DNS-Challenge`](https://github.com/microsoft/DNS-Challenge))

### Additional Core Dependencies

* Built on [PyTorch](https://pytorch.org/), [Triton](https://triton-lang.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [SoundFile](https://github.com/bastibe/python-soundfile), and [py-webrtcvad](https://github.com/wiseman/py-webrtcvad).

---

## Testing

```bash
python -m pip install ".[test,examples]"
python -m pytest examples/tests/
```
