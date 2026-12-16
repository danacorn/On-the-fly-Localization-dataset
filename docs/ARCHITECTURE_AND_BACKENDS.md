# Acoustic RIR Backends & On-the-Fly Rendering Architecture

This document explains how the library simulates moving multi-microphone room acoustics and how its on-the-fly (OTF) batch-parallel rendering modes execute on CPU workers and a single parent GPU.

---

## 1. End-to-End Pipeline: CPU Workers + Parent GPU Renderer

PyTorch `DataLoader` workers run in separate CPU processes and **never** initialize a CUDA context. All acoustic GPU synthesis runs in the parent process under a bounded VRAM envelope:

```text
  CPU DataLoader Workers (num_workers >= 1, fork / spawn / forkserver)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Deterministic scene seed: blake2b + SeedSequence(seed,epoch,idx) │
  │ 2. Sample room, T60, wall absorption, trajectories, SNRs            │
  │ 3. Decode & crop dry speech / directional noise + WebRTC VAD        │
  │ 4. Precompute receiver-aligned DOA/VAD labels & white-noise draws   │
  │ 5. Pack shared-memory PreparedBatch + prepare_rir_host() RNG latents│
  └───────────────────────────────┬─────────────────────────────────────┘
                                  │ Single shared-memory storage handle
                                  ▼
  Parent Process (Single CUDA Context, ParentRenderLoader)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Group compatible scenes (fft-size grouping or input_order)       │
  │ 2. Batched RIR generation on [B, K, S, M, L] (Triton fused scatter) │
  │ 3. Batched emission-time OLA convolution (Triton fused OLA + cuFFT) │
  │ 4. Direct-path active-power SNR calibration & peak limiting         │
  │ 5. Return audio [B, N, M] (float32 on CUDA) + collated label dict   │
  └─────────────────────────────────────────────────────────────────────┘
```

**Why this split matters:**
* **Reproducibility across worker counts:** Every scene draws its random numbers from an explicit `(seed, epoch, index, split)` `SeedSequence`, independent of worker count, scheduling order, or batch size.
* **Worker startup.** The parent starts CPU workers before its render thread and owns the CUDA context. With `fork`, each child calls `gc.freeze()` at initialization to keep its cyclic garbage collector from finalizing inherited LLVM/Triton objects. New objects created in the worker still undergo collection. This cannot protect against locks inherited from other threads. Prefer `spawn` or `forkserver` where supported if threads or CUDA are already running.
* **End of a pass.** Workers stop and the loader releases reusable render buffers by default. `persistent_workers` and `persistent_render_cache` control reuse between passes independently. PyTorch can still reserve freed GPU memory for later allocations.
* **Zero-copy worker handoff:** Large audio, geometry, and precomputed host RIR latents are packed into a single 64-byte-aligned shared-memory tensor (`PreparedBatch`) so only one file descriptor crosses the process boundary per batch.

---

## 2. RIR Backends & Acoustic Mechanisms

The acoustic model is selected via `rir.backend` (and `rir.late_policy`). All built-in models follow the physical free-field pressure scaling $1 / (4\pi d)$, express positions in meters and time in seconds, and apply smooth, topology-bounded sub-sample TOA jitter so identical coordinates produce consistent delays across trajectory updates.

### 2.1 `hybrid` (Recommended Default for Fast Batched GPU OTF)

`hybrid` combines exact shoebox **Image Source Method (ISM)** early reflections with a deterministic, physically calibrated late reverberant tail:

1. **Direct path & early reflections:**
   * Exact 3D shoebox mirror images are computed up to `early_order` (default `2`, or full wall-to-handoff coverage via `hybrid_early_coverage="to_handoff"`).
   * Six wall absorption weights (`scene.abs_weights_min` / `abs_weights_max`, ordered `[x-, x+, y-, y+, z-, z+]`) are converted into Eyring reflection coefficients $\beta_1 \dots \beta_6$ calibrated to match the sampled room dimensions and target $T_{60}$.
   * Each path's arrival delay is rendered with a normalized Hann-windowed sinc fractional-delay filter (`fractional_taps=9`).
2. **Late reverberation (`late_policy`):**
   * **`native` (default, full GPU scene-batching supported):** Places `late_paths` (default `1024`) virtual late image sources per source using stratified (or `iid`) arrival-time sampling over `[late_start_seconds, tail]`, where `tail = T60 * tail_db / 60` (`80 dB` $\approx 1.33 \times T_{60}$). Amplitudes follow the exponential decay rate $\ln(1000) / T_{60}$ normalized to the room constant's diffuse energy. Because virtual source vectors remain fixed in the room while the real source and array move along all $K$ knots, late paths maintain physically coherent motion without regenerating independent noise at every knot. A fused Triton kernel (`_late_fractional_scatter`) evaluates image distances, decay adjustments, and sinc scatter in GPU registers in a single launch. Optional `hybrid_late_gaussian_fraction` blends a calibrated Gaussian diffuse tail after 50 ms; optional `hybrid_late_paths_reference_t60` or `hybrid_late_paths_min` varies late path density with $T_{60}$.
   * **`torch_diffuse` / `gpu_diffuse` (scene-level renderer):** Replaces the virtual late paths after `late_handoff_seconds` (default `50 ms`) with an energy-calibrated Gaussian (`torch_diffuse`, with `late_crossfade_ms` cos/sin crossfade) or unit-variance logistic (`gpu_diffuse`) diffuse tail. Supports `late_spatial_mode="independent"` or `"plane_waves"` (`late_plane_waves=12` spatially correlated room-frame plane waves).
3. **TOA augmentation:**
   * Direct delay per path is $f_s \cdot d / c + \text{common} + \text{direct\_jitter\_fraction} \cdot \text{differential}$, where the differential bound is automatically capped by both array geometry (`jitter_angle_deg`) and phase tolerance (`jitter_phase_deg` at `jitter_frequency_hz`). Inspect exact bounds for any custom microphone array via `data_library.simulation.acoustics.jitter_recommendation(mic_positions)`.

### 2.2 `fram` (Inspired by FRA-RIR)

`fram` implements a fast random approximation inspired by **FRA-RIR** (Luo & Yu, INTERSPEECH 2023), replacing deterministic high-order shoebox enumeration with randomly placed virtual images:

* Draws `N` virtual images uniformly from `fram_images` (default `[1024, 4096]`), preserving each image's latent parameters across the moving trajectory.
* Perturbs each image's effective reflection count by $u \cdot \rho^\tau$ where $u \sim \mathcal{U}(\text{fram\_a}, \text{fram\_b})$ and $\rho$ is the image-to-direct distance ratio, bounded by `fram_gain_budget_db`.
* Supports configurable reflection polarity (`fram_polarity`: `"per_mic"`, `"shared"`, or `"positive"` with `fram_negative_probability`), optional 1st-order geometric wall anchors (`fram_early="wall_anchored"`), energy normalization (`fram_energy_reference_images=3072`), and optional `gpu_diffuse` / `torch_diffuse` late tails (`fram_sampling="early_focused"`).
* Runs through the single-scene renderer (`scene_render_mode` falls back to per-scene execution automatically, reported in `last_render_stats["fallback_reason"]`).

### 2.3 Optional External Backends (`gpurir` and `torchrir`)

For controlled cross-simulator validation and multi-backend training (`rir_mix`), the library includes adapters for two external ISM packages (installed separately; see [external backend setup](../data_library/simulation/external/README.md)):

* **`gpurir`:** Calls CUDA `gpuRIR.simulateRIR` (Sabine reflection coefficients + logistic diffuse tail) and optionally `gpuRIR.simulateTrajectory` (`conv_backend="gpurir"`, `ola_window="rectangular"`). Requires the seeded binding built by `build_seeded_gpurir.py` for deterministic OTF replay.
* **`torchrir`:** Calls `torchRIR` (v3.0.1, Sabine ISM + Gaussian diffuse tail, `reference_fractional_taps=81`), automatically rescaling its $1/r$ pressure convention to $1/(4\pi r)$.
* **Sabine validity note:** For external Sabine backends, wall absorption $\alpha_i = \frac{24 \ln(10) V w_i}{c \, T_{60} \sum_j S_j w_j}$ must satisfy $\alpha_i \le 1$ on every wall. If a room is very large with a very short $T_{60}$ and uneven `abs_weights`, raise the minimum $T_{60}$ (e.g. `0.25–0.45 s`) or tighten `abs_weights_min`.

### 2.4 Backend Comparison

| Backend / Policy | Early Reflections | Late Reverberation | GPU Scene Batching (`B` axis) | External Dep. | Typical Use Case |
| --- | --- | --- | --- | --- | --- |
| **`hybrid` / `native`** | Exact shoebox ISM (`early_order`) | 1,024 stratified virtual late paths (Triton fused) | **Yes (fastest)** | None | Primary high-throughput OTF training |
| **`hybrid` / `torch_diffuse`** | Exact ISM to handoff (`to_handoff`) | Calibrated Gaussian tail (+ optional plane waves) | No (per-scene) | None | Exact room early geometry + smooth diffuse tail |
| **`fram` / `native`** | Direct + random signed virtual images | Same random image pool | No (per-scene) | None | FRA-RIR-style randomized acoustic augmentation |
| **`fram` / `gpu_diffuse`** | 6 wall anchors + early-focused random images | Calibrated logistic diffuse tail | No (per-scene) | None | Controlled early density + smooth long tails |
| **`gpurir`** | External CUDA `gpuRIR` ISM | External `gpuRIR` logistic tail | No (per-scene) | `gpuRIR` | Reference comparison / `rir_mix` |
| **`torchrir`** | External `torchRIR` ISM (81-tap sinc) | External `torchRIR` Gaussian tail | No (per-scene) | `torchrir` | Reference comparison / `rir_mix` |

### 2.5 Per-Scene Augmentation (`rir_ranges`, `rir_mix`, `t60_curriculum`)

* **`splits.train.rir_ranges`:** Samples selected scalar RIR controls (e.g., `direct_jitter_fraction`, `common_jitter_samples`, `late_level_db`, `fram_tau`) uniformly per scene from `[min, max]`. Leave `{}` on `val`/`test` for fixed evaluation acoustics. Note that per-scene RIR parameter changes invoke the single-scene renderer.
* **`splits.train.rir_mix`:** Rotates across two or more RIR backend overrides within each training batch (for example mixing `hybrid` and `fram`) while keeping deterministic per-scene seeds.
* **`splits.train.t60_curriculum`:** Linearly ramps the training $T_{60}$ range from `start_range` at epoch 0 up to the full `splits.train.t60` range by `ramp_epochs`.

---

## 3. On-the-Fly Rendering Modes & Parallel Execution

### 3.1 `dynamic_otf` vs. `fixed_otf` vs. `tensor_otf`

All three modes render identical physical reflection paths; they differ only in **RIR length handling** and **buffer/collation policy**:

| Mode (`loader.render.otf_mode`) | RIR Length Horizon | GPU Buffer Reuse | Worker Collation | When to Choose |
| --- | --- | --- | --- | --- |
| **`dynamic_otf`** | **Natural length per scene** (`tail_db=80 dB` + propagation delay, zero tail truncation) | Per-call allocation (variable `L`) | Auto `PreparedBatch` (`prepare_rir_host`) when batched `hybrid/native` + `num_workers > 0` + `shared_memory` | **Default for full acoustic fidelity** across wide $T_{60}$ ranges (e.g., `0.2–1.3 s`) |
| **`fixed_otf`** | Fixed `round(fs * fixed_rir_seconds)` (shorter rooms zero-padded, longer tails cropped) | Optional flat reusable RIR + OLA workspace (`fixed_reuse_buffers=true`) | Auto `PreparedBatch` when batched `hybrid/native` + `num_workers > 0` + `shared_memory` | Fixed-horizon experiments where predictable memory and suffix-pruned late paths are desired |
| **`tensor_otf`** | Fixed `round(fs * fixed_rir_seconds)` | Reusable flat RIR + OLA workspace (`fixed_reuse_buffers=true`) | Always fixed-capacity `PreparedBatch` (`tensor_fixed_capacity=true`, even at `num_workers=0`) | **Maximum throughput** when a fixed horizon (e.g. `0.6 s` or `1.2 s`) is acceptable |

### 3.2 FFT-Size Scene Grouping (`scene_grouping`)

In `dynamic_otf`, each scene has a different natural RIR length $L_i$ (e.g., `~4,500` taps at $T_{60}=0.2\text{ s}$ vs. `~29,000` taps at $T_{60}=1.3\text{ s}$):
* **`scene_grouping="input_order"`:** Batches consecutive scenes `[0..g-1]`, padding the entire microbatch to the longest RIR in that slice.
* **`scene_grouping="fft"`:** Groups scenes inside the loader batch that share the same power-of-two FFT size (`8192`, `16384`, `32768`), runs each group with its smaller FFT, and scatters results back into the **exact original batch order**. This eliminates wasted FFT work on short rooms with zero acoustic difference (especially effective at `batch_size >= 16`).

### 3.3 Fused Triton OLA & Worker `PreparedBatch` (Lossless Default)

On CUDA `float32` (with Triton installed), `ola_backend="auto"` runs four deterministic kernels in `data_library/simulation/fused_ola.py`:
1. **`window_blocks`:** Gathers emission-time linear or Hann windows directly into contiguous `[B, Kc, S, nfft]` FFT buffers (eliminating intermediate masked copies and transposes).
2. **`pad_rir_blocks`:** Zero-pads strided RIR slices `[B, Kc, S, M, L]` to `[B, Kc, S, M, nfft]` in a single pass without pre-zeroing the buffer (`fill_` + `copy_` collapsed to one write).
3. **`sum_source_spectra_fused`:** Contracts `xf[B, Kc, S, F]` and `hf[B, Kc, S, M, F]` directly into `yf[B, Kc, M, F]` in one pass (saving multi-GiB intermediate spectrum traffic when `S >= 2`).
4. **`overlap_add`:** Each thread block iterates only over knots overlapping its `[t0, t0 + BLOCK_T)` tile and writes directly to the final `[B, N, M]` layout with **zero floating-point atomics** (making the fused OLA path bit-deterministic and removing scatter index buffers and the final transpose).

Combined with worker-side `PreparedBatch` (`prepare_rir_host` running per-room reflection coefficients and 1,024-path RNG latents in CPU workers), end-to-end `dynamic_otf` throughput on RTX 4090 rises from `188.5 scenes/s` to **`244.2–249.8 scenes/s`** (`max_abs_diff <= 3e-8`, identical labels), and `fixed_0p6s` (`tensor_otf`) rises from `294.4 scenes/s` to **`349.6–384.5 scenes/s`**.

### 3.4 Parallel Axes, GPU Saturation & Batch Decoupling

The batched renderer parallelizes across four axes simultaneously (`parallel_level=3`):
$$\text{Work per microbatch} \propto B_{\text{micro}} \times K \times S \times M \times N_{\text{FFT}}$$

For a single 5-second, 12-microphone, 50-knot, 2-source scene, there are already $50 \times 2 \times 12 = 1{,}200$ concurrent 16k–32k FFT transforms. Consequently:
* From `B=1` to `B=8..32`, GPU compute and HBM bandwidth rapidly saturate, dropping amortized cost from `~8.9 ms/scene` down to `~4.0 ms/scene` (`dynamic_otf`) or `~2.6 ms/scene` (`fixed_0p6s`).
* Beyond saturation, doubling the batch size doubles total wall time per batch while keeping `ms/scene` nearly flat (which is expected hardware scaling—not a parallelization bug).
* **Decoupling loader batch, microbatch, and optimizer batch:**
  * `loader.splits.train.batch_size` = scenes returned per `next(iter(loader))` (what your model sees in one forward pass).
  * `loader.render.scene_microbatch_size` = maximum scenes rendered simultaneously on GPU (automatically split in half on memory pressure without changing acoustics).
  * `training.accumulate_loader_batches` = number of loader batches accumulated per optimizer step (`effective_batch = batch_size * accumulate_loader_batches`).

### 3.5 Direct-Path Rendering & Moving SNR Calibration

SNR for both sensor white noise and directional noise is calibrated against the **active-frame power of the rendered moving direct speech** (`active_power_batch`, matching the legacy 512-sample frame rule >1% of per-mic peak):
* **`direct_render_mode="rir_ola"` (fast default in high-throughput presets):** Convolves dry speech with the direct-only RIR using emission-time OLA.
* **`direct_render_mode="samplewise"`:** Evaluates continuous per-sample fractional delays (`render_direct_batch`) for maximum time-of-arrival smoothness on rapid trajectories.

### 3.6 Opt-In Approximate Acceleration Modes (`2.2` & `2.3`)

Both modes are **disabled by default** (`conv_precision="fp32"`, `late_ola_stride=1`) so standard presets are strictly float32-lossless:

1. **FP16 cuFFT (`loader.render.conv_precision="fp16"`):**
   * Normalizes each scene's signal blocks and RIR segments using overflow-proof peak/$L_1$ scaling, partitions long RIRs into single-pass `<=16,384`-point cuFFT segments, runs `rfft` / spectrum contraction / `irfft` in `float16` / `complex32`, and rescales into `float32` inside `overlap_add`.
   * Cuts transient FFT VRAM by ~50% while maintaining **`~52 dB` waveform SNR** (`<0.01 dB` moving RMS envelope RMSE, identical 12-mic SRP-PHAT DOA tracking). Direct-path SNR calibration (`dp`) stays in exact `fp32`.
2. **Dual-Rate Late OLA (`loader.render.late_ola_stride > 1`, `early_rir_seconds=0.12`):**
   * Splits each RIR at `early_rir_seconds` (e.g., `120 ms`). Direct sound and all geometric early reflections (`0–120 ms`) are convolved at **all $K$ trajectory knots** using a short `8,192`-point FFT.
   * Only the diffuse late reverberant tail (`>=120 ms`) is convolved on every `late_ola_stride`-th knot (always retaining the first and last knot) with wider partition-of-unity Hann crossfade windows, then delayed by `+early_rir_seconds` during `overlap_add`.
   * Preserves exact direct-path SNR, early reflections, short-time energy envelope, and 3D SRP-PHAT localization while trading diffuse late-tail phase fidelity for up to **`270.4 scenes/s`** (`dynamic_otf`) and **`399.3 scenes/s`** (`fixed_0p6s`) when combined with `fp16`.
   * **Listen & inspect before enabling:** Run [`notebooks/speed_and_quality_comparison.ipynb`](../notebooks/speed_and_quality_comparison.ipynb) to audition A/B audio and `+24 dB` boosted residuals on moving scenes.
