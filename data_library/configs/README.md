# Configuration reference

| Start with | What it contains |
| --- | --- |
| [`plan_all_preset.json`](plan_all_preset.json) | Scene and renderer presets plus paths, duration, room and noise ranges, per-split counts, workers, batch size, accumulation and evaluation targets. |
| [`plan_all.json`](plan_all.json) | The same setup with every supported inline field written out, including the microphone coordinates and advanced RIR and loader controls. |
| [`plan.json`](plan.json) | A short example of overriding a scene profile. |

The full template lists each field once. Its values are a working example. Use this reference for the allowed values and the effect of each setting. Copy a plan into your project and update its paths. If it uses a separate path file, copy that file beside it.

## How a plan is resolved

`DataPlan.from_file("config/plan_all_preset.json")` reads [scene defaults](defaults/scene.json) and [loader defaults](defaults/loader.json), applies the named scene `preset`, applies the named `renderer` if supplied, then applies the fields written in your plan. Nested objects merge by key. Arrays and scalar values are replaced as a unit. Each `plan.loader(split, ...)` can override `batch_size`, `num_workers`, `device` and the sampler's `shuffle_seed` for that loader instance.

| Top-level key | What it controls |
| --- | --- |
| `preset` | Scene and RIR profile name, including any loader defaults for that profile. `DataPlan.presets()` lists the names. Omit it to use `fram_native`. |
| `renderer` | Optional renderer preset name or `null`. Loads the flat execution preset into the corresponding `scene`, `loader.render` and `loader.rir_chunks` fields. Explicit values in the plan take precedence. See [renderer presets](#renderer-presets). |
| `paths` | Path to a JSON file or an inline object of locations. In Python, pass a filename, mapping or `DataPaths` as `paths=`. |
| `mic_positions` | Array-local coordinates in metres, one `[x, y, z]` row per output channel in channel order and at least two rows. The default is the 12-channel Benchmark2 geometry. |
| `scene` | Settings shared across splits for waveform, room, trajectories, noise and labels. |
| `rir` | Acoustic backend, path model and reverberation controls. |
| `splits` | Per-split data settings under `train`, `val` and `test`. |
| `loader` | Device, workers, execution, RIR chunks and per-split batch settings. |
| `training` | Optional `accumulate_loader_batches` for the included training example and the GPU tuner. |
| `evaluation` | Optional `datasets` for testing in the included training example. |

`plan_all.json` contains explicit acoustic and renderer values. Use `plan_all_preset.json` when you want a change of preset to supply a new set of inherited settings. In the expanded template, change the explicit fields themselves. In a tuned or previously exported plan, `data` and `loader` can instead be filenames of **complete** settings documents. That format accepts `paths`, `training` and `evaluation` alongside the two references. JSON paths resolve relative to the file that declares them. Explicit `paths=` replaces the path configuration as a whole.

```bash
python -m data_library.check_data --config config/plan_all_preset.json --show-config
```

In Python, `plan.resolved()` includes the effective settings for all splits. `plan.config("train")` gives the dataset settings, including RIR chunks under `.rir`. `plan.loader_settings("train")` gives the loader settings. These methods can inspect OTF settings before opening the audio corpus. A saved split reads its manifest when inspected.

## Paths and data sources

| Field in `paths` | Meaning |
| --- | --- |
| `train`, `val`, `test` | Speech directory, list of directories or `null`. The loader recursively scans WAV, FLAC and OGG. The part of each filename stem before the first hyphen identifies the speaker. Speakers are sampled uniformly without replacement per scene from the combined pool. Use a list to include LibriSpeech `train-clean-100`, `train-clean-360` and `train-other-500`, and keep the directories you have and intend to use. Keep validation and test speaker pools separate for held-out evaluation. |
| `noise` | Directory of directional-noise recordings or `null`. It is required for corpus-backed splits that can draw directional noise unless a common root supplies it. White noise is generated on demand. |
| `locata` | Optional LOCATA directory containing the `dev/` and `eval/` trees. The training example uses it for real-recording evaluation. |
| `root` | Optional common directory for standard LibriSpeech and DNS-Challenge layouts. Individual speech and noise paths take precedence when set. |
| `audio_cache` | Optional directory for the shared on-disk decoded-audio cache. `loader.render.audio_cache_mb` controls the in-process cache separately. |
| `archives` | Map of split names to saved-data or legacy directories. An OTF split reads its source corpus. A saved split reads its archive. |

For a standalone copy of the library, place `data_library/` next to your Python code. In a Python script using workers, call the loader inside `if __name__ == "__main__":`. The notebook examples use zero workers so cells can also be run interactively.

## Scene

All distances are metres unless specified. For a uniform range, equal endpoints fix that quantity.

| Field in `scene` | Values and effect |
| --- | --- |
| `fs` | Sample rate in Hz. Corpus speech VAD expects 8000, 16000, 32000 or 48000 Hz. Speech and directional noise are downmixed and resampled on load. |
| `duration` | Output scene length in seconds. The waveform has `round(fs * duration)` samples and must fit at least one label frame. |
| `sources` | Nonempty list of candidate speech source counts, integers from 1 through `max_sources`. One entry is sampled uniformly per scene. |
| `max_sources` | Label/model capacity for speech. Unused speech slots are padded. |
| `room_min`, `room_max` | Lower and upper `[x, y, z]` shoebox side lengths. Each axis is sampled independently and both bounds must accommodate wall margins and geometry. |
| `abs_weights_min`, `abs_weights_max` | Six wall absorption-weight bounds in `(0, 1]`, in order `[x−, x+, y−, y+, z−, z+]`. The bounds sample relative wall weights per scene. The backend converts these weights and T60 to wall coefficients. See [room and wall absorption](#room-and-wall-absorption). |
| `noise_mode_probabilities` | Three probabilities that sum to one in the order white only, white and directional, directional only. |
| `directional_sources` | Number of separately positioned directional-noise sources in a scene that uses directional noise. |
| `snr_time_variation_db` | Nonnegative dB half-width for time-varying SNR. Use a scalar or `[white, directional]`. Uniform offsets at control points are cosine-interpolated. Use 0 for constant SNR. |
| `snr_control_period` | Positive seconds between SNR control points, given as a scalar or `[white, directional]`. The control has an effect when the matching variation is positive. |
| `trajectory_points` | Positive number of RIR knots over the scene including endpoints when there are at least two. One knot holds the first geometry. |
| `rir_rate_hz` | Positive RIR update rate or `null`. A specified rate takes precedence and assigns `ceil(duration * rate) + 1` knots. At 5 seconds with 50 knots the actual rate is 9.8 intervals/s. |
| `source_state` | `mobile` samples a path or a stationary source. `static` holds every speech and directional-noise source in place. |
| `trajectory_types` | Nonempty list drawn from `bezier`, `sinusoid` and `linear` for moving paths. |
| `static_probability` | Probability in `[0, 1]` of proposing a stationary path for an individual mobile source. Geometry constraints can reject a proposal. |
| `array_moving`, `array_rotating` | Independent flags for translation of the array centre and rotation during the scene. |
| `random_initial_orientation` | Randomizes the initial roll and pitch (±15°) and yaw (±180°). Set false for an initially aligned array. |
| `source_max_speed`, `array_max_speed` | Speech/noise source and array centre speed limits in m/s, from 0 to below 300. |
| `array_max_rotation_deg_s` | Maximum absolute angular speed in degrees per second. |
| `wall_margin` | Clearance from walls. The array centre also accounts for the microphone layout radius. |
| `min_source_array_distance` | Clearance between the source and array, on top of the array layout radius. |
| `min_source_source_distance` | Minimum distance between source trajectories, including directional noise. The geometry checks account for positions between knots. |
| `array_pos_min`, `array_pos_max` | Lower/upper three-axis fractions of room extent in `[0,1]` for drawing the array centre. The trajectory height profile can supply an absolute z range. |
| `source_gain_db` | Per-speaker dry gain range in dB. A draw of g rescales amplitude by `10^(g/20)`. |
| `clean_silence` | Applies the source VAD mask to dry speech before convolution. |
| `activity_dropout_probability` | Probability of dropping a contiguous region of a speaker's speech and VAD in multi-speaker training scenes. |
| `activity_dropout_max_seconds` | Maximum dropped duration. It is capped at 80% of the scene length. |
| `segment_length`, `segment_step` | Label window and hop in samples. For N samples, T = `1 + floor((N - segment_length) / segment_step)`. |
| `peak_limit` | Maximum absolute mixture amplitude in `(0,1]`. A common gain preserves relative component levels. |
| `max_audio_retries` | Positive retry limit when decoding, selecting decoder fallbacks or preparing voiced input. |
| `synthetic_audio` | Uses deterministic generated input and synthetic speech activity for local checks and notebooks. |
| `fixed_rir_seconds` | RIR horizon for `fixed_otf` and `tensor_otf`. The RIR is cropped or padded to `round(fs * fixed_rir_seconds)`. |
| `ola_window` | `linear` or `hann` for complementary knot weights at emission time. `rectangular` selects blockwise native gpuRIR convolution and must be paired with `loader.render.conv_backend="gpurir"`. |
| `direct_render_mode` | `rir_ola` renders the direct reference at RIR knots and interpolates it. `samplewise` computes propagation delay at each sample. Reflections use time-varying RIR convolution. |

The OLA model uses quasi-static geometry at knots. It blends neighbouring transforms at emission time. The final mixture follows the configured scene clock, including where reverberation extends beyond the recording. DOA labels use interpolated geometry in the rotating array's local frame, and speech activity includes direct propagation delay.

## Data splits and randomization

| Field in `splits.train`, `splits.val` or `splits.test` | Values and effect |
| --- | --- |
| `mode` | `otf`, `saved` or `trusted_legacy_wav`. OTF generates scenes as needed. Saved mode reads a completed `moving_data_v1` archive. Legacy WAV mode loads historical recordings and their trusted sidecars. |
| `count` | Number of OTF scenes available per epoch. An archive provides the count for a saved split. |
| `seed` | Nonnegative split seed. Scene identity depends on split, seed, epoch and sample index. The train loader's `set_epoch(epoch)` also advances its shuffle order. The example keeps validation and test at epoch zero. |
| `t60` | Uniform target reverberation interval `[min, max]` in seconds, with nonnegative bounds. A zero draw uses the direct path. |
| `white_snr`, `directional_snr` | Uniform dB SNR ranges for white and directional noise, respectively. Both use direct speech as the power reference. |
| `trajectory_height_profile` | `null` or an object with a scene-level `probability` in `[0,1]` and `array_center_z_m` and `speech_z_m` nonnegative ordered metre ranges. When drawn, these ranges intersect the allowed room height with clearance. Speech sources share the range and retain individual trajectories. Directional noise keeps the usual placement. An infeasible range cannot form a scene. |
| `rir_ranges` | Optional per-scene numeric overrides of the acoustic settings. Each supported parameter takes an ordered `[min, max]`. See [per-scene RIR draws](#per-scene-rir-draws). |
| `t60_curriculum` | Train only. `null` or `{"start_range": [lo, hi], "ramp_epochs": n}`. Both endpoints interpolate from `start_range` at epoch 0 to the split's `t60` at epoch n. Use an ordered lower-reverberation start interval and positive n. |
| `rir_mix` | Empty list or at least two RIR override objects for `dynamic_otf`. A scene picks `(index + epoch) % len(rir_mix)`, merging that entry over `rir` and its RIR chunks. Use `{}` for the base variant. All variants share sample rate and sound speed. Keep any configured range valid for every variant. |

For fixed geometry or controlled A/B, reuse the same split, seed, epoch and indices. Changing just a range's bounds keeps that parameter's draw coupled to the same underlying random stream. Set `trajectory_height_profile` to `null` for the regular geometric sampler, or use a probability and bounds to create a deliberate height distribution. The height profile is independent of virtual reflection directions. This example combines a height constraint, a T60 curriculum and a late-path density that scales with T60.

```json
{
  "preset": "hybrid_native_5s",
  "rir": {"late_paths": 1024, "hybrid_late_paths_reference_t60": 0.6},
  "splits": {
    "train": {
      "t60": [0.2, 1.3],
      "t60_curriculum": {"start_range": [0.2, 0.35], "ramp_epochs": 20},
      "trajectory_height_profile": {
        "probability": 0.5,
        "array_center_z_m": [1.5, 1.7],
        "speech_z_m": [1.25, 1.6]
      }
    }
  }
}
```

```bash
python -m data_library.check_data --config config/plan_all_preset.json --split val --generate datasets/val_archive
```

To reopen it, set `splits.val.mode` to `"saved"` and `paths.archives.val` to the archive directory, with the same microphone order and positions. Its manifest supplies the actual acoustic settings. `SavedDataset(directory)` can also read it directly. In Python, `generate_saved(dataset, directory, include_details=True)` retains diagnostic arrays and sampled scene metadata. Older `trusted_legacy_wav` archives include pickle sidecars and are intended for data you trust.

Earlier full plans stored `data_root`, `noise_root`, per-split `source_root` and `saved_path`, and `loader.render.audio_cache_dir` in the data and loader documents. The compatibility reader still accepts those names. In the inline plans, use `paths.root`, `paths.noise`, the split name in `paths`, `paths.archives` and `paths.audio_cache` respectively.

## Acoustic presets and backends

| Scene profile | Model |
| --- | --- |
| `fram_native` | Default profile. FRAM random images with a native tail. |
| `fram_early_diffuse` | FRAM with first-wall anchors, early-focused random images and a diffuse late field. |
| `fram_plane_waves` | Early-focused FRAM with a plane-wave diffuse field. |
| `hybrid_native` | Geometric early reflections and native virtual late paths. Its loader selects fixed-length `tensor_otf` with the scene defaults' 0.6 s horizon. |
| `hybrid_native_5s`, `hybrid_native_20s` | Dynamic-length Hybrid native with 5 s or 20 s output waveforms. Both profiles sample a height constraint in half of their training scenes as inherited. The two public plan templates explicitly set this constraint to `null`. |
| `hybrid_native_t60_curriculum` | Hybrid native with a T60 curriculum and a reference T60 for adaptive late-path density. |
| `hybrid_diffuse` | Geometric images through the early/late boundary and a calibrated diffuse tail. |
| `gpurir`, `torchrir` | External image/diffuse solvers. The preset supplies a suitable T60 range for the default room ranges. Check the feasibility of your own room, absorption and T60 ranges when overriding them. |
| `mixed_rir` | Round-robin training mixture of Hybrid native, FRAM plane-wave diffuse and torchRIR. Validation and test use the base model. |
| `simple_test` | Short scenes generated without an audio corpus. |

The backend values are `hybrid`, `fram`, `torchrir` and `gpurir`. The `late_policy` names `gpu_diffuse` and `torch_diffuse` refer to built-in tail models for Hybrid or FRAM. The actual external backends have separate setup instructions. [External backends](../simulation/external/README.md)

### Room and wall absorption

Hybrid uses the sampled six wall weights **including with a native tail**. It computes frequency-independent early reflection amplitudes and the room constant from the target T60, room dimensions and the wall weights. If Aᵢ is wall area, wᵢ is a relative weight and V is room volume, the built-in conversion uses `k = 24 * ln(10) * V / (c * T60 * sum(A_i * w_i))`, then `alpha_i = 1 - exp(-k * w_i)` and `beta_i = sqrt(1 - alpha_i)`. Multiplying every wall weight by the same factor gives the same coefficients. For unequal walls, vary their relative weights. The Hybrid native tail uses the room constant to set total reverberant energy and an amplitude envelope with decay rate `ln(1000) / T60`.

FRAM uses room size and T60 for its random-image coefficient. The per-wall weights affect its explicit wall anchors when `fram_early="wall_anchored"`. The external solvers use Sabine `alpha_i = k * w_i`. A coefficient exceeding 1 makes that room/T60/weight draw infeasible. They receive their own wall coefficients, an early/late boundary of `min(0.05, max(0.005, T60/3))` seconds and a room-dependent image limit.

### Common RIR and jitter controls

| Field in `rir` | Values and effect |
| --- | --- |
| `backend` | Acoustic model listed above. For a single comparison keep scene distribution, array, labels and renderer fixed. |
| `c` | Positive sound speed in m/s, used in propagation and label timing. |
| `direct_only` | Generates only the direct RIR, useful for checking arrival time and direction. |
| `tail_db` | 60–120 dB decay depth for the natural Hybrid/diffuse horizon and external output sizing. Native FRAM uses its T60-based support. Fixed render modes impose their own horizon. |
| `fractional_taps` | Positive odd interpolation kernel length used in internal fractional delay paths. |
| `reference_fractional_taps` | Positive odd kernel length passed to torchRIR's fractional-delay implementation. |
| `direct_jitter_fraction`, `early_jitter_fraction` | Nonnegative scales for microphone-dependent direct and early delay jitter. `early_jitter_fraction` affects built-in paths. For external backends the direct/common controls shift the whole generated RIR. |
| `common_jitter_samples` | Nonnegative bound in samples for a shared per-source delay offset. The shared offset cancels in pairwise TDOA. |
| `jitter_bound_mode` | `array` uses a geometry-conditioned bound for full-rank 3D arrays and the pairwise bound for lower ranks. `pair` uses the shortest positive baseline. |
| `jitter_angle_deg` | Angular budget in degrees used to derive the geometric delay bound. |
| `jitter_phase_deg`, `jitter_frequency_hz` | Phase budget in degrees at a positive frequency in Hz. The smaller of the geometric and phase-derived bounds controls per-microphone jitter. |
| `wall_jitter_samples` | Nonnegative path-wise shift bound for explicit reflected wall arrivals. Used by Hybrid and FRAM wall anchors. The direct path has its own jitter controls. |

The built-in direct delay in samples is `fs * distance / c + common + direct_jitter_fraction * differential`. The differential field varies smoothly over the trajectory and reuses path identities across knots. For angular budget θ, phase budget φ in radians, frequency f and M microphones, the full-rank geometric bound in seconds is `sin(θ) * sigma_min / (c * sqrt(M))`, where `sigma_min` is the smallest singular value of the centred microphone coordinates. The pairwise bound is `minimum_baseline * sin(θ) / (2 * c)`. The chosen geometric bound is capped by `φ / (4 * pi * f)`. These bound the delay perturbation. Measured localization error also depends on the signal and estimator.

Inspect the bound for your plan with `jitter_recommendation(plan.mic_positions.copy(), RIRConfig(fs=cfg.fs, **cfg.rir))` from `data_library.simulation.acoustics`, where `cfg = plan.config("train")` and `RIRConfig` is imported from `data_library`. The data tutorial measures direct arrivals with and without this perturbation.

### Hybrid early and native late controls

| Field in `rir` | Values and effect |
| --- | --- |
| `hybrid_early_coverage` | `order` enumerates wall images up to `early_order`. `to_handoff` uses any reachable wall image that can contribute before the diffuse transition, including the overlap window, and requires Hybrid with a diffuse policy. |
| `hybrid_early_negative_probability` | Probability in `[0,1]` of flipping the pressure gain of a Hybrid wall reflection. Defaults to `0.0`. The scene seed, source, absolute RIR knot, microphone and shoebox image select the sign. Direct sound and the native late sampler retain their existing signs. With a diffuse late policy, the early reflections still feed the usual late-field calibration. |
| `early_order` | Integer 0–8 for Hybrid's order-limited early reflections. A value of 0 retains the direct path and leaves late paths to the configured late policy. |
| `late_paths` | Integer ≥0, the Hybrid native late-path count or the upper/reference count when density varies. Increasing it changes reflection density and cost. The tail's energy is normalized. |
| `hybrid_late_paths_min` | `null` for a fixed count or an integer from 0 to `late_paths` for an inclusive uniform path-count draw. |
| `hybrid_late_paths_reference_t60` | `null` or a positive reference T60 in seconds. Hybrid native uses `max(1, round(late_paths * T60 / reference_T60))` for positive T60 and `late_paths`. Zero T60 or zero paths gives no native tail. Use either this control or `hybrid_late_paths_min`. |
| `hybrid_late_sampling` | `stratified` draws one arrival in each equal interval. `iid` allows clusters and gaps at the same path count. Virtual paths keep their direction and signed gain structure along the trajectory. |
| `hybrid_late_gaussian_fraction` | Target energy fraction in `[0,1]` for a Gaussian contribution to a Hybrid native tail. The native and Gaussian amplitude weights are the square roots of their energy shares. It uses the handoff/calibration/crossfade settings and preserves the native tail if the calibration window has no energy. |
| `late_start_seconds` | Native Hybrid onset parameter in seconds, capped at 0.1 × T60 before geometric delay and the onset ramp. |
| `late_level_db` | Late-energy level in dB for Hybrid native or for a calibrated diffuse tail. It is available for Hybrid and diffuse FRAM. |

For example, 1024 paths at the 0.6 s reference yields 341 at T60 0.2 s and 2219 at 1.3 s. This maintains a roughly constant path count per unit of reverberation time. Compare `stratified` and `iid` at the same count to isolate arrival density from total late energy.

### FRAM image controls

| Field in `rir` | Values and effect |
| --- | --- |
| `fram_images` | Inclusive positive integer `[min, max]` virtual image count. Equal bounds fix it. |
| `fram_a`, `fram_b` | Ordered finite limits of the per-path gain perturbation draw `u`. |
| `fram_tau` | Nonnegative exponent that weights gain perturbations according to the image/direct distance ratio. |
| `fram_gain_budget_db` | `null` or nonnegative peak dB budget that scales the perturbations down jointly over the trajectory. Zero disables the gain perturbation. |
| `fram_polarity` | `per_mic` draws one sign per path and channel, `shared` shares the path sign across microphones, and `positive` sets image gains positive. The direct path retains positive gain in all three cases. |
| `fram_negative_probability` | Per-draw probability of a negative image sign in `[0,1]` for `shared` or `per_mic`. |
| `fram_direction_sampling` | `legacy` uses the original direction distribution on the upper hemisphere. `isotropic` samples the full sphere uniformly. |
| `fram_early` | `random` generates early images statistically. `wall_anchored` installs explicit first-wall arrivals and keeps the statistical images after the first wall arrival. |
| `fram_sampling` | `full` spans the supported image-time range. `early_focused` samples the early range and requires a diffuse late policy. Conditional image sampling corrects the gain for probability mass. |
| `fram_energy_reference_images` | Positive reference count or `null`. With a reference, image amplitude is rescaled by `sqrt(reference / drawn_count)`. |

In FRAM, the effective reflection count has a perturbation proportional to `u * (image_distance / direct_distance)^fram_tau`, with a minimum reflection count of one. The resulting pressure amplitude is proportional to `beta^count / (4*pi*distance)`. This separates path gain variation, arrival time and polarity. For independent signs with negative probability p, two channels' signs on the same path have expected product `(1-2p)^2`. Shared signs have product 1. Aggregate channel coherence also depends on path delays and interference. Fractional-delay side lobes can be negative even for positive path gains.

### Diffuse handoff and tail ending

| Field in `rir` | Values and effect |
| --- | --- |
| `late_policy` | `native` uses each internal backend's late paths. `gpu_diffuse` uses unit-variance logistic carriers and extrapolates from the calibration window's midpoint. `torch_diffuse` uses Gaussian carriers, anchors the calibration at the end of the window and supports an equal-power crossfade. Both decay with T60. |
| `late_handoff_seconds` | Positive nominal boundary relative to emission. The renderer also guards the direct pulse and calibration window, so the effective boundary can be later. |
| `late_calibration_ms` | Positive duration in milliseconds of the early energy window used to scale the diffuse field. The direct pulse is excluded. If that window is empty the renderer uses the most recent available reflected energy and accounts for decay up to the handoff. |
| `late_crossfade_ms` | Nonnegative transition window in milliseconds for `torch_diffuse` and the native Gaussian contribution. `gpu_diffuse` uses its power-calibrated switch. |
| `late_spatial_mode` | `independent` generates independent channel carriers, or `plane_waves` shares directional carriers with inter-microphone delays in the room frame. Both reuse the underlying carriers along the trajectory. |
| `late_plane_waves` | Positive carrier count for the plane-wave mode. |
| `end_fade_ms` | Nonnegative cosine taper at the end of the built-in RIR buffer, after any fixed-length crop or padding. A fade suppresses a discontinuity at the cutoff. Choose the RIR horizon separately. |

### Per-scene RIR draws

Set, for example, `"rir_ranges": {"direct_jitter_fraction": [0.0, 0.5], "common_jitter_samples": [0.0, 0.1]}` in the train split. Each range uses its own deterministic random stream, independent of the other named ranges and scene geometry. Bounds must be finite and ordered. `dataset.prepare(index)["rir_parameters"]` reports the sampled values. A detailed saved archive also keeps them.

| Keys in `rir_ranges` | When accepted |
| --- | --- |
| `direct_jitter_fraction`, `common_jitter_samples` | All four backends. |
| `early_jitter_fraction` | Hybrid and FRAM. |
| `wall_jitter_samples` | Hybrid or FRAM with `wall_anchored`. |
| `late_level_db` | Hybrid or diffuse FRAM. May be negative or positive. |
| `fram_a`, `fram_b` | FRAM. The largest possible a must be at most the smallest possible b. |
| `fram_tau`, `fram_gain_budget_db` | FRAM. Both bounds are numeric and nonnegative. |
| `fram_negative_probability` | FRAM with `per_mic` or `shared`. Bounds are in `[0,1]`. |

Other acoustic fields are fixed in `rir`, with optional separate variants in `rir_mix`. In particular use `late_paths` with `hybrid_late_paths_min` or `hybrid_late_paths_reference_t60` to vary Hybrid native path density. Use `fram_images` to vary FRAM image count.

## Loader, renderer and memory

| Field in `loader` | Effect |
| --- | --- |
| `device` | `auto`, `cpu`, `cuda` or a specific `cuda:N`. `auto` uses CUDA when available. The parent process handles GPU rendering. |
| `num_workers` | Nonnegative number of CPU data-preparation workers. 0 prepares in the calling process. |
| `pin_memory` | For CUDA-capable runs, pins CPU outputs for host-to-device transfer. |
| `prefetch_factor` | Positive number of worker batches prepared ahead per worker when workers are enabled. |
| `persistent_workers` | Defaults to `false`. CPU workers exit after each pass. Set to `true` to keep them across passes when `num_workers > 0`. |
| `persistent_render_cache` | Defaults to `false`. The loader releases fixed RIR buffers and overlap-add plans when a pass ends or is closed. With `render.fixed_reuse_buffers=true`, batches within a pass still reuse the workspace. Set to `true` for reuse across passes. This setting is independent of CPU workers and PyTorch's CUDA allocator cache. |
| `splits.train.batch_size` | Number of scenes returned per loader batch. `val` and `test` have their own batch sizes. |
| `splits.train.shuffle` | Shuffles the train samples reproducibly. Validation and test use false. |
| `splits.train.drop_last` | Drops a final incomplete batch if true. Validation and test use false. |

| Field in `loader.render` | Values and effect |
| --- | --- |
| `otf_mode` | `dynamic_otf` uses the model's natural RIR length. `fixed_otf` crops/pads to `scene.fixed_rir_seconds`. `tensor_otf` uses that fixed horizon and packs recipes into prepared tensor batches. |
| `parallel_level` | 1 groups microphones and trajectory knots. 2 adds sources. 3 adds scenes on the supported batched path. |
| `scene_render_mode` | `batched` groups compatible scenes. `sequential` renders them individually. Some backends and acoustic options use the individual scene path. |
| `scene_microbatch_size` | Suggested maximum simultaneously rendered scenes within a loader batch. Memory pressure can reduce the group automatically. |
| `scene_grouping` | `input_order` or `fft` grouping for dynamic scenes. FFT grouping reduces padding, while the returned batch retains its original order. Fixed modes use their common horizon. |
| `scene_memory_budget_mb` | Scene-render workspace budget in MiB, including retained outputs and further bounded by available device memory. |
| `renderer_model_reserve_mb` | GPU memory headroom in MiB to leave for the caller's model and other operations. |
| `source_chunk_size` | Maximum sources grouped for RIR and convolution work. External backends require a source chunk large enough for the scene's maximum speech and directional source counts. |
| `conv_backend` | `loop` or `vectorized` for linear/Hann OLA, or `gpurir` for native rectangular convolution with CUDA. This selects convolution independently of the acoustic RIR backend. |
| `conv_chunk_size` | Maximum knots processed together in time-varying convolution. |
| `ola_backend` | `auto` selects the deterministic fused Triton window-gather, RIR-pad, spectrum-sum and overlap-add kernels on CUDA float32 (falling back to `torch` elsewhere). `torch` forces the reference scatter implementation; `triton` requires CUDA float32 with Triton installed. |
| `conv_precision` | `fp32` (exact default) or opt-in `fp16` (scaled `float16`/`complex32` cuFFT with single-pass RIR segmentation on the fused Triton path, ~52 dB waveform SNR while keeping direct-path SNR calibration in exact `fp32`). |
| `late_ola_stride`, `early_rir_seconds` | `late_ola_stride=1` (exact default) convolves the full RIR at all `K` knots. Setting `late_ola_stride > 1` enables opt-in dual-rate OLA: taps before `early_rir_seconds` (default `0.1` s) run at all `K` knots with a short FFT, while the diffuse late tail (`>= early_rir_seconds`) is convolved on every `late_ola_stride`-th knot (always including the first and last) with wider partition-of-unity crossfade windows. |
| `direct_sample_chunk` | Maximum samples processed together for samplewise direct rendering. |
| `rir_scatter_backend` | `auto` chooses a supported Triton kernel or Torch, `torch` forces Torch, `triton` requests the CUDA implementation for supported batched scatters. |
| `fixed_reuse_buffers` | Enables reuse of compatible renderer buffers in fixed-length modes. |
| `fixed_workspace_mb` | MiB limit on retained fixed buffers. 0 disables workspace retention. |
| `tensor_fixed_capacity` | Pads prepared tensor batches to configured speech/noise capacity for stable shapes when worker `PreparedBatch` collation is active. |
| `precompute_labels`, `precompute_white_noise` | Prepares labels and/or white-noise draws with the CPU recipe. |
| `recipe_transport` | `numpy` or `shared_memory` for worker recipes. With `num_workers > 0` and `shared_memory`, batched `hybrid/native` in `dynamic_otf` and `fixed_otf` automatically packs worker `PreparedBatch` storage (including `prepare_rir_host` CPU RNG latents), matching `tensor_otf` host offload while retaining natural RIR lengths and `scene_grouping="fft"` in `dynamic_otf`. |
| `render_prefetch_batches` | 0, 1 or 2 parent-rendered batches ahead when supported. Budget for their outputs when overlapping synthesis and training. |
| `worker_cpu_threads` | Positive thread count per CPU recipe worker. |
| `worker_start_method` | Defaults to `fork` for Linux. Choose `spawn` on Windows or macOS. If the parent already uses threads or CUDA, prefer `spawn` or `forkserver` where available to avoid inherited locks or CUDA state. OTF workers start before the render thread and only prepare CPU data. This option also controls saved-data workers. Ignored when `num_workers=0`. |
| `audio_cache_mb` | Decoded-audio memory budget in MiB per cache/process. 0 disables that in-memory cache. |

| Field in `loader.rir_chunks` | Effect |
| --- | --- |
| `memory_budget_mb` | Positive RIR/convolution component budget in MiB. Both this and the scene budget constrain the operator. |
| `trajectory_chunk` | Maximum RIR knot count handled together. The total knot count remains controlled by `scene.trajectory_points` or `scene.rir_rate_hz`. |
| `path_chunk` | Maximum simultaneous reflection paths in a renderer that supports chunking, independent of `late_paths` and `fram_images`. |

If group size or VRAM is limiting, inspect `batches.last_render_stats` for an OTF loader after consuming a batch. It reports the effective grouping and fallbacks. Memory limits reduce work per group or raise an error if one scene cannot fit. Change the acoustic horizon explicitly if you intend to shorten the tail. Loader batch size, renderer grouping and optimizer accumulation control different amounts of work.

### Renderer presets

Set `"renderer": "dynamic_otf"` at the top level of a plan, or pass `renderer="dynamic_otf"` to `DataPlan`. For example, use `"renderer": "tensor_otf"` with `"scene": {"fixed_rir_seconds": 1.0}` to choose the tensor path and override the preset's fixed horizon. Presets can also choose knot settings, direct render mode and OLA window. Override those explicitly when comparing performance with the same acoustics.

| Name | Main choices |
| --- | --- |
| `dynamic_otf` | Natural length, Hann OLA, batched convolution and shared worker transport. |
| `fastest_dynamic` | Natural length (`dynamic_otf`), FFT-size scene grouping (`scene_grouping="fft"`), fused Triton OLA and worker `PreparedBatch` with 24 GiB GPU workspace limits. |
| `fast_dual_rate` | Opt-in approximate preset combining `conv_precision="fp16"` and `late_ola_stride=4` (`early_rir_seconds=0.12`) on `dynamic_otf`. |
| `fixed_otf` | Fixed 1.2 s RIR and buffer reuse. |
| `tensor_otf` | Prepared tensor batches, fixed 1.2 s RIR and source chunks of 4. |
| `fastest`, `fastest_short` | Tensor presets with source chunks of 5 and fixed horizons of 1.2 s and 0.6 s respectively. The names identify recipes. Measured speed depends on the workload and hardware. |
| `fast_samplewise` | Samplewise direct rendering and linear OLA. |
| `balanced_low_memory`, `low_memory_256` | A 512 MiB component budget and path chunks of 256, with source chunks of 2 and 1 respectively. They use samplewise direct rendering. |

Some presets specify substantial workspace limits. Check [their JSON files](renderer) and tune for your available memory. For one split without a plan, use `DatasetConfig.from_preset(name, split="train", source_root=..., noise_root=..., rir={"backend": "hybrid"})` with `make_loader(config, batch_size=..., num_workers=..., device=...)`. The low-level API uses its own split defaults, overlays the same flat renderer preset and merges any explicitly passed `rir` overrides with the preset's RIR fields. Its default speech capacity is five.

## Training, evaluation and tuning

| Field | Effect |
| --- | --- |
| `training.accumulate_loader_batches` | Positive number of loader batches contributing to an update in the SpatialGRU example. Four loader batches of size four normally give 16 scenes per optimizer update. The last update may contain fewer scenes. Custom training loops can read `plan.training` and do their own accumulation. |
| `evaluation.datasets` | Any of `["simulated"]`, `["locata"]` or `["simulated", "locata"]`. These select the test sets in the SpatialGRU example. Validation during training still uses the validation loader. LOCATA uses the configured corpus path and expects the array and microphone order of its recordings. |

The SpatialGRU example reads these two sections from either plan template or a tuned plan. Its run configuration supplies the model, loss, optimizer and detailed evaluation controls. LOCATA uses full recordings by default with its own development threshold selection. Simulated thresholds use synthetic validation. The release checkout includes usage commands in `examples/training/README.md`.

GPU tuning accepts a `DataPlan`, a request mapping or [`tuning.json`](tuning.json). The tuning request can reference a `plan` or supply a `preset` and `renderer` directly. It can override `paths`, `scene`, `rir`, the `train` split, `mic_positions` (coordinates, a JSON filename or `"benchmark2"`), the `device` and `renderer_model_reserve_mb`. It benchmarks actual OTF batches while holding the acoustic workload and effective batch size fixed. `batch.size` and `batch.accumulate` optionally override the plan's train loader batch size and accumulation for this search.

For one baseline measurement, run `python -m data_library.check_data --config config/plan_all_preset.json --warmup 2 --steps 10`. It reports scenes per second and the renderer's final grouping statistics. Use `warm_input_cache(datasets, max_gib=..., reserve_gib=..., workers=...)` in Python to warm the host file cache for corpus-backed input if that is part of your measurement. This differs from each worker's decoded-audio cache.

Set `search.strategy` to `coordinate` for the default bounded search or `grid` to cross the requested candidate lists. Candidate keys are `batch_size`, `scene_microbatch_size`, `scene_grouping`, `trajectory_chunk`, `path_chunk`, `rir_scatter_backend`, `num_workers`, `recipe_transport`, `prefetch_factor` and `render_prefetch_batches`. `warmup_scenes`, `measure_scenes`, `repeats`, `epoch` and `cpu_threads` control measurements. Candidate batch sizes must divide the effective batch size, and with `drop_last` must drop the same number of scenes. External backends retain their reference trajectory and path chunks during tuning. The chosen candidate is checked against reference audio and labels. Pre-measured RTX 4090 configurations—both overall peak-throughput plans (`dynamic/`, `fixed_0p6s/`) and per-batch-size tuned plans (`by_batch_size/{dynamic,fixed_0p6s}/b{1,2,4,8,16,32}/`)—are provided under [`found_fastest_preset/`](found_fastest_preset/README.md).

```python
from data_library import tune_loader

if __name__ == "__main__":
    result = tune_loader("config/tuning.json", output="tuned")
    print(result.report["winner"]["scenes_per_second"], result.accumulate_loader_batches)
```

Load the saved configuration with `DataPlan.from_file("tuned/plan.json")`. It references its acoustic and loader documents and includes the tuned accumulation and evaluation targets. The local path file can be replaced or passed as `paths=`. `report.json` records timings and acoustic checks. `training_overrides.json` exposes the accumulation separately for integration.

## Batch and label contract

| Item | Shape or meaning |
| --- | --- |
| `audio` | Float32 `[B, N, M]` for batch, samples and microphones. |
| `doa` | `[B, T, 2, S]` in radians, ordered colatitude from +z then azimuth from +x towards +y. S is `max_sources`. |
| `vad_sources` | `[B, T, S]`, fraction of each label window with receiver-aligned activity. |
| `noise_doa`, `noise_vad_sources` | Analogous directional-noise angles and activity with the noise-source capacity in place of S. |
| `noise_exists`, `num_sources` | Noise slot presence and actual speech source count per scene. |
| `noise_mode` | 0 for white, 1 for both and 2 for directional noise. |
| `white_snr_db`, `directional_snr_db`, `t60_s` | Per-frame SNR targets and the sampled scene T60. |

In a PyTorch loop, move the labels to the same device as the model where needed. `dataset.render(recipe, return_details=True)` can return separate dry references, direct/reverberant speech, noise, RIRs, geometry and sample-level labels. The notebooks use this diagnostic API for listening, matching direct arrival times, measuring decay, and comparing spatial cues under controlled changes.
