# Spatial Audio Scene Explorer

Generate a room, watch the moving sources and microphone array, and listen to the full mix or to individual rendered voices. The direction readout uses the library's receiver-time, array-local ground truth. Azimuth wraps at ±180°, elevation is measured from the horizontal plane, and VAD shows speech activity at the receiver.

## Open the explorer

From the repository root in the same Python environment as the data library, run:

```bash
python -m examples.scene_demo.serve
```

Open [localhost:8765](http://127.0.0.1:8765). Enter a speech folder containing audio files, and optionally a noise file or folder. Leave the noise path empty for synthesized moving directional noise. You can set the seed, room dimensions, speaker count, duration, T60 and directional SNR in the form.

The **Use an existing DataPlan** option opens an on-the-fly split and renders the requested sample index and epoch. The plan controls the array, acoustics, noise and motion. The explorer uses the library's single-scene inspection renderer to expose the per-source audio and dense labels. Its stereo monitor plays two of the simulated microphones. **Download multichannel WAV** saves the entire array recording. The server keeps its generated bundles in a temporary directory for the current session.

## RIR Lab

Open [localhost:8765/lab](http://127.0.0.1:8765/lab) in the same server. The lab uses the library's RIR generator and time-varying convolution at 16 kHz. The bundled voice is ready to audition on startup.

- **Place and inspect.** Set the room dimensions and microphone topology, then drag the source or array on the room plan or enter their XYZ coordinates. Select the reference microphone for the RIR plot and audio, and a second microphone for the signed GCC-PHAT curve. The RIR and impulse-based localization update as you move.
- **Change the acoustics.** Select a RIR preset, change T60, early image order, late paths, or the fixed output horizon, and open **Jitter & RIR parameters** to edit the other `RIRConfig` fields and wall absorption weights. **↻** resamples the RIR seed while holding the room and pose fixed. The early count is the number of image positions considered at the specified order. Optional external RIR presets use their installed adapters.
- **Set up motion.** Choose **Draw source** or **Draw array**, then click waypoints or drag to sketch a path. Numeric XYZ waypoints and seeded random paths are in **Motion & waypoints**. The paths use piecewise-linear interpolation at the chosen speeds and hold when they reach the last waypoint. Initial roll, pitch and yaw set the array pose. Yaw rate controls rotation over time. Scrub **Pose time** to inspect a knot before playing the whole path.
- **Listen and compare.** Play at the cursor or play the full trajectory with the included demo voice or an uploaded WAV, FLAC or OGG file. Choose dry speech or wet reference-microphone audio. **Compare FP32 / FP16** runs the scaled cuFFT/Triton path on CUDA with the same RIR, speech, Hann or linear window, and late stride as FP32. Both wet versions share a playback gain. The readout reports waveform SNR and the sampled SRP peak shift for that experiment.
- **Analyze direction.** The 5° SRP-PHAT map and pair GCC-PHAT curve use the same adjustable frequency band. Choose the RIR impulse to inspect the latest pose, or rendered speech to inspect the convolved signal. During motion the speech estimate uses a roughly 240 ms receiver window near the playhead. The array-wide 3D GCC least-squares estimate requires a noncoplanar array. Pairwise GCC and SRP remain available for planar and linear arrays.
- **Keep a setup.** Save and load the room, microphone layout, waypoints, RIR settings and seeds as JSON. Uploaded audio stays in the local server session.

The bundled voice is `84-121123-0004` from [LibriSpeech dev-clean](https://www.openslr.org/12/), read by Christie Nowak via LibriVox. LibriSpeech © 2014 Vassil Panayotov, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source FLAC is unchanged. Lab playback applies gain and room convolution.

## Render from a configuration

Copy [scene.example.json](scene.example.json) and set `scene.source_root` to a speech folder or an array of folders. The `scene` object accepts [dataset settings](../../data_library/configs/README.md), including RIR parameters, array motion and T60 ranges. Put a custom array in the top-level `mic_positions` field as a list of `[x, y, z]` coordinates in metres. Set `noise_path` to an optional file or folder. Relative audio paths resolve from the configuration directory.

```bash
python -m examples.scene_demo.scene --config path/to/scene.json --output examples/scene_demo/generated/my-room
python -m examples.scene_demo.serve --scene-dir examples/scene_demo/generated/my-room
```

To render directly from a DataPlan:

```bash
python -m examples.scene_demo.scene --plan path/to/plan.json --split train --index 4 --epoch 0 \
  --output examples/scene_demo/generated/my-room
```

The bundle contains a scene timeline, per-track stereo previews, a multichannel array WAV and an edited stereo program with the selected chapter tracks. The scope of a solo is a rendered source, including its room response.

## Reproduce the social video

The [showcase configuration](showcase.json) specifies the three voices, exact clip placements, room, array pose, trajectories and audition order. Point `--audio-root` to the extracted `dev-clean` folder containing speaker directories such as `84` and `174`.

```bash
python -m examples.scene_demo.scene --config examples/scene_demo/showcase.json \
  --audio-root path/to/LibriSpeech/dev-clean --device cuda \
  --output examples/scene_demo/generated/showcase

python -m examples.scene_demo.serve --scene-dir examples/scene_demo/generated/showcase
```

Install Playwright and Chromium for MP4 export, and make FFmpeg available on your PATH. For an existing Chrome installation you can pass `--chrome /path/to/chrome`. Export produces a portrait H.264/AAC video and, optionally, a PNG cover and a standalone HTML viewer with embedded stereo tracks.

```bash
python -m pip install playwright
python -m playwright install chromium

python -m examples.scene_demo.export_video examples/scene_demo/generated/showcase \
  --output examples/scene_demo/generated/spatial-audio-in-motion.mp4 \
  --poster examples/scene_demo/generated/cover.png \
  --viewer examples/scene_demo/generated/scene-explorer.html
```

The standalone HTML supports playback, scrubbing and solos without a server. Use the served explorer to generate more scenes.

## Showcase voice credits

Speech from [LibriSpeech dev-clean](https://www.openslr.org/12/) © 2014 Vassil Panayotov, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Narrators are Christie Nowak, Peter Eastman and E. Tavano via LibriVox. The excerpts were edited, gain-adjusted, spatialized and mixed with synthetic directional noise. The source utterance IDs are listed in the showcase configuration.
