# Notebooks

Install the notebook dependencies from the release root and open this directory in JupyterLab.

```bash
python -m pip install ".[notebooks]"
jupyter lab notebooks
```

Run each notebook from top to bottom. They generate their own inputs and use CUDA when available. The audio players and plots appear after execution.

| Notebook | What to try |
| --- | --- |
| [Data tutorial](data_tutorial.ipynb) | Hear the mixture and individual components, inspect the moving array and its labels, compare arrival times and RIR update rates, and check OTF and saved batches. |
| [Acoustic model listening](acoustic_models_listening.ipynb) | Compare Hybrid and FRAM on matched geometry, inspect the early/late boundary and tail, listen to moving two-channel examples, and time each backend. |
| [RIR augmentation lab](rir_augmentation_lab.ipynb) | Vary FRAM gain and image signs, inspect Hybrid wall reflections and T60-dependent path density, and check per-scene parameter draws. |
| [Speed & quality comparison](speed_and_quality_comparison.ipynb) | Compare RTX 4090 OTF throughput across batch sizes `1..64`, listen A/B (plus `+24 dB` boosted residuals) to lossless Triton OLA vs opt-in FP16 cuFFT and dual-rate late OLA, and inspect STFT differences, moving RMS envelopes, Schroeder decay and 12-mic SRP-PHAT DOA tracking. |

Set `PLAN_FILE` in the data tutorial to use your own OTF plan. Set `SPEECH_FILE` in the listening notebook to hear an utterance you have locally. Its optional external comparison uses the installed gpuRIR and torchRIR adapters. [Configuration reference](../data_library/configs/README.md) · [External backends](../data_library/simulation/external/README.md)
