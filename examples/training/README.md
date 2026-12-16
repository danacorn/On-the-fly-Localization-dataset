# Train and evaluate SpatialGRU

This example uses the library's loaders, a small SpatialGRU and a permutation-invariant direction/activity loss. Run the commands below from the repository root.

```bash
python -m pip install ".[examples]"
```

## Configure once, then run

1. Open [configs/runs/default.json](configs/runs/default.json). Set a new `name` and point `plan` to your plan file. Relative paths start at the JSON file that declares them. The supplied plan is [plan_all_preset.json](../../data_library/configs/plan_all_preset.json).
2. Set the speech and noise folders in the plan's [paths.json](../../data_library/configs/paths.json). In the plan, choose the batch sizes, worker settings and `training.accumulate_loader_batches`.
3. Choose the test sets in the plan's `evaluation.datasets`. The default is `["simulated"]`. To include LOCATA, set `["simulated", "locata"]` and point `locata` in the paths file to the directory containing `dev/` and `eval/`.

```bash
python -m examples.training.run
```

The default `train_test` mode trains for 15 epochs, validates each epoch and runs the selected tests with `best.pt`. The run directory under `examples/training/outputs/` contains the resolved settings, history, checkpoints and `test_result.json`. Set `mode` to `train` to stop after training, or `test` to evaluate an existing `checkpoint`. LOCATA-only testing can use the checkpoint geometry without opening a simulated split.

## Progress and memory

Interactive terminals show `tqdm` bars for batches and recordings. Training and validation display the epoch and mean loss per scene. CUDA loss snapshots are copied asynchronously between refreshes. Redirected logs keep the epoch summaries.

By default the loader stops workers and releases reusable render buffers after each pass. The example returns unused CUDA allocator blocks between phases, including calibration and testing. Live model weights, optimizer state and explicitly retained caches stay allocated. No cache flush runs inside the batch loop.

## LOCATA and checkpoint selection

Set `validation_source` in [configs/training/default.json](configs/training/default.json) to `simulated` (default) or `locata_dev`. The latter also evaluates LOCATA dev each epoch to select the checkpoint. With the default automatic threshold, simulated validation and LOCATA dev each calibrate their own test threshold.

Both LOCATA dev and test process the selected recordings longest first. [Recording filters and per-task limits](configs/evaluation/default.json) apply before sorting. The default uses complete Benchmark2 recordings. If you enable silence trimming or a duration cap, sorting uses the resulting input lengths.

## Optional torch.compile

Set `compile_mode` in [configs/training/default.json](configs/training/default.json). The default `null` runs eagerly. To enable autotuning without CUDA Graph memory pools, use `"compile_mode": "max-autotune-no-cudagraphs"`. Other modes are `"default"`, `"reduce-overhead"` and `"max-autotune"`.

The setting applies to training, validation and test inference. SpatialGRU keeps complex STFT features and the native GRU in PyTorch while compiling the encoder and prediction head. Initial compilation and new input shapes can take extra time. Checkpoints work with compilation on or off.

## Other ways to run

Use `python -m examples.training.run --show` to inspect resolved settings. For a two-epoch run with generated audio and no corpus, use `python -m examples.training.run --config examples/training/configs/runs/simple_test.json`. You can also override `--plan`, `--output` or `--mode test --checkpoint PATH`, or use `--resume` to continue a saved run.

[Data plan reference](../../data_library/configs/README.md)
