# Train a small SpatialGRU

This optional example uses the library's train and validation loaders, a small SpatialGRU, and a permutation-invariant direction/activity loss. Install the example dependencies from the release root.

```bash
python -m pip install ".[examples]"
python -m examples.training.run --config examples/training/configs/runs/simple_test.json
```

The short run uses generated input, trains for two epochs and writes a checkpoint and a simulated test report. Use `--output DIRECTORY` to choose where the run is saved.

For a corpus-backed run, provide your plan. If the plan references a path file, put it at the referenced location.

```bash
python -m examples.training.run --plan config/plan_all_preset.json --show
python -m examples.training.run --plan config/plan_all_preset.json
```

Set `training.accumulate_loader_batches` in the plan for gradient accumulation. Choose `evaluation.datasets` as `["simulated"]`, `["locata"]`, or `["simulated", "locata"]`. For LOCATA, give `paths.locata` the directory with `dev/` and `eval/`. The default uses the full Benchmark2 recordings. Simulated validation and LOCATA dev supply separate activity thresholds.

Use `--mode test --checkpoint PATH` with an example checkpoint you trained. The plan still selects the test sets. For LOCATA-only test mode the example can use the checkpoint geometry and the LOCATA path without opening simulated test data. [Configuration reference](../../data_library/configs/README.md) · [Default run settings](configs/runs/default.json)
