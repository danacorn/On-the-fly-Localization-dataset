# Use data_library in your project

Place this folder next to your Python code and install the [dependencies](requirements.txt). Run `python -m data_library.simple_test` from the parent directory for a short generated batch.

Copy [`plan_all_preset.json`](configs/plan_all_preset.json) and [`paths.json`](configs/paths.json) into your own config folder. Edit corpus paths and load the plan as shown below. The plan can also receive a `DataPaths` object instead of a path file.

```python
from data_library import DataPlan

if __name__ == "__main__":
    plan = DataPlan.from_file("config/plan_all_preset.json")
    with plan.loader("train") as batches:
        audio, labels = next(iter(batches))
```

The full template exposes every inline field. The reference explains those fields, the renderer presets, output shapes and GPU tuning. [Full template](configs/plan_all.json) · [Configuration reference](configs/README.md)
