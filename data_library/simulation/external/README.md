# External RIR backends

Hybrid and FRAM use the core dependencies in `data_library/requirements.txt`. Choose `DataPlan("gpurir", paths=...)` or `DataPlan("torchrir", paths=...)` for an external backend. Each uses a compatible range of T60 values for the room sizes in its preset. Install the implementation for the same Python environment that imports the library.

- **gpuRIR** uses a CUDA build exposing `gpuRIR_bind.set_seed` to reproduce diffuse-tail draws. The build helper takes a gpuRIR checkout containing revision `fd8af43a4a113d3c2c05f0085a0119ecb1f1a484` and an empty output directory. It detects the CUDA toolkit and the current device's compute capability. Install pybind11 before building. Place the resulting `gpuRIR/` package and extension on your Python import path. [Build helper](build_seeded_gpurir.py)
- **torchRIR** uses version 3.0.1. Install it in your environment and apply the included integer-endpoint fix to its site-packages directory. [Endpoint fix](prepare_torchrir.py)

```bash
python -m data_library.simulation.external.build_seeded_gpurir path/to/gpuRIR build/gpurir
python -m data_library.simulation.external.prepare_torchrir path/to/site-packages
```
