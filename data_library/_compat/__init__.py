"""Compatibility imports for projects installed under the original package name."""
from importlib import import_module
import sys

from data_library import *
from data_library import __all__, __version__

# Older users imported renderer modules directly. Expose the same module objects
# so dataclasses, pickles, and renderer caches have one identity.
for _name in (
    'acoustics', 'audio_io', 'batch_convolution', 'batch_renderer', 'batch_rir',
    'config', 'dataset', 'diagnostics', 'fram', 'fused_plane', 'fused_scatter',
    'late_field', 'legacy', 'loaders', 'native_gaussian', 'prepared_batch',
    'storage', 'trajectory',
):
    _module = import_module(f'data_library.simulation.{_name}')
    globals()[_name] = sys.modules[f'{__name__}.{_name}'] = _module

from data_library import paths, plan
sys.modules[f'{__name__}.plan'] = plan
sys.modules[f'{__name__}.paths'] = paths
