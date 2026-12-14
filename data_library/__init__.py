"""Moving-array room simulation and portable PyTorch dataset loaders."""

from .simulation.acoustics import RIRConfig, dynamic_convolve, generate_rirs, render_direct
from .simulation.audio_io import warm_input_cache
from .simulation.batch_convolution import dynamic_convolve_batch, render_direct_batch
from .simulation.batch_rir import generate_rirs_batch
from .simulation.config import DatasetConfig
from .simulation.dataset import MovingDataset, ParentRenderLoader, active_power
from .simulation.legacy import TrustedLegacyDataset
from .simulation.loaders import SavedLoader, SplitLoaders, build_loaders, make_dataset, make_loader
from .paths import DataPaths
from .plan import DataPlan
from .simulation.prepared_batch import PreparedBatch, pack_prepared_batch
from .simulation.storage import SavedDataset, export_legacy, generate_saved
from .simulation.trajectory import resample_geometry, segment_labels

__version__ = '0.15.1'

__all__ = [
    'DataPaths', 'DataPlan', 'tune_loader', 'RIRConfig', 'DatasetConfig', 'MovingDataset', 'SavedDataset', 'TrustedLegacyDataset',
    'ParentRenderLoader', 'SavedLoader', 'SplitLoaders',
    'PreparedBatch', 'pack_prepared_batch',
    'generate_rirs', 'generate_rirs_batch',
    'dynamic_convolve', 'dynamic_convolve_batch',
    'render_direct', 'render_direct_batch', 'active_power',
    'generate_saved', 'export_legacy',
    'make_dataset', 'make_loader', 'build_loaders',
    'warm_input_cache', 'resample_geometry', 'segment_labels',
]


def tune_loader(request, *, batch=None, search=None, paths=None, output=None, progress=None):
    """Measure CUDA loaders for a workload and return the selected plan and report."""
    from .autotune import tune_loader as measure
    return measure(request, batch=batch, search=search, paths=paths, output=output, progress=progress)
