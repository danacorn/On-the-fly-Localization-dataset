"""Optional training controls for the public waveform trainer."""
from copy import deepcopy
import math
import random


DEFAULTS = {
    'compile_mode': None,
    'initialization': 'default',
    'initialization_seed': None,
    'shuffle_seed': None,
    'lr_schedule': None,
    'ema_decay': None,
    'validation_source': 'simulated',
}


def validate_controls(config):
    modes = ('default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs')
    if config['compile_mode'] is not None and config['compile_mode'] not in modes:
        raise ValueError(f"training.compile_mode must be null or one of {', '.join(modes)}")
    if config['initialization'] not in ('default', 'xavier'):
        raise ValueError('training.initialization must be default or xavier')
    for name in ('initialization_seed', 'shuffle_seed'):
        seed = config[name]
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError(f'training.{name} must be an unsigned 32-bit integer or null')
    decay = config['ema_decay']
    if decay is not None and (type(decay) not in (float, int) or not 0 < decay < 1):
        raise ValueError('training.ema_decay must be in (0,1) or null')
    if config['validation_source'] not in ('simulated', 'locata_dev'):
        raise ValueError('training.validation_source must be simulated or locata_dev')
    epoch_rates(config)


def epoch_rates(config):
    """Return one rate per epoch. Decays include the first and last endpoints."""
    schedule = config['lr_schedule']
    peak, epochs = config['learning_rate'], config['epochs']
    if schedule is None:
        return [peak] * epochs
    keys = {'kind', 'min_lr', 'warmup_epochs', 'hold_epochs', 'cycles'}
    if not isinstance(schedule, dict) or set(schedule) - keys or 'kind' not in schedule:
        raise ValueError(f'training.lr_schedule accepts {sorted(keys)} and requires kind')
    kind = schedule['kind']
    if kind not in ('fixed', 'cosine', 'exponential', 'step', 'triangle'):
        raise ValueError('lr_schedule.kind must be fixed, cosine, exponential, step or triangle')
    floor = schedule.get('min_lr', peak)
    warmup = schedule.get('warmup_epochs', 0)
    hold = schedule.get('hold_epochs', 0)
    cycles = schedule.get('cycles', 1)
    if type(floor) not in (float, int) or not 0 < floor <= peak:
        raise ValueError('lr_schedule.min_lr must be positive and <= learning_rate')
    if type(warmup) is not int or type(hold) is not int or min(warmup, hold) < 0 or warmup + hold >= epochs:
        raise ValueError('Nonnegative warmup_epochs and hold_epochs must leave at least one scheduled epoch')
    if type(cycles) is not int or cycles < 1 or (cycles != 1 and kind != 'triangle'):
        raise ValueError('Positive lr_schedule.cycles applies to the triangle schedule')
    remaining = epochs - warmup - hold
    if kind == 'triangle':
        if hold or remaining < 3 * cycles:
            raise ValueError('Triangle schedule requires at least three epochs per cycle and no hold')
        # Keep even-sized halves when possible. The 70-epoch, three-cycle
        # study used 24, 24 and 22 epochs with an exact peak and floor.
        pairs, extra = divmod(remaining // 2, cycles)
        lengths = [2 * (pairs + (i < extra)) + (i == cycles - 1 and remaining % 2)
                   for i in range(cycles)]
        if min(lengths) < 3:
            base, extra = divmod(remaining, cycles)
            lengths = [base + (i < extra) for i in range(cycles)]
        rates = []
        for length in lengths:
            half = length // 2
            # Even lengths include the turning point in both halves.
            rise_points = half + length % 2
            rise = [floor + (peak - floor) * i / (rise_points - 1) for i in range(rise_points)]
            rise[-1] = peak
            rates.extend(rise + list(reversed(rise[:half])))
    elif kind == 'fixed':
        rates = [peak] * (hold + remaining)
    elif kind == 'step':
        rates = [peak] * hold + [floor] * remaining
    else:
        fractions = [i / (remaining - 1) for i in range(remaining)] if remaining > 1 else [1.]
        if kind == 'cosine':
            decay = [floor + (peak - floor) * (1 + math.cos(math.pi * x)) / 2 for x in fractions]
        else:
            log_max, log_min = math.log(peak), math.log(floor)
            decay = [math.exp(log_max + (log_min - log_max) * x) for x in fractions]
        if remaining > 1:
            decay[0] = peak
        decay[-1] = floor
        rates = [peak] * hold + decay
    warm = [max(floor, rates[0] * (i + 1) / warmup) for i in range(warmup)]
    return warm + rates


def initialize_xavier(model):
    """Initialize the linear layers and individual GRU gates used by SpatialGRU."""
    from torch import nn

    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm) and module.elementwise_affine:
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.GRU):
            for name, param in module.named_parameters(recurse=False):
                if name.startswith('weight'):
                    for gate in param.chunk(3, dim=0):
                        nn.init.xavier_uniform_(gate)
                else:
                    nn.init.zeros_(param)


class ModelEMA:
    """Update the shadow model only after an AdamW step completes."""

    def __init__(self, model, decay):
        from torch import nn

        self.model = deepcopy(model).eval().requires_grad_(False)
        for module in self.model.modules():
            if isinstance(module, nn.RNNBase):
                module.flatten_parameters()
        self.decay = decay
        self.current_parameters = tuple(p.detach() for p in model.parameters())
        self.averages = tuple(self.model.parameters())

    def update(self, optimizer, args, kwargs):
        import torch

        with torch.no_grad():
            torch._foreach_lerp_(self.averages, self.current_parameters, 1 - self.decay)

    def evaluation_model(self, current):
        import torch

        with torch.no_grad():
            for shadow, value in zip(self.model.buffers(), current.buffers(), strict=True):
                shadow.copy_(value)
        return self.model


def random_state(device):
    import numpy as np
    import torch

    kind, keys, offset, gaussian, spare = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (kind, torch.from_numpy(keys.astype(np.int64)),
                                                  offset, gaussian, spare),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_random_state(state, device):
    import numpy as np
    import torch

    kind, keys, offset, gaussian, spare = state['numpy']
    random.setstate(state['python'])
    np.random.set_state((kind, keys.numpy().astype(np.uint32), offset, gaussian, spare))
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)
