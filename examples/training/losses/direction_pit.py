"""Per-scene framewise PIT. Each scene contributes one scalar to the objective."""
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F


class DirectionPIT(nn.Module):
    def __init__(self, *, context, direction_weight, activity_weight):
        super().__init__()
        slots = context['max_sources']
        if not 1 <= slots <= 6:
            raise ValueError('Example exact permutation matcher supports 1 to 6 source slots')
        if min(direction_weight, activity_weight) < 0 or direction_weight + activity_weight == 0:
            raise ValueError('Use nonnegative loss weights with at least one positive weight')
        self.register_buffer('permutations', torch.tensor(list(permutations(range(slots)))), persistent=False)
        self.register_buffer('slots', torch.arange(slots), persistent=False)
        self.direction_weight, self.activity_weight = direction_weight, activity_weight

    def forward(self, output, labels):
        doa = labels['doa']
        vad = labels['vad_sources'].float()
        if vad.ndim == 4:
            vad = vad.mean(2)
        extra = len(self.slots) - vad.size(-1)
        if extra < 0 or vad.shape[:2] != output['activity'].shape[:2]:
            raise ValueError('Check speaker capacity, label segment length and hop')
        inclination, azimuth = F.pad(doa, (0, extra)).unbind(2)
        target = torch.stack((inclination.sin()*azimuth.cos(), inclination.sin()*azimuth.sin(),
                              inclination.cos()), -1)
        vad = F.pad(vad, (0, extra))
        angular_cost = 1 - (output['vectors'].float().unsqueeze(-2) * target.unsqueeze(-3)).sum(-1)
        logits = output['logits'].float().unsqueeze(-1)
        binary_cost = F.softplus(logits) - logits * vad.unsqueeze(-2)
        cost = self.direction_weight * angular_cost * vad.unsqueeze(-2) + self.activity_weight * binary_cost
        scores = cost[..., self.slots, self.permutations].mean(-1)
        return scores.min(-1).values.mean(1)  # [B], independently normalized per scene


def build(**kwargs):
    return DirectionPIT(**kwargs)
