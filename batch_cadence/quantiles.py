"""Weighted multi-quantile loss for worker-owned regression targets."""
from dataclasses import dataclass
from math import fsum
from .ownership import owned
from .quantile_local import pinball
from .reduction import reduce_losses


@dataclass(frozen=True, slots=True)
class QuantileRow:
    key: str
    scores: tuple[float, ...]
    target: float
    weight: float = 1.0


def quantile_loss(shards, levels):
    levels = tuple(levels)
    if not levels or tuple(sorted(set(levels))) != levels or not all(0 < x < 1 for x in levels):
        raise ValueError('levels must be strictly increasing probabilities')

    def terms():
        for worker, row in owned(shards):
            if len(row.scores) != len(levels):
                raise ValueError('quantile count mismatch')
            pairs = [pinball(pred, row.target, level) for pred, level in zip(row.scores, levels)]
            yield (worker, row.key, row.weight, fsum(v for v, _ in pairs) / len(levels),
                   tuple(d / len(levels) for _, d in pairs))
    return reduce_losses(terms())
