"""Soft Dice with global smoothing and masked gradients."""
from math import fsum, isfinite
from .dice_terms import dice_terms


def dice(shards, smoothing=1.0):
    if not isfinite(smoothing) or smoothing <= 0:
        raise ValueError('smoothing must be positive')
    rows = {worker: tuple(pairs) for worker, pairs in shards.items()}
    terms = [dice_terms(pairs) for pairs in rows.values()]
    numerator = 2 * fsum(x[0] for x in terms) + smoothing
    denominator = fsum(x[1] + x[2] for x in terms) + smoothing
    score = numerator / denominator
    gradients = {worker: tuple(0.0 if y is None else (score - 2 * y) / denominator
                               for _, y in pairs) for worker, pairs in rows.items()}
    return 1 - score, gradients
