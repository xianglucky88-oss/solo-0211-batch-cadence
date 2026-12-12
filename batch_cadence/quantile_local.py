"""Pinball score with a zero subgradient at exact hits."""
from math import isfinite


def pinball(prediction, target, tau):
    if not (isfinite(prediction) and isfinite(target) and 0 < tau < 1):
        raise ValueError('invalid quantile regression point')
    gap = prediction - target
    slope = (1 - tau) if gap > 0 else -tau if gap < 0 else 0.0
    return gap * slope, slope
