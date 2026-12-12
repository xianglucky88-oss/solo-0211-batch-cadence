"""Directional finite difference for end-to-end objective diagnostics."""
from math import isfinite


def directional_difference(objective, point, direction, step=1e-5):
    if (len(point) != len(direction) or not isfinite(step) or step <= 0
            or not all(isfinite(x) for x in (*point, *direction))):
        raise ValueError('invalid finite-difference probe')
    upper = tuple(x + step * d for x, d in zip(point, direction))
    lower = tuple(x - step * d for x, d in zip(point, direction))
    return (objective(upper) - objective(lower)) / (2 * step)
