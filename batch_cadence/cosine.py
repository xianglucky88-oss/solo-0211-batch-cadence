"""Unit directions and tangent gradients for cosine objectives."""
from math import fsum, hypot
from .vectors import finite_vector


def unit(values):
    finite_vector(values)
    norm = hypot(*values)
    if not norm:
        return (0.0,) * len(values), 0.0
    return tuple(x / norm for x in values), norm


def cosine_pair(left, right):
    if len(left) != len(right):
        raise ValueError('embedding dimension mismatch')
    l, ln = unit(left)
    r, rn = unit(right)
    if not ln or not rn:
        return 0.0, (0.0,) * len(l), (0.0,) * len(r)
    c = fsum(x * y for x, y in zip(l, r))
    return c, tuple((y - c * x) / ln for x, y in zip(l, r)), tuple((x - c * y) / rn for x, y in zip(l, r))
