"""Shared finite-vector and weighted-example validation."""
from math import isfinite


def finite_vector(values):
    if not values or not all(isfinite(x) for x in values):
        raise ValueError('expected a nonempty finite vector')


def weight(value):
    if not isfinite(value) or value < 0:
        raise ValueError('expected finite nonnegative weight')
