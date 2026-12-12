"""Accumulate both roles in pair scores and backpropagate L2 normalization."""
from math import fsum, isfinite


def add_pair(rows, output, anchor, candidate, slope):
    left, right = rows[anchor].unit, rows[candidate].unit
    for index, (x, y) in enumerate(zip(left, right)):
        output[anchor][index] += slope * y
        output[candidate][index] += slope * x


def input_gradients(rows, slopes):
    output = {}
    for row, gradient in zip(rows, slopes):
        radial = fsum(value * unit for value, unit in zip(gradient, row.unit))
        tangent = tuple(((value - radial * unit) / row.scaled_norm) / row.scale
                        for value, unit in zip(gradient, row.unit))
        if not all(map(isfinite, tangent)):
            raise ValueError('embedding gradient is outside the finite range')
        output.setdefault(row.owner, {})[row.source.key] = tangent
    return output
