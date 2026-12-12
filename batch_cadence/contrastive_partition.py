"""Reduce tiled logits with a changing reference maximum."""
from math import exp, fsum, inf


def partition(tiles, temperature):
    peak, mass = -inf, 0.0
    for tile in tiles:
        if not tile:
            continue
        next_peak = max(peak, max(score for _, score in tile))
        terms = (exp((score - next_peak) / temperature) for _, score in tile)
        mass = fsum((mass * exp((peak - next_peak) / temperature), fsum(terms)))
        peak = next_peak
    return peak, mass
