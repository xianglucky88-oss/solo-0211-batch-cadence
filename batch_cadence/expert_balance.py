"""Objective for uneven routing with hard assignments kept fixed."""
from collections import Counter
from math import fsum
from .ownership import owned


def balance(shards, experts):
    if experts < 1:
        raise ValueError('positive expert count required')
    rows = list(owned(shards))
    if not rows:
        return 0.0, {}
    for _, row in rows:
        row.validate(experts)
    counts = Counter(row.expert for _, row in rows)
    slope = tuple(experts * (counts[i] / len(rows)) / len(rows) for i in range(experts))
    output = {}
    for worker, row in rows:
        output.setdefault(worker, {})[row.key] = slope
    return fsum(p * d for _, row in rows for p, d in zip(row.probabilities, slope)), output
