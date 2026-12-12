"""Normalize teacher-forced loss by the global count of real tokens."""
from math import fsum
from .ownership import owned
from .token_local import token_terms


def token_loss(shards):
    entries = [(worker, row.key, tuple(token_terms(row))) for worker, row in owned(shards)]
    count = sum(n for _, _, terms in entries for n, _, _ in terms)
    scale = max(1, count)
    grads = {}
    for worker, key, terms in entries:
        grads.setdefault(worker, {})[key] = tuple(tuple(d / scale for d in g) for _, _, g in terms)
    return fsum(v for _, _, terms in entries for _, v, _ in terms) / scale, count, grads
