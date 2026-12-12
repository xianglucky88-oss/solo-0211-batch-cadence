"""Compute teacher-forced negative log likelihood on non-padding positions."""
from math import exp
from .log_probs import log_prob


def token_terms(row):
    if len(row.scores) != len(row.classes):
        raise ValueError('one target required per position')
    for scores, target in zip(row.scores, row.classes):
        if target is None:
            yield 0, 0.0, (0.0,) * len(scores)
            continue
        if not 0 <= target < len(scores):
            raise ValueError('target outside vocabulary')
        logs = log_prob(scores)
        yield 1, -logs[target], tuple(exp(p) - (i == target) for i, p in enumerate(logs))
