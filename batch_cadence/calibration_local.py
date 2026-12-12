"""Multiclass quadratic probability score and its logit gradient."""
from math import exp, fsum
from .log_probs import log_prob


def brier_term(scores, target):
    probs = tuple(map(exp, log_prob(scores)))
    if not 0 <= target < len(probs):
        raise ValueError('target outside vocabulary')
    errors = tuple(p - (i == target) for i, p in enumerate(probs))
    mean = fsum(p * e for p, e in zip(probs, errors))
    return fsum(e * e for e in errors), tuple(2 * p * (e - mean) for p, e in zip(probs, errors))
