"""Shift-invariant log softmax."""
from math import exp, log, fsum
from .vectors import finite_vector


def log_prob(scores):
    finite_vector(scores)
    peak = max(scores)
    shifted = tuple(score - peak for score in scores)
    normalizer = log(fsum(exp(score) for score in shifted))
    return tuple(score - normalizer for score in shifted)
