"""Stable binary logistic loss for a signed logit."""
from math import exp, isfinite, log1p


def signed_logistic(margin):
    if not isfinite(margin):
        raise ValueError('nonfinite margin')
    small = exp(-abs(margin))
    incorrect = small / (1 + small) if margin >= 0 else 1 / (1 + small)
    return max(-margin, 0) + log1p(small), incorrect
