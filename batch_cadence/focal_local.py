"""Differentiate the focal hardness factor with respect to a signed logit."""
from .binary_loss import signed_logistic


def focal_term(margin, gamma):
    if not (0 <= gamma < float('inf')):
        raise ValueError('invalid focusing exponent')
    ce, wrong = signed_logistic(margin)
    factor = wrong ** gamma
    return factor * ce, -factor * (wrong + gamma * (1 - wrong) * ce)
