"""Sufficient statistics for a global soft Dice objective."""
from math import fsum
from .pixels import supervised


def dice_terms(pairs):
    valid = list(supervised(pairs))
    return (fsum(p * y for p, y in valid), fsum(p for p, _ in valid),
            sum(y for _, y in valid))
