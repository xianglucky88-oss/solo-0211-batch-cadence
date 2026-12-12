"""Validate supervised soft-mask entries after ignored pixels are removed."""
from math import isfinite


def supervised(pairs):
    for prediction, label in pairs:
        if label is None:
            continue
        if label not in (0, 1) or not isfinite(prediction) or not 0 <= prediction <= 1:
            raise ValueError('invalid supervised pixel')
        yield prediction, label
