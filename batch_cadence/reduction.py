"""Reduce weighted objectives and return normalized gradients by owner."""
from math import fsum
from .vectors import weight


def reduce_losses(rows):
    entries = list(rows)
    for _, _, w, _, _ in entries:
        weight(w)
    mass = fsum(row[2] for row in entries)
    scaled = ((owner, key, w / mass if mass else 0.0, loss, gradient)
              for owner, key, w, loss, gradient in entries)
    gradients = {}
    terms = []
    for owner, key, w, loss, gradient in scaled:
        terms.append(w * loss if w else 0.0)
        gradients.setdefault(owner, {})[key] = tuple(w * g if w else 0.0 for g in gradient)
    return fsum(terms), gradients
