"""Train with the weighted multiclass Brier objective."""
from .calibration_local import brier_term
from .ownership import owned
from .reduction import reduce_losses


def brier(shards):
    def terms():
        for worker, row in owned(shards):
            loss, gradient = brier_term(row.scores, row.target)
            yield worker, row.key, row.weight, loss, gradient
    return reduce_losses(terms())
