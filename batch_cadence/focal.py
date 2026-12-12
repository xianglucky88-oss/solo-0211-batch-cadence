"""Binary focal objective with one scalar score per example."""
from .focal_local import focal_term
from .ownership import owned
from .reduction import reduce_losses


def focal(shards, gamma=2.0):
    def terms():
        for worker, row in owned(shards):
            if len(row.scores) != 1 or row.target not in (0, 1):
                raise ValueError('focal expects binary examples')
            direction = 2 * row.target - 1
            value, derivative = focal_term(direction * row.scores[0], gamma)
            yield worker, row.key, row.weight, value, (direction * derivative,)
    return reduce_losses(terms())
