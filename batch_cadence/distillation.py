"""Pair fixed teachers to students by identity independently of worker order."""
from .distill_local import distilled
from .ownership import owned
from .reduction import reduce_losses


def distill(shards, teachers, temperature=1.0):
    def terms():
        for worker, row in owned(shards):
            if row.key not in teachers:
                raise ValueError(f'missing teacher for {row.key!r}')
            loss, grad = distilled(row.scores, teachers[row.key], temperature)
            yield worker, row.key, row.weight, loss, grad
    return reduce_losses(terms())
