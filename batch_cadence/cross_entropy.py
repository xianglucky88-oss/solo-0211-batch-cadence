"""Globally normalize weighted softmax cross-entropy across workers."""
from math import exp, fsum
from .log_probs import log_prob
from .ownership import owned
from .reduction import reduce_losses
from .smoothing import smoothed_target


def cross_entropy(shards, smoothing=0.0):
    def terms():
        for worker, row in owned(shards):
            logs = log_prob(row.scores)
            target = smoothed_target(len(logs), row.target, smoothing)
            loss = -fsum(t * logp for t, logp in zip(target, logs) if t)
            yield worker, row.key, row.weight, loss, tuple(exp(p) - t for t, p in zip(target, logs))
    return reduce_losses(terms())
