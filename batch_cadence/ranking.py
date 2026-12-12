"""Pairwise logistic ranking objective and per-document derivatives."""
from math import fsum, isfinite
from .binary_loss import signed_logistic
from .ownership import owned
from .pair_scores import preferences
from .rank_examples import RankingRow


def rank_pairs(shards):
    items = list(owned(shards))
    if not all(isinstance(row, RankingRow) and isfinite(row.score) for _, row in items):
        raise ValueError('expected finite ranking rows')
    grads = {(owner, row.key): [] for owner, row in items}
    values = []
    for left, good, right, bad in preferences(items):
        ce, p = signed_logistic(good.score - bad.score)
        values.append(ce)
        grads[left, good.key].append(-p)
        grads[right, bad.key].append(p)
    count = max(1, len(values))
    result = {}
    for (owner, key), terms in grads.items():
        result.setdefault(owner, {})[key] = fsum(terms) / count
    return fsum(values) / count, result
