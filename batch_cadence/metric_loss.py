"""Paired embedding loss for independently owned batch samples."""
from dataclasses import dataclass
from .cosine import cosine_pair
from .ownership import owned
from .reduction import reduce_losses


@dataclass(frozen=True, slots=True)
class Pair:
    key: str
    left: tuple[float, ...]
    right: tuple[float, ...]
    match: bool
    weight: float = 1.0


def cosine_loss(shards, margin=0.0):
    if not -1 <= margin < 1:
        raise ValueError('margin must be in [-1, 1)')

    def terms():
        for owner, row in owned(shards):
            similarity, left, right = cosine_pair(row.left, row.right)
            if row.match:
                value, sign = 1 - similarity, -1
            else:
                value, sign = max(0.0, similarity - margin), int(similarity > margin)
            yield owner, row.key, row.weight, value, tuple(sign * d for d in (*left, *right))
    return reduce_losses(terms())
