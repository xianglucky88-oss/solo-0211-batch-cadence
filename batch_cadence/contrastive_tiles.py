"""Visit bounded, reusable blocks of cross-shard cosine scores."""
from math import fsum


def score_tiles(rows, anchor, block_size):
    vector = rows[anchor].unit
    for start in range(0, len(rows), block_size):
        yield [
            (index, fsum(left * right for left, right in zip(vector, rows[index].unit)))
            for index in range(start, min(start + block_size, len(rows)))
            if index != anchor
        ]
