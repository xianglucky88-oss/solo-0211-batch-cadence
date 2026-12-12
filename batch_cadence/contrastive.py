"""Global weighted supervised contrastive loss without a dense score matrix."""
from collections import Counter
from math import exp, fsum, isfinite, log

from .contrastive_gradient import add_pair, input_gradients
from .contrastive_partition import partition
from .contrastive_rows import normalize_rows
from .contrastive_tiles import score_tiles


def supervised_contrastive(shards, *, temperature=0.1, block_size=256):
    """Compare active anchors with all other rows across every input shard."""
    if not isfinite(temperature) or temperature < 1e-12:
        raise ValueError('temperature must be finite and at least 1e-12')
    if type(block_size) is not int or block_size <= 0:
        raise ValueError('block size must be a positive integer')
    rows = normalize_rows(shards)
    labels = Counter(row.source.label for row in rows)
    slopes = [[0.0] * len(row.unit) for row in rows]
    active = [(index, row) for index, row in enumerate(rows)
              if row.source.weight and labels[row.source.label] > 1]
    scale = max((row.source.weight for _, row in active), default=1.0)
    total = fsum(row.source.weight / scale for _, row in active)
    terms = []
    for index, row in active:
        positive_mass = 1.0 / (labels[row.source.label] - 1)
        weight = (row.source.weight / scale) / total
        peak, mass = partition(score_tiles(rows, index, block_size), temperature)
        tile_losses = []
        for tile in score_tiles(rows, index, block_size):
            gaps = []
            for candidate, score in tile:
                shifted = (score - peak) / temperature
                target = 0.0
                if rows[candidate].source.label == row.source.label:
                    target = positive_mass
                    gaps.append(-shifted * positive_mass)
                slope = (exp(shifted) / mass - target) * weight / temperature
                add_pair(rows, slopes, index, candidate, slope)
            tile_losses.append(fsum(gaps))
        terms.append(weight * (log(mass) + fsum(tile_losses)))
    return fsum(terms), input_gradients(rows, slopes)
