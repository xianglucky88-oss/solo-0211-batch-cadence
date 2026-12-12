"""Penalize squared correlation across a partitioned pair of activations."""
from math import sqrt
from .covariance import CrossMoments, summarize


def decorrelate(shards):
    rows = {worker: tuple(points) for worker, points in shards.items()}
    global_state = CrossMoments()
    for points in rows.values():
        global_state = global_state.merge(summarize(points))
    m = global_state
    if m.xx <= 0 or m.yy <= 0:
        return 0.0, {k: ((0.0, 0.0),) * len(v) for k, v in rows.items()}
    norm_x, norm_y = sqrt(m.xx), sqrt(m.yy)
    r = (m.xy / norm_x) / norm_y
    gradients = {}
    for key, points in rows.items():
        values = []
        for x, y, w in points:
            dx, dy = (x - m.x) / norm_x, (y - m.y) / norm_y
            values.append((2 * r * w * (dy - r * dx) / norm_x,
                           2 * r * w * (dx - r * dy) / norm_y))
        gradients[key] = tuple(values)
    return r * r, gradients
