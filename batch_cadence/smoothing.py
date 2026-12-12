"""Construct a target law with uniform label smoothing."""


def smoothed_target(size, correct, epsilon):
    if not 0 <= epsilon < 1 or not 0 <= correct < size:
        raise ValueError('invalid target or smoothing')
    background = epsilon / size
    return tuple(background + (1 - epsilon if c == correct else 0) for c in range(size))
