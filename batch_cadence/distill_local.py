"""Temperature-scaled KL against a fixed teacher distribution."""
from math import exp, fsum, isfinite
from .log_probs import log_prob


def distilled(student, teacher, temperature):
    if not isfinite(temperature) or temperature <= 0 or len(student) != len(teacher):
        raise ValueError('invalid distillation shapes or temperature')
    s = log_prob(tuple(x / temperature for x in student))
    t = log_prob(tuple(x / temperature for x in teacher))
    mass = tuple(map(exp, t))
    loss = temperature ** 2 * fsum(p * (y - x) for p, x, y in zip(mass, s, t) if p)
    grad = tuple(temperature * (exp(x) - p) for x, p in zip(s, mass))
    return loss, grad
