"""Weighted cross-feature moments with pairwise merging."""
from dataclasses import dataclass
from .vectors import finite_vector, weight


@dataclass(frozen=True, slots=True)
class CrossMoments:
    mass: float = 0.0
    x: float = 0.0
    y: float = 0.0
    xx: float = 0.0
    xy: float = 0.0
    yy: float = 0.0

    def merge(self, other):
        if not self.mass:
            return other
        if not other.mass:
            return self
        mass = self.mass + other.mass
        ratio = other.mass / mass
        dx, dy = other.x - self.x, other.y - self.y
        bridge = self.mass * ratio
        return CrossMoments(mass, self.x + dx * ratio, self.y + dy * ratio,
                            self.xx + other.xx + bridge * dx * dx,
                            self.xy + other.xy + bridge * dx * dy,
                            self.yy + other.yy + bridge * dy * dy)


def summarize(points):
    result = CrossMoments()
    for x, y, w in points:
        finite_vector((x, y))
        weight(w)
        result = result.merge(CrossMoments(w, x, y))
    return result
