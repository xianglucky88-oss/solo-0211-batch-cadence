"""Worker-owned routed token with an expert probability distribution."""
from dataclasses import dataclass
from math import fsum, isclose
from .vectors import finite_vector


@dataclass(frozen=True, slots=True)
class Assignment:
    key: str
    probabilities: tuple[float, ...]
    expert: int

    def validate(self, experts):
        finite_vector(self.probabilities)
        if (len(self.probabilities) != experts or min(self.probabilities) < 0
                or not isclose(fsum(self.probabilities), 1.0, abs_tol=1e-10, rel_tol=0)
                or not 0 <= self.expert < experts):
            raise ValueError('invalid expert assignment')
