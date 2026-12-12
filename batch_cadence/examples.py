"""Records shared by multiclass objectives."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Example:
    key: str
    scores: tuple[float, ...]
    target: int
    weight: float = 1.0
