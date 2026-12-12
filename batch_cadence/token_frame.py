"""A worker-owned padded microbatch row."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenRow:
    key: str
    scores: tuple[tuple[float, ...], ...]
    classes: tuple[int | None, ...]
