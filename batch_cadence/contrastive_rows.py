"""Validate and normalize embeddings before comparing them across shards."""
from dataclasses import dataclass
from math import hypot

from .ownership import owned
from .vectors import finite_vector, weight


@dataclass(frozen=True, slots=True)
class ContrastiveRow:
    key: str
    label: str
    embedding: tuple[float, ...]
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class UnitRow:
    owner: str
    source: ContrastiveRow
    unit: tuple[float, ...]
    scale: float
    scaled_norm: float


def normalize_rows(shards):
    rows = []
    dimension = None
    for owner, row in owned(shards):
        if not isinstance(row.key, str) or not row.key or not isinstance(row.label, str):
            raise ValueError('expected a nonempty key and a string label')
        finite_vector(row.embedding)
        weight(row.weight)
        scale = max(map(abs, row.embedding))
        if not scale:
            raise ValueError('embedding norm must be positive')
        scaled = tuple(value / scale for value in row.embedding)
        scaled_norm = hypot(*scaled)
        if dimension is None:
            dimension = len(row.embedding)
        if len(row.embedding) != dimension:
            raise ValueError('embedding dimensions differ')
        unit = tuple(value / scaled_norm for value in scaled)
        rows.append(UnitRow(owner, row, unit, scale, scaled_norm))
    return sorted(rows, key=lambda row: row.source.key)
