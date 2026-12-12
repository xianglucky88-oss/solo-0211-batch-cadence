"""Training rows for pairwise ranking."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RankingRow:
    key: str
    query: str
    relevance: int
    score: float
