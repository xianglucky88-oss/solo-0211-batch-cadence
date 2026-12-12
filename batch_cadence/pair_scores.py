"""Construct within-query ordered preference pairs."""
from collections import defaultdict


def preferences(rows):
    by_group = defaultdict(list)
    for item in rows:
        by_group[item[1].query].append(item)
    for items in by_group.values():
        for owner, row in items:
            for other_owner, other in items:
                if row.relevance > other.relevance:
                    yield owner, row, other_owner, other
