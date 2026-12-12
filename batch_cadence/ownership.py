"""Check identities and retain worker ownership of globally unique samples."""


def owned(shards):
    seen = set()
    for worker, rows in shards.items():
        for row in rows:
            if row.key in seen:
                raise ValueError(f'duplicate sample {row.key!r}')
            seen.add(row.key)
            yield worker, row
