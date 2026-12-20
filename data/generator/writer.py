"""Write daily batches as CSV files, locally or to a mounted UC volume path."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import date, timedelta
from pathlib import Path

from generator.core import InsuranceGenerator


def write_csv(rows: Iterable[Mapping[str, object]], path: Path) -> int:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def write_batches(
    generator: InsuranceGenerator, out: Path, first_day: date, days: int
) -> tuple[Counter, Counter]:
    """Write ``days`` batches and return (rows per entity, injected issues)."""
    written: Counter = Counter()
    injected: Counter = Counter()
    for offset in range(days):
        day = first_day + timedelta(days=offset)
        claims = generator.claims(day)
        batch = {
            "customers": generator.customers(day),
            "policies": generator.policies(day),
            "claims": claims.rows,
        }
        for entity, rows in batch.items():
            path = out / entity / f"batch_date={day.isoformat()}" / f"{entity}.csv"
            written[entity] += write_csv(rows, path)
        injected.update(claims.injected)
    return written, injected
