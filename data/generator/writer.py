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


def next_batch_day(out: Path, book_start: date) -> date:
    """Return the day after the latest batch, or the book start if there is none.

    Claims are written last, so a day that was only partly written has no claims
    file and is generated again.
    """
    days = [
        date.fromisoformat(folder.name.removeprefix("batch_date="))
        for folder in (out / "claims").glob("batch_date=*")
        if (folder / "claims.csv").is_file()
    ]
    return max(days) + timedelta(days=1) if days else book_start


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
