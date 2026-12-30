"""From which day a source writes a column differently. Plain Python, like batch_sizes.py.

It works on counts per batch and format. A format is the shape of a value, such as N-N-N for a date.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from datetime import date
from typing import NamedTuple

# A column has changed if at least this share of a batch is in a format never used before...
NEW_FORMAT_SHARE = 0.1
# ...or if at least this share of a batch is wrong. A few wrong values are ordinary bad rows.
WRONG_SHARE = 0.5
EMPTY = "empty"


class Count(NamedTuple):
    rows: int
    wrong: int


Counts = Mapping[tuple[date, str], Count]


def changes(counts: Counts, by_format_only: bool = False) -> dict[tuple[date, str], date]:
    """The first batch of a change, for each batch and format whose wrong values it explains.

    There must be an earlier batch without the change. If the column always looked like this, then
    nothing shows that it changed. ``by_format_only`` is for a check that also depends on other
    files: there, many wrong values say nothing about the column.
    """
    days = sorted({day for day, _ in counts})
    rows, wrong = Counter(), Counter()
    for (day, _), count in counts.items():
        rows[day] += count.rows
        wrong[day] += count.wrong

    def first_day(day: date, changed: Callable[[date], bool]) -> date | None:
        """Go back from this batch while the change is there. None if it is there from the start."""
        first = None
        for d in reversed([d for d in days if d <= day]):
            if not changed(d):
                return first
            first = d
        return None

    found = {}
    for (day, written_as), count in counts.items():
        if not count.wrong:
            continue
        used = {d: counts[(d, written_as)].rows for d in days if (d, written_as) in counts}
        first = None
        if written_as != EMPTY:
            first = first_day(
                day, lambda d, used=used: used.get(d, 0) >= NEW_FORMAT_SHARE * rows[d]
            )
            if first and min(used) < first:
                first = None  # Some earlier rows were already written like this.
        if first is None and not by_format_only:
            first = first_day(day, lambda d: wrong[d] >= WRONG_SHARE * rows[d])
        if first:
            found[(day, written_as)] = first
    return found


def usual_format(counts: Counts, before: date) -> str | None:
    """The format of most rows in the batches before this day."""
    seen = Counter()
    for (day, written_as), count in counts.items():
        if day < before:
            seen[written_as] += count.rows
    return min(seen, key=lambda f: (-seen[f], f)) if seen else None
