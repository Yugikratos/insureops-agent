"""Whether a batch is as big as usual. Plain Python, so that the jobs, previews and tests agree.

The two limits are the repository owner's. The number of good batches needed is Claude Code's.
"Usual" is the median of the recent good batches of the same source, and a batch is good if it
arrived and was not short itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from statistics import median
from typing import NamedTuple

import dq_rules as rules

MISSING = "missing"
TOO_LOW = "too low"
LOW = "low"
NORMAL = "normal"
NO_HISTORY = "not enough history"
# The statuses that fail the row-count check. LOW is only a warning.
FAILED = (MISSING, TOO_LOW)


class Size(NamedTuple):
    usual_rows: float | None
    good_batches: int
    status: str


def judge(rows_by_day: Mapping[date, int]) -> dict[date, Size]:
    """Compare each batch of one source with the batches before it.

    ``rows_by_day`` holds what the source sent for each batch date, with a file that came twice
    counted once, and zero for a file that never arrived.
    """
    days = sorted(rows_by_day)
    sizes = {}
    for n, day in enumerate(days):
        window = days[max(0, n - rules.RECENT_BATCHES) : n]
        arrived = [rows_by_day[d] for d in window if rows_by_day[d] > 0]
        good = [r for r in arrived if r >= rules.WARN_SHARE_OF_USUAL_ROWS * median(arrived)]
        usual = float(median(good)) if len(good) >= rules.MIN_GOOD_BATCHES else None
        sizes[day] = Size(usual, len(good), _status(rows_by_day[day], usual))
    return sizes


def _status(rows: int, usual: float | None) -> str:
    if rows == 0:
        return MISSING
    if usual is None:
        return NO_HISTORY
    if rows < rules.MIN_SHARE_OF_USUAL_ROWS * usual:
        return TOO_LOW
    return LOW if rows < rules.WARN_SHARE_OF_USUAL_ROWS * usual else NORMAL
