"""Data-quality incidents described as data, so that a test case needs no code of its own.

An incident is a few daily batches from the normal generator with some events applied, in the order
they are listed. ``day`` counts back from the newest batch: 0 is the newest, 1 the day before.

The previous run saw every batch except the newest, each loaded once and without a code bug. This
run sees everything. Failures that the previous run already had are old, and the rest are new.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from generator.config import GeneratorConfig, IssueLimits
from generator.core import InsuranceGenerator, Row
from generator.writer import write_csv

NEWEST = date(2026, 11, 7)
MAX_DAYS = 14
SOURCES = ("customers", "policies", "claims")
# A few ordinary bad rows on every day, so that old and unrelated failures are always present.
BACKGROUND = IssueLimits(
    null_policy_id=2, duplicate_claim=2, future_loss_date=2, orphan_policy=2, negative_amount=2
)
DATES = ("loss_date", "reported_date")
AMOUNTS = ("claim_amount", "assessed_amount", "paid_amount")

# How each format writes a value. The name shows what a value looks like afterwards.
DATE_FORMATS = {
    "31/12/2026": "%d/%m/%Y",
    "12/31/2026": "%m/%d/%Y",
    "31.12.2026": "%d.%m.%Y",
    "20261231": "%Y%m%d",
    "2026-31-12": "%Y-%d-%m",
}
AMOUNT_FORMATS: dict[str, Callable[[float], str]] = {
    "1234,56": lambda v: f"{v:.2f}".replace(".", ","),
    "1,234.56": lambda v: f"{v:,.2f}",
    "$1234.56": lambda v: f"${v:.2f}",
    "1234.56 USD": lambda v: f"{v:.2f} USD",
    "-1234.56": lambda v: f"{-v:.2f}",
}
ID_FORMATS: dict[str, Callable[[str], str]] = {
    "POL2026123100001": lambda v: v.replace("-", ""),
    "pol-20261231-00001": str.lower,
}
EMPTY = "empty"

# Bugs in our own code. They change the typed value and never the raw one.
BUGS = {
    "swap_day_month": "loss_date is read with day and month swapped",
    "add_a_year": "loss_date is read one year too late",
    "flip_sign": "claim_amount gets the wrong sign",
    "cut_policy_id": "policy_id loses its last character",
    "lose_policy_id": "policy_id is lost",
    "double_rows": "every claim comes out twice",
}

FileKey = tuple[str, date, str]


@dataclass
class Delivery:
    """The files that arrived, and what our own side did with them."""

    files: dict[FileKey, list[Row]]
    rng: random.Random
    # How often our job loaded a file again after its first load.
    extra_loads: dict[FileKey, int] = field(default_factory=dict)
    bugs: list[str] = field(default_factory=list)
    raw_rows_available: bool = True
    lineage_available: bool = True

    def key(self, source: str, day: int) -> FileKey:
        found = (source, _date(day), f"{source}.csv")
        if found not in self.files:
            raise ValueError(f"there is no {source} file for day {day}")
        return found


@dataclass(frozen=True)
class Incident:
    key: str
    seed: int
    events: tuple[dict, ...] = ()
    days: int = 6
    released: bool = False

    def __post_init__(self) -> None:
        if not 2 <= self.days <= MAX_DAYS:
            raise ValueError(f"days must be between 2 and {MAX_DAYS}")

    @property
    def run_id(self) -> str:
        """An opaque ID, so that nothing the agent sees names the incident."""
        return "run-" + hashlib.sha256(f"{self.key}:{self.seed}".encode()).hexdigest()[:10]

    @property
    def releases(self) -> tuple[str, str]:
        """Code version of the previous run and of this one."""
        before, after = (
            hashlib.sha256(f"{self.seed}:{n}".encode()).hexdigest()[:7] for n in (1, 2)
        )
        return before, after if self.released else before


def _date(day: int) -> date:
    return NEWEST - timedelta(days=day)


# --- Events


def file_missing(d: Delivery, source: str, day: int = 0) -> None:
    """The file of that day has not arrived by the time of this run."""
    del d.files[d.key(source, day)]


def file_sent_again(
    d: Delivery,
    source: str,
    day: int = 0,
    arrives: int | None = None,
    keep: float = 1.0,
    changed_rows: int = 0,
) -> None:
    """The source sends that day's file a second time under another name. It arrives with the batch
    of day `arrives` (by default the same day). `keep` is the share of the rows that the second file
    holds. In `changed_rows` of them, one value differs from the first file."""
    rows = [dict(r) for r in d.files[d.key(source, day)]]
    rows = rows[: math.ceil(len(rows) * keep)]
    column = {"claims": "claim_amount", "policies": "annual_premium", "customers": "city"}[source]
    for row in d.rng.sample(rows, changed_rows):
        value = row[column]
        row[column] = f"New {value}" if isinstance(value, str) else round(float(value) * 1.1, 2)
    folder = _date(day if arrives is None else arrives)
    number = 2 + sum(s == source and f == folder and n != f"{s}.csv" for s, f, n in d.files)
    d.files[(source, folder, f"{source}_{number}.csv")] = rows


def file_loaded_again(d: Delivery, source: str, day: int = 0, times: int = 1) -> None:
    """Our job loads that day's file again, `times` times, each in a run of its own, without
    removing what it loaded before."""
    key = d.key(source, day)
    d.extra_loads[key] = d.extra_loads.get(key, 0) + times


def file_cut_short(d: Delivery, source: str, keep: float, day: int = 0) -> None:
    """Only the first part of that day's file arrived. `keep` is the share of the rows in it."""
    rows = d.files[d.key(source, day)]
    del rows[math.ceil(len(rows) * keep) :]


def column_reformatted(
    d: Delivery, column: str, format: str, from_day: int = 0, share: float = 1.0
) -> None:
    """From that day on, the source writes one claims column in another format. `share` is the part
    of the rows that it does this for."""
    if format == EMPTY:
        write: Callable = lambda v: None  # noqa: E731
    elif column in DATES and format in DATE_FORMATS:
        write = lambda v: v.strftime(DATE_FORMATS[format])  # noqa: E731
    elif column in AMOUNTS and format in AMOUNT_FORMATS:
        write = lambda v: AMOUNT_FORMATS[format](float(v))  # noqa: E731
    elif column == "policy_id" and format in ID_FORMATS:
        write = ID_FORMATS[format]
    else:
        raise ValueError(f"{column} cannot be written as {format!r}")
    for (source, day, _), rows in d.files.items():
        if source == "claims" and day >= _date(from_day):
            for row in d.rng.sample(rows, round(len(rows) * share)):
                if row[column] is not None:
                    row[column] = write(row[column])


def bad_rows(d: Delivery, fault: str, count: int, day: int = 0) -> None:
    """Exactly `count` rows of that day's claims file have an ordinary fault, with nothing else in
    common. List this before any `column_reformatted`."""
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    on, key = _date(day), d.key("claims", day)
    copies = Counter(r["claim_id"] for r in d.files[key])
    # Leave out the ordinary rows that already have this fault, so that the count is exact.
    if fault == "repeated_row":
        rows = list({r["claim_id"]: r for r in d.files[key]}.values())
    else:
        rows = [r for r in d.files[key] if not FAULTS[fault](r, on)]
    clean = [
        r
        for r in rows
        if copies[r["claim_id"]] == 1 and not any(has(r, on) for has in FAULTS.values())
    ]
    for n, row in enumerate(d.rng.sample(clean, count), start=1):
        if fault == "missing_policy_id":
            row["policy_id"] = None
        elif fault == "unknown_policy":
            row["policy_id"] = f"POL-MISSING-{on:%Y%m%d}-9{n:04d}"
        elif fault == "future_loss_date":
            row["loss_date"] = on + timedelta(days=d.rng.randint(1, 365))
        elif fault == "negative_amount":
            row["claim_amount"] = -abs(float(row["claim_amount"]))
        else:
            rows.append(dict(row))
    d.files[key] = rows


FAULTS: dict[str, Callable[[Row, date], bool]] = {
    "missing_policy_id": lambda row, on: row["policy_id"] is None,
    "unknown_policy": lambda row, on: "MISSING" in str(row["policy_id"]),
    "future_loss_date": lambda row, on: row["loss_date"] > on,
    "negative_amount": lambda row, on: float(row["claim_amount"]) < 0,
    "repeated_row": lambda row, on: False,
}


def text_in_rows(d: Delivery, column: str, text: str, every: int = 1, day: int = 0) -> None:
    """Every n-th row of that day's claims file holds this text in one column."""
    for row in d.files[d.key("claims", day)][::every]:
        row[column] = text


def code_bug(d: Delivery, bug: str) -> None:
    """Our own code handles a value wrongly in this run, in every batch. The raw rows stay right.
    Set `released: true` as well if the bug came with a release."""
    if bug not in BUGS:
        raise ValueError(f"unknown bug {bug!r}")
    d.bugs.append(bug)


def raw_rows_unavailable(d: Delivery) -> None:
    """The failing rows can no longer be looked up in the raw layer."""
    d.raw_rows_available = False


def lineage_unavailable(d: Delivery) -> None:
    """The catalog has not recorded yet which tables feed the checked table."""
    d.lineage_available = False


EVENTS: dict[str, Callable] = {
    f.__name__: f
    for f in (
        file_missing,
        file_sent_again,
        file_loaded_again,
        file_cut_short,
        column_reformatted,
        bad_rows,
        text_in_rows,
        code_bug,
        raw_rows_unavailable,
        lineage_unavailable,
    )
}


# --- Building an incident


def parse(key: str, incident: dict) -> Incident:
    """Read an incident from a YAML case. Mistakes give an error that says what is wrong.

    The run ID comes from ``key``, or from the case's own ID.
    """
    unknown = set(incident) - {"key", "seed", "days", "released", "events"}
    if unknown or "seed" not in incident:
        raise ValueError(
            f"{key}: needs a seed, and has unknown fields: {sorted(unknown) or 'none'}"
        )
    kinds = [item.get("type") for item in incident.get("events") or []]
    if "column_reformatted" in kinds and "bad_rows" in kinds[kinds.index("column_reformatted") :]:
        raise ValueError(f"{key}: list bad_rows before column_reformatted")
    for item in incident.get("events") or []:
        function = EVENTS.get(item.get("type"))
        if function is None:
            raise ValueError(f"{key}: unknown event {item.get('type')!r}")
        try:
            inspect.signature(function).bind(None, **{k: v for k, v in item.items() if k != "type"})
        except TypeError as error:
            raise ValueError(f"{key}: {item['type']}: {error}") from None
    events = tuple(incident.get("events") or ())
    fields = {k: incident[k] for k in ("days", "released") if k in incident}
    return Incident(incident.get("key", key), incident["seed"], events, **fields)


def build(incident: Incident) -> Delivery:
    """The incident's files, as rows by (source, batch date, file name), with its events applied."""
    config = GeneratorConfig(
        seed=incident.seed,
        customers_per_day=60,
        policies_per_day=120,
        claims_per_day=150,
        issues=BACKGROUND,
    )
    start = _date(incident.days - 1)
    generator = InsuranceGenerator(config, start)
    files: dict[FileKey, list[Row]] = {}
    for n in range(incident.days):
        day = start + timedelta(days=n)
        batch = {
            "customers": generator.customers(day),
            "policies": generator.policies(day),
            "claims": generator.claims(day).rows,
        }
        for source, rows in batch.items():
            files[(source, day, f"{source}.csv")] = [dict(r) for r in rows]
    delivery = Delivery(files, random.Random(f"{incident.seed}:events"))
    for item in incident.events:
        EVENTS[item["type"]](delivery, **{k: v for k, v in item.items() if k != "type"})
    return delivery


def write(incident: Incident, root: Path) -> Delivery:
    """Write the incident's files under root/<run id>."""
    delivery = build(incident)
    for (source, day, name), rows in delivery.files.items():
        write_csv(rows, root / incident.run_id / source / f"batch_date={day}" / name)
    return delivery
