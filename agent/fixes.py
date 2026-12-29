"""What to do about each cause, and the queries that can help.

The pipeline owns every table it builds. A manual change would be refused, or undone by the next
run. So no fix here writes to a table: it asks the source, loads a file again, or changes how the
pipeline reads one. The SQL is always a single SELECT for the pipeline to use. Code builds it from
the templates below, and no model writes any part of it.

Only the standard library is imported, because the evidence job uses the list of formats as well.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from agent.causes import MISSING, Cause, Finding
from agent.safe_text import listing, quoted

DATE, AMOUNT = "DATE", "DECIMAL(18, 2)"
# How to read a value in each format, with @ for the column. Each one reads nothing but its own
# format. A layout that starts with the year is left out: with day and month swapped, many values
# still look right, so nobody could tell which way round they are.
_DATES = {
    layout: f"CAST(try_to_timestamp(@, '{layout}') AS DATE)"
    for layout in (
        "dd/MM/yyyy",
        "MM/dd/yyyy",
        "dd.MM.yyyy",
        "dd-MM-yyyy",
        "MM-dd-yyyy",
        "yyyyMMdd",
    )
}
_AMOUNTS = {
    "decimal comma": (
        "CASE WHEN @ RLIKE '^-?[0-9]+,[0-9]{1,2}$' "
        f"THEN try_cast(replace(@, ',', '.') AS {AMOUNT}) END"
    ),
    "thousands comma": (
        "CASE WHEN @ RLIKE '^-?[0-9]{1,3}(,[0-9]{3})+([.][0-9]+)?$' "
        f"THEN try_cast(replace(@, ',', '') AS {AMOUNT}) END"
    ),
}
TYPES = {
    "loss_date": DATE,
    "reported_date": DATE,
    "claim_amount": AMOUNT,
    "assessed_amount": AMOUNT,
    "paid_amount": AMOUNT,
}
READERS = {column: _DATES if kind == DATE else _AMOUNTS for column, kind in TYPES.items()}
# One check reads these three, so a fix for one of them does not help if another changed as well.
CHECKED_TOGETHER = ("reported_date", "assessed_amount", "paid_amount")
# The values that did not fit the raw table, without the path of the file that Auto Loader adds.
RESCUED = 'regexp_replace(_rescued_data, \'"_file_path" *: *"[^"]*"\', \'\')'

MANUAL = "Manual fix needed"
KEPT = (
    "It keeps one row for each claim: the one from the earliest batch, then from the file whose "
    "file name comes first, then from the first load."
)
FULL_REFRESH = (
    "First check that every older file is still in the landing folder, because a full refresh "
    "loads only the files that are there."
)


@dataclass(frozen=True)
class Fix:
    """What a person can do about a cause."""

    text: str
    # Writes the query for the table it is given, so that a copy can be tried in the same way as
    # the real one. None if no safe query exists, and then the text says so.
    query: Callable[[str], str] | None = None
    query_text: str = ""
    # The column that the query reads in a new way. Empty if it keeps one row for each claim.
    column: str = ""

    @property
    def with_query(self) -> str:
        return f"{self.text} {self.query_text}"

    def without_query(self, reason: str) -> str:
        """For when the query cannot be offered after all."""
        return f"{self.text} {MANUAL}: {reason}"


def reader_sql(column: str, name: str, value: str | None = None) -> str:
    """The expression that reads a column in one of the known formats."""
    return READERS[column][name].replace("@", value or column)


def one_row_per_claim(table: str) -> str:
    return (
        f"SELECT * FROM {table} QUALIFY row_number() OVER "
        "(PARTITION BY claim_id ORDER BY batch_date, _source_file, _ingested_at) = 1"
    )


def read_new_format(column: str, name: str, table: str) -> str:
    return (
        f"SELECT * EXCEPT ({column}), coalesce(try_cast({column} AS {TYPES[column]}), "
        f"{reader_sql(column, name)}) AS {column} FROM {table}"
    )


def propose(finding: Finding) -> Fix:
    return _FIXES[finding.cause](finding)


# --- One fix for each cause


def _days(files: list[dict] | tuple[dict, ...], kind: str = "") -> str:
    """Which file of which day, for each of them."""
    return listing([f"the {kind}{f['entity']} file of {f['batch_date']}" for f in files])


def _late_reference_file(finding: Finding) -> Fix:
    it, folder = ("it", "folder") if len(finding.files) == 1 else ("them", "folders")
    again = (
        " The next run checks every claim again, so claims that were rejected only for this are "
        "then accepted."
        if any(f["entity"] == "policies" for f in finding.files)
        else ""
    )
    return Fix(
        f"Source: ask for {_days(finding.files)}. Reload: put {it} in the landing {folder} of "
        f"{'that day' if it == 'it' else 'those days'} and run the pipeline again.{again} "
        f"{MANUAL}: SQL cannot replace a file that has not arrived."
    )


def _file_sent_twice(finding: Finding) -> Fix:
    found = []
    for f in finding.files:
        name, other, both = quoted(f["source_file"]), quoted(f["same_rows_in"]), f["rows_in_both"]
        more = f["rows_in_file"] - both
        # The second file can also be the complete one, sent after a first that was cut off.
        found.append(
            f"{name} holds all {both} rows of {other} and {more} more"
            if more
            else f"{name} repeats {other}"
        )
    due = [f for f in finding.files if f["size_status"] == MISSING]
    ask = f" Ask for {_days(due)} too, because only old rows came for it." if due else ""
    return Fix(
        f"Source: tell them that {listing(found)}, and ask them to send each row only once.{ask}",
        one_row_per_claim,
        "Pipeline: read the raw claims with the query below, so that a repeated file changes "
        f"nothing. {KEPT}",
    )


def _load_repeated(finding: Finding) -> Fix:
    return Fix(
        f"Reload: run a full refresh of {finding.table} and the tables built from it. It loads "
        f"each file once. {FULL_REFRESH}",
        one_row_per_claim,
        "Pipeline: read the raw claims with the query below, so that a repeated load changes "
        f"nothing. {KEPT}",
    )


def _source_format_changed(finding: Finding) -> Fix:
    first = finding.files[0]
    column, name = first["column_checked"], first["readable_as"]
    source = f"Source: ask whether the change to {column} was meant, and whether it will stay."
    if name in READERS.get(column, {}):
        return Fix(
            source,
            partial(read_new_format, column, name),
            f"Pipeline: read {column} with the query below. It reads the new format ({name}) and "
            "leaves values in the old one as they are.",
            column,
        )
    if first["raw_format"] == "empty":
        why = f"the {column} values are not in the file, so the source has to send them"
    elif column == "policy_id":
        why = "someone has to confirm which old ID each of the new IDs stands for"
    elif first["raw_format"] == first["usual_format"]:
        why = "the values themselves are wrong, and nothing in the file shows the right ones"
    else:
        why = "no format that this project knows reads all of the new values"
    return Fix(f"{source} Pipeline: change how it is read once that is clear. {MANUAL}: {why}.")


def _incomplete_file(finding: Finding) -> Fix:
    names = listing([quoted(f["source_file"]) for f in finding.files])
    tables = listing([f"bronze.{f['entity']}" for f in finding.files])
    it = "it" if " and " not in tables else "them"
    return Fix(
        f"Source: ask for {_days(finding.files, 'complete ')}. Reload: put the complete data in "
        f"place of {names} and run a full refresh of {tables} and the tables built from {it}, "
        "because a normal run skips a file name that it has loaded before. "
        f"{FULL_REFRESH} {MANUAL}: SQL cannot bring back rows that were never sent."
    )


def _own_code_change(finding: Finding) -> Fix:
    again = f"run the pipeline again. It builds {finding.table} from the raw rows, which are right."
    if finding.table == "silver.policies":
        again = (
            f"run a full refresh of {finding.table} and the tables built from it, because a normal "
            "run reads each raw policy only once."
        )
    return Fix(
        f"Pipeline: undo or correct the last release, then {again} {MANUAL}: the mistake is in our "
        "code, not in the data."
    )


_FIXES = {
    Cause.LATE_REFERENCE_FILE: _late_reference_file,
    Cause.FILE_SENT_TWICE: _file_sent_twice,
    Cause.LOAD_REPEATED: _load_repeated,
    Cause.SOURCE_FORMAT_CHANGED: _source_format_changed,
    Cause.INCOMPLETE_FILE: _incomplete_file,
    Cause.OWN_CODE_CHANGE: _own_code_change,
}
