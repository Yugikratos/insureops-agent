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

from agent.causes import Cause, Finding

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


def _late_reference_file(finding: Finding) -> Fix:
    entity, day = finding.files[0]["entity"], finding.files[0]["batch_date"]
    again = (
        " The next run checks every claim again, so claims that were rejected only for this are "
        "then accepted."
        if entity == "policies"
        else ""
    )
    return Fix(
        f"Source: ask for the {entity} file of {day}. Reload: put it in the landing folder of "
        f"that day and run the pipeline again.{again} {MANUAL}: SQL cannot replace a file that has "
        "not arrived."
    )


def _file_sent_twice(finding: Finding) -> Fix:
    first = finding.files[0]
    source = f"Source: tell them that {first['source_file']} repeats {first['same_rows_in']}"
    if finding.table != "bronze.claims":
        return Fix(
            f"{source}, and ask for the {first['entity']} file that is due. {MANUAL}: SQL cannot "
            "replace a file that has not arrived."
        )
    return Fix(
        f"{source}, and ask them to stop.",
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
    first = finding.files[0]
    return Fix(
        f"Source: ask for the complete {first['entity']} file of {first['batch_date']}. Reload: "
        f"replace {first['source_file']} with it and run a full refresh of {finding.table} and "
        "the tables built from it, because a normal run skips a file name that it has loaded "
        f"before. {FULL_REFRESH} "
        f"{MANUAL}: SQL cannot bring back rows that were never sent."
    )


def _own_code_change(finding: Finding) -> Fix:
    return Fix(
        "Pipeline: undo or correct the last release, then run the pipeline again. It builds "
        f"{finding.table} from the raw rows, which are right. {MANUAL}: the mistake is in our "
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
