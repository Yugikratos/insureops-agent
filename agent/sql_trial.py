"""Tries a proposed query on a disposable copy of the raw claims, before anyone is asked to use it.

Only the queries in agent/fixes.py come here, so no SQL from a model or from a data row is ever run.
The copies are tables with random names in a schema of their own, and are dropped afterwards. The
pipeline's tables are only read.

The agent's own identity can neither read tables nor create them, so this uses the login of the
person who runs the agent, as saving a proposal does.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from agent import proposals as store
from agent.fixes import CHECKED_TOGETHER, RESCUED, TYPES, Fix
from agent.safe_text import identifier
from agent.settings import dataops_settings

SCRATCH = dataops_settings().scratch_schema
SCENARIO_CLAIMS = f"{dataops_settings().ops_schema}.scenario_claims"
# What our own side adds to a raw row. Copies of a row can differ in these and still be the same.
OURS = {"batch_date", "_source_file", "_ingested_at"}


@dataclass(frozen=True)
class Trial:
    passed: bool
    # What was counted before and after, or why the query must not be offered.
    text: str


def try_query(fix: Fix, run_id: str, claims: str) -> Trial:
    """Run the fix's query on a copy of the claims of this run, and compare before with after."""
    copy = f"{SCRATCH}.trial_{secrets.token_hex(6)}"
    after = f"{copy}_after"
    run = store.run_statement
    # The value before the query, to compare with afterwards.
    before = f", {fix.column} AS _before" if fix.column else ""
    try:
        if store.is_real_run(run_id):
            run(f"CREATE TABLE {copy} AS SELECT *{before} FROM {claims}")
        else:
            run(
                f"CREATE TABLE {copy} AS SELECT * EXCEPT (run_id){before} FROM {SCENARIO_CLAIMS} "
                "WHERE run_id = :run_id",
                run_id=run_id,
            )
        run(f"CREATE TABLE {after} AS {fix.query(copy)}")
        check = _new_format if fix.column else _one_row_per_claim
        return check(copy, after, fix.column)
    except store.StoreError as error:
        print(f"The query could not be tried on a copy. {error}")
        return Trial(False, "the query could not be tried on a copy, so it is not offered.")
    finally:
        for table in (after, copy):
            _drop(table)


def _drop(table: str) -> None:
    try:
        store.run_statement(f"DROP TABLE IF EXISTS {table}")
    except store.StoreError:
        print(f"Could not drop the copy {table}. It can be deleted.")


def _counts(statement: str) -> list[int]:
    return [int(value) for value in store.run_statement(statement)[0]]


def _one_row_per_claim(copy: str, after: str, column: str) -> Trial:
    """One row for each claim, the first by the stated rule. Only exact copies may be left out."""
    names = [row[0] for row in store.run_statement(f"SHOW COLUMNS IN {copy}")]
    content = ", ".join(
        f"{RESCUED} AS _rescued_data" if name == "_rescued_data" else identifier(name)
        for name in names
        if name not in OURS
    )
    place = "struct({0}.batch_date, {0}._source_file, {0}._ingested_at)"
    before, claims, left, claims_left, differing, not_first = _counts(
        f"""SELECT
          (SELECT count(*) FROM {copy}),
          (SELECT count(DISTINCT claim_id) FROM {copy}),
          (SELECT count(*) FROM {after}),
          (SELECT count(DISTINCT claim_id) FROM {after}),
          (SELECT count(*) FROM (
            SELECT claim_id FROM {copy} GROUP BY claim_id
            HAVING count(DISTINCT to_json(struct({content}))) > 1)),
          (SELECT count(*) FROM {after} a JOIN {copy} c ON c.claim_id = a.claim_id
            WHERE {place.format("c")} < {place.format("a")})"""
    )
    if differing:
        which = "1 claim has" if differing == 1 else f"{differing} claims have"
        return Trial(
            False,
            f"{which} copies with different values, so a person must decide which one is right.",
        )
    if not (left == claims == claims_left) or not_first:
        return Trial(False, "the query did not keep exactly one row for each claim on a copy.")
    return Trial(
        True,
        f"Tried on a copy: {before} rows before and {left} after, one for each claim. The "
        f"{before - left} rows that it leaves out are exact copies of rows that it keeps.",
    )


def _new_format(copy: str, after: str, column: str) -> Trial:
    """The same rows, with more values that can be read and none that changed."""
    old = f"try_cast(_before AS {TYPES[column]})"
    others = [c for c in CHECKED_TOGETHER if c != column and column in CHECKED_TOGETHER]
    still_failing = "".join(
        f", count_if({old} IS NULL AND {column} IS NOT NULL AND "
        f"try_cast({other} AS {TYPES[other]}) IS NULL)"
        for other in others
    )
    before, left, changed, read, unread, *failing = _counts(
        f"""SELECT
          (SELECT count(*) FROM {copy}),
          count(*),
          count_if({old} IS NOT NULL AND {column} IS DISTINCT FROM {old}),
          count_if({old} IS NULL AND {column} IS NOT NULL),
          count_if({column} IS NULL AND trim(_before) <> ''){still_failing}
        FROM {after}"""
    )
    if before != left or changed or not read:
        return Trial(False, "the query changed other rows or values on a copy.")
    if unread:
        which = "1 value" if unread == 1 else f"{unread} values"
        return Trial(False, f"on a copy, {which} still could not be read.")
    if names := " and ".join(c for c, n in zip(others, failing, strict=True) if n):
        return Trial(
            False,
            f"the rows would still fail the check, because {names} cannot be read either.",
        )
    return Trial(
        True,
        f"Tried on a copy: {before} rows before and {left} after. It reads {read} values of "
        f"{column} that could not be read before, and all others stay the same.",
    )
