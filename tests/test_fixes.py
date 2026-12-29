"""The fix for each cause. No fix may write to a table, and code builds every query."""

import sqlite3

import pytest
import sqlglot
import triage_rows as rows
from sqlglot import exp
from test_causes import ONE_CAUSE

from agent.causes import Case, Cause, Finding, decide
from agent.fixes import READERS, propose, reader_sql
from agent.safe_text import plain_sql, sql_action

BRONZE = "workspace.dev_insureops_bronze.claims"


def fix_for(evidence):
    return propose(decide(Case(*evidence)).finding)


@pytest.mark.parametrize("cause", Cause)
def test_a_fix_is_one_query_that_only_reads_or_says_that_it_is_manual(cause):
    fix = fix_for(ONE_CAUSE[cause][0])
    if fix.query:
        plain = plain_sql(fix.query(BRONZE))
        assert plain and sql_action(plain) == "SELECT"
        assert [
            t.sql() for t in sqlglot.parse_one(plain, read="databricks").find_all(exp.Table)
        ] == [BRONZE]
    assert ("Manual fix needed" in fix.text) == (fix.query is None)
    assert "Manual fix needed: because" in fix.without_query("because")


def test_which_causes_have_a_query():
    with_query = {cause for cause in Cause if fix_for(ONE_CAUSE[cause][0]).query}
    assert with_query == {Cause.FILE_SENT_TWICE, Cause.LOAD_REPEATED, Cause.SOURCE_FORMAT_CHANGED}


@pytest.mark.parametrize(
    ("cause", "kinds"),
    [
        (Cause.LATE_REFERENCE_FILE, ("Source:", "Reload:")),
        (Cause.FILE_SENT_TWICE, ("Source:", "Pipeline:")),
        (Cause.LOAD_REPEATED, ("Reload:", "Pipeline:")),
        (Cause.SOURCE_FORMAT_CHANGED, ("Source:", "Pipeline:")),
        (Cause.INCOMPLETE_FILE, ("Source:", "Reload:")),
        (Cause.OWN_CODE_CHANGE, ("Pipeline:",)),
    ],
)
def test_each_fix_changes_the_source_the_pipeline_or_a_load(cause, kinds):
    text = fix_for(ONE_CAUSE[cause][0]).with_query
    found = tuple(k for k in ("Source:", "Reload:", "Pipeline:") if k in text)
    assert found == kinds


# --- One row for each claim


def run_in_sqlite(query, claims):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE claims (claim_id, batch_date, _source_file, _ingested_at, note)")
    db.executemany("INSERT INTO claims VALUES (?, ?, ?, ?, ?)", claims)
    (statement,) = sqlglot.transpile(query, read="databricks", write="sqlite")
    return sorted((r[0], r[4]) for r in db.execute(statement))


@pytest.mark.parametrize("evidence", [rows.sent_twice(), rows.loaded_twice()])
def test_the_query_keeps_exactly_one_row_by_the_rule_that_the_fix_states(evidence):
    fix = fix_for(evidence)
    claims = [
        ("A", "2026-11-07", "b.csv", 1, "a later batch"),
        ("A", "2026-11-06", "z.csv", 9, "kept: the earliest batch"),
        ("B", "2026-11-07", "claims_2.csv", 1, "a later file name"),
        ("B", "2026-11-07", "claims.csv", 9, "kept: the first file name"),
        ("C", "2026-11-07", "claims.csv", 2, "a second load"),
        ("C", "2026-11-07", "claims.csv", 1, "kept: the first load"),
        ("D", "2026-11-07", "claims.csv", 1, "kept: the only one"),
    ]
    kept = run_in_sqlite(fix.query("claims"), claims)
    assert [claim for claim, _ in kept] == ["A", "B", "C", "D"]
    assert all(note.startswith("kept") for _, note in kept)
    for words in ("one row for each claim", "earliest batch", "file name", "first load"):
        assert words in fix.with_query


# --- New formats


@pytest.mark.parametrize("column", READERS)
def test_a_known_format_is_read_next_to_the_old_one(column):
    for name in READERS[column]:
        fix = fix_for(rows.new_format(column_checked=column, readable_as=name))
        sql = fix.query(BRONZE)
        assert f"* EXCEPT ({column})" in sql and f"try_cast({column} AS" in sql
        assert reader_sql(column, name) in sql and fix.column == column


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"readable_as": None}, "no format that this project knows reads all of the new values"),
        ({"raw_format": "empty", "readable_as": None}, "values are not in the file"),
        ({"raw_format": "N-N-N", "readable_as": None}, "values themselves are wrong"),
        ({"column_checked": "policy_id", "readable_as": None}, "new IDs"),
    ],
)
def test_a_format_that_code_cannot_read_safely_is_a_manual_fix(changes, words):
    fix = fix_for(rows.new_format(**changes))
    assert fix.query is None and words in fix.text


def test_a_reader_never_guesses_between_day_and_month():
    """Swapped values in the usual layout look right, so no reader is offered for them."""
    patterns = {name for column in ("loss_date", "reported_date") for name in READERS[column]}
    assert not any(p.startswith("yyyy-") for p in patterns)


def test_a_repeated_reference_file_has_no_query():
    old = rows.path("policies", rows.YESTERDAY)
    copy = {"source_file": rows.path("policies"), "same_rows_in": old, "rows_in_both": 120}
    batch = rows.missing(rows_in_file=120, **copy)
    fix = propose(Finding(Cause.FILE_SENT_TWICE, "bronze.policies", 150, (), (batch,)))
    assert fix.query is None and "Manual fix needed" in fix.text and "Source:" in fix.text
