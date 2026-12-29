"""The trial of a proposed query: it writes nothing but its own copies, and always drops them.

tests/test_triage_evidence.py runs the same SQL for real, on a local Spark.
"""

import pytest
import sqlglot
import triage_rows as rows
from sqlglot import exp
from test_causes import ONE_CAUSE

from agent import sql_trial
from agent.causes import Case, Cause, decide
from agent.fixes import propose
from agent.sql_trial import SCRATCH, try_query

CLAIMS = "workspace.dev_insureops_bronze.claims"
COPY = f"{SCRATCH}.trial_"
ONE_ROW = propose(decide(Case(*ONE_CAUSE[Cause.LOAD_REPEATED][0])).finding)
FORMAT = propose(decide(Case(*ONE_CAUSE[Cause.SOURCE_FORMAT_CHANGED][0])).finding)
GOOD = {ONE_ROW: [300, 150, 150, 150, 0, 0], FORMAT: [300, 300, 0, 150, 0]}


@pytest.fixture
def warehouse(monkeypatch):
    """Records every statement. `counts` is what the check finds, and `broken` makes one fail."""

    class Warehouse:
        counts, broken, real = None, None, True
        statements: list = []
        new_columns: list = []

        def run_statement(self, statement, **values):
            self.statements.append((statement, values))
            if self.broken is not None and self.broken in statement:
                raise sql_trial.store.StoreError("no such thing")
            if statement.startswith("SELECT"):
                return [[str(n) for n in self.counts]]
            columns = [["claim_id"], ["policy_id"], ["batch_date"], ["_source_file"]]
            columns += [[name] for name in self.new_columns]
            if statement.startswith("DESCRIBE"):
                # Databricks clusters a new table by itself, and says so below its columns.
                return [*columns, ["# Clustering Information"], ["# col_name"]]
            return columns if statement.startswith("SHOW COLUMNS") else []

    warehouse = Warehouse()
    warehouse.statements, warehouse.new_columns = [], []
    monkeypatch.setattr(sql_trial.store, "run_statement", warehouse.run_statement)
    monkeypatch.setattr(sql_trial.store, "is_real_run", lambda run_id: warehouse.real)
    return warehouse


def written(statement):
    """The table that a statement creates or drops, or None if it only reads."""
    if statement.startswith("SHOW COLUMNS IN "):
        return None
    tree = sqlglot.parse_one(statement, read="databricks")
    if isinstance(tree, exp.Create | exp.Drop):
        assert tree.args["kind"] == "TABLE"
        return next(tree.find_all(exp.Table)).sql("databricks")
    assert isinstance(tree, exp.Select), statement
    return None


@pytest.mark.parametrize("fix", [ONE_ROW, FORMAT], ids=["one row", "new format"])
def test_only_its_own_copies_are_written_and_both_are_dropped(warehouse, fix):
    warehouse.counts = GOOD[fix]
    result = try_query(fix, "run-1", CLAIMS)
    assert result.passed and "Tried on a copy: 300 rows before" in result.text
    targets = [t for s, _ in warehouse.statements if (t := written(s))]
    assert len(targets) == 4 and all(t.startswith(COPY) for t in targets)
    copy, after = targets[:2]
    assert after == f"{copy}_after" and sorted(targets[2:]) == [copy, after]
    # The pipeline's table is read once, to make the copy.
    assert [CLAIMS in s for s, _ in warehouse.statements].count(True) == 1


def test_copies_are_compared_by_what_the_source_sent(warehouse):
    warehouse.counts = GOOD[ONE_ROW]
    try_query(ONE_ROW, "run-1", CLAIMS)
    (check,) = [s for s, _ in warehouse.statements if s.startswith("SELECT")]
    assert "to_json(struct(`claim_id`, `policy_id`))" in check


def test_a_column_name_from_a_file_header_is_only_a_name(warehouse):
    """A new header becomes a column of the raw table, whatever it says."""
    warehouse.counts = GOOD[ONE_ROW]
    warehouse.new_columns = ["run_id", "secret((SELECT 1))", "a`) FROM x --"]
    try_query(ONE_ROW, "run-1", CLAIMS)
    (check,) = [s for s, _ in warehouse.statements if s.startswith("SELECT")]
    assert "`policy_id`, `run_id`, `secret((SELECT 1))`, `a``) FROM x --`))" in check
    names = {c.name for c in sqlglot.parse_one(check, read="databricks").find_all(exp.Column)}
    assert set(warehouse.new_columns) <= names


def test_every_trial_has_copies_of_its_own(warehouse):
    warehouse.counts = GOOD[ONE_ROW]
    names = set()
    for _ in range(3):
        warehouse.statements.clear()
        try_query(ONE_ROW, "run-1", CLAIMS)
        names.add(written(warehouse.statements[0][0]))
    assert len(names) == 3


@pytest.mark.parametrize("broken", ["CREATE", "QUALIFY", "SHOW COLUMNS", "count(DISTINCT"])
def test_a_query_that_cannot_be_tried_is_not_offered_and_leaves_nothing(warehouse, broken, capsys):
    warehouse.counts, warehouse.broken = GOOD[ONE_ROW], broken
    result = try_query(ONE_ROW, "run-1", CLAIMS)
    assert not result.passed and "could not be tried" in result.text
    # The reason goes to the log. The report could end up in an issue.
    assert "no such thing" in capsys.readouterr().out and "no such thing" not in result.text
    assert [s.split()[0] for s, _ in warehouse.statements[-2:]] == ["DROP", "DROP"]


def test_a_copy_that_cannot_be_dropped_is_named(warehouse, capsys):
    warehouse.counts, warehouse.broken = GOOD[ONE_ROW], "DROP"
    assert try_query(ONE_ROW, "run-1", CLAIMS).passed
    assert capsys.readouterr().out.count(f"Could not drop the copy {COPY}") == 2


def test_a_test_incident_is_tried_on_its_own_rows(warehouse):
    warehouse.counts, warehouse.real = GOOD[ONE_ROW], False
    try_query(ONE_ROW, "run-1", CLAIMS)
    first, values = warehouse.statements[0]
    assert "scenario_claims" in first and values == {"run_id": "run-1"}
    # Our own label for the incident is not one of the source's columns.
    assert "* EXCEPT (run_id)" in first
    assert not any(CLAIMS in s for s, _ in warehouse.statements)


def test_a_fix_for_one_of_two_changed_columns_is_not_offered(warehouse):
    """The rows would still fail the check, because it reads three columns at once."""
    changed = rows.new_format(column_checked="assessed_amount", readable_as="decimal comma")
    fix = propose(decide(Case(*changed)).finding)
    warehouse.counts = [300, 300, 0, 150, 0, 0, 0]
    assert try_query(fix, "run-1", CLAIMS).passed
    warehouse.counts = [300, 300, 0, 150, 0, 0, 150]
    result = try_query(fix, "run-1", CLAIMS)
    assert not result.passed and "paid_amount cannot be read either" in result.text


@pytest.mark.parametrize(
    ("fix", "counts", "words"),
    [
        (ONE_ROW, [300, 150, 150, 150, 2, 0], "2 claims have copies with different values"),
        (ONE_ROW, [300, 150, 150, 150, 1, 0], "1 claim has copies with different values"),
        (ONE_ROW, [300, 150, 151, 150, 0, 0], "exactly one row"),
        (ONE_ROW, [300, 150, 149, 149, 0, 0], "exactly one row"),
        (ONE_ROW, [300, 150, 150, 150, 0, 1], "exactly one row"),
        (FORMAT, [300, 299, 0, 150, 0], "changed other rows"),
        (FORMAT, [300, 300, 1, 150, 0], "changed other rows"),
        (FORMAT, [300, 300, 0, 0, 0], "changed other rows"),
        (FORMAT, [300, 300, 0, 149, 1], "1 value still could not be read"),
        (FORMAT, [300, 300, 0, 148, 2], "2 values still could not be read"),
    ],
)
def test_counts_that_do_not_add_up_stop_the_proposal(warehouse, fix, counts, words):
    warehouse.counts = counts
    result = try_query(fix, "run-1", CLAIMS)
    assert not result.passed and words in result.text
