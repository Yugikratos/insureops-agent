"""The development cases, the tools' SQL files and the jobs that produce the evidence."""

from collections import Counter

import pytest
import sqlglot
import yaml
from deploy_tools import function_statements

import dq_rules
from agent.causes import Cause
from agent.mcp_client import KNOWN_COLUMNS, TOOL_NAMES
from generator.incidents import build, parse, write
from preview_incident import problems
from run_evals import GOLDEN, load_cases
from tools.run_readonly_sql import DIALECT
from triage_scorers import NOT_ENOUGH

ROOT = GOLDEN.parents[1]
CASES = load_cases("triage")
FUNCTIONS = function_statements(ROOT / "tools", "cat.tools", "cat.dev_ops")


def test_every_cause_has_two_development_cases_and_two_must_be_refused():
    causes = Counter(c["expected"]["root_cause"] for c in CASES)
    assert causes == {**dict.fromkeys(map(str, Cause), 2), NOT_ENOUGH: 2}
    rules = {*dq_rules.CLAIMS_DROP, *dq_rules.CLAIMS_WARN, dq_rules.BATCH_ROW_COUNT_RULE}
    assert {c["expected"]["failed_rule"] for c in CASES} <= rules


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_the_development_cases_are_valid(case):
    assert problems(case) == []


def test_the_first_scored_run_can_still_be_compared():
    """The same cases kept the same run IDs, and their old results are still there."""
    assert (
        parse(CASES[0]["id"], CASES[0]["incident"]).run_id == parse("late-1", {"seed": 11}).run_id
    )
    baseline = yaml.safe_load((GOLDEN.parent / "results" / "triage-ALL.json").read_text("utf-8"))
    assert baseline["summary"]["root_cause_accuracy"] == {"mean": 8 / 12, "n": 12}
    assert {f["id"] for f in baseline["failures"]} <= {c["id"] for c in CASES}


def test_nothing_the_agent_sees_names_the_cause(tmp_path):
    for case in CASES:
        write(parse(case["id"], case["incident"]), tmp_path)
    visible = " ".join(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")).lower()
    for word in ("late", "twice", "restart", "format", "short", "release", "mixed", "few"):
        assert word not in visible


def test_incidents_are_reproducible():
    incident = parse(CASES[0]["id"], CASES[0]["incident"])
    assert build(incident).files == build(incident).files


def test_function_files_are_filled_in_and_create_only_functions():
    assert set(FUNCTIONS) == TOOL_NAMES
    for name, sql in FUNCTIONS.items():
        assert "{{" not in sql and sql.startswith(f"CREATE OR REPLACE FUNCTION cat.tools.{name}(")
        body = sql.split("\nRETURN\n", 1)[1]
        (query,) = sqlglot.parse(body, read=DIALECT)
        assert query.key in {"select", "union"}, name


def test_the_client_knows_every_column_that_a_tool_returns():
    """A column that it does not know would be an error, or would stay text instead of a number."""
    for name, sql in FUNCTIONS.items():
        returned = sql.split("RETURNS TABLE (", 1)[1].split(")\n", 1)[0]
        columns = {c.split()[0]: c.split()[1] for c in returned.replace("\n", " ").split(",")}
        assert set(columns) <= KNOWN_COLUMNS, name


def test_job_files_are_valid_yaml():
    jobs = yaml.safe_load((ROOT / "resources" / "job.yml").read_text(encoding="utf-8"))
    tasks = jobs["resources"]["jobs"]["daily_batch"]["tasks"]
    assert [t["task_key"] for t in tasks] == ["generate", "pipeline", "evidence"]
