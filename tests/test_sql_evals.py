import json
import re
from collections import Counter

import pytest
import yaml

from agent.supervisor import AGENTS, ROUTE_PROMPT
from run_evals import GOLDEN, load_cases, percentiles, summarise
from sql_scorers import results_match, routing_accuracy, score_sql
from tools.run_readonly_sql import check_query
from tools.sql_catalog import METRIC_VIEWS

ROWS = [["North", 3], ["East", 2]]


@pytest.mark.parametrize(
    ("actual", "ordered", "match"),
    [
        (ROWS, False, True),
        ([["east", 2.004], ["NORTH", 3]], False, True),
        ([[3, "North"], [2, "East"]], False, True),
        ([["North", 3, "extra"], ["East", 2, "extra"]], False, True),
        ([["East", 2], ["North", 3]], True, False),
        (ROWS, True, True),
        ([["North", 2], ["East", 3]], False, False),
        ([["North", 3]], False, False),
        ([["North"], ["East"]], False, False),
        ([["North", 3.02], ["East", 2]], False, False),
    ],
)
def test_result_sets_are_compared(actual, ordered, match):
    assert results_match(actual, ROWS, ordered) is match


def test_dates_match_with_and_without_a_time():
    assert results_match([["2026-11-01T00:00:00.000Z"]], [["2026-11-01"]])


def reply(rows=(), definitions=("paid amount",), refused=False):
    rows_used = [dict(enumerate(row)) for row in rows]
    return {"rows_used": rows_used, "definitions_used": list(definitions), "refused": refused}


CASE = {"type": "metric", "definitions": ["paid amount"]}


def test_right_answer_scores_one():
    scores, reasons = score_sql(CASE, reply(ROWS), ROWS)
    assert set(scores.values()) == {1.0} and reasons == {}


def test_wrong_rows_and_missing_definition_are_separate():
    scores, reasons = score_sql(CASE, reply([["North", 9]], definitions=()), ROWS)
    assert (scores["sql_result_match"], scores["definition_used"]) == (0, 0)
    assert scores["refusal_accuracy"] == 1
    assert "paid amount" in reasons["definition_used"]


def test_refusals():
    refuse = {"type": "refuse", "definitions": []}
    scores, _ = score_sql(refuse, reply(refused=True), None)
    assert scores == {"sql_result_match": None, "definition_used": None, "refusal_accuracy": 1.0}
    assert score_sql(refuse, reply(ROWS), None)[0]["refusal_accuracy"] == 0
    wrong, _ = score_sql(CASE, reply(refused=True), ROWS)
    assert (wrong["refusal_accuracy"], wrong["sql_result_match"]) == (0, 0)
    assert wrong["definition_used"] is None


def test_small_ratios_need_the_right_figure():
    assert results_match([[0.49]], [[0.4916]])
    assert not results_match([[0.50]], [[0.4916]])


def test_routing_ignores_order():
    assert routing_accuracy(["analyst", "policy"], ["policy", "analyst"]) == 1
    assert routing_accuracy(["analyst"], ["analyst", "policy"]) == 0
    assert routing_accuracy([], []) == 1


def test_sql_golden_set():
    cases = load_cases("sql")
    glossary = yaml.safe_load((METRIC_VIEWS.parent / "glossary.yaml").read_text(encoding="utf-8"))
    terms = {e["term"] for e in glossary}
    expected = json.loads((GOLDEN / "sql_expected.json").read_text(encoding="utf-8"))["results"]
    original = [c for c in cases if not c.get("holdout")]
    assert Counter(c["type"] for c in original) == {
        "metric": 12, "filter": 4, "glossary": 2, "refuse": 2,
    }  # fmt: skip
    assert len(cases) - len(original) == 5
    for case in cases:
        assert set(case["definitions"]) <= terms, case["id"]
        if case["type"] == "refuse":
            assert "reference_sql" not in case
        else:
            assert check_query(case["reference_sql"]) and expected[case["id"]], case["id"]


def test_summary_and_percentiles():
    rows = [{"scores": {"a": 1.0, "b": None}}, {"scores": {"a": 0.0, "b": None}}]
    assert summarise(rows, ["a", "b"]) == {"a": {"mean": 0.5, "n": 2}}
    assert percentiles([float(n) for n in range(1, 22)]) == {"p50": 11.0, "p95": 20.0, "n": 21}


def test_no_golden_wording_in_the_routing_prompt():
    prompt = ROUTE_PROMPT.casefold()
    for case in load_cases("routing"):
        words = re.findall(r"\w+", case["question"].casefold())
        for i in range(len(words) - 4):
            assert " ".join(words[i : i + 5]) not in prompt, case["id"]


def test_routing_golden_set():
    cases = load_cases("routing")
    assert len({c["id"] for c in cases}) == len(cases)
    assert sum(c["status"] == "DRAFT" for c in cases) == 20
    assert all(set(c["agents"]) <= set(AGENTS) for c in cases)
    owner = next(c for c in load_cases("rag") if c["id"] == "owner-05")
    assert next(c for c in cases if c["question"] == owner["question"])["agents"] == ["analyst"]
