import json

import pytest
import yaml

from check_thresholds import RESULTS, THRESHOLDS, check, main

RULES = {
    "a": {"minimum": 0.9, "gate": True},
    "b": {"minimum": 0.9, "gate": False},
}


def test_only_gated_metrics_below_the_minimum_fail():
    lines, failures = check(RULES, {"a": {"mean": 0.95, "n": 10}, "b": {"mean": 0.1, "n": 10}})
    assert failures == [] and "report only" in lines[1]

    _, failures = check(RULES, {"a": {"mean": 0.89, "n": 10}, "b": {"mean": 1, "n": 10}})
    assert len(failures) == 1 and failures[0].startswith("a:")


def test_a_missing_gated_metric_fails():
    _, failures = check(RULES, {"b": {"mean": 1, "n": 1}})
    assert failures == ["a: no result"]


@pytest.mark.parametrize(("mean", "code"), [(0.95, 0), (0.5, 1)])
def test_exit_code(tmp_path, mean, code):
    thresholds, results = tmp_path / "t.yaml", tmp_path / "r.json"
    thresholds.write_text(yaml.safe_dump({"rag": RULES}))
    summary = {"a": {"mean": mean, "n": 3}}
    results.write_text(json.dumps({"recorded": "today", "summary": summary}))
    assert main(["--thresholds", str(thresholds), "--results", str(results)]) == code


def test_committed_thresholds_match_the_proposal():
    proposed = yaml.safe_load((THRESHOLDS.parent / "thresholds.proposed.yaml").read_text())
    # The proposal may also hold suites that the owner has not approved yet.
    assert yaml.safe_load(THRESHOLDS.read_text())["rag"] == proposed["rag"]
    assert {m for m, r in proposed["rag"].items() if not r["gate"]} == {
        "faithfulness",
        "partial_answer_accuracy",
        "premise_correction",
    }


def test_recorded_results_cover_every_gated_metric():
    recorded = json.loads(RESULTS.read_text())
    gated = {m for m, r in yaml.safe_load(THRESHOLDS.read_text())["rag"].items() if r["gate"]}
    assert gated <= set(recorded["summary"])
