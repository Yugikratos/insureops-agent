import json

import pytest
import yaml

from check_thresholds import SUITES, THRESHOLDS, check, main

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


def write_files(folder, skip=()):
    """Passing thresholds and results for every suite, except those in skip."""
    thresholds = folder / "t.yaml"
    thresholds.write_text(yaml.safe_dump({s: RULES for s in SUITES if s not in skip}))
    for file_name in sum(SUITES.values(), ()):
        record = {"recorded": "today", "summary": {"a": {"mean": 0.95, "n": 3}}}
        (folder / file_name).write_text(json.dumps(record))
    return ["--thresholds", str(thresholds), "--results", str(folder)]


def test_passes_when_every_suite_is_above_its_minimum(tmp_path):
    assert main(write_files(tmp_path)) == 0


def test_answers_without_scores_are_mentioned(tmp_path, capsys):
    arguments = write_files(tmp_path)
    record = {"recorded": "x", "summary": {"a": {"mean": 1, "n": 3}}, "tool_unavailable": 2}
    (tmp_path / "triage-DEV.json").write_text(json.dumps(record))
    assert main(arguments) == 0
    assert "tool unavailable: 2 answers have no scores" in capsys.readouterr().out


def test_the_number_of_cases_and_runs_is_shown_and_all_runs_are_needed(tmp_path, capsys):
    arguments = write_files(tmp_path)
    record = {"recorded": "x", "summary": {"a": {"mean": 1, "n": 28}}}
    record |= {"runs": [{}, {}], "runs_planned": 2, "cases": [{}] * 14}
    path = tmp_path / "triage-DEV.json"
    path.write_text(json.dumps(record))
    assert main(arguments) == 0
    assert "n counts answers: 14 cases, 2 of 2 runs" in capsys.readouterr().out
    path.write_text(json.dumps(record | {"runs_planned": 3}))
    assert main(arguments) == 1


def test_the_heldout_set_is_checked_once_it_has_been_run(tmp_path, capsys):
    arguments = write_files(tmp_path)
    path = tmp_path / "triage-HELDOUT.json"
    path.write_text(json.dumps({"recorded": "x", "summary": {"a": {"mean": 0.5, "n": 3}}}))
    assert main(arguments) == 1
    path.unlink()
    capsys.readouterr()
    assert main(arguments) == 0
    assert "triage-HELDOUT.json: not run yet" in capsys.readouterr().out


@pytest.mark.parametrize("suite", ["rag", "sql", "routing", "triage"])
def test_fails_when_any_suite_is_low_or_missing(tmp_path, suite):
    arguments = write_files(tmp_path)
    path = tmp_path / SUITES[suite][0]
    path.write_text(json.dumps({"recorded": "x", "summary": {"a": {"mean": 0.5, "n": 3}}}))
    assert main(arguments) == 1
    path.unlink()
    assert main(arguments) == 1
    assert main(write_files(tmp_path, skip=[suite])) == 1


def test_committed_minimums_match_the_proposal():
    def rules(path):
        suites = yaml.safe_load(path.read_text(encoding="utf-8"))
        return {(s, m): (r["minimum"], r["gate"]) for s in suites for m, r in suites[s].items()}

    approved = rules(THRESHOLDS)
    proposed = rules(THRESHOLDS.parent / "thresholds.proposed.yaml")
    # A new suite waits in the proposal until the owner approves it.
    assert approved == {key: rule for key, rule in proposed.items() if key[0] in SUITES}
    assert {suite for suite, _ in approved} == set(SUITES)
    assert {metric for (_, metric), (_, gate) in approved.items() if not gate} == {
        "faithfulness",
        "partial_answer_accuracy",
        "premise_correction",
        "evidence_validity_answered",
        "root_cause_accuracy",
        "upstream_table_accuracy",
        "correct_refusal",
    }


def test_the_owners_decision_on_evidence():
    """Every claim must be shown by its evidence. The owner decided this on 2026-12-29."""
    triage = yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))["triage"]
    assert triage["evidence_validity"]["minimum"] == 1 and triage["evidence_validity"]["gate"]


def test_recorded_results_pass_the_committed_thresholds():
    assert main([]) == 0
