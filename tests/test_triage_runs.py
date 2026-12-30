"""How the triage suite is run and recorded. No Databricks needed."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

import run_evals
from agent import sql_trial
from agent.agents import dataops
from agent.mcp_client import ToolError
from run_evals import (
    MAX_SESSIONS,
    SESSION_SECONDS,
    asked_once,
    clean_commit,
    paced,
    patient,
    triage_cases,
    triage_results,
)
from triage_scorers import NO_ANSWER, NOT_ENOUGH, TOOL_UNAVAILABLE, TRIAGE_METRICS


def test_development_cases_come_with_the_run_that_holds_their_evidence():
    cases = triage_cases("development")
    assert len(cases) == 14 == len({c["run_id"] for c in cases})
    assert all(c["run_id"].startswith("run-") for c in cases)


@pytest.mark.parametrize(("statuses", "allowed"), [("AA", True), ("AD", False), ("DD", False)])
def test_heldout_cases_run_only_after_the_owner_approved_them_all(monkeypatch, statuses, allowed):
    names = {"A": "APPROVED", "D": "DRAFT"}
    cases = [
        {"id": f"x-{n}", "status": names[s], "incident": {"seed": n}, "expected": {}}
        for n, s in enumerate(statuses)
    ]
    monkeypatch.setattr(run_evals, "load_cases", lambda name: cases)
    if allowed:
        assert len(triage_cases("heldout")) == 2
    else:
        with pytest.raises(SystemExit, match="not approved"):
            triage_cases("heldout")


@pytest.fixture
def repository(tmp_path):
    def git(*arguments):
        who = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *who, *arguments], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / "evals" / "results").mkdir(parents=True)
    (tmp_path / "agent.py").write_text("1")
    git("add", ".")
    git("commit", "-m", "First")
    return tmp_path


def test_results_belong_to_a_commit(repository):
    commit = clean_commit(repository)
    assert len(commit) >= 7
    # The results of the set that ran just before may still be uncommitted.
    (repository / "evals" / "results" / "triage-DEV.json").write_text("{}")
    assert clean_commit(repository) == commit
    # Committing results does not change the version, so missing runs can still be added.
    for command in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com"]):
        more = ["commit", "-m", "Results"] if command[0] == "-c" else []
        subprocess.run(["git", *command, *more], cwd=repository, check=True, capture_output=True)
    assert clean_commit(repository) == commit
    (repository / "agent.py").write_text("2")
    assert clean_commit(repository) is None


def row(case_id, answer, **scores):
    report = {"root_cause": answer, "sql_test": "", "failed_rule": "r"}
    expected = {"root_cause": NOT_ENOUGH if case_id == "b" else "file_sent_twice"}
    return {
        "id": case_id,
        "expected": expected,
        "report": report,
        "scores": dict.fromkeys(TRIAGE_METRICS) | scores,
        "reasons": {k: "why" for k, v in scores.items() if v < 1},
        "steps": None,
    }


def test_every_run_and_every_case_is_reported_on_its_own():
    good = [
        row("a", "file_sent_twice", root_cause_accuracy=1.0, evidence_validity=1.0),
        row("b", NOT_ENOUGH, correct_refusal=1.0, evidence_validity=1.0),
    ]
    bad = [
        row("a", NOT_ENOUGH, root_cause_accuracy=0.0, evidence_validity=0.5),
        row("b", TOOL_UNAVAILABLE),
    ]
    found = triage_results([good, bad], ["m1", "m2"])
    assert found["summary"]["root_cause_accuracy"] == {"mean": 0.5, "n": 2}
    assert found["summary"]["evidence_validity"]["n"] == 3
    first, second = found["runs"]
    assert (first["mlflow_run_id"], first["tool_unavailable"]) == ("m1", 0)
    assert first["summary"]["root_cause_accuracy"] == {"mean": 1.0, "n": 1}
    assert (second["summary"]["root_cause_accuracy"]["mean"], second["tool_unavailable"]) == (0, 1)
    assert found["tool_unavailable"] == 1
    assert found["cases"] == [
        {
            "id": "a",
            "expected": "file_sent_twice",
            "answers": ["file_sent_twice", NOT_ENOUGH],
            "scores": {"root_cause_accuracy": [1.0, 0.0], "evidence_validity": [1.0, 0.5]},
            "reasons": [{}, {"root_cause_accuracy": "why", "evidence_validity": "why"}],
        },
        {
            "id": "b",
            "expected": NOT_ENOUGH,
            "answers": [NOT_ENOUGH, TOOL_UNAVAILABLE],
            "scores": {"evidence_validity": [1.0, None], "correct_refusal": [1.0, None]},
        },
    ]


def test_the_trial_of_a_query_is_recorded():
    tried = row("a", "file_sent_twice")
    tried["report"]["sql_test"] = "Tried on a copy: 300 rows before and 150 after."
    ((case,),) = [triage_results([[tried]], ["m"])["cases"]]
    assert case["sql_tests"] == ["Tried on a copy: 300 rows before and 150 after."]


def server(*outcomes):
    outcomes, calls = list(outcomes), []

    def call(tool, **arguments):
        calls.append((tool, arguments))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return call, calls


def test_an_outage_is_waited_out(monkeypatch):
    waits = []
    monkeypatch.setattr(run_evals.time, "sleep", waits.append)
    call, calls = server(ToolError("down"), ToolError("down"), [{"a": 1}])
    assert patient(call)("trace_lineage", run_id="run-1") == [{"a": 1}]
    assert len(calls) == 3 and waits == list(run_evals.OUTAGE_PAUSES[:2])


def test_a_long_outage_is_passed_on_to_the_agent(monkeypatch):
    monkeypatch.setattr(run_evals.time, "sleep", lambda seconds: None)
    call, calls = server(*[ToolError("down")] * 6)
    with pytest.raises(ToolError):
        patient(call)("trace_lineage", run_id="run-1")
    assert len(calls) == 6


def test_a_call_waits_until_the_server_has_a_free_session(monkeypatch):
    now, sent = [0.0], []
    monkeypatch.setattr(run_evals.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(run_evals.time, "sleep", lambda seconds: now.append(now.pop() + seconds))
    call = paced(lambda tool, **arguments: sent.append(now[0]))
    for _ in range(MAX_SESSIONS + 2):
        call("trace_lineage", run_id="run-1")
        now.append(now.pop() + 5)
    assert sent[:MAX_SESSIONS] == [5.0 * n for n in range(MAX_SESSIONS)]
    # The next one waits for the end of the first session, and then a place is free every 5 seconds.
    assert sent[MAX_SESSIONS:] == [SESSION_SECONDS, SESSION_SECONDS + 5]


def test_the_tools_can_be_asked_once_for_all_runs():
    call, calls = server([{"a": 1}], ToolError("down"), [{"a": 2}])
    once = asked_once(call)
    once("trace_lineage", run_id="run-1")[0]["a"] = "changed by the caller"
    assert once("trace_lineage", run_id="run-1") == [{"a": 1}]
    with pytest.raises(ToolError):
        once("trace_lineage", run_id="run-2")
    # A failed call is not an answer, so the next run asks again.
    assert once("trace_lineage", run_id="run-2") == [{"a": 2}]
    assert len(calls) == 3


# --- A whole run, with a stand-in for the agent


def answered(run_id):
    report = dataops.TriageReport(
        failed_rule="r",
        root_cause=NOT_ENOUGH,
        confidence_reason="secret row",
        needs_human=True,
        steps=dataops.Steps(rules=NOT_ENOUGH),
    )
    item = {"id": "E1", "tool": "get_dq_failures", "arguments": {}, "result": [{"rule": "r"}]}
    return report, [dataops.Evidence(**item)]


@pytest.fixture
def suite(monkeypatch, tmp_path):
    """Run a set of two cases. The attribute ``agent`` answers in place of the real agent."""
    cases = [
        {
            "id": f"x-{n}",
            "run_id": f"run-{n}",
            "expected": {"root_cause": NOT_ENOUGH, "failed_rule": "r", "upstream_table": ""},
        }
        for n in range(2)
    ]
    mlflow = MagicMock()
    mlflow.start_run.return_value.__enter__.return_value.info.run_id = "m1"
    golden = tmp_path / "golden"
    golden.mkdir()

    def run(name="development", runs=1, **options):
        return run_evals.run_triage(name, runs, **options)

    run.mlflow, run.agent = mlflow, answered
    run.saved = lambda name="DEV": json.loads(
        (tmp_path / "results" / f"triage-{name}.json").read_text()
    )
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setattr(run_evals, "GOLDEN", golden)
    monkeypatch.setattr(run_evals, "triage_cases", lambda name: cases)
    monkeypatch.setattr(run_evals, "clean_commit", lambda: "abc1234")
    monkeypatch.setattr(run_evals, "use_experiment", lambda: None)
    monkeypatch.setattr(run_evals.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(dataops, "call_tool", lambda tool, **arguments: [])
    monkeypatch.setattr(dataops, "triage_with_evidence", lambda run_id: run.agent(run_id))
    monkeypatch.setattr(sql_trial.store, "run_statement", lambda statement: [[1]])
    return run


def test_a_finished_run_is_kept_when_a_later_one_stops(suite):
    calls = []

    def agent(run_id):
        calls.append(run_id)
        if len(calls) > 2:
            raise SystemExit("stopped")
        return answered(run_id)

    suite.agent = agent
    with pytest.raises(SystemExit):
        suite(runs=3)
    assert len(suite.saved()["runs"]) == 1 and suite.saved()["runs_planned"] == 3


def test_results_are_kept_when_mlflow_fails(suite, capsys):
    suite.mlflow.log_metrics.side_effect = ConnectionError("https://host")
    suite(runs=2)
    assert len(suite.saved()["runs"]) == 2
    err = capsys.readouterr().err
    assert "ConnectionError" in err and "https" not in err


def test_an_error_is_tried_again_and_then_counts_as_no_answer(suite):
    calls = []

    def agent(run_id):
        calls.append(run_id)
        if run_id == "run-1" or calls.count("run-0") < 2:
            raise ValueError("a row")
        return answered(run_id)

    suite.agent = agent
    suite()
    first, second = suite.saved()["cases"]
    assert first["answers"] == [NOT_ENOUGH] and first["errors"] == [["ValueError"]]
    assert second["answers"] == [NO_ANSWER] and second["errors"] == [["ValueError"] * 3]
    assert suite.saved()["no_answer"] == 1
    assert suite.saved()["summary"]["correct_refusal"] == {"mean": 0.5, "n": 2}


def with_answers(suite, *causes):
    """Give these answers one after the other. The set has two cases, so each run takes two."""
    causes = list(causes)

    def agent(run_id):
        report, items = answered(run_id)
        return report.model_copy(update={"root_cause": causes.pop(0)}), items

    suite.agent = agent


def test_a_run_without_a_working_tool_or_model_is_not_recorded(suite, monkeypatch):
    """For example when the daily quota is used up. The missing runs can be added later."""
    monkeypatch.setattr(run_evals, "MAX_OUTAGES", 2)
    with_answers(suite, NOT_ENOUGH, NOT_ENOUGH, *[TOOL_UNAVAILABLE] * 12)
    with pytest.raises(SystemExit, match="finished runs"):
        suite("heldout", 3)
    assert len(suite.saved("HELDOUT")["runs"]) == 1


def test_a_brief_outage_of_the_model_is_tried_again(suite):
    with_answers(suite, TOOL_UNAVAILABLE, NOT_ENOUGH, NOT_ENOUGH)
    suite()
    assert suite.saved()["tool_unavailable"] == 0


def test_every_start_of_the_heldout_set_leaves_a_trace(suite, tmp_path):
    stopped_after_one_run(suite)
    suite("heldout", 3, resume=True)
    lines = (tmp_path / "results" / "triage-HELDOUT-starts.txt").read_text().splitlines()
    assert len(lines) == 2 and all("abc1234" in line for line in lines)
    assert "resume" in lines[1] and "resume" not in lines[0]


def test_a_mistake_in_the_heldout_file_does_not_show_its_content(monkeypatch, tmp_path):
    (tmp_path / "triage_heldout.yaml").write_text("- id: [x\n  why: secret\n")
    monkeypatch.setattr(run_evals, "GOLDEN", tmp_path)
    with pytest.raises(SystemExit) as stopped:
        triage_cases("heldout")
    assert "secret" not in str(stopped.value) and stopped.value.__suppress_context__


def test_single_outages_far_apart_do_not_stop_the_set(suite, monkeypatch):
    one = (*[TOOL_UNAVAILABLE] * 3, "file_sent_twice")
    monkeypatch.setattr(run_evals, "ThreadPoolExecutor", lambda n: ThreadPoolExecutor(1))
    with_answers(suite, *one * 4)
    suite(runs=4)
    assert suite.saved()["tool_unavailable"] == 4


def test_missing_evidence_stops_the_run(suite):
    def agent(run_id):
        report, (item,) = answered(run_id)
        return report, [item.model_copy(update={"result": []})]

    suite.agent = agent
    with pytest.raises(SystemExit, match="triage_scenarios"):
        suite()


def test_the_heldout_set_runs_three_times_and_only_once(suite, capsys):
    with pytest.raises(SystemExit, match="--runs 3"):
        suite("heldout")
    suite("heldout", 3)
    out = capsys.readouterr()
    assert "x-0" in out.out and "secret" not in out.out + out.err
    with pytest.raises(SystemExit, match="never replaced"):
        suite("heldout", 3)


def stopped_after_one_run(suite):
    """Start the held-out set, and stop it during the second run."""
    calls = []

    def agent(run_id):
        calls.append(run_id)
        if len(calls) > 2:
            raise SystemExit("quota")
        return answered(run_id)

    suite.agent = agent
    with pytest.raises(SystemExit, match="quota"):
        suite("heldout", 3)
    suite.agent = answered


def test_only_the_missing_runs_are_added_and_finished_ones_stay(suite):
    stopped_after_one_run(suite)
    before = suite.saved("HELDOUT")
    asked = []
    suite.agent = lambda run_id: asked.append(run_id) or answered(run_id)
    suite("heldout", 3, resume=True)
    after = suite.saved("HELDOUT")
    assert len(asked) == 4 and len(after["runs"]) == 3
    assert after["runs"][0] == before["runs"][0]
    assert after["cases"][0]["answers"] == [NOT_ENOUGH] * 3
    assert after["summary"]["correct_refusal"] == {"mean": 1.0, "n": 6}
    assert after["mlflow_run_id"] == before["mlflow_run_id"]
    with pytest.raises(SystemExit, match="nothing to add"):
        suite("heldout", 3, resume=True)


def test_runs_of_another_version_are_never_added(suite, monkeypatch):
    with pytest.raises(SystemExit, match="nothing to add"):
        suite("heldout", 3, resume=True)
    stopped_after_one_run(suite)
    with pytest.raises(SystemExit, match="same"):
        suite("heldout", 3, resume=True, tools_once=True)
    monkeypatch.setattr(run_evals, "clean_commit", lambda: "fffffff")
    with pytest.raises(SystemExit, match="same"):
        suite("heldout", 3, resume=True)


def test_a_record_can_be_read_back_as_the_runs_it_came_from():
    good = row("a", "file_sent_twice", root_cause_accuracy=1.0) | {"errors": ["ValueError"]}
    good["report"] |= {"sql_test": "Tried", "fix": "Reload"}
    good["steps"] = {"rules": "file_sent_twice", "model": "agreed", "right": [True, True]}
    alone = triage_results([[good]], ["m1"])
    assert triage_results(run_evals.finished_runs(alone), ["m1"]) == alone
    assert alone["cases"][0]["fixes"] == ["Reload"]
    bad = row("a", NOT_ENOUGH, root_cause_accuracy=0.0) | {"errors": []}
    bad["steps"] = {"rules": "file_sent_twice", "model": "stopped", "right": [True, False]}
    record = triage_results([[good], [bad]], ["m1", "m2"])
    assert triage_results(run_evals.finished_runs(record), ["m1", "m2"]) == record


def test_a_run_records_what_the_rules_and_the_model_said(suite):
    def agent(run_id):
        report, items = answered(run_id)
        steps = dataops.Steps(rules="file_sent_twice", model="stopped")
        return report.model_copy(update={"steps": steps}), items

    suite.agent = agent
    suite(runs=2)
    saved = suite.saved()
    assert saved["cases"][0]["rules"] == ["file_sent_twice"] * 2
    assert saved["cases"][0]["model"] == ["stopped"] * 2
    assert saved["cases"][0]["answers"] == [NOT_ENOUGH] * 2
    # Both cases should have been refused, so the model stopped a wrong answer each time.
    assert saved["runs"][0]["rules_and_model"]["wrong_stopped"] == 2
    assert saved["rules_and_model"]["wrong_stopped"] == 4


def test_the_steps_survive_when_missing_runs_are_added(suite):
    stopped_after_one_run(suite)
    before = suite.saved("HELDOUT")["runs"][0]
    suite("heldout", 3, resume=True)
    assert suite.saved("HELDOUT")["runs"][0] == before
    assert len(suite.saved("HELDOUT")["cases"][0]["rules"]) == 3


def test_a_query_that_was_not_offered_is_explained_in_the_record():
    tried = row("a", "file_sent_twice")
    tried["report"]["fix"] = "Manual fix needed: the trial could not run."
    (case,) = triage_results([[tried]], ["m"])["cases"]
    assert case["fixes"] == ["Manual fix needed: the trial could not run."]
