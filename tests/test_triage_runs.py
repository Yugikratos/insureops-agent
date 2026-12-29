"""How the triage suite is run and recorded. No Databricks needed."""

import subprocess

import pytest

import run_evals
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
from triage_scorers import NOT_ENOUGH, TOOL_UNAVAILABLE, TRIAGE_METRICS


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
    assert patient(call, [])("trace_lineage", run_id="run-1") == [{"a": 1}]
    assert len(calls) == 3 and waits == list(run_evals.OUTAGE_PAUSES[:2])


def test_a_long_outage_is_passed_on_to_the_agent_and_counted(monkeypatch):
    monkeypatch.setattr(run_evals.time, "sleep", lambda seconds: None)
    failed = []
    call, calls = server(*[ToolError("down")] * 6)
    with pytest.raises(ToolError):
        patient(call, failed)("trace_lineage", run_id="run-1")
    assert len(calls) == 6 and failed == ["trace_lineage"]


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
