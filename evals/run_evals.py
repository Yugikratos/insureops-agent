"""Run an evaluation suite and log the results to MLflow.

It reports scores and never passes or fails. evals/check_thresholds.py compares the saved
rag results with evals/thresholds.yaml.

Examples:
    python evals/run_evals.py rag
    python evals/run_evals.py rag --status OWNER
    python evals/run_evals.py sql
    python evals/run_evals.py routing --graph
    python evals/run_evals.py triage --runs 3
    python evals/run_evals.py triage --set heldout --runs 3
    python evals/run_evals.py rag --retrieval-only --label query-rewrite
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

GOLDEN = Path(__file__).parent / "golden"
SUITES = ("sql", "rag", "routing", "triage")
# The triage sets: the file with the cases, and the name of the recorded results. triage-ALL.json is
# the first scored run, from before the fixes. It is kept as the baseline and never written again.
TRIAGE_SETS = {"development": ("triage", "DEV"), "heldout": ("triage_heldout", "HELDOUT")}
# The tool server opens a Spark session for every call and keeps it for about 11 minutes. With about
# 20 of them open, a new call gets no answer (measured, see docs/workspace-check.md). So stay below.
MAX_SESSIONS = 18
SESSION_SECONDS = 11 * 60
# Seconds to wait before repeating a triage tool call that failed.
OUTAGE_PAUSES = (30, 60, 120, 240, 240)
# After this many cases in a row without a working tool or model, the suite stops. The daily quota
# may be used up, and a run full of outages must not count as finished.
MAX_OUTAGES = 3
# Seconds to wait before a case is tried again after an error in our code or in a library.
CASE_PAUSES = (60, 300)
HELDOUT_RUNS = 3


def load_cases(suite: str) -> list[dict]:
    """Return the real cases in a golden set, leaving out template entries."""
    cases = yaml.safe_load((GOLDEN / f"{suite}.yaml").read_text(encoding="utf-8")) or []
    return [c for c in cases if not c.get("template")]


def with_retry(call: Callable[[], object], attempts: int = 3, wait_seconds: float = 2) -> None:
    for attempt in range(1, attempts + 1):
        try:
            call()
            return
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(wait_seconds)


def log_trace_scores(row: dict, source_id: str = "evals/scorers.py") -> None:
    """Attach each score to the question's trace, with the reason when it is below 1."""
    import mlflow
    from mlflow.entities import AssessmentSource

    from scorers import JUDGE_MODEL, JUDGED_METRICS

    code = AssessmentSource(source_type="CODE", source_id=source_id)
    judge = AssessmentSource(source_type="LLM_JUDGE", source_id=JUDGE_MODEL)
    for metric, value in row["scores"].items():
        if value is not None:
            feedback = partial(
                mlflow.log_feedback,
                trace_id=row["trace_id"],
                name=metric,
                value=value,
                source=judge if metric in JUDGED_METRICS else code,
                rationale=row["reasons"].get(metric),
                metadata=row.get("details", {}).get(metric),
            )
            with_retry(feedback)


def use_experiment() -> None:
    import mlflow

    from agent.settings import rag_settings

    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(rag_settings().mlflow_experiment)


def run_retrieval(label: str) -> dict:
    """Score only retrieval_hit_at_5, to see the effect of one search change."""
    import mlflow

    from agent.retrieval import retrieve
    from scorers import missed_sections, names

    use_experiment()
    cases = [c for c in load_cases("rag") if c["expected"]]
    rows = []
    with mlflow.start_run(run_name=f"retrieval-{label}"):
        for case in cases:
            chunks = retrieve(case["question"])
            missed = missed_sections(case, chunks)
            rows.append(
                {
                    "id": case["id"],
                    "hit": not missed,
                    "missed": names(missed),
                    "retrieved": [c.chunk_id for c in chunks],
                }
            )
            print(json.dumps(rows[-1]), flush=True)
        score = sum(r["hit"] for r in rows) / len(rows)
        mlflow.log_metrics({"retrieval_hit_at_5": score, "retrieval_hit_at_5_n": len(rows)})
        mlflow.log_dict({"cases": rows}, "retrieval.json")
    return {"retrieval_hit_at_5": score, "n": len(rows)}


def save_results(
    suite: str, status: str | None, summary: dict, run_id: str, **extra: object
) -> Path:
    """Write a summary to evals/results/. Commit it after a run: the CI eval gate reads it."""
    from datetime import date

    path = GOLDEN.parent / "results" / f"{suite}-{status or 'ALL'}.json"
    path.parent.mkdir(exist_ok=True)
    record = {"recorded": date.today().isoformat(), "mlflow_run_id": run_id, "summary": summary}
    record |= extra
    # A stop while writing must not damage the results that are already there.
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return new.replace(path)


def run_rag(status: str | None = None) -> dict:
    import mlflow

    from agent.agents import policy
    from agent.retrieval import TOP_K
    from agent.settings import SEARCH_MODELS, LLMSettings, rag_settings
    from scorers import JUDGE_MODEL, JUDGES, score_case, summarise

    use_experiment()
    cases = [c for c in load_cases("rag") if status in (None, c["status"])]
    if not cases:
        raise SystemExit(f"No questions with status {status}")

    rows = []
    with mlflow.start_run(run_name="policy-rag") as run:
        mlflow.log_params(
            {
                "model": LLMSettings.from_env().model,
                "search_model": LLMSettings.from_env(models=SEARCH_MODELS).model,
                "judge_model": JUDGE_MODEL,
                "top_k": TOP_K,
                "query_type": rag_settings().search_query_type,
                "cases": len(cases),
                **{f"{k.lower()}_cases": n for k, n in Counter(c["status"] for c in cases).items()},
            }
        )
        mlflow.log_text(policy.SYSTEM_PROMPT, "system_prompt.txt")
        mlflow.log_artifacts(str(JUDGES), "judges")
        mlflow.log_artifact(str(GOLDEN / "rag.yaml"))
        for case in cases:
            result, chunks = policy.answer_with_context(case["question"])
            trace_id = mlflow.get_last_active_trace_id()
            details: dict = {}
            scores, reasons = score_case(case, result, chunks, details=details)
            rows.append(
                {
                    "id": case["id"],
                    "type": case["type"],
                    "status": case["status"],
                    "question": case["question"],
                    "result": result.model_dump(),
                    "retrieved": [c.chunk_id for c in chunks],
                    "scores": scores,
                    "reasons": reasons,
                    "details": details,
                    "trace_id": trace_id,
                }
            )
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

        summary = summarise([r["scores"] for r in rows])
        mlflow.log_metrics({name: s["mean"] for name, s in summary.items()})
        mlflow.log_metrics({f"{name}_n": s["n"] for name, s in summary.items()})
        mlflow.log_dict({"summary": summary, "cases": rows}, "results.json")
        save_results("rag", status, summary, run.info.run_id)
        mlflow.flush_trace_async_logging()
        # One request per score, so send them in parallel. Keep the pool small: each request may
        # ask the Databricks CLI for a token, and too many at once makes some of them fail.
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(log_trace_scores, rows))
    return summary


def summarise(rows: list[dict], metrics: Iterable[str]) -> dict[str, dict[str, float]]:
    """Average each metric over the questions it applies to, with the number of questions."""
    summary = {}
    for metric in metrics:
        values = [r["scores"][metric] for r in rows if r["scores"][metric] is not None]
        if values:
            summary[metric] = {"mean": sum(values) / len(values), "n": len(values)}
    return summary


def percentiles(seconds: list[float]) -> dict[str, float]:
    p95 = statistics.quantiles(seconds, n=20, method="inclusive")[18]
    return {
        "p50": round(statistics.median(seconds), 1),
        "p95": round(p95, 1),
        "n": len(seconds),
    }


def run_sql(status: str | None = None) -> dict:
    """Score the Analyst agent. Questions run four at a time, because they are independent."""
    import mlflow

    from agent.agents import analyst
    from agent.settings import LLMSettings
    from compute_sql_expected import EXPECTED, data_fingerprint
    from sql_scorers import SQL_METRICS, score_sql

    use_experiment()
    cases = [c for c in load_cases("sql") if status in (None, c["status"])]
    if not cases:
        raise SystemExit(f"No questions with status {status}")
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    if data_fingerprint() != expected["data"]:
        raise SystemExit("The gold data has changed. Run evals/compute_sql_expected.py first.")

    def run_case(case: dict) -> dict:
        reply = analyst.answer_question(case["question"]).model_dump()
        trace_id = mlflow.get_last_active_trace_id(thread_local=True)
        scores, reasons = score_sql(case, reply, expected["results"].get(case["id"]))
        keys = ("id", "type", "status", "question")
        row = {k: case[k] for k in keys} | {
            "holdout": case.get("holdout", False),
            "result": reply,
            "scores": scores,
            "reasons": reasons,
        }
        print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
        return row | {"trace_id": trace_id}

    with mlflow.start_run(run_name="analyst-sql") as run:
        mlflow.log_params(
            {
                "model": LLMSettings.from_env().model,
                "cases": len(cases),
                **expected["data"],
            }
        )
        mlflow.log_text(analyst.SQL_PROMPT, "sql_prompt.txt")
        mlflow.log_text(analyst.ANSWER_PROMPT, "answer_prompt.txt")
        mlflow.log_artifact(str(GOLDEN / "sql.yaml"))
        mlflow.log_artifact(str(EXPECTED))
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(run_case, cases))

        mlflow.flush_trace_async_logging()
        # Worker threads do not see the active run, so link their traces to it here.
        mlflow.MlflowClient().link_traces_to_run([r["trace_id"] for r in rows], run.info.run_id)
        for row in rows:
            spans = {s.name for s in mlflow.get_trace(row["trace_id"]).data.spans}
            row["retried"] = "plan_sql_2" in spans

        summary = summarise(rows, SQL_METRICS)
        groups = {}
        for name, held in (("original", False), ("holdout", True)):
            members = [r for r in rows if r["holdout"] is held]
            groups[name] = {
                "questions": len(members),
                "retried": sum(r["retried"] for r in members),
                "summary": summarise(members, SQL_METRICS),
            }
        mlflow.log_metrics({name: s["mean"] for name, s in summary.items()})
        mlflow.log_metrics({f"{name}_n": s["n"] for name, s in summary.items()})
        mlflow.log_text(
            json.dumps({"summary": summary, "cases": rows}, default=str), "results.json"
        )
        save_results("sql", status, summary, run.info.run_id, groups=groups)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(partial(log_trace_scores, source_id="evals/sql_scorers.py"), rows))
    return {"summary": summary, "groups": groups}


def run_routing(graph: bool = False) -> dict:
    """Score route() on the routing cases, one at a time so that the timings are realistic.

    With ``graph``, each question also goes through the whole supervisor to time it. DataOps
    questions are routed but not run, because that agent would save proposals for approval.
    """
    import mlflow

    from agent import supervisor
    from agent.settings import LLMSettings
    from sql_scorers import routing_accuracy

    use_experiment()
    cases = load_cases("routing")
    rows = []
    with mlflow.start_run(run_name="routing") as run:
        mlflow.log_params({"model": LLMSettings.from_env().model, "cases": len(cases)})
        mlflow.log_text(supervisor.ROUTE_PROMPT, "route_prompt.txt")
        for case in cases:
            row = {k: case[k] for k in ("id", "status", "question")} | {"expected": case["agents"]}

            started = time.perf_counter()
            plan = supervisor.check_plan(supervisor.route(case["question"]))
            row["route_seconds"] = time.perf_counter() - started
            row["plan"] = plan
            if graph and "dataops" not in plan["agents"]:
                state = supervisor.ask(case["question"], lambda _, plan=plan: plan)
                row["graph_seconds"] = time.perf_counter() - started
                row["answer"], row["refused"] = state["answer"], state["refused"]
            score = routing_accuracy(case["agents"], row["plan"]["agents"])
            row["scores"] = {"routing_accuracy": score}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

        summary = summarise(rows, ["routing_accuracy"])
        groups = {
            status: summarise([r for r in rows if r["status"] == status], ["routing_accuracy"])
            for status in ("DRAFT", "OWNER")
        }
        # Opening write commands never reach the model, so they would only flatter the timing.
        asked = [r for r in rows if not supervisor.WRITE_COMMAND.match(r["question"])]
        latency = {"route": percentiles([r["route_seconds"] for r in asked])}
        # A refusal calls no agent, so it says nothing about the time to get an answer.
        whole = [r["graph_seconds"] for r in rows if "graph_seconds" in r and r["plan"]["agents"]]
        if whole:
            latency["graph"] = percentiles(whole)
        wrong = [
            {k: r[k] for k in ("id", "status", "question", "expected", "plan")}
            for r in rows
            if not r["scores"]["routing_accuracy"]
        ]
        mlflow.log_metric("routing_accuracy", summary["routing_accuracy"]["mean"])
        mlflow.log_dict({"summary": summary, "groups": groups, "cases": rows}, "results.json")
        extra = {"groups": groups, "latency_seconds": latency, "wrong_routes": wrong}
        save_results("routing", None, summary, run.info.run_id, **extra)
    return {"summary": summary, **extra}


def triage_cases(name: str) -> list[dict]:
    """The cases of one set, each with the run that holds its evidence."""
    from preview_incident import incidents

    try:
        cases = load_cases(TRIAGE_SETS[name][0])
    except yaml.YAMLError:
        # The message would show the lines around the mistake.
        raise SystemExit(f"{TRIAGE_SETS[name][0]}.yaml is not valid YAML.") from None
    if name == "heldout" and any(c["status"] != "APPROVED" for c in cases):
        raise SystemExit("The owner has not approved the held-out cases yet.")
    return [c | {"run_id": incidents.parse(c["id"], c["incident"]).run_id} for c in cases]


def clean_commit(root: Path = GOLDEN.parents[1]) -> str | None:
    """The commit that is being measured, or None if the code has changes that are in no commit.

    A commit that only adds results does not change the version.
    """

    def git(*arguments: str) -> str:
        done = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"git {arguments[0]} failed")
        return done.stdout

    changes = [line[3:] for line in git("status", "--porcelain", "-uall").splitlines()]
    if any(not path.startswith("evals/results/") for path in changes):
        return None
    return git("log", "-1", "--format=%h", "--", ".", ":(exclude)evals/results").strip()


def paced(call: Callable[..., list[dict]]) -> Callable[..., list[dict]]:
    """Hold a call back until the tool server has a free session for it."""
    sent: deque[float] = deque()
    one_at_a_time = threading.Lock()

    def paced_call(tool: str, **arguments) -> list[dict]:
        with one_at_a_time:
            if len(sent) == MAX_SESSIONS:
                time.sleep(max(0.0, sent.popleft() + SESSION_SECONDS - time.monotonic()))
            sent.append(time.monotonic())
            return call(tool, **arguments)

    return paced_call


def patient(call: Callable[..., list[dict]], hidden: bool = False) -> Callable[..., list[dict]]:
    """Repeat a failed tool call after a pause.

    The tool server has no free session for minutes if something else used them. Repeating a call
    cannot change a diagnosis, because the recorded evidence is fixed. A call that never succeeds is
    passed on, so that the agent reports the tool as unavailable. ``hidden`` keeps the error text
    off the screen.
    """
    from agent.mcp_client import ToolError

    def patient_call(tool: str, **arguments) -> list[dict]:
        for pause in (*OUTAGE_PAUSES, None):
            try:
                return call(tool, **arguments)
            except ToolError as error:
                about = "" if hidden else f": {error}"
                print(f"{tool} failed{about}", file=sys.stderr, flush=True)
                if pause is None:
                    raise
            time.sleep(pause)
        raise AssertionError("unreachable")

    return patient_call


def asked_once(call: Callable[..., list[dict]]) -> Callable[..., list[dict]]:
    """Ask the tool server once for each call, and give the same answer in later runs.

    The recorded evidence of an incident does not change, so asking again would return the same
    rows. It would only use more of the daily quota.
    """
    answers: dict[tuple, list[dict]] = {}

    def call_once(tool: str, **arguments) -> list[dict]:
        key = (tool, *sorted(arguments.items()))
        if key not in answers:
            answers[key] = call(tool, **arguments)
        return copy.deepcopy(answers[key])

    return call_once


def triage_results(runs: list[list[dict]], mlflow_run_ids: list[str]) -> dict:
    """The record of a set: all runs together, each run on its own, and each case on its own."""
    from triage_scorers import NO_ANSWER, TOOL_UNAVAILABLE, TRIAGE_METRICS, rules_and_model

    def without_answer(rows: list[dict]) -> dict[str, int]:
        answers = [r["report"]["root_cause"] for r in rows]
        return {
            "tool_unavailable": answers.count(TOOL_UNAVAILABLE),
            "no_answer": answers.count(NO_ANSWER),
        }

    cases = []
    for rows in zip(*runs, strict=True):
        scores = {m: [r["scores"][m] for r in rows] for m in TRIAGE_METRICS}
        line = {
            "id": rows[0]["id"],
            "expected": rows[0]["expected"]["root_cause"],
            "answers": [r["report"]["root_cause"] for r in rows],
            "scores": {m: s for m, s in scores.items() if any(x is not None for x in s)},
        }
        if any(r["steps"] for r in rows):
            # What the rules decided alone, and whether the model agreed with it or stopped it.
            line["rules"] = [r["steps"] and r["steps"]["rules"] for r in rows]
            line["model"] = [r["steps"] and r["steps"]["model"] for r in rows]
            line["right"] = [r["steps"] and r["steps"]["right"] for r in rows]
        if any(r["reasons"] for r in rows):
            line["reasons"] = [r["reasons"] for r in rows]
        if any(r["report"]["sql_test"] for r in rows):
            line["sql_tests"] = [r["report"]["sql_test"] for r in rows]
        # If the trial of a query failed, only the text of the fix says so.
        if any(r["report"].get("fix") for r in rows):
            line["fixes"] = [r["report"].get("fix", "") for r in rows]
        if any(r.get("errors") for r in rows):
            line["errors"] = [r["errors"] for r in rows]
        cases.append(line)
    everything = [row for rows in runs for row in rows]
    return {
        "summary": summarise(everything, TRIAGE_METRICS),
        **without_answer(everything),
        "rules_and_model": rules_and_model(everything),
        "runs": [
            {
                "mlflow_run_id": run_id,
                **without_answer(rows),
                "rules_and_model": rules_and_model(rows),
                "summary": summarise(rows, TRIAGE_METRICS),
            }
            for rows, run_id in zip(runs, mlflow_run_ids, strict=True)
        ],
        "cases": cases,
    }


def finished_runs(record: dict) -> list[list[dict]]:
    """The runs in a record, in the form that ``triage_results`` takes."""
    from triage_scorers import TRIAGE_METRICS

    def row(case: dict, n: int) -> dict:
        def of(name: str, empty: object) -> object:
            return case[name][n] if name in case else empty

        scores = {m: case["scores"][m][n] if m in case["scores"] else None for m in TRIAGE_METRICS}
        report = {"root_cause": case["answers"][n], "sql_test": of("sql_tests", "")}
        return {
            "id": case["id"],
            "expected": {"root_cause": case["expected"]},
            "report": report | {"fix": of("fixes", "")},
            "scores": scores,
            "reasons": of("reasons", {}),
            "errors": of("errors", []),
            "steps": {k: case[k][n] for k in ("rules", "model", "right")}
            if known(case, n)
            else None,
        }

    def known(case: dict, n: int) -> bool:
        return "rules" in case and case["rules"][n] is not None

    return [[row(case, n) for case in record["cases"]] for n in range(len(record["runs"]))]


def run_triage(
    name: str = "development", repeats: int = 1, tools_once: bool = False, resume: bool = False
) -> dict:
    """Score the DataOps agent on one set of incidents, several times in a row.

    Nothing is saved as a proposal. The results are recorded only if the code is committed, so that
    they always belong to one version of it. They are saved after every run, so that a later error
    cannot lose them. The held-out set runs once, and nothing in it is shown on the screen.

    ``resume`` adds the runs that are missing after a stop. The finished ones are never run again.
    """
    import mlflow

    from agent import sql_trial
    from agent.agents import dataops
    from agent.settings import LLMSettings
    from triage_scorers import NO_ANSWER, NOT_ENOUGH, TOOL_UNAVAILABLE, score_triage, steps_of

    cases = triage_cases(name)
    hidden = name == "heldout"
    if hidden and repeats != HELDOUT_RUNS:
        raise SystemExit(f"The held-out set needs --runs {HELDOUT_RUNS}.")
    path = GOLDEN.parent / "results" / f"triage-{TRIAGE_SETS[name][1]}.json"
    if hidden and path.exists() and not resume:
        raise SystemExit("The held-out set has been run, and its results are never replaced.")
    earlier = json.loads(path.read_text(encoding="utf-8")) if resume and path.exists() else {}
    if resume and len(earlier.get("runs", ())) >= earlier.get("runs_planned", 0):
        raise SystemExit("No run was stopped, so there is nothing to add.")
    commit = clean_commit()
    if commit is None:
        if hidden:
            raise SystemExit("Commit the code first: the held-out set measures one fixed version.")
        print("The code has uncommitted changes, so nothing will be recorded.", file=sys.stderr)
    use_experiment()
    # Without a login or a warehouse, the trial of every proposed query would fail quietly.
    sql_trial.store.run_statement("SELECT 1")
    model = LLMSettings.from_env().model
    about = {"commit": commit, "model": model, "tools_asked_once": tools_once}
    about |= {"runs_planned": repeats}
    if earlier and about != {k: earlier.get(k) for k in about}:
        raise SystemExit("Missing runs need the same commit, model and options as the first ones.")
    # Cases without a working tool or model since a cause was last named. Refusals do not count,
    # because many of them never ask the model.
    outages: list[str] = []
    dataops.call_tool = patient(paced(dataops.call_tool), hidden)
    if tools_once:
        dataops.call_tool = asked_once(dataops.call_tool)

    def answer(case: dict) -> tuple[dataops.TriageReport, list, list[str]]:
        """The report, its evidence and the errors on the way to it."""
        errors: list[str] = []
        for pause in (*CASE_PAUSES, None):
            try:
                # Only the run is given: finding the failed rule is part of the task.
                report, evidence = dataops.triage_with_evidence(case["run_id"])
                if report.root_cause != TOOL_UNAVAILABLE or pause is None:
                    return report, evidence, errors
                errors.append(TOOL_UNAVAILABLE)
            except Exception as error:
                # One case must not cost the answers to all others.
                errors.append(type(error).__name__)
                print(f"{case['id']}: {errors[-1]}", file=sys.stderr, flush=True)
            if pause is not None:
                time.sleep(pause)
        crashed = dataops.TriageReport(
            failed_rule="", root_cause=NO_ANSWER, confidence_reason=errors[-1], needs_human=True
        )
        return crashed, [], errors

    def stop_if_down() -> None:
        if len(outages) >= MAX_OUTAGES:
            raise SystemExit(
                "The tools or the model do not answer. Only the finished runs are recorded."
            )

    def run_case(case: dict) -> dict:
        stop_if_down()
        report, evidence, errors = answer(case)
        if report.root_cause == TOOL_UNAVAILABLE:
            outages.append(case["id"])
        elif report.root_cause not in (NOT_ENOUGH, NO_ANSWER):
            outages.clear()
        if evidence and not evidence[0].result:
            raise SystemExit(
                f"{case['id']} has no evidence. First run the job triage_scenarios"
                + (" with --params set=heldout." if hidden else ".")
            )
        trace_id = mlflow.get_last_active_trace_id(thread_local=True)
        steps = report.steps.model_dump()
        report = report.model_dump(mode="json")
        evidence = [e.model_dump(mode="json") for e in evidence]
        scores, reasons = score_triage(case, report, evidence)
        row = {k: case[k] for k in ("id", "run_id", "expected")}
        row |= {"report": report, "scores": scores, "reasons": reasons, "errors": errors}
        row["steps"] = steps_of(case, report, steps)
        shown = {"id": case["id"]} if hidden else row
        print(json.dumps(shown, ensure_ascii=False, default=str), flush=True)
        return row | {"evidence_items": evidence, "trace_id": trace_id}

    def log_run(rows: list[dict], run_id: str) -> None:
        one = triage_results([rows], [run_id])
        mlflow.log_params({"model": model, "cases": len(cases), "commit": commit or "none"})
        mlflow.log_text(dataops.DIAGNOSIS_PROMPT, "triage_prompt.txt")
        mlflow.log_artifact(str(GOLDEN / f"{TRIAGE_SETS[name][0]}.yaml"))
        mlflow.log_metrics({metric: s["mean"] for metric, s in one["summary"].items()})
        mlflow.log_metrics({k: one[k] for k in ("tool_unavailable", "no_answer")})
        mlflow.log_text(json.dumps(one | {"cases": rows}, default=str), "results.json")
        mlflow.flush_trace_async_logging()
        # Worker threads do not see the active run, so link their traces to it here.
        traces = [r["trace_id"] for r in rows if r["trace_id"]]
        mlflow.MlflowClient().link_traces_to_run(traces, run_id)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(partial(log_trace_scores, source_id="evals/triage_scorers.py"), rows))

    if hidden:
        # A run that is stopped halfway leaves no results, but it must not go unnoticed.
        path.parent.mkdir(exist_ok=True)
        with path.with_name("triage-HELDOUT-starts.txt").open("a", encoding="utf-8") as starts:
            now = time.strftime("%Y-%m-%d %H:%M")
            starts.write(f"{now} {commit}{' resume' if resume else ''}\n")

    results: dict = {}
    runs = finished_runs(earlier) if earlier else []
    run_ids = [r["mlflow_run_id"] for r in earlier.get("runs", ())]
    for number in range(len(runs) + 1, repeats + 1):
        with mlflow.start_run(run_name=f"triage-{name}-{number}") as run:
            with ThreadPoolExecutor(3) as pool:
                rows = list(pool.map(run_case, cases))
            stop_if_down()
            runs.append(rows)
            run_ids.append(run.info.run_id)
            results = triage_results(runs, run_ids)
            if commit:
                rest = {k: v for k, v in results.items() if k != "summary"}
                where = TRIAGE_SETS[name][1]
                save_results("triage", where, results["summary"], run_ids[0], **about | rest)
            try:
                log_run(rows, run_ids[-1])
            except Exception as error:
                # The answers are saved already. Only their copy in MLflow is incomplete.
                print(f"MLflow, run {number}: {type(error).__name__}", file=sys.stderr, flush=True)
    return results


def main() -> None:
    # Windows writes redirected output in a legacy encoding, which cannot hold every character
    # that a model or MLflow prints. That once stopped a run halfway.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--label", default="check", help="Run name for --retrieval-only")
    parser.add_argument("--status", choices=("OWNER", "DRAFT"), help="Run only these questions")
    parser.add_argument("--graph", action="store_true", help="Routing: also time the whole graph")
    parser.add_argument("--set", choices=TRIAGE_SETS, default="development", help="Triage only")
    parser.add_argument("--runs", type=int, default=1, help="Triage: how often to run the set")
    parser.add_argument(
        "--tools-once", action="store_true", help="Triage: later runs reuse the first tool answers"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Triage: add the runs that are missing after a stop"
    )
    args = parser.parse_args()
    if args.suite == "triage":
        result = run_triage(args.set, args.runs, args.tools_once, args.resume)
        if args.set == "heldout":
            result = {"saved": "evals/results/triage-HELDOUT.json", "runs": len(result["runs"])}
    elif args.suite == "sql":
        result = run_sql(args.status)
    elif args.suite == "routing":
        result = run_routing(args.graph)
    else:
        result = run_retrieval(args.label) if args.retrieval_only else run_rag(args.status)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
