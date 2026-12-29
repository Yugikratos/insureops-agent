"""Run an evaluation suite and log the results to MLflow.

It reports scores and never passes or fails. evals/check_thresholds.py compares the saved
rag results with evals/thresholds.yaml.

Examples:
    python evals/run_evals.py rag
    python evals/run_evals.py rag --status OWNER
    python evals/run_evals.py sql
    python evals/run_evals.py routing --graph
    python evals/run_evals.py triage
    python evals/run_evals.py rag --retrieval-only --label query-rewrite
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

GOLDEN = Path(__file__).parent / "golden"
SUITES = ("sql", "rag", "routing", "triage")
# Seconds to wait before repeating a triage tool call that failed.
OUTAGE_PAUSES = (30, 60, 120, 240, 240)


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
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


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


def run_triage() -> dict:
    """Score the DataOps agent on the scenarios. Nothing is saved as a proposal.

    The managed tool server is sometimes unreachable for minutes, and a missing answer looks just
    like a correct refusal. So a failed tool call is repeated after a pause, which cannot change a
    diagnosis because the recorded evidence is fixed. If it still fails, no results are saved.
    """
    import mlflow

    from agent.agents import dataops
    from agent.mcp_client import ToolError
    from agent.settings import LLMSettings
    from triage_scorers import NOT_ENOUGH, TRIAGE_METRICS, score_triage

    use_experiment()
    cases = load_cases("triage")
    call_tool, tool_errors = dataops.call_tool, []

    def watched_call(tool: str, **arguments) -> list[dict]:
        for pause in (*OUTAGE_PAUSES, None):
            try:
                return call_tool(tool, **arguments)
            except ToolError as error:
                print(f"{tool} failed: {error}", file=sys.stderr, flush=True)
                if pause is None:
                    tool_errors.append(f"{tool}: {error}")
                    raise
            time.sleep(pause)

    dataops.call_tool = watched_call

    def run_case(case: dict) -> dict:
        if tool_errors:
            raise SystemExit(f"Stopped, nothing recorded. {tool_errors[0]}")
        # Only the run is given: finding the failed rule is part of the task.
        report, evidence = dataops.triage_with_evidence(case["run_id"])
        trace_id = mlflow.get_last_active_trace_id(thread_local=True)
        report = report.model_dump(mode="json")
        evidence = [e if isinstance(e, dict) else e.model_dump(mode="json") for e in evidence]
        scores, reasons = score_triage(case, report, evidence)
        row = {**case, "report": report, "scores": scores, "reasons": reasons}
        print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
        return row | {"evidence_items": evidence, "trace_id": trace_id}

    with mlflow.start_run(run_name="triage") as run:
        mlflow.log_params({"model": LLMSettings.from_env().model, "cases": len(cases)})
        mlflow.log_text(dataops.DIAGNOSIS_PROMPT, "triage_prompt.txt")
        mlflow.log_artifact(str(GOLDEN / "triage.yaml"))
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(run_case, cases))
        if tool_errors:
            raise SystemExit(f"Stopped, nothing recorded. {tool_errors[0]}")
        summary = summarise(rows, TRIAGE_METRICS)
        groups = {
            name: summarise(
                [r for r in rows if (r["root_cause"] == NOT_ENOUGH) is refuse], TRIAGE_METRICS
            )
            for name, refuse in (("known_cause", False), ("not_enough_evidence", True))
        }
        failures = [
            {"id": r["id"], "expected": r["root_cause"], "reasons": r["reasons"]}
            for r in rows
            if r["reasons"]
        ]
        mlflow.log_metrics({name: s["mean"] for name, s in summary.items()})
        mlflow.log_text(
            json.dumps({"summary": summary, "cases": rows}, default=str), "results.json"
        )
        extra = {"groups": groups, "failures": failures}
        save_results("triage", None, summary, run.info.run_id, **extra)
        mlflow.flush_trace_async_logging()
        mlflow.MlflowClient().link_traces_to_run([r["trace_id"] for r in rows], run.info.run_id)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(partial(log_trace_scores, source_id="evals/triage_scorers.py"), rows))
    return {"summary": summary, **extra}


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
    args = parser.parse_args()
    if args.suite == "triage":
        result = run_triage()
    elif args.suite == "sql":
        result = run_sql(args.status)
    elif args.suite == "routing":
        result = run_routing(args.graph)
    else:
        result = run_retrieval(args.label) if args.retrieval_only else run_rag(args.status)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
