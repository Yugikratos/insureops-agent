"""Run an evaluation suite and log the results to MLflow.

Only the rag suite is implemented. It reports scores and never passes or fails: the owner
will add thresholds in evals/thresholds.yaml.

Examples:
    python evals/run_evals.py rag
    python evals/run_evals.py rag --status OWNER
    python evals/run_evals.py rag --retrieval-only --label query-rewrite
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

GOLDEN = Path(__file__).parent / "golden"
SUITES = ("sql", "rag", "triage")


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


def log_trace_scores(row: dict) -> None:
    """Attach each score to the question's trace, with the reason when it is below 1."""
    import mlflow
    from mlflow.entities import AssessmentSource

    from scorers import JUDGE_MODEL, JUDGED_METRICS

    code = AssessmentSource(source_type="CODE", source_id="evals/scorers.py")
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
                metadata=row["details"].get(metric),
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


def save_results(status: str | None, summary: dict, run_id: str, note: str = "") -> Path:
    """Write the summary that the CI eval gate checks. Commit it after a run."""
    from datetime import date

    path = GOLDEN.parent / "results" / f"rag-{status or 'ALL'}.json"
    path.parent.mkdir(exist_ok=True)
    record = {"recorded": date.today().isoformat(), "mlflow_run_id": run_id, "summary": summary}
    if note:
        record["note"] = note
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
        save_results(status, summary, run.info.run_id)
        mlflow.flush_trace_async_logging()
        # One request per score, so send them in parallel. Keep the pool small: each request may
        # ask the Databricks CLI for a token, and too many at once makes some of them fail.
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(log_trace_scores, rows))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--label", default="check", help="Run name for --retrieval-only")
    parser.add_argument("--status", choices=("OWNER", "DRAFT"), help="Run only these questions")
    args = parser.parse_args()
    if args.suite != "rag":
        # TODO(owner): choose cases and scorers for the sql and triage suites.
        raise NotImplementedError(f"The {args.suite} suite is designed by the repository owner")
    result = run_retrieval(args.label) if args.retrieval_only else run_rag(args.status)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
