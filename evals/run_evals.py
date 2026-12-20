"""Run an evaluation suite and log the results to MLflow.

Only the rag suite is implemented. There are no pass thresholds yet: the owner sets them.

Example: python evals/run_evals.py rag
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from rag_metrics import score_case, summarise

GOLDEN = Path(__file__).parent / "golden"
SUITES = ("sql", "rag", "triage")


def load_cases(suite: str) -> list[dict]:
    """Return the real cases in a golden set, leaving out template entries."""
    cases = yaml.safe_load((GOLDEN / f"{suite}.yaml").read_text(encoding="utf-8")) or []
    return [c for c in cases if not c.get("template")]


def run_rag() -> dict[str, float]:
    import mlflow

    from agent.agents import policy
    from agent.settings import LLMSettings, rag_settings

    cases = load_cases("rag")
    settings = rag_settings()
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(settings.mlflow_experiment)

    rows, scores = [], []
    with mlflow.start_run(run_name="policy-rag"):
        mlflow.log_params(
            {
                "model": LLMSettings.from_env().model,
                "top_k": policy.TOP_K,
                "query_type": settings.search_query_type,
                "cases": len(cases),
                "draft_cases": Counter(c["status"] for c in cases)["DRAFT"],
            }
        )
        mlflow.log_text(policy.SYSTEM_PROMPT, "system_prompt.txt")
        mlflow.log_artifact(str(GOLDEN / "rag.yaml"))
        for case in cases:
            result, chunks = policy.answer_with_context(case["question"])
            score = score_case(
                case,
                retrieved=[(c.doc, c.section) for c in chunks],
                cited=[(c.doc, c.section) for c in result.citations],
                refused=result.refused,
            )
            scores.append(score)
            rows.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    **result.model_dump(),
                    "retrieved": [c.chunk_id for c in chunks],
                    **score,
                }
            )
            print(json.dumps(rows[-1], ensure_ascii=False))
        metrics = summarise(scores)
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"cases": rows}, "results.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    suite = parser.parse_args().suite
    if suite != "rag":
        # TODO(owner): choose cases and scorers for the sql and triage suites.
        raise NotImplementedError(f"The {suite} suite is designed by the repository owner")
    print(json.dumps(run_rag(), indent=2))


if __name__ == "__main__":
    main()
