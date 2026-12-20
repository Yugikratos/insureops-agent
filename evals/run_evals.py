"""MLflow evaluation runner (stub): loads the golden sets, does not score them yet."""

from __future__ import annotations

from pathlib import Path

import yaml

GOLDEN = Path(__file__).parent / "golden"
SUITES = ("sql", "rag", "triage")


def load_cases(suite: str) -> list[dict]:
    """Return the real cases in a golden set, leaving out template entries."""
    cases = yaml.safe_load((GOLDEN / f"{suite}.yaml").read_text(encoding="utf-8")) or []
    return [c for c in cases if not c.get("template")]


def run_suite(suite: str) -> None:
    # TODO(owner): choose scorers and thresholds, then call mlflow.genai.evaluate.
    raise NotImplementedError("Evaluation design is written by the repository owner")


if __name__ == "__main__":
    for name in SUITES:
        print(f"{name}: {len(load_cases(name))} cases")
