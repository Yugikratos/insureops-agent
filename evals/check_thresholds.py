"""Eval gate: compare the latest recorded eval results with evals/thresholds.yaml.

CI has no Databricks login, so it cannot run the eval itself. Instead, run_evals.py saves a
summary in evals/results/, which is committed, and this check fails if any gated metric in it
is below its minimum. Metrics marked `gate: false` are only reported.

Example: python evals/check_thresholds.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

EVALS = Path(__file__).parent
THRESHOLDS = EVALS / "thresholds.yaml"
RESULTS = EVALS / "results" / "rag-DRAFT.json"


def check(thresholds: dict, summary: dict) -> tuple[list[str], list[str]]:
    """Return the report lines and the failures."""
    lines, failures = [], []
    for metric, rule in thresholds.items():
        result = summary.get(metric)
        if result is None:
            line = f"{metric}: no result"
            if rule["gate"]:
                failures.append(line)
            lines.append(line)
            continue
        ok = result["mean"] >= rule["minimum"]
        status = ("pass" if ok else "FAIL") if rule["gate"] else "report only"
        score = f"{result['mean']:.3f} (minimum {rule['minimum']:.2f}, n={result['n']})"
        line = f"{metric}: {score} {status}"
        lines.append(line)
        if rule["gate"] and not ok:
            failures.append(line)
    return lines, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    thresholds = yaml.safe_load(args.thresholds.read_text(encoding="utf-8"))["rag"]
    recorded = json.loads(args.results.read_text(encoding="utf-8"))
    print(f"Results: {args.results.name}, recorded {recorded['recorded']}")
    lines, failures = check(thresholds, recorded["summary"])
    print("\n".join(lines))
    if failures:
        print(f"\nEval gate failed: {len(failures)} metric(s) below the minimum.")
        return 1
    print("\nEval gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
