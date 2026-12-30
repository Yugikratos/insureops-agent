"""Eval gate: compare the latest recorded eval results with evals/thresholds.yaml.

CI has no Databricks login, so it cannot run the eval itself. Instead, run_evals.py saves a
summary in evals/results/, which is committed. This check fails if any gated metric is below its
minimum, or if a suite has no thresholds or results. Metrics marked `gate: false` are only
reported.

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
RESULTS = EVALS / "results"
# The recorded results that each suite's thresholds apply to.
SUITES = {
    "rag": ("rag-DRAFT.json",),
    "sql": ("sql-ALL.json",),
    "routing": ("routing-ALL.json",),
    "triage": ("triage-DEV.json", "triage-HELDOUT.json"),
}
# The held-out cases can only run once the owner has approved them.
MAY_BE_MISSING = {"triage-HELDOUT.json"}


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
    parser.add_argument("--results", type=Path, default=RESULTS, help="Folder of results")
    args = parser.parse_args(argv)
    thresholds = yaml.safe_load(args.thresholds.read_text(encoding="utf-8"))
    failures = []
    for suite, file_name in ((s, f) for s, files in SUITES.items() for f in files):
        path = args.results / file_name
        if file_name in MAY_BE_MISSING and not path.is_file():
            print(f"{suite} ({file_name}: not run yet)\n")
            continue
        if suite not in thresholds or not path.is_file():
            failures.append(suite)
            print(f"{suite}: FAIL, no thresholds or no {file_name}\n")
            continue
        recorded = json.loads(path.read_text(encoding="utf-8"))
        lines, failed = check(thresholds[suite], recorded["summary"])
        failures += failed
        print(f"{suite} ({file_name}, recorded {recorded['recorded']})")
        if planned := recorded.get("runs_planned"):
            cases, runs = len(recorded["cases"]), len(recorded["runs"])
            lines.append(f"n counts answers: {cases} cases, {runs} of {planned} runs")
            if runs < planned:
                failures.append(lines[-1])
        if recorded.get("tool_unavailable"):
            lines.append(f"tool unavailable: {recorded['tool_unavailable']} answers have no scores")
        if recorded.get("no_answer"):
            lines.append(f"no answer: {recorded['no_answer']} answers count as wrong")
        print("".join(f"  {line}\n" for line in lines))
    if failures:
        print(f"Eval gate failed: {len(failures)} problem(s).")
        return 1
    print("Eval gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
