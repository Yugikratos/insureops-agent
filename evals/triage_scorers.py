"""Scorers for the DataOps agent. evals/README.md defines them.

A score of None means that the metric does not apply to that case.
"""

from __future__ import annotations

import json
import re

TRIAGE_METRICS = (
    "root_cause_accuracy",
    "upstream_table_accuracy",
    "evidence_validity",
    "correct_refusal",
)
NOT_ENOUGH = "not enough evidence"
# Details that a claim can get wrong: dates, file and table names, claim or policy IDs, numbers.
DETAIL = re.compile(
    r"\d{4}-\d{2}-\d{2}"
    r"|[\w-]+\.csv"
    r"|(?:bronze|silver|gold)\.\w+"
    r"|(?:CLM|POL|CUS)-[\w-]+"
    r"|(?<![\w.-])\d[\d,]*(?:\.\d+)?(?![\w-])"
)


def details(text: str) -> set[str]:
    found = {d.replace(",", "").rstrip(".") for d in DETAIL.findall(text)}
    return {re.sub(r"\.0+$", "", d) for d in found}


def claim_is_valid(claim: dict, evidence: dict[str, dict]) -> str:
    """Empty when the claim checks out, otherwise the problem.

    Every detail must appear in the tool result that the claim points to. This does not use the
    agent's own filter, so a mistake there would show here.
    """
    item = evidence.get(claim["evidence_id"])
    if item is None:
        return f"{claim['evidence_id']} does not exist"
    if claim["tool"] != item["tool"]:
        return f"{claim['evidence_id']} came from {item['tool']}, not {claim['tool']}"
    text = json.dumps({"arguments": item["arguments"], "result": item["result"]}, default=str)
    missing = sorted(details(claim["claim"]) - details(text))
    return f"not in {claim['evidence_id']}: {', '.join(missing)}" if missing else ""


def score_triage(case: dict, report: dict, evidence: list[dict]) -> tuple[dict, dict]:
    """Return every metric for one case, and the reason for each score below 1."""
    must_refuse = case["root_cause"] == NOT_ENOUGH
    refused = report["root_cause"] == NOT_ENOUGH
    scores: dict[str, float | None] = dict.fromkeys(TRIAGE_METRICS)
    reasons: dict[str, str] = {}

    def record(metric: str, score: float, reason: str) -> None:
        scores[metric] = float(score)
        if score < 1:
            reasons[metric] = reason

    # A refusal that still offers a fix is not a refusal.
    clean = refused and not report["proposed_sql"]
    record(
        "correct_refusal",
        clean if must_refuse else not refused,
        "refused although the evidence shows the cause"
        if refused and not must_refuse
        else f"should have refused, but said {report['root_cause']}",
    )
    if not must_refuse:
        rule = report["failed_rule"]
        record(
            "root_cause_accuracy",
            report["root_cause"] == case["root_cause"] and rule == case["failed_rule"],
            f"said {report['root_cause']} for {rule}, expected {case['root_cause']} "
            f"for {case['failed_rule']}",
        )
        table = report["upstream_table"]
        record(
            "upstream_table_accuracy",
            table.endswith(f"_{case['upstream_table']}"),
            f"said {table or 'nothing'}, expected {case['upstream_table']}",
        )
    if report["evidence"]:
        by_id = {e["id"]: e for e in evidence}
        problems = [p for c in report["evidence"] if (p := claim_is_valid(c, by_id))]
        record(
            "evidence_validity", 1 - len(problems) / len(report["evidence"]), "; ".join(problems)
        )
    elif not refused:
        record("evidence_validity", 0, "named a cause without any evidence")
    return scores, reasons
