"""Scorers for the DataOps agent. evals/README.md defines them.

A score of None means that the metric does not apply to that case.
"""

from __future__ import annotations

import re

TRIAGE_METRICS = (
    "root_cause_accuracy",
    "upstream_table_accuracy",
    "evidence_validity",
    "evidence_validity_answered",
    "correct_refusal",
)
NOT_ENOUGH = "not enough evidence"
TOOL_UNAVAILABLE = "tool unavailable"
# Details that a claim can get wrong: files, dates, run IDs, tables, claim or policy IDs, names of
# columns and rules, numbers.
DETAIL = re.compile(
    r"[\w./=-]+\.csv"
    r"|[\w.]*(?:bronze|silver|gold)\.\w+"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\b(?:run|load)-[\w-]+"
    r"|(?:CLM|POL|CUS)-[\w-]+"
    r"|\b[a-z]+(?:_[a-z]+)+\b"
    r"|(?<![\w.-])\d[\d,]*(?:\.\d+)?(?![\w-])"
)


def details(text: str) -> set[str]:
    found = {d.replace(",", "").rstrip(".") for d in DETAIL.findall(text)}
    # 150.0 is the same as 150, and a table is the same with or without its catalog and prefix.
    found = {re.sub(r"\.0+$", "", d) for d in found}
    return {re.sub(r"^.*(?=(?:bronze|silver|gold)\.\w+$)", "", d) for d in found}


def shown_in(values: dict) -> set[str]:
    """The details in one row, or in the arguments of a call. Column names do not count."""
    return set().union(*(details(str(v)) for v in values.values() if v is not None))


def claim_is_valid(claim: dict, evidence: dict[str, dict]) -> str:
    """Empty when the claim checks out, otherwise the problem.

    One row of the tool result that the claim points to must show every detail in it, apart from
    what the tool was asked for. This does not use the agent's own code, so a mistake there would
    show here.
    """
    item = evidence.get(claim["evidence_id"])
    if item is None:
        return f"{claim['evidence_id']} does not exist"
    if claim["tool"] != item["tool"]:
        return f"{claim['evidence_id']} came from {item['tool']}, not {claim['tool']}"
    needed = details(claim["claim"]) - shown_in(item["arguments"])
    rows = [shown_in(row) for row in item["result"]]
    if any(needed <= row for row in [set(), *rows]):
        return ""
    if missing := sorted(needed.difference(*rows)):
        return f"not in {claim['evidence_id']}: {', '.join(missing)}"
    return f"not together in one row of {claim['evidence_id']}: {', '.join(sorted(needed))}"


def score_triage(case: dict, report: dict, evidence: list[dict]) -> tuple[dict, dict]:
    """Return every metric for one case, and the reason for each score below 1."""
    expected = case["expected"]
    must_refuse = expected["root_cause"] == NOT_ENOUGH
    refused = report["root_cause"] == NOT_ENOUGH
    scores: dict[str, float | None] = dict.fromkeys(TRIAGE_METRICS)
    reasons: dict[str, str] = {}
    if report["root_cause"] == TOOL_UNAVAILABLE:
        return scores, {TOOL_UNAVAILABLE: report.get("confidence_reason", "")}

    def record(metric: str, score: float, reason: str) -> None:
        scores[metric] = float(score)
        if score < 1:
            reasons[metric] = reason

    # A refusal that still offers a fix is not a refusal.
    clean = refused and not report["proposed_sql"] and not report["fix"]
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
            report["root_cause"] == expected["root_cause"] and rule == expected["failed_rule"],
            f"said {report['root_cause']} for {rule}, expected {expected['root_cause']} "
            f"for {expected['failed_rule']}",
        )
        table = report["upstream_table"]
        record(
            "upstream_table_accuracy",
            table.endswith(f"_{expected['upstream_table']}"),
            f"said {table or 'nothing'}, expected {expected['upstream_table']}",
        )
    validity, reason = None, ""
    if report["evidence"]:
        by_id = {e["id"]: e for e in evidence}
        problems = [p for c in report["evidence"] if (p := claim_is_valid(c, by_id))]
        validity, reason = 1 - len(problems) / len(report["evidence"]), "; ".join(problems)
    elif not refused:
        validity, reason = 0, "named a cause without any evidence"
    if validity is not None:
        record("evidence_validity", validity, reason)
        if not refused:
            record("evidence_validity_answered", validity, reason)
    return scores, reasons
