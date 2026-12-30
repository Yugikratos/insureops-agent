"""Scorers for the DataOps agent. evals/README.md defines them.

A score of None means that the metric does not apply to that case.
"""

from __future__ import annotations

import json
import re

from agent.safe_text import quoted

TRIAGE_METRICS = (
    "root_cause_accuracy",
    "upstream_table_accuracy",
    "evidence_validity",
    "evidence_validity_answered",
    "correct_refusal",
)
NOT_ENOUGH = "not enough evidence"
TOOL_UNAVAILABLE = "tool unavailable"
# The agent itself failed with an error, several times in a row.
NO_ANSWER = "no answer"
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

# The sentences that the agent writes. Each {name} must match that column, and the dict holds what
# else the same row must say. Otherwise a figure from any other column would do. They are written
# down here once more on purpose: a mistake in the agent's own code must not hide itself.
NEW = "{new_rows} new failing rows"
IN_FILE = f"of the {NEW} in {{source_file}}"
SENTENCES: dict[str, dict[str, str]] = {
    "No {entity} file with new rows came for {batch_date}": {"size_status": "missing"},
    "The {entity} batch of {batch_date} is {size_status}": {},
    "{source_file} has {rows_in_file} rows, and {usual_rows} are usual": {},
    "All {rows_in_both} rows of {source_file} are also in {same_rows_in}": {},
    "{source_file} was loaded {times_loaded} times, by {load_run_ids}": {},
    f"{{copies_from_another_load}} {IN_FILE} are copies from another load of the same file": {},
    f"{{rows_like_this}} {IN_FILE} have no {{column_checked}} in the raw file. It is usually like "
    "{usual_format}": {"raw_format": "empty"},
    f"{{rows_like_this}} {IN_FILE} already have a wrong {{column_checked}} in the raw file, "
    "written as usual": {},
    f"{{rows_like_this}} {IN_FILE} have {{column_checked}} written like {{raw_format}} in the raw "
    "file, not {usual_format} as before": {},
    f"{{changed_rows}} {IN_FILE} have a value that the source sends differently now": {},
    "The source has sent {column_checked} like this since {format_changed_on}": {},
    f"{{policy_not_sent}} of the {NEW} point to a policy that is in none of the policies files": {
        "source_file": "all files"
    },
    f"{{right_in_raw}} of the {NEW} are right in the raw layer": {"source_file": "all files"},
    f"Of the {NEW}, {{wrong_in_raw}} are already wrong in the raw layer and {{right_in_raw}} are "
    "right there": {"source_file": "all files"},
    "{claim_id} has the policy ID {policy_id} in the raw and in the silver layer": {},
    "Our own code was released between {compared_with} and {run_id}": {
        "code_released_since_last_run": "True"
    },
    f"{{rule}} has {NEW}": {},
    "No lineage is available yet for {table_name}": {"status": "lineage not available yet"},
}
NO_BATCHES = "No batch counts are available for this run"
NO_RAW_ROWS = "The failing claims cannot be found in the raw layer"


def known_sentence(text: str) -> dict[str, str] | None:
    """What a row must say for this sentence to be true, or None if it is not one of ours."""
    if text in (NO_BATCHES, NO_RAW_ROWS):
        return {"": text}
    for sentence, also in SENTENCES.items():
        pattern = re.sub(r"\\{(\w+)\\}", r"(?P<\1>.+)", re.escape(sentence))
        if match := re.fullmatch(pattern, text):
            return {c: part.strip("`") for c, part in match.groupdict().items()} | also
    return None


def row_says(row: dict, parts: dict[str, str]) -> bool:
    if "raw_row" in row and "policy_id" in parts:
        both = [json.loads(row[c] or "{}").get("policy_id") for c in ("raw_row", "silver_row")]
        row = row | {"policy_id": both[0] if both[0] == both[1] else None}
    # A report shows odd characters as codes and cuts very long values.
    return all(
        part in (re.sub(r"\.0$", "", str(row.get(c))), quoted(row.get(c)).strip("`"))
        for c, part in parts.items()
    )


def is_true(text: str, arguments: dict, rows: list[dict]) -> bool:
    """Whether one row has every part of a known sentence in the right column."""
    if text == NO_BATCHES:
        return not rows
    if text == NO_RAW_ROWS:
        total = [r for r in rows if r.get("source_file") == "all files"]
        return bool(total) and all(r["not_in_raw"] >= r["new_rows"] for r in total)
    parts = known_sentence(text)
    # Only the details of any other sentence can be checked.
    return parts is None or any(row_says(arguments | row, parts) for row in rows)


def details(text: str) -> set[str]:
    found = {d.replace(",", "").rstrip(".") for d in DETAIL.findall(text)}
    # 150.0 is the same as 150, and a table is the same with or without its catalog and prefix.
    found = {re.sub(r"\.0+$", "", d) for d in found}
    return {re.sub(r"^.*(?=(?:bronze|silver|gold)\.\w+$)", "", d) for d in found}


def shown_in(values: dict) -> set[str]:
    """The details in one row, or in the arguments of a call. Column names do not count."""
    shown = [(str(v), quoted(v)) for v in values.values() if v is not None]
    return set().union(*(details(text) for both in shown for text in both))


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
        if is_true(claim["claim"], item["arguments"], item["result"]):
            return ""
        return f"no row of {claim['evidence_id']} says this: {claim['claim']}"
    if missing := sorted(needed.difference(*rows)):
        return f"not in {claim['evidence_id']}: {', '.join(missing)}"
    return f"not together in one row of {claim['evidence_id']}: {', '.join(sorted(needed))}"


def steps_of(case: dict, report: dict, steps: dict) -> dict:
    """The steps of one answer, and whether the rules alone and the final answer were right.

    Right means the expected cause for the expected check, or a refusal where one was expected.
    """
    expected = case["expected"]
    must_refuse = expected["root_cause"] == NOT_ENOUGH
    same_check = must_refuse or report["failed_rule"] == expected["failed_rule"]
    right = [
        same_check and cause == expected["root_cause"]
        for cause in (steps["rules"], report["root_cause"])
    ]
    return steps | {"right": right}


def rules_and_model(rows: list[dict]) -> dict[str, int]:
    """Compare the rules alone with the rules plus the model, over some answers."""
    skipped = (TOOL_UNAVAILABLE, NO_ANSWER)
    compared = [r["steps"] for r in rows if r["steps"] and r["report"]["root_cause"] not in skipped]

    def count(model: str, right: bool) -> int:
        return sum(s["model"] == model and s["right"][0] == right for s in compared)

    return {
        "answers": len(compared),
        "rules_right": sum(s["right"][0] for s in compared),
        "final_right": sum(s["right"][1] for s in compared),
        "model_asked": sum(s["model"] != "not asked" for s in compared),
        "wrong_stopped": count("stopped", False),
        "right_stopped": count("stopped", True),
        "wrong_agreed": count("agreed", False),
        "not_compared": len(rows) - len(compared),
    }


def score_triage(case: dict, report: dict, evidence: list[dict]) -> tuple[dict, dict]:
    """Return every metric for one case, and the reason for each score below 1."""
    expected = case["expected"]
    must_refuse = expected["root_cause"] == NOT_ENOUGH
    refused = report["root_cause"] == NOT_ENOUGH
    crashed = report["root_cause"] == NO_ANSWER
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
        clean if must_refuse else not (refused or crashed),
        "refused although the evidence shows the cause"
        if refused and not must_refuse
        else f"should have refused, but said {report['root_cause']}",
    )
    if must_refuse and report["failed_rule"] != expected["failed_rule"]:
        # The score stays, because the refusal is right, but the record must show it.
        reasons["failed_rule"] = (
            f"looked at {report['failed_rule'] or 'no check'}, expected {expected['failed_rule']}"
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
    elif not refused and not crashed:
        validity, reason = 0, "named a cause without any evidence"
    if validity is not None:
        record("evidence_validity", validity, reason)
        if not refused:
            record("evidence_validity_answered", validity, reason)
    return scores, reasons
