"""Scorers for the Analyst agent and the supervisor's routing. evals/README.md defines them.

A score of None means that the metric does not apply to that question.
"""

from __future__ import annotations

from itertools import permutations

SQL_METRICS = ("sql_result_match", "definition_used", "refusal_accuracy")
# Allows a figure rounded to two decimals, and no more: a loss ratio is below 1.
TOLERANCE = 0.005 + 1e-9


def _normal(value):
    """Numbers as floats, dates without a time, and text without case."""
    if value is None or isinstance(value, (int, float)):
        return value if value is None else float(value)
    text = str(value).strip().casefold()
    return text[:10] if len(text) > 10 and text[4] == text[7] == "-" and text[10] in "t " else text


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= TOLERANCE
    return a == b


def _rows_match(actual: list[tuple], expected: list[tuple], ordered: bool) -> bool:
    def equal(left, right):
        return all(_same(a, b) for a, b in zip(left, right, strict=True))

    if ordered:
        return all(equal(a, e) for a, e in zip(actual, expected, strict=True))
    left = list(actual)
    for row in expected:
        found = next((i for i, a in enumerate(left) if equal(a, row)), None)
        if found is None:
            return False
        left.pop(found)
    return True


def results_match(actual: list[list], expected: list[list], ordered: bool = False) -> bool:
    """Whether the actual rows contain the expected result.

    Column names, column order and extra columns are ignored. Row order counts only when
    ``ordered`` is true. Numbers may differ by 0.005, which allows for rounding.
    """
    if len(actual) != len(expected):
        return False
    if not expected:
        return True
    actual = [tuple(_normal(v) for v in row) for row in actual]
    expected = [tuple(_normal(v) for v in row) for row in expected]
    return any(
        _rows_match([tuple(row[i] for i in columns) for row in actual], expected, ordered)
        for columns in permutations(range(len(actual[0])), len(expected[0]))
    )


def score_sql(case: dict, reply: dict, expected: list[list] | None) -> tuple[dict, dict]:
    """Return every metric for one question, and the reason for each score below 1."""
    must_refuse = case["type"] == "refuse"
    scores: dict[str, float | None] = dict.fromkeys(SQL_METRICS)
    reasons: dict[str, str] = {}

    def record(metric: str, passed: bool, reason: str) -> None:
        scores[metric] = float(passed)
        if not passed:
            reasons[metric] = reason

    record(
        "refusal_accuracy",
        reply["refused"] == must_refuse,
        "refused an answerable question" if reply["refused"] else "answered instead of refusing",
    )
    if must_refuse:
        return scores, reasons
    rows = [list(row.values()) for row in reply["rows_used"]]
    record(
        "sql_result_match",
        not reply["refused"] and results_match(rows, expected, case.get("ordered", False)),
        "refused" if reply["refused"] else f"got {rows[:5]}, expected {expected[:5]}",
    )
    if reply["refused"]:
        return scores, reasons
    missing = set(case["definitions"]) - set(reply["definitions_used"])
    record("definition_used", not missing, f"not used: {', '.join(sorted(missing))}")
    return scores, reasons


def routing_accuracy(expected: list[str], chosen: list[str]) -> float:
    """1 if route() chose exactly the expected agents, in any order."""
    return float(set(expected) == set(chosen))
