"""Scoring for the Policy agent. These definitions are DRAFT until the owner reviews them.

- Retrieval hit rate: share of answerable questions where every expected section was retrieved.
- Citation correctness: share of answerable questions where every expected section was cited.
  A wrongly refused question scores 0. Extra citations are listed per case, not penalised.
- Refusal accuracy: share of all questions where the agent refused exactly when it should.
"""

from __future__ import annotations

Section = tuple[str, str]


def expected_sections(case: dict) -> set[Section]:
    return {(e["doc"], e["section"]) for e in case["expected"]}


def score_case(case: dict, retrieved: list[Section], cited: list[Section], refused: bool) -> dict:
    expected = expected_sections(case)
    answerable = bool(expected)
    return {
        "retrieval_hit": expected <= set(retrieved) if answerable else None,
        "citation_correct": expected <= set(cited) if answerable else None,
        "refusal_correct": refused != answerable,
        "extra_citations": [" / ".join(s) for s in cited if s not in expected],
    }


def summarise(scores: list[dict]) -> dict[str, float]:
    """Average each metric over the cases it applies to."""
    names = {
        "retrieval_hit_rate": "retrieval_hit",
        "citation_correctness": "citation_correct",
        "refusal_accuracy": "refusal_correct",
    }
    metrics = {}
    for metric, key in names.items():
        values = [s[key] for s in scores if s[key] is not None]
        if values:
            metrics[metric] = sum(values) / len(values)
    return metrics
