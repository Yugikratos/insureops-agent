"""Scorers for the Policy agent. The owner chose the metrics; evals/README.md defines them.

A score of None means that the metric does not apply to that question.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from agent.agents.policy import PolicyAnswer
from grounded_numbers import has_figures, ungrounded_figures
from tools.search_policies import PolicyChunk

JUDGE_MODEL = "databricks-gpt-oss-120b"
JUDGE_PROMPT = Path(__file__).parent / "judges" / "faithfulness.md"
METRICS = (
    "retrieval_hit_at_5",
    "citation_precision",
    "citation_recall",
    "faithfulness",
    "grounded_numbers",
    "refusal_accuracy",
    "partial_answer_accuracy",
)

Section = tuple[str, str]


class ClaimVerdict(BaseModel):
    claim: str
    reason: str
    supported: bool


class Verdict(BaseModel):
    claims: list[ClaimVerdict] = Field(description="Every factual claim in the answer")


def expected_sections(case: dict) -> set[Section]:
    return {(e["doc"], e["section"]) for e in case["expected"]}


def judge_prompt(question: str, answer: str, chunks: list[PolicyChunk]) -> str:
    sources = "\n\n".join(f'<extract id="{c.chunk_id}">\n{c.content}\n</extract>' for c in chunks)
    values = {"sources": sources, "question": question, "answer": answer}
    # One pass, so placeholder-like text inside a question or answer is left alone.
    template = JUDGE_PROMPT.read_text(encoding="utf-8")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], template)


def judge_faithfulness(question: str, answer: str, chunks: list[PolicyChunk]) -> Verdict:
    """Ask the judge model which claims in the answer the retrieved chunks support."""
    from agent.llm import get_chat_model
    from agent.settings import LLMSettings

    # Fixed, so that changing the agent's model does not also change the judge.
    model = get_chat_model(LLMSettings("databricks", JUDGE_MODEL))
    judge = model.with_structured_output(Verdict, method="json_schema")
    return judge.with_retry(stop_after_attempt=3).invoke(judge_prompt(question, answer, chunks))


def score_case(
    case: dict, result: PolicyAnswer, chunks: list[PolicyChunk], judge=judge_faithfulness
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Return every metric for one question, and the reason for each score below 1."""
    expected = expected_sections(case)
    cited = {(c.doc, c.section) for c in result.citations}
    retrieved = {(c.doc, c.section) for c in chunks}
    scores: dict[str, float | None] = dict.fromkeys(METRICS)
    reasons: dict[str, str] = {}

    def names(sections: set[Section]) -> str:
        return "; ".join(" / ".join(s) for s in sorted(sections))

    def record(metric: str, score: float, reason: str) -> None:
        scores[metric] = float(score)
        if score < 1:
            reasons[metric] = reason

    if expected:
        found = expected & cited
        missed = names(expected - retrieved)
        record("retrieval_hit_at_5", expected <= retrieved, f"not retrieved: {missed}")
        record(
            "citation_recall", len(found) / len(expected), f"not cited: {names(expected - cited)}"
        )
        if cited:
            extra = names(cited - expected)
            record("citation_precision", len(found) / len(cited), f"cited, not expected: {extra}")

    record(
        "refusal_accuracy",
        result.refused == (not expected),
        "refused an answerable question" if result.refused else "answered instead of refusing",
    )
    if case["type"] == "partial":
        record(
            "partial_answer_accuracy",
            not result.refused and bool(result.missing_info),
            "refused" if result.refused else "answered without listing missing_info",
        )

    if not result.refused:
        claims = judge(case["question"], result.answer, chunks).claims
        if not claims:
            raise ValueError(f"{case['id']}: the judge found no claims in the answer")
        unsupported = [c for c in claims if not c.supported]
        record(
            "faithfulness",
            1 - len(unsupported) / len(claims),
            " | ".join(f"{c.claim} ({c.reason})" for c in unsupported),
        )
        if has_figures(result.answer):
            cited_ids = {c.chunk_id for c in result.citations}
            text = "\n\n".join(c.content for c in chunks if c.chunk_id in cited_ids)
            missing = ungrounded_figures(result.answer, text)
            record("grounded_numbers", not missing, f"not in cited chunks: {', '.join(missing)}")
    return scores, reasons


def summarise(scores: list[dict[str, float | None]]) -> dict[str, dict[str, float]]:
    """Average each metric over the questions it applies to, with the number of questions."""
    summary = {}
    for metric in METRICS:
        values = [s[metric] for s in scores if s[metric] is not None]
        if values:
            summary[metric] = {"mean": sum(values) / len(values), "n": len(values)}
    return summary
