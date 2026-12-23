"""Scorers for the Policy agent. The owner chose the metrics; evals/README.md defines them.

A score of None means that the metric does not apply to that question.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from agent.agents.policy import PolicyAnswer
from grounded_numbers import calculations, has_figures, ungrounded_figures
from tools.search_policies import PolicyChunk

# Not the agent's model, so that the judge does not share its blind spots.
JUDGE_MODEL = "databricks-llama-4-maverick"
JUDGES = Path(__file__).parent / "judges"
JUDGED_METRICS = ("faithfulness", "premise_correction")
METRICS = (
    "retrieval_hit_at_5",
    "citation_precision",
    "citation_recall",
    "faithfulness",
    "grounded_numbers",
    "refusal_accuracy",
    "partial_answer_accuracy",
    "premise_correction",
    "missing_info_flagged",
)

Section = tuple[str, str]


class Claim(BaseModel):
    claim: str = Field(description="One atomic claim from the answer")
    reason: str = Field(description="Why the quote proves the claim, or which detail is missing")
    quote: str = Field(description="Exact text from one extract, or empty if nothing proves it")


class Claims(BaseModel):
    claims: list[Claim] = Field(description="Every atomic claim in the answer")


class CheckedClaim(Claim):
    quote_found: bool
    figures_missing: list[str]
    supported: bool


class PremiseVerdict(BaseModel):
    reason: str
    corrected: bool


def expected_sections(case: dict) -> set[Section]:
    return {(e["doc"], e["section"]) for e in case["expected"]}


def acceptable_sections(case: dict) -> set[Section]:
    """Sections that are fine to cite but not needed for the answer."""
    return {(e["doc"], e["section"]) for e in case.get("acceptable_citations", [])}


def missed_sections(case: dict, chunks: list[PolicyChunk]) -> set[Section]:
    """Sections the question needs that were not retrieved."""
    return expected_sections(case) - {(c.doc, c.section) for c in chunks}


def names(sections: set[Section]) -> str:
    return "; ".join(" / ".join(s) for s in sorted(sections))


def describe(claim: CheckedClaim) -> str:
    if claim.figures_missing:
        problem = f"quote lacks {', '.join(claim.figures_missing)}"
    elif claim.quote.strip():
        problem = f"quote not found: {claim.quote!r}"
    else:
        problem = "no quote"
    return f"{claim.claim} ({problem}. {claim.reason})"


def fill_prompt(judge: str, **values: str) -> str:
    """Fill a judge prompt in one pass, so placeholder-like text in a value is left alone."""
    template = (JUDGES / f"{judge}.md").read_text(encoding="utf-8")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], template)


def _ask_judge(schema: type[BaseModel], prompt: str):
    from agent.llm import get_chat_model
    from agent.settings import LLMSettings

    model = get_chat_model(LLMSettings("databricks", JUDGE_MODEL))
    judge = model.with_structured_output(schema, method="json_schema")
    return judge.with_retry(stop_after_attempt=3).invoke(prompt)


def figures_not_in_quote(claim: str, quote: str, question: str = "") -> list[str]:
    """Numbers and currencies in the claim that its quote does not account for.

    The rule is the one grounded_numbers uses, with the quote as the only cited text: a number
    may also come from the question, or from a calculation the claim shows. A currency must be
    in the quote.
    """
    return [
        f for f in ungrounded_figures(claim, [quote], question) if f.startswith(("number", "curr"))
    ]


def check_quotes(
    claims: list[Claim], chunks: list[PolicyChunk], question: str = ""
) -> list[CheckedClaim]:
    """Mark a claim as supported only if code confirms the judge's quote.

    The quote must be an exact part of a retrieved chunk, and the claim's numbers and currencies
    must be accounted for (see figures_not_in_quote). This catches "$50,000" proved by "50,000".
    """
    checked = []
    for claim in claims:
        quote = claim.quote.strip()
        found = bool(quote) and any(quote in c.content for c in chunks)
        missing = figures_not_in_quote(claim.claim, quote, question) if found else []
        checked.append(
            CheckedClaim(
                **claim.model_dump(),
                quote_found=found,
                figures_missing=missing,
                supported=found and not missing,
            )
        )
    return checked


def judge_faithfulness(question: str, answer: str, chunks: list[PolicyChunk]) -> list[CheckedClaim]:
    """Ask the judge to split the answer into claims and quote support, then check the quotes."""
    sources = "\n\n".join(f'<extract id="{c.chunk_id}">\n{c.content}\n</extract>' for c in chunks)
    prompt = fill_prompt("faithfulness", sources=sources, question=question, answer=answer)
    claims = _ask_judge(Claims, prompt).claims
    if not claims:
        raise ValueError(f"The judge found no claims in: {answer}")
    return check_quotes(claims, chunks, question)


def judge_premise(question: str, answer: str, correction: str) -> PremiseVerdict:
    """Ask the judge whether the answer corrects the false assumption in the question."""
    prompt = fill_prompt(
        "premise_correction", question=question, answer=answer, correction=correction
    )
    return _ask_judge(PremiseVerdict, prompt)


def score_case(
    case: dict,
    result: PolicyAnswer,
    chunks: list[PolicyChunk],
    judge=judge_faithfulness,
    premise_judge=judge_premise,
    details: dict | None = None,
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Return every metric for one question, and the reason for each score below 1.

    If ``details`` is given, it receives extra facts per metric for the trace.
    """
    question = case["question"]
    expected = expected_sections(case)
    cited = {(c.doc, c.section) for c in result.citations}
    scores: dict[str, float | None] = dict.fromkeys(METRICS)
    reasons: dict[str, str] = {}

    def record(metric: str, score: float, reason: str) -> None:
        scores[metric] = float(score)
        if score < 1:
            reasons[metric] = reason

    if expected:
        found = expected & cited
        missed = missed_sections(case, chunks)
        record("retrieval_hit_at_5", not missed, f"not retrieved: {names(missed)}")
        record(
            "citation_recall", len(found) / len(expected), f"not cited: {names(expected - cited)}"
        )
        if cited:
            extra = cited - expected - acceptable_sections(case)
            record(
                "citation_precision",
                1 - len(extra) / len(cited),
                f"cited, not expected or acceptable: {names(extra)}",
            )
        record(
            "missing_info_flagged",
            not missed or bool(result.missing_info),
            "a needed section was not retrieved, and the agent "
            + ("refused" if result.refused else "answered without missing_info"),
        )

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
    if case["type"] == "false_premise":
        if result.refused:
            record("premise_correction", 0, "refused")
        else:
            verdict = premise_judge(question, result.answer, case["correction"])
            record("premise_correction", verdict.corrected, verdict.reason)

    if not result.refused:
        claims = judge(question, result.answer, chunks)
        unsupported = [c for c in claims if not c.supported]
        record(
            "faithfulness",
            1 - len(unsupported) / len(claims),
            " | ".join(describe(c) for c in unsupported),
        )
        if has_figures(result.answer):
            cited_ids = {c.chunk_id for c in result.citations}
            texts = [c.content for c in chunks if c.chunk_id in cited_ids]
            wrong = ungrounded_figures(result.answer, texts, question)
            if details is not None:
                details["grounded_numbers"] = {
                    "calculations": calculations(result.answer, texts, question)
                }
            record("grounded_numbers", not wrong, f"not grounded: {', '.join(wrong)}")
    return scores, reasons


def summarise(scores: list[dict[str, float | None]]) -> dict[str, dict[str, float]]:
    """Average each metric over the questions it applies to, with the number of questions."""
    summary = {}
    for metric in METRICS:
        values = [s[metric] for s in scores if s[metric] is not None]
        if values:
            summary[metric] = {"mean": sum(values) / len(values), "n": len(values)}
    return summary
