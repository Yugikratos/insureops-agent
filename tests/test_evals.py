from pathlib import Path

import pytest

from agent.agents.policy import Citation, PolicyAnswer, RetrievalSignal
from chunking import chunk_folder
from grounded_numbers import has_figures, ungrounded_figures
from judge_agreement import compare, load_calibration, load_chunks
from run_evals import load_cases, with_retry
from scorers import (
    ClaimVerdict,
    PremiseVerdict,
    Verdict,
    expected_sections,
    fill_prompt,
    score_case,
    summarise,
)
from tools.search_policies import PolicyChunk

DOCS = Path(__file__).parents[1] / "docs" / "policies"
TYPES = {"single", "multi", "numeric", "false_premise", "partial", "unanswerable"}


def chunk(name: str, content: str = "Text") -> PolicyChunk:
    return PolicyChunk(chunk_id=name, doc="Doc", section=name, content=content, score=1)


def case(*expected: str, type: str = "single") -> dict:
    sections = [{"doc": "Doc", "section": s} for s in expected]
    return {
        "id": "t",
        "type": type,
        "question": "Q?",
        "expected": sections,
        "correction": "C",
    }


def answer(*cited: str, text: str = "Yes.", missing: tuple = ()) -> PolicyAnswer:
    return PolicyAnswer(
        answer=text,
        citations=[Citation(doc="Doc", section=s, chunk_id=s) for s in cited],
        missing_info=list(missing),
        refused=not cited,
        retrieval_signal=RetrievalSignal(supporting_chunks=len(cited)),
    )


def judge(*supported: bool):
    claims = [ClaimVerdict(claim=f"c{n}", reason="r", supported=s) for n, s in enumerate(supported)]
    return lambda question, text, chunks: Verdict(claims=claims)


def no_judge(*args):
    raise AssertionError("the judge must not be called for a refusal")


CHUNKS = [chunk("A"), chunk("B"), chunk("C")]


def test_golden_set_is_valid():
    known = {(c.doc_title, c.section_path) for c in chunk_folder(DOCS)}
    cases = load_cases("rag")
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert c["status"] in {"DRAFT", "OWNER"} and c["type"] in TYPES, c["id"]
        assert expected_sections(c) <= known, c["id"]
        assert bool(c["expected"]) == (c["type"] != "unanswerable"), c["id"]
        assert bool(c.get("correction")) == (c["type"] == "false_premise"), c["id"]
        if c["type"] == "multi":
            assert len({e["doc"] for e in c["expected"]}) > 1, c["id"]


def test_perfect_answer_scores_one_everywhere():
    scores, reasons = score_case(case("A", "B"), answer("A", "B"), CHUNKS, judge(True, True))
    assert reasons == {}
    not_applicable = {"grounded_numbers", "partial_answer_accuracy", "premise_correction"}
    assert {k for k, v in scores.items() if v is None} == not_applicable
    assert {v for v in scores.values() if v is not None} == {1.0}


def test_citation_precision_and_recall_are_separate():
    scores, reasons = score_case(case("A", "B"), answer("A", "C"), CHUNKS, judge(True))
    assert (scores["citation_precision"], scores["citation_recall"]) == (0.5, 0.5)
    assert "Doc / C" in reasons["citation_precision"] and "Doc / B" in reasons["citation_recall"]

    extra, _ = score_case(case("A"), answer("A", "B"), CHUNKS, judge(True))
    assert (extra["citation_precision"], extra["citation_recall"]) == (0.5, 1.0)


def test_retrieval_needs_every_expected_section():
    scores, reasons = score_case(case("A", "Z"), answer("A"), CHUNKS, judge(True))
    assert scores["retrieval_hit_at_5"] == 0
    assert "Doc / Z" in reasons["retrieval_hit_at_5"]


def test_faithfulness_is_the_share_of_supported_claims():
    scores, reasons = score_case(case("A"), answer("A"), CHUNKS, judge(True, False, True, True))
    assert scores["faithfulness"] == 0.75
    assert "c1" in reasons["faithfulness"]


def test_wrong_refusal():
    scores, _ = score_case(case("A"), answer(), CHUNKS, no_judge)
    assert scores["refusal_accuracy"] == 0 and scores["citation_recall"] == 0
    assert scores["citation_precision"] is None and scores["faithfulness"] is None


def test_correct_refusal_counts_only_towards_refusal_accuracy():
    scores, _ = score_case(case(type="unanswerable"), answer(), CHUNKS, no_judge)
    assert {k: v for k, v in scores.items() if v is not None} == {"refusal_accuracy": 1.0}


@pytest.mark.parametrize(
    ("result", "expected"),
    [(answer("A", missing=("x",)), 1), (answer("A"), 0), (answer(), 0)],
)
def test_partial_answer_needs_an_answer_and_missing_info(result, expected):
    scores, _ = score_case(case("A", type="partial"), result, CHUNKS, judge(True))
    assert scores["partial_answer_accuracy"] == expected


def test_grounded_numbers_reads_only_the_cited_chunks():
    chunks = [chunk("A", "Pay 500."), chunk("B", "Pay 900.")]
    good, _ = score_case(case("A"), answer("A", text="It is 500."), chunks, judge(True))
    bad, reasons = score_case(case("A"), answer("A", text="It is 900."), chunks, judge(True))
    assert (good["grounded_numbers"], bad["grounded_numbers"]) == (1, 0)
    assert "number 900" in reasons["grounded_numbers"]


@pytest.mark.parametrize("corrected", [True, False])
def test_premise_correction_applies_only_to_false_premise_questions(corrected):
    def premise_judge(question, text, correction):
        assert correction == "C"
        return PremiseVerdict(corrected=corrected, reason="why")

    args = (answer("A"), CHUNKS, judge(True), premise_judge)
    scores, _ = score_case(case("A", type="false_premise"), *args)
    assert scores["premise_correction"] == corrected
    assert score_case(case("A"), *args)[0]["premise_correction"] is None


def test_refusing_a_false_premise_question_is_not_a_correction():
    scores, _ = score_case(case("A", type="false_premise"), answer(), CHUNKS, no_judge, no_judge)
    assert scores["premise_correction"] == 0


@pytest.mark.parametrize(
    ("needed", "result", "expected"),
    [
        (("A",), answer("A"), 1),
        (("A", "Z"), answer("A", missing=("z",)), 1),
        (("A", "Z"), answer("A"), 0),
        (("Z",), answer(), 0),
    ],
)
def test_missing_info_must_be_flagged_when_a_needed_section_was_missed(needed, result, expected):
    scores, _ = score_case(case(*needed), result, CHUNKS, judge(True))
    assert scores["missing_info_flagged"] == expected


SOURCE = (
    "Claims Authority Limits (QM-CL-03) > 3. Payment\n\n**3.1** Approve up to 50,000 within "
    "15 business days. A waiting period of 72 hours applies, and 80% after two years."
)


@pytest.mark.parametrize(
    "text",
    [
        "Up to 50000.",
        "A 72\u2011hour wait.",
        "Within 15 business days.",
        "80 percent after 2 years.",
        "See QM-CL-03 section 3.1.",
        "QM\u2011CL\u201103 3.1 applies.",
        "No one is covered.",
    ],
)
def test_grounded_figures_pass(text):
    assert ungrounded_figures(text, SOURCE) == []


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("Up to $50,000.", ["currency USD"]),
        ("Up to 50,000 dollars.", ["currency USD"]),
        ("Up to 60,000.", ["number 60000"]),
        ("Within 15 days.", ["unit day"]),
        ("After 72 weeks.", ["unit week"]),
        ("Within 3 hours.", ["number 3"]),
        ("See section 9.9.", ["reference 9.9"]),
    ],
)
def test_ungrounded_figures_are_listed(text, missing):
    assert ungrounded_figures(text, SOURCE) == missing


QUESTION = "The loss is 8,200 with a 500 deductible, reported after 45 weeks."


@pytest.mark.parametrize(
    "text",
    ["The loss is 8,200.", "Pay 8,200 - 500 = 7,700.", "Half of it: 4,100.", "80% is 6,560."],
)
def test_numbers_from_the_question_and_one_step_arithmetic_pass(text):
    assert ungrounded_figures(text, SOURCE, QUESTION) == []


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("Pay 7,701.", ["number 7701"]),
        ("Pay $7,700.", ["currency USD"]),
        ("After 45 weeks.", ["unit week"]),
    ],
)
def test_arithmetic_and_the_question_do_not_excuse_other_figures(text, missing):
    assert ungrounded_figures(text, SOURCE, QUESTION + " It was $8,200.") == missing


def test_calibration_set_is_complete():
    items = load_calibration()
    assert len(items) == 10 == len({i["id"] for i in items})
    known = load_chunks()
    for item in items:
        assert item["question"] and item["answer"] and set(item["chunk_ids"]) <= set(known)
        assert "human_label" in item


def test_agreement_uses_only_labelled_answers():
    items = load_calibration()[:3]
    for item, label in zip(items, ("faithful", "unfaithful", None), strict=True):
        item["human_label"] = label
    results = compare(items, judge(True, False))
    assert [r["judge_label"] for r in results] == ["unfaithful", "unfaithful"]

    items[0]["human_label"] = "yes"
    with pytest.raises(ValueError, match="human_label"):
        compare(items, judge(True))


def test_answer_without_figures():
    assert not has_figures("No, that is excluded.")
    assert has_figures("Within two days.")


def test_judge_prompt_leaves_placeholder_like_text_in_the_question():
    values = {"sources": "Source text", "question": "Why {{answer}}?", "answer": "Because."}
    prompt = fill_prompt("faithfulness", **values)
    assert "Source text" in prompt and "Why {{answer}}?" in prompt and "Because." in prompt
    assert "{{sources}}" not in prompt


def test_summary_averages_only_where_a_metric_applies():
    first, _ = score_case(case("A"), answer("A"), CHUNKS, judge(True))
    second, _ = score_case(case(type="unanswerable"), answer("A"), CHUNKS, judge(True))
    summary = summarise([first, second])
    assert summary["refusal_accuracy"] == {"mean": 0.5, "n": 2}
    assert summary["citation_recall"] == {"mean": 1.0, "n": 1}
    assert "partial_answer_accuracy" not in summary


@pytest.mark.parametrize(("failures", "succeeds"), [(0, True), (2, True), (3, False)])
def test_with_retry_gives_up_after_three_attempts(failures, succeeds):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) <= failures:
            raise ConnectionError("401")

    if succeeds:
        with_retry(flaky, wait_seconds=0)
        assert len(calls) == failures + 1
    else:
        with pytest.raises(ConnectionError):
            with_retry(flaky, wait_seconds=0)
        assert len(calls) == 3
