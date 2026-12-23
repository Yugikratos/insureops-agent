from pathlib import Path

import pytest

from agent.agents.policy import Citation, PolicyAnswer, RetrievalSignal
from chunking import chunk_folder
from grounded_numbers import calculations, has_figures, ungrounded_figures
from judge_agreement import compare, load_calibration, load_chunks
from run_evals import load_cases, with_retry
from scorers import (
    CheckedClaim,
    Claim,
    PremiseVerdict,
    acceptable_sections,
    check_quotes,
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
    claims = [
        CheckedClaim(
            claim=f"c{n}",
            reason="r",
            quote="q" if s else "",
            quote_found=s,
            figures_missing=[],
            supported=s,
        )
        for n, s in enumerate(supported)
    ]
    return lambda question, text, chunks: claims


def no_judge(*args):
    raise AssertionError("the judge must not be called for a refusal")


CHUNKS = [chunk("A"), chunk("B"), chunk("C")]


def test_golden_set_is_valid():
    known = {(c.doc_title, c.section_path) for c in chunk_folder(DOCS)}
    cases = load_cases("rag")
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert c["status"] in {"DRAFT", "OWNER"} and c["type"] in TYPES, c["id"]
        assert expected_sections(c) | acceptable_sections(c) <= known, c["id"]
        assert not expected_sections(c) & acceptable_sections(c), c["id"]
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


def test_acceptable_citations_count_as_correct_for_precision_only():
    allowed = case("A") | {"acceptable_citations": [{"doc": "Doc", "section": "B"}]}
    scores, _ = score_case(allowed, answer("A", "B"), CHUNKS, judge(True))
    assert (scores["citation_precision"], scores["citation_recall"]) == (1.0, 1.0)

    scores, reasons = score_case(allowed, answer("B", "C"), CHUNKS, judge(True))
    assert (scores["citation_precision"], scores["citation_recall"]) == (0.5, 0.0)
    assert "Doc / B" not in reasons["citation_precision"]


@pytest.mark.parametrize(
    ("quote", "supported"),
    [
        ("Pay up to 500.", True),
        ("  up to 500 ", True),
        ("Pay up to $500.", False),
        ("pay up to 500.", False),
        ("Pay ... 500.", False),
        ("", False),
        ("  ", False),
    ],
)
def test_a_claim_needs_an_exact_quote_from_one_chunk(quote, supported):
    chunks = [chunk("A", "Nothing here."), chunk("B", "Pay up to 500. Wait 3 days.")]
    (checked,) = check_quotes([Claim(claim="c", reason="r", quote=quote)], chunks)
    assert checked.supported == supported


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
    assert ungrounded_figures(text, [SOURCE]) == []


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
    assert ungrounded_figures(text, [SOURCE]) == missing


CITED = ["The limit is 350,000. Contents are covered up to 50% of it, less 1,000.", "Pay 10,000."]


@pytest.mark.parametrize(
    "text",
    [
        "Contents: 50% of 350,000 is 175,000.",
        "350,000 limit minus the 1,000 is 349,000.",
        "350,000 \u2212 1,000 = 349,000.",
        "350,000 / 50 = 7,000.",
        "The limit is 350,000 - 1,000 - 50.",
        "You said 8,200.",
    ],
)
def test_question_numbers_and_shown_arithmetic_from_one_chunk_pass(text):
    assert ungrounded_figures(text, CITED, "The loss is 8,200.") == []


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("The most for contents is 175,000.", ["number 175000"]),
        ("50% of the 350,000 limit is 175,001.", ["number 175001"]),
        ("350,000 + 10,000 = 360,000.", ["number 360000"]),
        ("8,300 - 1,000 = 7,300.", ["number 7300", "number 8300"]),
        ("10,000 - 1,000 = 9,000.", ["number 9000"]),
        ("50% of $350,000 is $175,000.", ["currency USD"]),
        ("Within 50 weeks.", ["unit week"]),
    ],
)
def test_other_arithmetic_is_not_accepted(text, missing):
    assert ungrounded_figures(text, CITED, "It was $8,200, 45 weeks ago.") == missing


def test_calculation_operands_from_the_question_are_tagged():
    question = "The loss is 8,200 and the deductible is 1,000."
    text = "8,200 - 1,000 = 7,200, then 50% of 350,000 is 175,000."
    assert ungrounded_figures(text, CITED, question) == []
    found = calculations(text, CITED, question)
    assert [c["result"] for c in found] == ["7200", "175000"]
    assert found[0]["operands"] == [
        {"value": "8,200", "source": "question"},
        {"value": "1,000", "source": "question"},
    ]
    assert {o["source"] for o in found[1]["operands"]} == {"cited chunk"}


def test_a_question_operand_must_be_written_as_in_the_question():
    text = "8200 - 1,000 = 7,200."
    assert ungrounded_figures(text, CITED, "It was 8,200.") == ["number 7200"]
    assert ungrounded_figures(text, CITED, "It was 8200.") == []


def test_score_case_records_calculations_for_the_trace():
    details = {}
    chunks = [chunk("A", "Its deductible is 1,000.")]
    result = answer("A", text="5,000 minus 1,000 = 4,000.")
    scores, _ = score_case(
        case("A") | {"question": "A 5,000 loss?"}, result, chunks, judge(True), details=details
    )
    assert scores["grounded_numbers"] == 1
    (calculation,) = details["grounded_numbers"]["calculations"]
    assert calculation["operands"][0] == {"value": "5,000", "source": "question"}


RULE = "Senior adjusters may approve up to 50,000."


@pytest.mark.parametrize(
    ("claim", "quote", "supported", "missing"),
    [
        (RULE, RULE, True, []),
        (RULE.replace("50,000", "$50,000"), RULE, False, ["currency USD"]),
        (RULE.replace("50,000", "60,000"), RULE, False, ["number 60000"]),
        (RULE, "Not in any chunk.", False, []),
    ],
)
def test_a_claim_needs_its_figures_in_its_quote(claim, quote, supported, missing):
    chunks = [chunk("A", "**1.2** Senior adjusters may approve up to 50,000.")]
    (checked,) = check_quotes([Claim(claim=claim, reason="r", quote=quote)], chunks)
    assert (checked.supported, checked.figures_missing) == (supported, missing)


def test_calibration_set_is_complete():
    items = load_calibration()
    assert len(items) == 10 == len({i["id"] for i in items})
    known = load_chunks()
    for item in items:
        assert item["question"] and item["answer"] and set(item["chunk_ids"]) <= set(known)
        assert "human_label" in item


def test_agreement_uses_only_labelled_answers():
    items = load_calibration()[:3]
    for item, label in zip(items, ("pass", "fail", None), strict=True):
        item["human_label"] = label
    results = compare(items, judge(True, False))
    assert [r["judge_label"] for r in results] == ["fail", "fail"]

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


def test_claim_figures_follow_the_grounded_numbers_rule():
    quote = "Payment equals the loss less the 1,000 deductible."
    chunks = [chunk("A", quote)]

    def check(claim):
        claims = [Claim(claim=claim, reason="r", quote=quote)]
        (checked,) = check_quotes(claims, chunks, "The loss is 18,000.")
        return checked.supported, checked.figures_missing

    assert check("18,000 - 1,000 = 17,000 is paid.") == (True, [])
    assert check("The loss is 18,000 and the deductible 1,000.") == (True, [])
    assert check("We pay 17,000.") == (False, ["number 17000"])
    assert check("18,000 - 1,000 = 17,000 dollars is paid.") == (False, ["currency USD"])
