from pathlib import Path

import pytest

from chunking import chunk_folder
from rag_metrics import expected_sections, score_case, summarise
from run_evals import load_cases

A, B, C = ("Doc", "A"), ("Doc", "B"), ("Doc", "C")
ANSWERABLE = {"expected": [{"doc": "Doc", "section": "A"}, {"doc": "Doc", "section": "B"}]}
UNANSWERABLE = {"expected": []}


def test_expected_sections_exist_in_the_documents():
    chunks = chunk_folder(Path(__file__).parents[1] / "docs" / "policies")
    known = {(c.doc_title, c.section_path) for c in chunks}
    for case in load_cases("rag"):
        assert expected_sections(case) <= known, case["id"]


def test_every_expected_section_must_be_retrieved_and_cited():
    full = score_case(ANSWERABLE, [A, B, C], [A, B, C], refused=False)
    assert full["retrieval_hit"] and full["citation_correct"] and full["refusal_correct"]
    assert full["extra_citations"] == ["Doc / C"]

    partial = score_case(ANSWERABLE, [A, C], [A], refused=False)
    assert not partial["retrieval_hit"] and not partial["citation_correct"]


def test_wrong_refusal_counts_against_citations_and_refusals():
    score = score_case(ANSWERABLE, [A, B], [], refused=True)
    assert score["retrieval_hit"]
    assert not score["citation_correct"] and not score["refusal_correct"]


def test_unanswerable_cases_count_only_towards_refusal_accuracy():
    scores = [
        score_case(ANSWERABLE, [A, B], [A, B], refused=False),
        score_case(UNANSWERABLE, [A], [], refused=True),
        score_case(UNANSWERABLE, [A], [A], refused=False),
    ]
    assert summarise(scores) == {
        "retrieval_hit_rate": 1.0,
        "citation_correctness": 1.0,
        "refusal_accuracy": pytest.approx(2 / 3),
    }
