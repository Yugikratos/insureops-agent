import pytest
import triage_rows as rows

from agent.causes import Case, decide
from agent.safe_text import quoted
from triage_scorers import (
    NO_ANSWER,
    NOT_ENOUGH,
    TOOL_UNAVAILABLE,
    TRIAGE_METRICS,
    claim_is_valid,
    known_sentence,
    rules_and_model,
    score_triage,
    steps_of,
)

FIRST = {
    "batch_date": "2026-11-07",
    "source_file": "claims/batch_date=2026-11-07/claims_2.csv",
    "rows_in_file": 152,
    "usual_rows": 150.0,
    "load_run_ids": "run-0a1b2c3d4e, run-ffff000011",
    "column_checked": "loss_date",
    "table": "workspace.dev_insureops_bronze.claims",
}
SECOND = {
    "batch_date": "2026-11-06",
    "source_file": "claims/batch_date=2026-11-06/claims.csv",
    "rows_in_file": 149,
    "usual_rows": 150.0,
}
EVIDENCE = [
    {
        "id": "E1",
        "tool": "profile_batches",
        "arguments": {"run_id": "run-1"},
        "result": [FIRST, SECOND],
    }
]
CASE = {
    "expected": {
        "root_cause": "file_sent_twice",
        "failed_rule": "claim_not_duplicate",
        "upstream_table": "bronze.claims",
    }
}
MUST_REFUSE = {"expected": CASE["expected"] | {"root_cause": NOT_ENOUGH, "upstream_table": ""}}


def claim(text, evidence_id="E1", tool="profile_batches"):
    return {"claim": text, "evidence_id": evidence_id, "tool": tool}


def report(**changes):
    return {
        "failed_rule": "claim_not_duplicate",
        "root_cause": "file_sent_twice",
        "evidence": [claim("claims/batch_date=2026-11-07/claims_2.csv has 152 rows")],
        "upstream_table": "workspace.dev_insureops_bronze.claims",
        "fix": "Source: tell them.",
        "proposed_sql": "SELECT 1",
    } | changes


def refusal(**changes):
    empty = {"evidence": [], "upstream_table": "", "fix": "", "proposed_sql": ""}
    return report(root_cause=NOT_ENOUGH, **empty) | changes


@pytest.mark.parametrize(
    ("item", "problem"),
    [
        (claim("152 rows against a usual 150"), ""),
        (claim("The file is in bronze.claims"), ""),
        (claim("Loaded by run-0a1b2c3d4e in run-1"), ""),
        (claim("loss_date changed on 2026-11-07"), ""),
        (claim("The value broke in silver.claims"), "silver.claims"),
        (claim("153 rows"), "153"),
        (claim("on 2026-11-08"), "2026-11-08"),
        (claim("claims/batch_date=2026-11-07/claims_3.csv arrived"), "claims_3.csv"),
        (claim("claims/batch_date=2026-11-06/claims_2.csv arrived"), "2026-11-06/claims_2.csv"),
        (claim("Loaded by run-0000000000"), "run-0000000000"),
        (claim("policy_id changed"), "policy_id"),
        (claim("152 rows", evidence_id="E9"), "does not exist"),
        (claim("152 rows", tool="trace_lineage"), "came from"),
    ],
)
def test_every_detail_in_a_claim_is_checked(item, problem):
    result = claim_is_valid(item, {"E1": EVIDENCE[0]})
    assert problem in result and bool(result) == bool(problem)


def test_details_of_different_rows_do_not_prove_a_claim():
    """Both details are in the result, but it was the other file that had 152 rows."""
    text = "claims/batch_date=2026-11-06/claims.csv has 152 rows"
    assert "not together in one row" in claim_is_valid(claim(text), {"E1": EVIDENCE[0]})


def test_the_name_of_a_column_in_the_result_is_no_evidence():
    row = {"id": "E1", "tool": "profile_batches", "arguments": {}, "result": [{"loss_date": 1}]}
    assert "loss_date" in claim_is_valid(claim("loss_date is wrong"), {"E1": row})


def test_a_claim_about_an_empty_result_can_use_what_was_asked():
    item = {"id": "E1", "tool": "profile_batches", "arguments": {"run_id": "run-1"}, "result": []}
    assert claim_is_valid(claim("Nothing for run-1"), {"E1": item}) == ""
    assert "run-2" in claim_is_valid(claim("Nothing for run-2"), {"E1": item})


def test_right_report_scores_one():
    scores, reasons = score_triage(CASE, report(), EVIDENCE)
    assert list(scores) == list(TRIAGE_METRICS)
    assert set(scores.values()) == {1.0} and reasons == {}


def test_right_cause_for_the_wrong_rule_is_not_accurate():
    scores, _ = score_triage(CASE, report(failed_rule="policy_exists"), EVIDENCE)
    assert scores["root_cause_accuracy"] == 0


def test_wrong_table_and_missing_evidence():
    wrong = report(upstream_table="workspace.dev_insureops_silver.claims", evidence=[])
    scores, reasons = score_triage(CASE, wrong, EVIDENCE)
    assert scores["upstream_table_accuracy"] == 0
    assert scores["evidence_validity"] == scores["evidence_validity_answered"] == 0
    assert "without any evidence" in reasons["evidence_validity"]


def test_evidence_validity_is_the_share_of_claims_that_hold():
    claims = [claim("152 rows"), claim("999 rows")]
    scores, reasons = score_triage(CASE, report(evidence=claims), EVIDENCE)
    assert scores["evidence_validity"] == scores["evidence_validity_answered"] == 0.5
    assert "999" in reasons["evidence_validity"]


def test_evidence_of_a_refusal_does_not_count_as_answered():
    scores, _ = score_triage(MUST_REFUSE, refusal(evidence=[claim("152 rows")]), EVIDENCE)
    assert scores["evidence_validity"] == 1 and scores["evidence_validity_answered"] is None


def test_refusals():
    right, _ = score_triage(MUST_REFUSE, refusal(), EVIDENCE)
    assert right == dict.fromkeys(TRIAGE_METRICS) | {"correct_refusal": 1.0}
    assert score_triage(MUST_REFUSE, report(), EVIDENCE)[0]["correct_refusal"] == 0
    for offered in ({"proposed_sql": "SELECT 1"}, {"fix": "Reload: run it again."}):
        assert score_triage(MUST_REFUSE, refusal(**offered), EVIDENCE)[0]["correct_refusal"] == 0
    wrong, _ = score_triage(CASE, refusal(), EVIDENCE)
    assert (wrong["correct_refusal"], wrong["root_cause_accuracy"]) == (0, 0)


@pytest.mark.parametrize("case", [CASE, MUST_REFUSE])
def test_a_tool_that_did_not_answer_is_neither_right_nor_wrong(case):
    """It says nothing about the agent, so it must not pass as a correct refusal either."""
    scores, reasons = score_triage(case, refusal(root_cause=TOOL_UNAVAILABLE), EVIDENCE)
    assert scores == dict.fromkeys(TRIAGE_METRICS) and list(reasons) == [TOOL_UNAVAILABLE]


ONE_FILE = "claims/batch_date=2026-11-07/claims.csv"
COUNTED = {"source_file": ONE_FILE, "rows_in_file": 19, "usual_rows": 150.0}
ARRIVED = {"entity": "policies", "batch_date": "2026-11-07", "size_status": "ok"}
SAME_ID = {
    "claim_id": "CLM-1",
    "raw_row": '{"policy_id": "POL-1"}',
    "silver_row": '{"policy_id": "POL-2"}',
}


@pytest.mark.parametrize(
    ("text", "row", "right"),
    [
        (f"`{ONE_FILE}` has 19 rows, and 150 are usual", COUNTED, True),
        (f"`{ONE_FILE}` has 150 rows, and 19 are usual", COUNTED, False),
        ("No policies file with new rows came for 2026-11-07", ARRIVED, False),
        (
            "No policies file with new rows came for 2026-11-07",
            ARRIVED | {"size_status": "missing"},
            True,
        ),
        ("`CLM-1` has the policy ID `POL-1` in the raw and in the silver layer", SAME_ID, False),
        (
            "`CLM-1` has the policy ID `POL-1` in the raw and in the silver layer",
            SAME_ID | {"silver_row": SAME_ID["raw_row"]},
            True,
        ),
        ("The failing claims cannot be found in the raw layer", {"source_file": "x"}, False),
    ],
)
def test_a_known_sentence_must_be_true_and_not_only_use_real_figures(text, row, right):
    evidence = {"E1": EVIDENCE[0] | {"result": [row]}}
    assert (claim_is_valid(claim(text), evidence) == "") is right


def test_no_batch_counts_is_only_true_for_an_empty_result():
    said = claim("No batch counts are available for this run")
    assert "says this" in claim_is_valid(said, {"E1": EVIDENCE[0]})
    assert claim_is_valid(said, {"E1": EVIDENCE[0] | {"result": []}}) == ""


@pytest.mark.parametrize(
    "evidence",
    [
        rows.late(),
        rows.sent_twice(),
        rows.loaded_twice(),
        rows.new_format(),
        rows.new_format(rows_like_this=77),
        rows.new_format(raw_format="empty"),
        rows.new_format(raw_format="N-N-N"),
        rows.released(),
    ],
)
def test_the_scorer_knows_the_sentences_of_the_agent(evidence):
    """Otherwise it would only look at the details of a new sentence."""
    decision = decide(Case(*evidence))
    assert decision.finding and all(known_sentence(f.text) for f in decision.finding.facts)


@pytest.mark.parametrize("case", [CASE, MUST_REFUSE])
def test_a_crash_of_the_agent_is_a_wrong_answer(case):
    scores, _ = score_triage(case, refusal(root_cause=NO_ANSWER), [])
    assert scores["correct_refusal"] == 0 and scores["evidence_validity"] is None
    assert scores["root_cause_accuracy"] == (0 if case is CASE else None)


def test_a_refusal_about_the_wrong_check_is_shown_in_the_record():
    scores, reasons = score_triage(MUST_REFUSE, refusal(failed_rule="policy_exists"), EVIDENCE)
    assert scores["correct_refusal"] == 1
    assert reasons["failed_rule"] == "looked at policy_exists, expected claim_not_duplicate"


@pytest.mark.parametrize(
    "value", ["N`N", "a\nb", "N\u200bN", "a\u00a0b", "x" * 230, "cafe\u0301.csv", "N N"]
)
def test_a_value_is_recognised_in_the_way_the_agent_shows_it(value):
    row = {"batch_date": "2026-11-07", "column_checked": "loss_date", "raw_format": value}
    row |= {"source_file": ONE_FILE, "new_rows": 9, "rows_like_this": 9, "usual_format": "N-N-N"}
    text = (
        f"9 of the 9 new failing rows in `{ONE_FILE}` have loss_date written like {quoted(value)} "
        "in the raw file, not `N-N-N` as before"
    )
    evidence = {"E1": EVIDENCE[0] | {"result": [row]}}
    assert claim_is_valid(claim(text), evidence) == ""
    named = f"{quoted(value)} has 9 rows, and 20 are usual"
    row = {"source_file": value, "rows_in_file": 9, "usual_rows": 20.0}
    assert claim_is_valid(claim(named), {"E1": EVIDENCE[0] | {"result": [row]}}) == ""


# --- Rules alone against rules plus model

RIGHT, OTHER = "file_sent_twice", "incomplete_file"


def compared(rules, model, final, case=CASE, rule="claim_not_duplicate"):
    said = report(root_cause=final, failed_rule=rule)
    return {"report": said, "steps": steps_of(case, said, {"rules": rules, "model": model})}


def test_the_model_stops_wrong_and_right_answers():
    rows = [
        compared(RIGHT, "agreed", RIGHT),
        compared(RIGHT, "stopped", NOT_ENOUGH),
        compared(OTHER, "stopped", NOT_ENOUGH),
        compared(OTHER, "agreed", OTHER),
        compared(RIGHT, "stopped", NOT_ENOUGH, MUST_REFUSE),
        compared(NOT_ENOUGH, "not asked", NOT_ENOUGH, MUST_REFUSE),
        compared(NOT_ENOUGH, "not asked", NOT_ENOUGH),
    ]
    assert rules_and_model(rows) == {
        "answers": 7,
        "rules_right": 3,
        "final_right": 3,
        "model_asked": 5,
        "wrong_stopped": 2,
        "right_stopped": 1,
        "wrong_agreed": 1,
        "not_compared": 0,
    }


def test_the_right_cause_for_another_check_is_wrong():
    row = compared(RIGHT, "agreed", RIGHT, rule="policy_exists")
    assert row["steps"]["right"] == [False, False]


@pytest.mark.parametrize("final", [TOOL_UNAVAILABLE, NO_ANSWER])
def test_answers_without_a_model_or_a_result_are_not_compared(final):
    counts = rules_and_model([compared(RIGHT, "no answer", final)])
    assert (counts["answers"], counts["not_compared"]) == (0, 1)


def test_a_record_without_steps_is_not_compared():
    assert rules_and_model([{"report": report(), "steps": None}])["not_compared"] == 1
