import pytest

from triage_scorers import NOT_ENOUGH, claim_is_valid, score_triage

EVIDENCE = [
    {
        "id": "E1",
        "tool": "profile_batches",
        "arguments": {"run_id": "run-1"},
        "result": [
            {
                "batch_date": "2026-11-07",
                "source_file": "claims/batch_date=2026-11-07/claims_2.csv",
                "rows_in_file": 152,
                "usual_rows": 150.0,
                "table": "workspace.dev_insureops_bronze.claims",
            }
        ],
    }
]
CASE = {
    "root_cause": "file_sent_twice",
    "failed_rule": "claim_not_duplicate",
    "upstream_table": "bronze.claims",
}


def claim(text, evidence_id="E1", tool="profile_batches"):
    return {"claim": text, "evidence_id": evidence_id, "tool": tool}


def report(**changes):
    return {
        "failed_rule": "claim_not_duplicate",
        "root_cause": "file_sent_twice",
        "evidence": [claim("claims_2.csv has 152 rows on 2026-11-07")],
        "upstream_table": "workspace.dev_insureops_bronze.claims",
        "proposed_sql": "SELECT 1",
    } | changes


@pytest.mark.parametrize(
    ("item", "problem"),
    [
        (claim("152 rows against a usual 150"), ""),
        (claim("The file is in bronze.claims"), ""),
        (claim("The value broke in silver.claims"), "silver.claims"),
        (claim("153 rows"), "153"),
        (claim("on 2026-11-08"), "2026-11-08"),
        (claim("claims_3.csv arrived"), "claims_3.csv"),
        (claim("152 rows", evidence_id="E9"), "does not exist"),
        (claim("152 rows", tool="trace_lineage"), "came from"),
    ],
)
def test_every_detail_in_a_claim_is_checked(item, problem):
    result = claim_is_valid(item, {"E1": EVIDENCE[0]})
    assert problem in result and bool(result) == bool(problem)


def test_right_report_scores_one():
    scores, reasons = score_triage(CASE, report(), EVIDENCE)
    assert set(scores.values()) == {1.0} and reasons == {}


def test_right_cause_for_the_wrong_rule_is_not_accurate():
    scores, _ = score_triage(CASE, report(failed_rule="policy_exists"), EVIDENCE)
    assert scores["root_cause_accuracy"] == 0


def test_wrong_table_and_missing_evidence():
    wrong = report(upstream_table="workspace.dev_insureops_silver.claims", evidence=[])
    scores, _ = score_triage(CASE, wrong, EVIDENCE)
    assert (scores["upstream_table_accuracy"], scores["evidence_validity"]) == (0, 0)


def test_refusals():
    refusal = report(root_cause=NOT_ENOUGH, evidence=[], upstream_table="", proposed_sql="")
    must_refuse = CASE | {"root_cause": NOT_ENOUGH, "upstream_table": ""}

    right, _ = score_triage(must_refuse, refusal, EVIDENCE)
    assert right == {
        "root_cause_accuracy": None,
        "upstream_table_accuracy": None,
        "evidence_validity": None,
        "correct_refusal": 1.0,
    }
    assert score_triage(must_refuse, report(), EVIDENCE)[0]["correct_refusal"] == 0
    with_sql = refusal | {"proposed_sql": "SELECT 1"}
    assert score_triage(must_refuse, with_sql, EVIDENCE)[0]["correct_refusal"] == 0
    wrong, _ = score_triage(CASE, refusal, EVIDENCE)
    assert (wrong["correct_refusal"], wrong["root_cause_accuracy"]) == (0, 0)
