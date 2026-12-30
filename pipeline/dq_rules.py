"""Data-quality rules used by the silver layer.

Keeping the rules as plain data lets the pipeline, the quarantine table and the
tests share one definition. Conditions are written to return true or false, never
null, so a missing value always counts as a failure.
"""

# Keys the rest of the model cannot work without. A failure stops the update.
CUSTOMERS_FAIL = {"customer_id_present": "customer_id IS NOT NULL"}
POLICIES_FAIL = {"policy_id_present": "policy_id IS NOT NULL"}
CLAIMS_FAIL = {"claim_id_present": "claim_id IS NOT NULL"}

CUSTOMERS_WARN = {
    "email_present": "email IS NOT NULL",
    "dates_readable": "date_of_birth IS NOT NULL AND created_date IS NOT NULL",
}

POLICIES_DROP = {
    "policy_dates_valid": "coalesce(expiry_date > effective_date, false)",
    "policy_terms_valid": "coalesce(coverage_limit > 0 AND deductible >= 0, false)",
}

# Rows that would distort claims reporting. They are dropped from silver.claims
# and kept in silver.claims_quarantine.
CLAIMS_DROP = {
    "policy_id_present": "policy_id IS NOT NULL",
    "claim_not_duplicate": "duplicate_rank = 1",
    "loss_date_not_future": "coalesce(loss_date <= batch_date, false)",
    # Null policy IDs are reported by policy_id_present, not counted twice here.
    "policy_exists": "policy_id IS NULL OR policy_found",
}

# A negative amount may be a genuine reversal, so the row is kept and flagged.
# Gold leaves flagged amounts out of its totals.
# A value that could not be read is null, which also counts as a failure.
CLAIMS_WARN = {
    "claim_amount_not_negative": "coalesce(claim_amount >= 0, false)",
    "other_values_readable": (
        "reported_date IS NOT NULL AND assessed_amount IS NOT NULL AND paid_amount IS NOT NULL"
    ),
}

# The checks above on the raw text of a column, to tell a wrong value in the source file from a
# mistake of ours. They use none of our typing code (claim_checks.py), so that a bug there cannot
# hide itself. claim_not_duplicate has no column: triage/evidence.py compares its rows.
RAW_CHECKS = {
    "policy_id_present": {"policy_id": "trim(policy_id) <> ''"},
    "loss_date_not_future": {
        "loss_date": "try_cast(loss_date AS DATE) <= try_cast(batch_date AS DATE)"
    },
    "policy_exists": {"policy_id": "policy_id IS NULL OR raw_policy_found"},
    "claim_amount_not_negative": {"claim_amount": "try_cast(claim_amount AS DECIMAL(18, 2)) >= 0"},
    "other_values_readable": {
        "reported_date": "try_cast(reported_date AS DATE) IS NOT NULL",
        "assessed_amount": "try_cast(assessed_amount AS DECIMAL(18, 2)) IS NOT NULL",
        "paid_amount": "try_cast(paid_amount AS DECIMAL(18, 2)) IS NOT NULL",
    },
}
# A policy that we may drop for bad terms does not count as found in the raw layer either.
RAW_POLICY_VALID = (
    "policy_id IS NOT NULL AND coalesce(try_cast(expiry_date AS DATE) > "
    "try_cast(effective_date AS DATE) AND try_cast(coverage_limit AS DECIMAL(18, 2)) > 0 "
    "AND try_cast(deductible AS DECIMAL(18, 2)) >= 0, false)"
)

# Checked per batch, not per row, by triage/evidence.py: every row of a cut-off file can be valid.
BATCH_ROW_COUNT_RULE = "batch_row_count_normal"
# The owner's limits, compared with the median of recent good batches (triage/batch_sizes.py).
MIN_SHARE_OF_USUAL_ROWS = 0.5  # below this the check fails
WARN_SHARE_OF_USUAL_ROWS = 0.8  # from there to below this it is only a warning
RECENT_BATCHES = 14
# Chosen by Claude Code: with fewer, there is not enough history to judge a size.
MIN_GOOD_BATCHES = 3

# Generator issue -> the rule that must catch it.
ISSUE_TO_RULE = {
    "null_policy_id": "policy_id_present",
    "duplicate_claim": "claim_not_duplicate",
    "future_loss_date": "loss_date_not_future",
    "orphan_policy": "policy_exists",
    "negative_amount": "claim_amount_not_negative",
}


def all_pass(rules: dict[str, str]) -> str:
    """SQL condition that is true when every rule passes."""
    return " AND ".join(f"({condition})" for condition in rules.values())


def failed_rules(rules: dict[str, str]) -> str:
    """SQL expression returning an array with the names of the failed rules."""
    cases = ", ".join(f"CASE WHEN NOT ({cond}) THEN '{name}' END" for name, cond in rules.items())
    return f"array_compact(array({cases}))"
