"""Rows as the DataOps tools return them, for tests of the checks and of the agent."""

import json

PREFIX = "workspace.dev_insureops_"
TODAY, YESTERDAY = "2026-11-07", "2026-11-06"


def path(source="claims", day=TODAY, name=None):
    return f"{source}/batch_date={day}/{name or source}.csv"


def failure(rule="claim_not_duplicate", new=150, **changes):
    row = {
        "run_id": "run-7",
        "rule": rule,
        "level": "row",
        "checked_table": f"{PREFIX}silver.claims",
        "failed_rows": new + 10,
        "new_rows": new,
        "old_rows": 10,
        "new_batch_dates": 1,
        "first_new_batch": TODAY,
        "last_new_batch": TODAY,
        "compared_with": "run-6",
        "code_released_since_last_run": False,
    }
    return row | changes


def batch_failure(source="claims", day=TODAY):
    table = f"{PREFIX}bronze.{source}"
    days = {"first_new_batch": day, "last_new_batch": day}
    return failure("batch_row_count_normal", 1, level="batch", checked_table=table, **days)


def batch(source="claims", day=TODAY, rows=150, usual=150.0, status="normal", **changes):
    row = {
        "entity": source,
        "batch_date": day,
        "source_file": path(source, day),
        "rows_in_file": rows,
        "rows_loaded": rows,
        "times_loaded": 1,
        "load_run_ids": "run-7",
        "same_rows_in": None,
        "rows_in_both": None,
        "usual_rows": usual,
        "good_batches": 5,
        "size_status": status,
        "is_new_batch": day == TODAY,
    }
    return row | changes


def missing(source="policies", day=TODAY, **changes):
    gone = {"source_file": None, "times_loaded": 0, "load_run_ids": None, "status": "missing"}
    return batch(source, day, 0, 120.0, **gone | changes)


def compared(file=None, day=TODAY, new=150, **changes):
    """One file with new failures, all of them already wrong in the raw layer."""
    row = {
        "source_file": file or path(day=day),
        "batch_date": day,
        "rows_in_file": 150,
        "new_rows": new,
        "wrong_in_raw": new,
        "right_in_raw": 0,
        "not_in_raw": 0,
        "copies_in_same_file": 0,
        "copies_from_another_file": 0,
        "copies_from_another_load": 0,
        "policy_not_sent": 0,
        "strange_policy_ids": 0,
        "times_loaded": 1,
        "load_run_ids": "run-7",
        "same_rows_in": None,
        "rows_in_both": None,
        "column_checked": None,
        "raw_format": None,
        "usual_format": None,
        "changed_rows": 0,
        "rows_like_this": 0,
        "format_changed_on": None,
        "readable_as": None,
    }
    return row | changes


def with_total(*files):
    """Add the line for all files that the tool puts first."""
    per_file = ("times_loaded", "rows_in_file", "rows_like_this")
    counts = [k for k, v in compared().items() if isinstance(v, int) and k not in per_file]
    total = dict.fromkeys(compared()) | {k: sum(f[k] for f in files) for k in counts}
    return [total | {"source_file": "all files"}, *files]


# One set of rows for each cause: the failures, the batches and the comparison with the raw layer.


def late(**changes):
    rows = compared(policy_not_sent=150, column_checked="policy_id", **changes)
    return [failure("policy_exists")], [missing(), batch()], with_total(rows)


def sent_twice():
    first, second = path(), path(name="claims_2")
    same = {"rows_in_both": 150}
    batches = [batch(same_rows_in=second, **same)]
    batches += [batch(source_file=second, same_rows_in=first, **same)]
    copy = compared(second, copies_from_another_file=150, same_rows_in=first, **same)
    return [failure()], batches, with_total(copy)


def loaded_twice():
    loads = {"times_loaded": 2, "load_run_ids": "run-7, run-8"}
    rows = compared(copies_from_another_load=150, **loads)
    return [failure()], [batch(rows_loaded=300, **loads)], with_total(rows)


def new_format(**changes):
    written = {
        "column_checked": "loss_date",
        "raw_format": "N/N/N",
        "usual_format": "N-N-N",
        "changed_rows": 150,
        "rows_like_this": 150,
        "format_changed_on": TODAY,
        "readable_as": "dd/MM/yyyy",
    }
    return (
        [failure("loss_date_not_future")],
        [batch()],
        with_total(compared(**written | changes)),
    )


def short(source="claims", rows=19, usual=150.0):
    return [batch_failure(source)], [batch(source, rows=rows, usual=usual, status="too low")], []


def sampled(raw_id, silver_id, **changes):
    """A failing row from sample_bad_rows, with its policy ID in the raw and the silver layer."""
    ids = {"raw_row": raw_id, "silver_row": silver_id}
    row = {k: json.dumps({"claim_id": "CLM-1", "policy_id": v}) for k, v in ids.items()}
    row |= {"claim_id": "CLM-1", "batch_date": TODAY, "source_file": path(), "is_new": True}
    return row | {"raw_is_wrong": False, "copy_of": None, "column_checked": "policy_id"} | changes


def released():
    rows = compared(wrong_in_raw=0, right_in_raw=150, column_checked="loss_date")
    found = failure("loss_date_not_future", code_released_since_last_run=True)
    return [found], [batch()], with_total(rows)
