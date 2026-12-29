"""The checks that decide a cause, on rows as the tools return them."""

import pytest
import triage_rows as rows
from triage_rows import TODAY, YESTERDAY, batch, compared, failure, missing, path, with_total

from agent.causes import MIN_BAD_ROWS, Case, Cause, decide
from triage_scorers import claim_is_valid

ONE_CAUSE = {
    Cause.LATE_REFERENCE_FILE: (rows.late(), "bronze.policies"),
    Cause.FILE_SENT_TWICE: (rows.sent_twice(), "bronze.claims"),
    Cause.LOAD_REPEATED: (rows.loaded_twice(), "bronze.claims"),
    Cause.SOURCE_FORMAT_CHANGED: (rows.new_format(), "bronze.claims"),
    Cause.INCOMPLETE_FILE: (rows.short(), "bronze.claims"),
    Cause.OWN_CODE_CHANGE: (rows.released(), "silver.claims"),
}


def named(evidence):
    """The cause that the checks name, or the reason for none."""
    decision = decide(Case(*evidence))
    return decision.finding.cause if decision.finding else decision.reason


@pytest.mark.parametrize("cause", Cause)
def test_each_cause_is_named_with_the_earliest_table_that_shows_it(cause):
    evidence, table = ONE_CAUSE[cause]
    finding = decide(Case(*evidence)).finding
    assert (finding.cause, finding.table) == (cause, table)


@pytest.mark.parametrize("cause", Cause)
def test_every_fact_is_shown_by_one_row_of_the_tool_it_names(cause):
    failures, batches, comparison = ONE_CAUSE[cause][0]
    results = {
        "get_dq_failures": failures,
        "profile_batches": batches,
        "compare_with_raw": comparison,
    }
    facts = decide(Case(failures, batches, comparison)).finding.facts
    assert facts
    for fact in facts:
        item = {"id": "E1", "tool": fact.tool, "arguments": {}, "result": results[fact.tool]}
        claim = {"claim": fact.text, "evidence_id": "E1", "tool": fact.tool}
        assert claim_is_valid(claim, {"E1": item}) == ""


# --- Two causes


def both(first, second):
    """The evidence of two causes together, for the same failed check."""
    files = [f for f in (*first[2], *second[2]) if f["source_file"] != "all files"]
    count = sum(f["new_rows"] for f in files)
    changes = {"code_released_since_last_run": True} if rows.released() in (first, second) else {}
    failures = [first[0][0] | {"new_rows": count} | changes]
    return failures, [*first[1], *second[1]], with_total(*files)


def test_a_file_sent_twice_and_another_loaded_twice_is_refused():
    old = path(day=YESTERDAY)
    loads = {"times_loaded": 2, "load_run_ids": "run-6, run-8"}
    again = compared(old, YESTERDAY, new=5, copies_from_another_load=5, **loads)
    sent = rows.sent_twice()
    reason = named(both(sent, ([], [batch(day=YESTERDAY, **loads)], with_total(again))))
    assert "more than one cause" in reason
    assert "sent twice" in reason and "repeated" in reason


def test_a_new_format_and_a_bug_of_ours_are_refused():
    assert "more than one cause" in named(both(rows.new_format(), rows.released()))


def test_a_second_cause_with_too_few_rows_does_not_count():
    old = path(day=YESTERDAY)
    loads = {"times_loaded": 2, "load_run_ids": "run-6, run-8"}
    again = compared(old, YESTERDAY, new=4, copies_from_another_load=4, **loads)
    mixed = both(rows.sent_twice(), ([], [batch(day=YESTERDAY, **loads)], with_total(again)))
    assert named(mixed) == Cause.FILE_SENT_TWICE


@pytest.mark.parametrize(
    ("not_sent", "expected"),
    # The missing file counts for a claim only if no policies file holds its policy, whatever the
    # ID looks like.
    [(0, Cause.SOURCE_FORMAT_CHANGED), (4, Cause.SOURCE_FORMAT_CHANGED), (5, "more than one")],
)
def test_a_new_id_format_while_a_policies_file_is_missing(not_sent, expected):
    changed = {
        "column_checked": "policy_id",
        "raw_format": "AN",
        "usual_format": "A-N-N",
        "changed_rows": 150,
        "format_changed_on": TODAY,
    }
    files = with_total(compared(policy_not_sent=not_sent, **changed))
    assert expected in named(([failure("policy_exists")], [missing(), batch()], files))


def test_a_cause_that_explains_under_half_of_the_failures_is_refused():
    copies = compared(new=60, copies_from_another_load=25, copies_in_same_file=35)
    copies |= {"times_loaded": 2, "load_run_ids": "run-7, run-8"}
    reason = named(([failure(new=60)], [batch()], with_total(copies)))
    assert "explains only 25 of the 60" in reason


def test_policy_ids_unlike_any_other_are_not_blamed_on_a_file():
    """A missing or short file can only explain claims whose policy ID could be in it."""
    failures = [failure("policy_exists", 70)]
    files = with_total(compared(new=70, policy_not_sent=10, strange_policy_ids=60))
    cut = batch("policies", YESTERDAY, rows=36, usual=120.0, status="too low")
    assert "explains only 10 of the 70" in named((failures, [cut, batch()], files))
    assert "explains only 10 of the 70" in named((failures, [missing(), batch()], files))
    reason = named((failures, [batch("policies"), batch()], files))
    assert "60 of the new failing rows have a policy ID unlike any in the policies files" in reason


def test_a_count_is_only_given_for_the_rows_that_it_is_true_for():
    """Two columns or formats can change at once, and one line shows only the most common."""
    changed = rows.new_format(column_checked="reported_date", rows_like_this=77)
    first, others, since = [f.text for f in decide(Case(*changed)).finding.facts]
    assert first.startswith("77 of the 150 new failing rows") and "`N/N/N`" in first
    assert others.startswith("150 of the 150 new failing rows") and "differently" in others
    assert since == f"The source has sent reported_date like this since {TODAY}"


# --- Repeated load or file sent twice


def test_copies_with_other_values_are_not_the_same_file():
    """A corrected file repeats the claim IDs, but not all of the rows."""
    first, second = path(), path(name="claims_2")
    batches = [batch(same_rows_in=second, rows_in_both=140)]
    batches += [batch(source_file=second, same_rows_in=first, rows_in_both=140)]
    copy = compared(second, copies_from_another_file=140, same_rows_in=first, rows_in_both=140)
    assert "None of the six" in named(([failure()], batches, with_total(copy)))


def test_a_repeat_that_holds_only_part_of_the_first_file_is_still_sent_twice():
    first, second = path(), path(name="claims_2")
    batches = [batch(same_rows_in=second, rows_in_both=75)]
    batches += [batch(source_file=second, rows=75, same_rows_in=first, rows_in_both=75)]
    copy = compared(second, new=75, copies_from_another_file=75, rows_in_file=75)
    copy |= {"same_rows_in": first, "rows_in_both": 75}
    assert named(([failure(new=75)], batches, with_total(copy))) == Cause.FILE_SENT_TWICE


def test_ordinary_repeated_rows_in_one_file_fit_no_cause():
    copies = compared(new=12, copies_in_same_file=12)
    assert "None of the six" in named(([failure(new=12)], [batch()], with_total(copies)))


# --- Files


def test_a_short_policies_file_explains_claims_without_a_policy():
    failures, _, files = rows.late()
    batches = [batch("policies", rows=30, usual=120.0, status="too low"), batch()]
    finding = decide(Case(failures, batches, files)).finding
    assert (finding.cause, finding.table) == (Cause.INCOMPLETE_FILE, "bronze.policies")


def test_a_policies_file_that_came_after_the_failing_claims_does_not_explain_them():
    failures, _, _ = rows.late()
    files = with_total(compared(day=YESTERDAY, policy_not_sent=150, column_checked="policy_id"))
    failures = [failures[0] | {"first_new_batch": YESTERDAY, "last_new_batch": YESTERDAY}]
    assert "None of the six" in named((failures, [missing(day=TODAY)], files))


@pytest.mark.parametrize("source", ["customers", "policies"])
def test_a_missing_reference_file_is_late_even_if_only_the_row_count_shows_it(source):
    evidence = [rows.batch_failure(source)], [missing(source)], []
    finding = decide(Case(*evidence)).finding
    assert (finding.cause, finding.table) == (Cause.LATE_REFERENCE_FILE, f"bronze.{source}")


def test_a_missing_claims_file_fits_no_cause():
    reason = named(([rows.batch_failure()], [missing("claims")], []))
    assert "None of the six" in reason and "only a reference file counts as late" in reason


def test_a_missing_claims_file_is_not_counted_as_a_late_reference_file():
    failures = [rows.batch_failure("claims"), rows.batch_failure("policies")]
    reason = named((failures, [missing("claims"), missing("policies")], []))
    assert "explains only 1 of the 2" in reason


def test_a_missing_and_a_short_file_are_two_causes():
    failures = [rows.batch_failure("customers"), rows.batch_failure("claims")]
    batches = [missing("customers"), batch(rows=19, status="too low")]
    assert "more than one cause" in named((failures, batches, []))


def test_an_old_file_sent_in_place_of_the_new_one_fits_two_causes():
    old = path("policies", YESTERDAY)
    copy = {"source_file": path("policies"), "same_rows_in": old, "rows_in_both": 120}
    failures, _, files = rows.late()
    batches = [missing(rows_in_file=120, **copy), batch()]
    assert "more than one cause" in named((failures, batches, files))


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"status": "low", "rows": 70}, "not small enough to call it incomplete"),
        ({"status": "not enough history", "rows": 30, "usual": None}, "not enough history"),
        ({"status": "normal"}, "None of the six"),
    ],
)
def test_a_policies_file_that_is_not_known_to_be_incomplete_is_no_cause(changes, words):
    failures, _, files = rows.late()
    policies = batch("policies", **{"usual": 120.0} | changes)
    assert words in named((failures, [policies, batch()], files))


def test_the_file_that_may_be_short_is_named_and_not_the_newest_one():
    failures, _, files = rows.late()
    new = {"status": "not enough history", "usual": None}
    sizes = {"2026-11-04": 120, "2026-11-05": 118, YESTERDAY: 24, TODAY: 121}
    batches = [batch("policies", day, rows=n, **new) for day, n in sizes.items()]
    reason = named((failures, batches, files))
    assert f"not enough history to say whether the policies file of {YESTERDAY} is" in reason
    assert TODAY not in reason


# --- Our own code


def test_a_bug_without_a_release_is_refused():
    failures, batches, files = rows.released()
    failures = [failures[0] | {"code_released_since_last_run": False}]
    reason = named((failures, batches, files))
    assert "not released" in reason


@pytest.mark.parametrize(
    ("silver_id", "table"), [("POL-1", "silver.policies"), ("POL-", "silver.claims")]
)
def test_policies_that_our_own_tables_lost_are_traced_to_their_table(silver_id, table):
    """If the claim still has the right policy ID, then the policy itself is what we lost."""
    files = with_total(compared(wrong_in_raw=0, right_in_raw=150, column_checked="policy_id"))
    failures = [failure("policy_exists", code_released_since_last_run=True)]
    sample = [rows.sampled("POL-1", silver_id)] * 3 + [rows.sampled("POL-9", "x", is_new=False)]
    finding = decide(Case(failures, [batch()], files, sample)).finding
    assert (finding.cause, finding.table) == (Cause.OWN_CODE_CHANGE, table)
    assert len(finding.facts) == (3 if table == "silver.policies" else 2)


def test_a_release_does_not_explain_rows_that_are_already_wrong_in_the_raw_layer():
    failures, batches, files = rows.new_format()
    failures = [failures[0] | {"code_released_since_last_run": True}]
    assert named((failures, batches, files)) == Cause.SOURCE_FORMAT_CHANGED


def test_the_smallest_number_of_rows_that_shows_a_pattern():
    def format_changed_in(count):
        failures, batches, _ = rows.new_format()
        files = with_total(rows.new_format(new=count, changed_rows=count)[2][1])
        return named(([failures[0] | {"new_rows": count}], batches, files))

    assert format_changed_in(MIN_BAD_ROWS) == Cause.SOURCE_FORMAT_CHANGED
    assert "None of the six" in format_changed_in(MIN_BAD_ROWS - 1)


def test_a_corrected_file_is_no_repeat_although_a_third_file_is_one():
    """Two old files are the same. The new one shares most of their rows and corrects the rest."""
    old, twin, new = path(day="2026-11-05"), path(day="2026-11-05", name="claims_2"), path()
    same = {"rows_in_both": 150}
    batches = [
        batch(day="2026-11-05", same_rows_in=twin, **same),
        batch(day="2026-11-05", source_file=twin, same_rows_in=old, **same),
        batch(same_rows_in=old, rows_in_both=140),
    ]
    new = compared(new, new=140, copies_from_another_file=140, same_rows_in=old, rows_in_both=140)
    assert "None of the six" in named(([failure(new=140)], batches, with_total(new)))


def test_an_old_file_sent_along_with_a_short_one_is_not_called_incomplete():
    old = path(day=YESTERDAY)
    extra = batch(source_file=path(name="claims_2"), same_rows_in=old, status="too low")
    failures, short, _ = rows.short()
    finding = decide(Case(failures, [*short, extra | {"rows_in_both": 150}], [])).finding
    assert [f["source_file"] for f in finding.files] == [path()]


def test_nothing_is_said_about_a_release_without_an_earlier_run():
    failures, batches, files = rows.released()
    first = {"compared_with": "no earlier run", "code_released_since_last_run": False}
    reason = named(([failures[0] | first], batches, files))
    assert "not released" not in reason and "no earlier run" in reason
