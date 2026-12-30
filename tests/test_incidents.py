"""The incident format, the preview tool and the batch-size limits.

Nothing here may show what is in the held-out cases, even when a test fails.
"""

from datetime import date, timedelta

import pytest
import yaml
from batch_sizes import judge

from generator.incidents import NEWEST, build, parse
from preview_incident import (
    CAUSES,
    TABLES,
    check_to_explain,
    facts,
    main,
    problems,
    problems_in_set,
    typed,
)
from run_evals import GOLDEN, load_cases

DAY = NEWEST.isoformat()


def incident(*events, **fields):
    return parse("t", {"seed": 7, "events": list(events)} | fields)


def look(*events, **fields):
    return facts(incident(*events, **fields))


def newest_file(found, source, name):
    return next(
        f for f in found["files"] if (f["source"], f["day"], f["file"]) == (source, NEWEST, name)
    )


def test_a_quiet_run_has_only_a_few_ordinary_failures():
    found = look()
    assert max(found["new_rows"].values(), default=0) < 5
    assert found["old_rows"] and found["short_or_missing_files"] == []
    assert build(incident()).files == build(incident()).files


def test_missing_policies_leave_the_newest_claims_without_a_policy():
    found = look({"type": "file_missing", "source": "policies"})
    assert check_to_explain(found) == "policy_exists"
    assert list(found["new_rows_by_file"]["policy_exists"]) == [f"{DAY}/claims.csv"]
    assert newest_file(found, "policies", "(never arrived)")["status"] == "missing"


@pytest.mark.parametrize("arrives", [None, 0])
def test_a_file_sent_again_is_another_file_with_the_same_rows(arrives):
    event = {"type": "file_sent_again", "source": "claims", "day": 2 if arrives == 0 else 0}
    found = look(event | ({} if arrives is None else {"arrives": arrives}))
    copy = newest_file(found, "claims", "claims_2.csv")
    first = f"{NEWEST - timedelta(days=event['day'])}/claims.csv"
    assert (copy["same_content_as"], copy["loads"]) == (first, 1)
    assert check_to_explain(found) == "claim_not_duplicate"


def test_text_in_rows_is_put_in_every_nth_row():
    found = build(
        incident({"type": "text_in_rows", "column": "cause_of_loss", "text": "Hello", "every": 3})
    )
    rows = found.files[("claims", NEWEST, "claims.csv")]
    marked = [n for n, row in enumerate(rows) if row["cause_of_loss"] == "Hello"]
    assert marked == list(range(0, len(rows), 3))


def test_a_corrected_file_does_not_have_the_same_rows():
    found = look({"type": "file_sent_again", "source": "claims", "changed_rows": 3})
    assert newest_file(found, "claims", "claims_2.csv")["same_content_as"] == ""


def test_a_file_loaded_again_is_still_one_file():
    found = look({"type": "file_loaded_again", "source": "claims", "times": 2})
    line = newest_file(found, "claims", "claims.csv")
    assert (line["loads"], line["status"]) == (3, "normal")
    assert found["new_rows"]["claim_not_duplicate"] >= 2 * line["rows"]


@pytest.mark.parametrize(
    ("keep", "status", "explained"),
    [(0.3, "too low", "batch_row_count_normal"), (0.6, "low", None), (0.9, "normal", None)],
)
def test_a_short_file(keep, status, explained):
    found = look({"type": "file_cut_short", "source": "customers", "keep": keep})
    assert newest_file(found, "customers", "customers.csv")["status"] == status
    assert found["short_or_missing_files"] == ([f"customers {DAY}"] if explained else [])


@pytest.mark.parametrize(
    ("column", "format", "rule"),
    [
        ("loss_date", "31/12/2026", "loss_date_not_future"),
        ("loss_date", "2026-31-12", "loss_date_not_future"),
        ("reported_date", "20261231", "other_values_readable"),
        ("claim_amount", "1234,56", "claim_amount_not_negative"),
        ("claim_amount", "-1234.56", "claim_amount_not_negative"),
        ("paid_amount", "$1234.56", "other_values_readable"),
        ("policy_id", "POL2026123100001", "policy_exists"),
        ("policy_id", "empty", "policy_id_present"),
    ],
)
def test_a_new_format_fails_the_check_of_its_column(column, format, rule):
    found = look({"type": "column_reformatted", "column": column, "format": format})
    assert check_to_explain(found) == rule


@pytest.mark.parametrize(
    ("bug", "rule"),
    [
        ("swap_day_month", "loss_date_not_future"),
        ("add_a_year", "loss_date_not_future"),
        ("flip_sign", "claim_amount_not_negative"),
        ("cut_policy_id", "policy_exists"),
        ("lose_policy_id", "policy_id_present"),
        ("double_rows", "claim_not_duplicate"),
    ],
)
def test_a_bug_changes_our_values_in_every_batch_and_not_the_raw_ones(bug, rule):
    event = {"type": "code_bug", "bug": bug}
    found = look(event, released=True)
    assert check_to_explain(found) == rule and len(found["new_rows_by_file"][rule]) == 6
    assert build(incident(event)).files == build(incident()).files


@pytest.mark.parametrize(
    ("fault", "rule"),
    [
        ("missing_policy_id", "policy_id_present"),
        ("unknown_policy", "policy_exists"),
        ("future_loss_date", "loss_date_not_future"),
        ("negative_amount", "claim_amount_not_negative"),
        ("repeated_row", "claim_not_duplicate"),
    ],
)
@pytest.mark.parametrize("count", [4, 12])
def test_bad_rows_are_counted_exactly(fault, rule, count):
    found = look({"type": "bad_rows", "fault": fault, "count": count})
    assert found["new_rows"][rule] == count and check_to_explain(found) == rule


@pytest.mark.parametrize(
    "wrong",
    [
        {"type": "nothing"},
        {"type": "file_missing"},
        {"type": "file_missing", "source": "policies", "extra": 1},
        {"type": "code_bug", "bug": "other"},
        {"type": "column_reformatted", "column": "loss_date", "format": "1234,56"},
        {"type": "file_missing", "source": "policies", "day": 9},
    ],
)
def test_mistakes_in_an_incident_are_reported(wrong):
    with pytest.raises((ValueError, KeyError)):
        build(incident(wrong))


def test_values_are_read_as_a_plain_cast_would():
    raw = {"loss_date": "2026-02-30", "reported_date": "2026-2-3"}
    raw |= {"claim_amount": "1,5", "assessed_amount": "-7", "paid_amount": None}
    assert typed(raw) == {
        "loss_date": None,
        "reported_date": "2026-02-03",
        "claim_amount": None,
        "assessed_amount": -7.0,
        "paid_amount": None,
    }


def sizes(*rows):
    days = {date(2026, 11, 1) + timedelta(days=n): r for n, r in enumerate(rows)}
    return [(s.usual_rows, s.good_batches, s.status) for s in judge(days).values()]


@pytest.mark.parametrize(
    ("rows", "status"),
    [(0, "missing"), (49, "too low"), (50, "low"), (79, "low"), (80, "normal"), (300, "normal")],
)
def test_limits_at_their_edges(rows, status):
    assert sizes(100, 100, 100, rows)[-1] == (100.0, 3, status)


def test_usual_comes_from_recent_good_batches_only():
    # The missing and the short batch do not count, and neither does anything older than 14 batches.
    assert sizes(100, 0, 20, 100, 100, 60)[-1] == (100.0, 3, "low")
    assert sizes(*[900] * 5, *[100] * 14, 100)[-1] == (100.0, 14, "normal")


def test_too_little_history_is_said_so():
    assert sizes(100, 100, 10)[-1] == (None, 2, "not enough history")
    assert sizes(100, 0, 0, 10)[-1][2] == "not enough history"
    assert sizes(100, 0)[-1][2] == "missing"


CASE = {
    "id": "x-1",
    "status": "DRAFT",
    "story": "The policies file did not come.",
    "incident": {"seed": 7, "events": [{"type": "file_missing", "source": "policies"}]},
    "expected": {
        "failed_rule": "policy_exists",
        "root_cause": "late_reference_file",
        "upstream_table": "bronze.policies",
    },
    "why": "There is no policies file.",
}


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({}, ""),
        ({"why": " "}, "filled in"),
        ({"expected": CASE["expected"] | {"root_cause": "gremlins"}}, "known cause"),
        ({"expected": CASE["expected"] | {"upstream_table": "gold.x"}}, "known table"),
        ({"expected": CASE["expected"] | {"root_cause": "not enough evidence"}}, "empty"),
        ({"expected": CASE["expected"] | {"failed_rule": "policy_id_present"}}, "the data gives"),
        ({"incident": {"seed": 7, "events": [{"type": "nothing"}]}}, "cannot be built"),
    ],
)
def test_case_files_are_checked(changes, words):
    found = problems(yaml.safe_load(yaml.safe_dump(CASE | changes)))
    assert bool(found) == bool(words) and words in " ".join(found)


def test_a_set_needs_one_case_per_cause_and_six_refusals():
    answers = [*CAUSES, *["not enough evidence"] * 6]
    cases = [
        {"id": f"x-{n}", "incident": {"seed": n}, "expected": {"root_cause": answer}}
        for n, answer in enumerate(answers)
    ]
    assert problems_in_set(cases) == []
    assert problems_in_set(cases[1:]) and problems_in_set([*cases[:-1], cases[0]])
    assert len(TABLES) == 4


def test_the_preview_shows_a_few_failing_rows():
    event = {"type": "bad_rows", "fault": "missing_policy_id", "count": 9}
    lines = look(event)["examples"]["policy_id_present"]
    assert len(lines) == 3 and all("policy_id=None" in line for line in lines)


def test_the_heldout_set_is_valid_and_new():
    cases = yaml.safe_load((GOLDEN / "triage_heldout.yaml").read_text(encoding="utf-8"))
    count = sum(len(problems(c)) for c in cases) + len(problems_in_set(cases))
    assert count == 0, "see preview_incident.py --check"
    heldout = {parse(c["id"], c["incident"]).run_id for c in cases}
    shared = len(heldout & {parse(c["id"], c["incident"]).run_id for c in load_cases("triage")})
    assert (len(heldout), shared) == (12, 0)


def test_a_check_never_shows_what_is_in_the_file(tmp_path, capsys):
    path = tmp_path / "cases.yaml"
    path.write_text("- id: a\n  why: [secret\n")
    assert main([str(path), "--check"]) == 1
    path.write_text("- {id: a, why: secret}\n")
    assert main([str(path), "--check"]) == 1
    shown = capsys.readouterr()
    assert "secret" not in shown.out + shown.err and "a: not valid" in shown.out
