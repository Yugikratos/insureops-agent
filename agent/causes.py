"""The six known causes, and what the evidence must show before one of them is named.

The causes are the repository owner's, from their own experience. Each check below reads the tool
results and says which new failures its cause explains. ``decide`` then names a cause or refuses, so
that decision is made here and never by the model.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import median

from agent.safe_text import listing, quoted

# The owner's limit: fewer new failing rows are too few to show a pattern.
MIN_BAD_ROWS = 5
# The one cause that fits must also explain at least this share of the new failures.
MIN_SHARE_EXPLAINED = 0.5
MAX_FILES_NAMED = 3

ALL_FILES = "all files"
MISSING, TOO_LOW, LOW, NO_HISTORY = "missing", "too low", "low", "not enough history"
REFERENCE_FILES = ("customers", "policies")
# The rule that compares claims with a reference file, and that file.
RULE_NEEDS = {"policy_exists": "policies"}
DUPLICATES = "claim_not_duplicate"


class Cause(StrEnum):
    LATE_REFERENCE_FILE = "late_reference_file"
    FILE_SENT_TWICE = "file_sent_twice"
    LOAD_REPEATED = "load_repeated_without_cleanup"
    SOURCE_FORMAT_CHANGED = "source_format_changed"
    INCOMPLETE_FILE = "incomplete_file"
    OWN_CODE_CHANGE = "own_code_change"


# How each cause reads in a sentence, and whether the source has to act on it.
CAUSE_TEXT = {
    Cause.LATE_REFERENCE_FILE: ("a reference file arrived late", True),
    Cause.FILE_SENT_TWICE: ("the same file was sent twice", True),
    Cause.LOAD_REPEATED: ("a load was repeated without cleaning up first", False),
    Cause.SOURCE_FORMAT_CHANGED: ("the source changed a format", True),
    Cause.INCOMPLETE_FILE: ("a file arrived incomplete", True),
    Cause.OWN_CODE_CHANGE: ("our own code changed", False),
}


@dataclass(frozen=True)
class Fact:
    """A statement that code made from one row of a tool result, so the row always shows it."""

    text: str
    tool: str


@dataclass(frozen=True)
class Finding:
    """A cause that passes its check."""

    cause: Cause
    # The earliest table in which the fault can be seen, such as bronze.policies.
    table: str
    # How many of the new failures it explains.
    explains: int
    facts: tuple[Fact, ...]
    # The files behind it, as the tools described them. A file that never arrived has no name.
    files: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Decision:
    finding: Finding | None
    # Why no cause is named, and the facts behind that.
    reason: str = ""
    facts: tuple[Fact, ...] = ()
    # Every cause that passed its check, for the trace.
    passed: tuple[Cause, ...] = ()


@dataclass(frozen=True)
class Case:
    """The evidence about one failed check."""

    # From get_dq_failures. A check on whole batches can fail for several tables.
    failures: list[dict]
    # From profile_batches: one line per file, or per batch whose file never arrived.
    batches: list[dict]
    # From compare_with_raw: one line per file with new failures, and one for all of them.
    compared: list[dict] = field(default_factory=list)
    # From sample_bad_rows: some of the failing rows, in the raw and in the silver layer.
    sample: list[dict] = field(default_factory=list)

    @property
    def rule(self) -> str:
        return self.failures[0]["rule"]

    @property
    def by_batch(self) -> bool:
        return self.failures[0]["level"] == "batch"

    @property
    def new(self) -> int:
        return sum(new_rows(f) for f in self.failures)

    @property
    def files(self) -> list[dict]:
        return [f for f in self.compared if f["source_file"] != ALL_FILES]

    @property
    def total(self) -> dict:
        return next((f for f in self.compared if f["source_file"] == ALL_FILES), {})

    @property
    def released(self) -> bool:
        return bool(self.failures[0].get("code_released_since_last_run"))

    def failed_batches(self) -> list[dict]:
        """The batches that this check newly rejected, for a check on whole batches."""
        found = []
        for f in self.failures:
            entity = f["checked_table"].split(".")[-1]
            found += [
                b
                for b in self.batches
                if b["entity"] == entity
                and b["size_status"] in (MISSING, TOO_LOW)
                and str(f["first_new_batch"]) <= str(b["batch_date"]) <= str(f["last_new_batch"])
            ]
        return found

    def suspects(self, status: str, entities: tuple[str, ...] = ()) -> tuple[list[dict], int]:
        """Batches of this size that could explain the failures, and how many they explain."""
        if self.by_batch:
            found = [b for b in self.failed_batches() if b["size_status"] == status]
            found = [b for b in found if not entities or b["entity"] in entities]
            return found, len({(b["entity"], str(b["batch_date"])) for b in found})
        entity = RULE_NEEDS.get(self.rule)
        found = [b for b in self.batches if b["entity"] == entity and b["size_status"] == status]
        found = [
            b for b in found if str(b["batch_date"]) <= str(self.failures[0]["last_new_batch"])
        ]
        if not found:
            return [], 0
        # A claim can only point to a policy from its own day or before.
        first = min(str(b["batch_date"]) for b in found)
        rows = sum(
            number(f, "policy_not_sent") for f in self.files if str(f["batch_date"]) >= first
        )
        return found, rows


# What get_dq_failures says instead of a run ID.
NO_EARLIER_RUN = "no earlier run"


def number(row: dict, column: str) -> int:
    return int(row.get(column) or 0)


def new_rows(failure: dict) -> int:
    """New failures, or all of them when there is no earlier run to compare with."""
    new = failure.get("new_rows")
    return number(failure, "failed_rows") if new is None else new


# --- One check for each cause


def late_reference_file(case: Case) -> Finding | None:
    """A reference file has not arrived, and its rows are what is missing."""
    batches, rows = case.suspects(MISSING, REFERENCE_FILES)
    if not batches:
        return None
    facts = [
        Fact(f"No {b['entity']} file with new rows came for {b['batch_date']}", "profile_batches")
        for b in batches[:MAX_FILES_NAMED]
    ]
    table = f"bronze.{batches[0]['entity']}"
    facts += missing_policies(case)
    return Finding(Cause.LATE_REFERENCE_FILE, table, rows, tuple(facts), tuple(batches))


def held_in_full(row: dict) -> bool:
    """Whether another file of the same source holds every row of this one."""
    return bool(row.get("same_rows_in")) and row["rows_in_both"] == row["rows_in_file"]


def file_sent_twice(case: Case) -> Finding | None:
    """Two different files hold the same rows."""
    copies, facts = [], []
    if case.rule == DUPLICATES:
        by_name = {b["source_file"]: b for b in case.batches}
        for f in case.files:
            if not number(f, "copies_from_another_file"):
                continue
            # Either of the two files can be the one that the other holds in full.
            if held_in_full(f):
                facts.append(Fact(same_rows(f), "compare_with_raw"))
            elif held_in_full(other := by_name.get(f["same_rows_in"], {})) and (
                f["rows_in_both"] == other["rows_in_file"]
            ):
                facts.append(Fact(same_rows(other), "profile_batches"))
            else:
                continue
            size = by_name.get(f["source_file"], {}).get("size_status")
            copies.append(f | {"entity": "claims", "size_status": size})
        table = "bronze.claims"
        rows = sum(number(f, "copies_from_another_file") for f in copies)
    else:
        # The source can also send an old file again in place of the one that is due.
        batches, rows = case.suspects(MISSING)
        copies = [b for b in batches if b["source_file"] and held_in_full(b)]
        facts = [Fact(same_rows(b), "profile_batches") for b in copies]
        table = f"bronze.{copies[0]['entity']}" if copies else ""
    if not copies:
        return None
    return Finding(
        Cause.FILE_SENT_TWICE, table, rows, tuple(facts[:MAX_FILES_NAMED]), tuple(copies)
    )


def same_rows(row: dict) -> str:
    return (
        f"All {row['rows_in_both']} rows of {quoted(row['source_file'])} are also in "
        f"{quoted(row['same_rows_in'])}"
    )


def load_repeated(case: Case) -> Finding | None:
    """Several of our own runs loaded the same file."""
    files = [
        f
        for f in case.files
        if number(f, "times_loaded") > 1 and number(f, "copies_from_another_load")
    ]
    if case.rule != DUPLICATES or not files:
        return None
    facts = []
    for f in files[:MAX_FILES_NAMED]:
        facts.append(
            Fact(
                f"{quoted(f['source_file'])} was loaded {f['times_loaded']} times, by "
                f"{f['load_run_ids']}",
                "compare_with_raw",
            )
        )
    first = files[0]
    facts.append(
        Fact(
            f"{first['copies_from_another_load']} of the {first['new_rows']} new failing rows in "
            f"{quoted(first['source_file'])} are copies from another load of the same file",
            "compare_with_raw",
        )
    )
    rows = number(case.total, "copies_from_another_load")
    return Finding(Cause.LOAD_REPEATED, "bronze.claims", rows, tuple(facts), tuple(files))


def source_format_changed(case: Case) -> Finding | None:
    """One raw column is suddenly empty, wrong or written differently from a certain day."""
    files = [f for f in case.files if number(f, "changed_rows")]
    if not files:
        return None
    facts = []
    for f in files[:MAX_FILES_NAMED]:
        rest = f"of the {f['new_rows']} new failing rows in {quoted(f['source_file'])}"
        some = f"{f['rows_like_this']} {rest}"
        column, now, usual = f["column_checked"], f["raw_format"], f["usual_format"]
        if now == "empty":
            text = f"{some} have no {column} in the raw file. It is usually like {quoted(usual)}"
        elif now == usual:
            text = f"{some} already have a wrong {column} in the raw file, written as usual"
        else:
            text = (
                f"{some} have {column} written like {quoted(now)} in the raw file, not "
                f"{quoted(usual)} as before"
            )
        facts.append(Fact(text, "compare_with_raw"))
        if number(f, "rows_like_this") < f["changed_rows"]:
            # Several columns or formats changed, and the line above is about the most common one.
            text = f"{f['changed_rows']} {rest} have a value that the source sends differently now"
            facts.append(Fact(text, "compare_with_raw"))
    first = files[0]
    facts.append(
        Fact(
            f"The source has sent {first['column_checked']} like this since "
            f"{first['format_changed_on']}",
            "compare_with_raw",
        )
    )
    rows = number(case.total, "changed_rows")
    return Finding(Cause.SOURCE_FORMAT_CHANGED, "bronze.claims", rows, tuple(facts), tuple(files))


def incomplete_file(case: Case) -> Finding | None:
    """A file has under half of its usual rows."""
    batches, rows = case.suspects(TOO_LOW)
    if not batches:
        return None
    # An old file sent along with a short one shares its batch, but it is not the short one.
    batches = [b for b in batches if not held_in_full(b)] or batches
    facts = [
        Fact(
            f"{quoted(b['source_file'])} has {b['rows_in_file']} rows, and "
            f"{b['usual_rows']:.12g} are usual",
            "profile_batches",
        )
        for b in batches[:MAX_FILES_NAMED]
    ]
    return Finding(
        Cause.INCOMPLETE_FILE,
        f"bronze.{batches[0]['entity']}",
        rows,
        (*facts, *missing_policies(case)),
        tuple(batches),
    )


def own_code_change(case: Case) -> Finding | None:
    """The raw rows are right, ours are wrong, and our code was just released."""
    rows = number(case.total, "right_in_raw")
    if not rows or not case.released:
        return None
    failure = case.failures[0]
    facts = (
        Fact(
            f"Our own code was released between {failure['compared_with']} and {failure['run_id']}",
            "get_dq_failures",
        ),
        Fact(
            f"{rows} of the {case.total['new_rows']} new failing rows are right in the raw layer",
            "compare_with_raw",
        ),
    )
    lost = lost_policy(case)
    table = "silver.policies" if lost else "silver.claims"
    return Finding(Cause.OWN_CODE_CHANGE, table, rows, (*facts, *lost))


def lost_policy(case: Case) -> tuple[Fact, ...]:
    """For claims whose policy is in the raw layer, and that still have its right ID in silver.

    Then nothing is wrong with the claims, and our own table of policies has lost some.
    """
    if case.rule not in RULE_NEEDS:
        return ()
    checked = [r for r in case.sample if r["is_new"] and r.get("raw_is_wrong") is False]
    ids = [
        (r["claim_id"], *(json.loads(r[c])["policy_id"] for c in ("raw_row", "silver_row")))
        for r in checked
    ]
    if not ids or any(raw != ours for _, raw, ours in ids):
        return ()
    claim, policy, _ = ids[0]
    text = f"{quoted(claim)} has the policy ID {quoted(policy)} in the raw and in the silver layer"
    return (Fact(text, "sample_bad_rows"),)


def missing_policies(case: Case) -> list[Fact]:
    """For a missing or short reference file: the claims that point to rows it should hold."""
    if case.by_batch:
        return []
    text = (
        f"{number(case.total, 'policy_not_sent')} of the {case.total['new_rows']} new failing rows "
        "point to a policy that is in none of the policies files"
    )
    return [Fact(text, "compare_with_raw")]


CHECKS: tuple[Callable[[Case], Finding | None], ...] = (
    late_reference_file,
    file_sent_twice,
    load_repeated,
    source_format_changed,
    incomplete_file,
    own_code_change,
)


# --- The decision


def decide(case: Case) -> Decision:
    """Name the one cause that the evidence supports, or say why there is none.

    A cause counts as soon as it explains enough new failures to show a pattern, even if another
    one explains more. So two causes at once always end in a refusal.
    """
    enough = 1 if case.by_batch else MIN_BAD_ROWS
    found = [f for check in CHECKS if (f := check(case)) and f.explains >= enough]
    passed = tuple(f.cause for f in found)
    facts = tuple(fact for f in found for fact in f.facts)
    if len(found) > 1:
        names = " and ".join(f"that {CAUSE_TEXT[c][0]}" for c in passed)
        return Decision(None, f"The evidence fits more than one cause: {names}.", facts, passed)
    if not found:
        return Decision(None, why_none(case), what_is_known(case), passed)
    if found[0].explains < MIN_SHARE_EXPLAINED * case.new or (
        case.by_batch and found[0].explains < case.new
    ):
        reason = (
            f"The evidence shows that {CAUSE_TEXT[passed[0]][0]}, but that explains only "
            f"{found[0].explains} of the {case.new} new failures."
        )
        return Decision(None, reason, facts, passed)
    return Decision(found[0], passed=passed)


def why_none(case: Case) -> str:
    """The closest thing to an explanation, when no cause passes its check."""
    reason = "None of the six known causes fits the evidence."
    if case.by_batch:
        gone = [b for b in case.failed_batches() if b["size_status"] == MISSING]
        if gone:
            reason += (
                f" The {gone[0]['entity']} file of {gone[0]['batch_date']} never arrived, and "
                "only a reference file counts as late."
            )
        return reason
    if number(case.total, "right_in_raw") >= MIN_BAD_ROWS:
        if case.failures[0].get("compared_with") == NO_EARLIER_RUN:
            why = "there is no earlier run to say whether our code changed"
        else:
            why = "our code was not released since the last run"
        return f"{reason} The raw rows are right and ours are wrong, but {why}."
    if (strange := number(case.total, "strange_policy_ids")) >= MIN_BAD_ROWS:
        return (
            f"{reason} {strange} of the new failing rows have a policy ID unlike any in the "
            "policies files."
        )
    entity = RULE_NEEDS.get(case.rule)
    last = str(case.failures[0].get("last_new_batch"))
    files = [b for b in case.batches if b["entity"] == entity and str(b["batch_date"]) <= last]
    if low := [str(b["batch_date"]) for b in files if b["size_status"] == LOW]:
        return (
            f"{reason} The {entity} file of {listing(low)} is smaller than usual, but not small "
            "enough to call it incomplete."
        )
    # The first files never have enough history. Only one that looks short is worth naming.
    unknown = [b for b in files if b["size_status"] == NO_HISTORY]
    middle = median([number(b, "rows_in_file") for b in files] or [0])
    short = [b for b in unknown if number(b, "rows_in_file") < middle / 2]
    if doubtful := short or [b for b in unknown if str(b["batch_date"]) == last]:
        return (
            f"{reason} There is not enough history to say whether the {entity} file of "
            f"{listing(sorted(str(b['batch_date']) for b in doubtful))} is complete."
        )
    return reason


def what_is_known(case: Case) -> tuple[Fact, ...]:
    if case.by_batch:
        return tuple(
            Fact(
                f"The {b['entity']} batch of {b['batch_date']} is {b['size_status']}",
                "profile_batches",
            )
            for b in case.failed_batches()[:MAX_FILES_NAMED]
        )
    total = case.total
    if not total:
        return ()
    text = (
        f"Of the {total['new_rows']} new failing rows, {number(total, 'wrong_in_raw')} are already "
        f"wrong in the raw layer and {number(total, 'right_in_raw')} are right there"
    )
    return (Fact(text, "compare_with_raw"),)
