"""Show what an incident looks like in the data, before any agent sees it.

For whoever writes or reviews a triage case. It builds the files on this computer, applies the
pipeline's own checks to them and prints what can be looked up about the run. It names no cause.

    python evals/preview_incident.py evals/golden/triage_heldout.yaml
    python evals/preview_incident.py evals/golden/triage_heldout.yaml heldout-03

--check only says whether the cases are valid, and --events lists what an incident can hold.
"""

from __future__ import annotations

import argparse
import inspect
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("data", "pipeline", "triage")]

import batch_sizes  # noqa: E402

import dq_rules as rules  # noqa: E402
from generator import incidents  # noqa: E402
from generator.incidents import NEWEST, SOURCES, Delivery, Incident  # noqa: E402

ROW_RULES = {**rules.CLAIMS_DROP, **rules.CLAIMS_WARN}
CAUSES = (
    "late_reference_file",
    "file_sent_twice",
    "load_repeated_without_cleanup",
    "source_format_changed",
    "incomplete_file",
    "own_code_change",
)
NOT_ENOUGH = "not enough evidence"
TABLES = ("bronze.customers", "bronze.policies", "bronze.claims", "silver.claims")
CASE_FIELDS = {"id", "status", "story", "incident", "expected", "why"}
MIN_BAD_ROWS = 5
COLUMNS = (
    "claim_id",
    "policy_id",
    "loss_date",
    "reported_date",
    "claim_amount",
    "assessed_amount",
    "paid_amount",
    "batch_date",
    "source_file",
    "policy_found",
    "duplicate_rank",
)


# --- The pipeline's typing and checks, on plain Python rows


def read_date(value: object) -> str | None:
    """The date that a plain cast reads, as ISO text, or None."""
    match = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", str(value))
    try:
        return date(*map(int, match.groups())).isoformat() if match else None
    except ValueError:
        return None


def read_amount(value: object) -> float | None:
    return round(float(value), 2) if re.fullmatch(r"[+-]?\d+(\.\d+)?", str(value)) else None


def typed(row: dict) -> dict:
    out = dict(row)
    out |= {c: read_date(row[c]) for c in incidents.DATES}
    out |= {c: read_amount(row[c]) for c in incidents.AMOUNTS}
    return out


def apply_bug(rows: list[dict], bug: str) -> list[dict]:
    """The same effect on typed rows as triage/lab.py gives it on Databricks."""
    rows = [dict(r) for r in rows]
    if bug == "double_rows":
        return rows + [dict(r) for r in rows]
    for row in rows:
        loss = row["loss_date"]
        if bug == "swap_day_month" and loss:
            year, month, day = loss.split("-")
            row["loss_date"] = read_date(f"{year}-{day}-{month}")
        elif bug == "add_a_year" and loss:
            row["loss_date"] = (date.fromisoformat(loss) + timedelta(days=365)).isoformat()
        elif bug == "flip_sign" and row["claim_amount"] is not None:
            row["claim_amount"] = -row["claim_amount"]
        elif bug == "cut_policy_id" and row["policy_id"]:
            row["policy_id"] = row["policy_id"][:-1]
        elif bug == "lose_policy_id":
            row["policy_id"] = None
    return rows


def failing_rows(delivery: Delivery, before: bool) -> set[tuple]:
    """Every (rule, claim, file, copy) that fails, in the previous run or in this one."""
    files = {k: v for k, v in delivery.files.items() if not before or k[1] < NEWEST}
    claims = []
    for key, rows in files.items():
        source, day, name = key
        if source == "claims":
            place = {"batch_date": day.isoformat(), "source_file": f"{day}/{name}"}
            loads = 1 if before else 1 + delivery.extra_loads.get(key, 0)
            claims += [typed(r) | place for _ in range(loads) for r in rows]
    for bug in () if before else delivery.bugs:
        claims = apply_bug(claims, bug)
    policies = {
        r["policy_id"] for (s, _, _), rows in files.items() if s == "policies" for r in rows
    }
    rank: Counter = Counter()
    for row in sorted(claims, key=lambda r: (r["batch_date"], r["source_file"])):
        rank[row["claim_id"]] += 1
        row |= {
            "duplicate_rank": rank[row["claim_id"]],
            "policy_found": row["policy_id"] in policies,
        }

    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE TABLE claims ({', '.join(COLUMNS)})")
    places = ", ".join("?" * len(COLUMNS))
    db.executemany(
        f"INSERT INTO claims VALUES ({places})", [[r[c] for c in COLUMNS] for r in claims]
    )
    failed = set()
    for rule, condition in ROW_RULES.items():
        copies: Counter = Counter()
        for found in db.execute(
            f"SELECT claim_id, source_file FROM claims WHERE NOT ({condition})"
        ):
            copies[found] += 1
            failed.add((rule, *found, copies[found]))
    db.close()
    return failed


def example_rows(delivery: Delivery, failed: set[tuple], limit: int = 3) -> dict[str, list[str]]:
    """A few of the failing rows for each rule, as they arrived."""
    lines = defaultdict(list)
    for rule, claim_id, source_file, _ in sorted(failed):
        if len(lines[rule]) < limit:
            day, name = source_file.split("/")
            rows = delivery.files[("claims", date.fromisoformat(day), name)]
            row = next(r for r in rows if r["claim_id"] == claim_id)
            lines[rule].append(", ".join(f"{c}={row[c]}" for c in COLUMNS if c in row))
    return dict(lines)


# --- Facts about files


def contents(rows: list[dict]) -> tuple:
    return tuple(sorted(tuple(str(v) for v in r.values()) for r in rows))


def file_facts(delivery: Delivery) -> list[dict]:
    """One line per file, and one per file that never arrived."""
    sent_on = {day for _, day, _ in delivery.files}
    first, last = min(sent_on), max(sent_on)  # An incident is far shorter than any long gap.
    # Every source sends a file every day, so a day without any file counts too.
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    first_with: dict[tuple, str] = {}
    lines = []
    for source in SOURCES:
        sent = {}
        for day in days:
            names = sorted(n for s, d, n in delivery.files if (s, d) == (source, day))
            sent[day] = 0
            for name in names:
                rows = delivery.files[(source, day, name)]
                same = first_with.setdefault((source, contents(rows)), f"{day}/{name}")
                same = "" if same == f"{day}/{name}" else same
                sent[day] += 0 if same else len(rows)
                loads = 1 + delivery.extra_loads.get((source, day, name), 0)
                line = {"rows": len(rows), "loads": loads, "same_content_as": same}
                lines.append({"source": source, "day": day, "file": name} | line)
            if not names:
                line = {"rows": 0, "loads": 0, "same_content_as": ""}
                lines.append({"source": source, "day": day, "file": "(never arrived)"} | line)
        for day, size in batch_sizes.judge(sent).items():
            for line in lines:
                if (line["source"], line["day"]) == (source, day):
                    line |= size._asdict() | {"batch_rows": sent[day]}
    return lines


def facts(incident: Incident) -> dict:
    """What can be looked up about the run: failures by rule, files and releases."""
    delivery = incidents.build(incident)
    now, earlier = (failing_rows(delivery, before) for before in (False, True))
    new, old = Counter(k[0] for k in now - earlier), Counter(k[0] for k in now & earlier)
    files = file_facts(delivery)
    # The same order as the tool gives: most new rows first, then by name.
    most_first = sorted(new.items(), key=lambda item: (-item[1], item[0]))
    short = [f for f in files if f["status"] in batch_sizes.FAILED]
    batches = sorted({(f["source"], f["day"]) for f in short if f["day"] == NEWEST})
    by_file: dict[str, Counter] = defaultdict(Counter)
    for rule, _, source_file, _ in now - earlier:
        by_file[rule][source_file] += 1
    return {
        "new_rows": dict(most_first),
        "old_rows": dict(old),
        "new_rows_by_file": {rule: dict(c) for rule, c in by_file.items()},
        "examples": example_rows(delivery, now - earlier),
        "short_or_missing_files": [f"{s} {d}" for s, d in batches],
        "files": files,
        "released": incident.released,
        "raw_rows_available": delivery.raw_rows_available,
        "lineage_available": delivery.lineage_available,
    }


def check_to_explain(found: dict) -> str:
    """The check with the most new failing rows. The row-count check comes before one with fewer
    than five."""
    rule, rows = next(iter(found["new_rows"].items()), ("", 0))
    few = rows < MIN_BAD_ROWS and found["short_or_missing_files"]
    return rules.BATCH_ROW_COUNT_RULE if few else rule


# --- Checking a file of cases


def problems(case: dict) -> list[str]:
    """What is wrong with the form of a case. It does not judge the answer."""
    if set(case) != CASE_FIELDS:
        return [f"needs exactly these fields: {', '.join(sorted(CASE_FIELDS))}"]
    expected = case["expected"]
    if set(expected) != {"failed_rule", "root_cause", "upstream_table"}:
        return ["expected needs failed_rule, root_cause and upstream_table"]
    found = []
    refused = expected["root_cause"] == NOT_ENOUGH
    if not refused and expected["root_cause"] not in CAUSES:
        found.append("root_cause is not a known cause")
    if expected["upstream_table"] not in (("",) if refused else TABLES):
        found.append("upstream_table must be a known table, or empty for not enough evidence")
    if not all(str(case[f] or "").strip() for f in ("story", "why")):
        found.append("story and why must be filled in")
    try:
        explained = check_to_explain(facts(incidents.parse(case["id"], case["incident"])))
    except (ValueError, KeyError, TypeError) as error:
        return [*found, f"the incident cannot be built: {type(error).__name__}: {error}"]
    if explained != expected["failed_rule"]:
        found.append(f"failed_rule is {expected['failed_rule']}, but the data gives {explained}")
    return found


def problems_in_set(cases: list[dict]) -> list[str]:
    """Problems across a held-out set: one case per cause, and six that must be refused."""
    causes = Counter(c["expected"]["root_cause"] for c in cases)
    found = []
    if causes != {**dict.fromkeys(CAUSES, 1), NOT_ENOUGH: 6}:
        found.append("needs one case for each of the six causes and six for not enough evidence")
    for name, values in (
        ("id", [c["id"] for c in cases]),
        ("seed", [c["incident"]["seed"] for c in cases]),
    ):
        if len(set(values)) != len(values):
            found.append(f"each {name} must be used once")
    return found


# --- Printing


def show(case: dict) -> None:
    incident = incidents.parse(case["id"], case["incident"])
    found = facts(incident)
    print(f"\n=== {case['id']}  ({incident.days} days, our code released: {incident.released})")
    print("Check to explain:", check_to_explain(found) or "none, nothing fails")
    print("New failing rows by check:", found["new_rows"] or "none")
    for rule, files in found["new_rows_by_file"].items():
        print(f"  {rule}: " + ", ".join(f"{f}: {n}" for f, n in sorted(files.items())))
    if lines := found["examples"].get(check_to_explain(found)):
        print("Some of the rows that fail this check, as they arrived:")
        print("\n".join(f"  {line}" for line in lines))
    print("Old failing rows by check:", found["old_rows"] or "none")
    print("New short or missing files:", found["short_or_missing_files"] or "none")
    for name in ("raw_rows_available", "lineage_available"):
        if not found[name]:
            print(f"{name}: no")
    print("Files that are not one normal load:")
    odd = [
        f
        for f in found["files"]
        if f["loads"] != 1 or f["same_content_as"] or f["status"] != "normal"
        if f["day"] == NEWEST or f["status"] != batch_sizes.NO_HISTORY or f["loads"] != 1
    ]
    odd += [f for f in found["files"] if f["file"] != f"{f['source']}.csv" and f not in odd]
    for f in odd:
        usual = f"usual {f['usual_rows']:.0f}" if f["usual_rows"] else "usual unknown"
        same = f", same rows as {f['same_content_as']}" if f["same_content_as"] else ""
        print(
            f"  {f['source']} {f['day']} {f['file']}: {f['rows']} rows ({usual}: {f['status']}), "
            f"loaded {f['loads']} times{same}"
        )
    expected = (case.get("expected") or {}).get("failed_rule")
    if expected and expected != check_to_explain(found):
        print(f"MISMATCH: the case expects {expected}")


def show_events() -> None:
    for name, function in incidents.EVENTS.items():
        parameters = [str(p) for p in inspect.signature(function).parameters.values()][1:]
        print(f"\n{name}({', '.join(p.replace(chr(39), '') for p in parameters)})")
        print("   " + re.sub(r"\s+", " ", inspect.getdoc(function)))
    print("\nFormats for dates:", ", ".join(incidents.DATE_FORMATS), f"or {incidents.EMPTY}")
    print("Formats for amounts:", " | ".join(incidents.AMOUNT_FORMATS), f"or {incidents.EMPTY}")
    print("Formats for policy_id:", ", ".join(incidents.ID_FORMATS), f"or {incidents.EMPTY}")
    print("Bugs:", "; ".join(f"{k} ({v})" for k, v in incidents.BUGS.items()))
    print("Faults:", ", ".join(incidents.FAULTS))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show what an incident looks like in the data.")
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("case", nargs="*", help="Only these case IDs")
    parser.add_argument("--check", action="store_true", help="Only say whether the file is valid")
    parser.add_argument("--events", action="store_true", help="List the events you can use")
    args = parser.parse_args(argv)
    if args.events:
        show_events()
        return 0
    if args.file is None:
        parser.error("give a YAML file with cases, or --events")
    try:
        cases = yaml.safe_load(args.file.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        # The message would show the lines around the mistake.
        mark = getattr(error, "problem_mark", None)
        print("not valid YAML" + (f", near line {mark.line + 1}" if mark else ""))
        return 1
    if args.check:
        # The problem itself can give away what is in a held-out case.
        found = [f"{c.get('id')}: not valid" for c in cases if problems(c)]
        found = found or problems_in_set(cases)
        print("\n".join(found) or f"{len(cases)} cases, all valid")
        return bool(found)
    for case in cases:
        if not args.case or case["id"] in args.case:
            show(case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
