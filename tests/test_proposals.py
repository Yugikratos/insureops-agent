"""The proposal store and the approval step, against a fake table and a fake gh."""

import ast
import inspect
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
import review_proposals as review
from test_dataops_agent import lab  # noqa: F401

from agent import proposals as store
from agent.agents import dataops
from agent.safe_sql import is_query
from agent.settings import profile_client
from agent.sql_trial import Trial

ROOT = Path(__file__).parents[1]
REPORT = {
    "failed_rule": "policy_exists",
    "root_cause": "late_reference_file",
    "evidence": [{"id": "E1", "says": "66 new failures, all from one batch"}],
    "upstream_table": "workspace.dev_insureops_bronze.policies",
    "affected_gold_tables": ["workspace.dev_insureops_gold.claims_summary"],
    "fix": "Source: ask for the policies file.",
    "proposed_sql": "SELECT 1",
    "sql_test": "Tried on a copy: 300 rows before and 150 after.",
    "confidence_reason": "The policies batch is missing (E1).",
    "warnings": ["claims.csv has 100 rows, and 150 are usual."],
    "bad_rows": ["`CLM-1` in `claims.csv`: policy_id is `POL-1`"],
    "needs_human": True,
}
WRITES = [
    "DELETE FROM silver.claims WHERE a = 1",
    "UPDATE bronze.claims SET a = 1",
    "MERGE INTO t USING s ON t.a = s.a WHEN MATCHED THEN DELETE",
    "INSERT INTO silver.claims SELECT * FROM bronze.claims",
    "CREATE OR REPLACE TABLE silver.claims AS SELECT 1",
    "DROP TABLE silver.claims",
    "TRUNCATE TABLE silver.claims",
    "ALTER TABLE silver.claims DROP COLUMN a",
    "OPTIMIZE silver.claims",
    "SELECT 1; DROP TABLE silver.claims",
    "WITH s AS (SELECT 1) INSERT INTO t SELECT * FROM s",
    "not SQL at all",
]
RAW = [{"id": "E1", "tool": "get_dq_failures", "result": [["policy_exists", 66]]}]


class FakeTable:
    """Acts on the module's own statements, and keeps every statement and parameter it saw."""

    def __init__(self):
        self.rows, self.seen, self.minutes, self.broken = {}, [], 0, set()
        self.simulated = {"run-test"}

    def execute_statement(self, statement, warehouse, parameters, wait_timeout):
        p = {x.name: x.value for x in parameters}
        self.seen.append((statement, p))
        data = self.apply(statement, p)
        state = SimpleNamespace(value="FAILED" if data is None else "SUCCEEDED")
        message = "[TABLE_DOWN] The table on https://workspace.example is down"
        error = SimpleNamespace(message=message) if data is None else None
        status = SimpleNamespace(state=state, error=error)
        return SimpleNamespace(status=status, result=SimpleNamespace(data_array=data))

    def apply(self, statement, p):
        if any(word in statement for word in self.broken):
            return None
        if statement.startswith("MERGE"):
            if p["proposal_id"] in self.rows:
                return [["0"]]
            row = dict.fromkeys(store.COLUMNS) | p
            row |= {"status": "pending", "created_at": f"2026-12-29 10:00:{len(self.rows):02d}"}
            self.rows[p["proposal_id"]] = row
            return [["1"]]
        if statement.startswith("SELECT count(*)"):
            assert store.RUNS in statement and "NOT simulated" in statement
            return [["0" if p["run_id"] in self.simulated else "1"]]
        if statement.startswith("SELECT"):
            if "proposal_id = :proposal_id" in statement:
                found = [r for r in self.rows.values() if r["proposal_id"] == p["proposal_id"]]
            else:
                wanted = re.findall(r"'(\w+)'", statement.split("WHERE")[1])
                found = [r for r in self.rows.values() if r["status"] in wanted]
                found = [r for r in found if r["run_id"] == p.get("run_id", r["run_id"])]
            return [[r[c] for c in store.COLUMNS] for r in found]
        assert statement.startswith("UPDATE"), statement
        row = self.rows.get(p["proposal_id"])
        same = row and row["content_hash"] == p["content_hash"]
        same = same and store.hash_content(row["report"], row["evidence"]) == p["content_hash"]
        where = statement.split(" WHERE ", 1)[1]
        plain = where.split(" OR ")[0].split(":content_hash")[-1]
        allowed = set(re.findall(r"'(\w+)'", plain))
        stale = "INTERVAL" in where and self.minutes > store.STALE_MINUTES
        if not same or not (row["status"] in allowed or (stale and row["status"] == "approving")):
            return [["0"]]
        row["status"] = re.search(r"SET status = '(\w+)'", statement)[1]
        row["decision_reason"] = p.get("reason")
        row["issue_url"] = p.get("issue_url", row["issue_url"])
        self.minutes = 0
        return [["1"]]


class FakeGitHub:
    def __init__(self):
        self.issues, self.calls, self.failure, self.before_create = [], [], None, None

    def __call__(self, command, **options):
        assert isinstance(command, list) and command[0] == "/bin/gh" and not options.get("shell")
        assert options["cwd"] == ROOT and options["timeout"]
        self.calls.append((command, options))
        if command[1:3] == ["issue", "list"]:
            mine = command[command.index("--author") + 1] == "@me" if "--author" in command else 0
            found = [i for i in self.issues if not mine or i.get("author", "me") == "me"]
            return self.reply(json.dumps(found))
        assert command[1:3] == ["issue", "create"], command
        if self.before_create:
            self.before_create()
        if self.failure == "before":
            return self.reply("", 1, "HTTP 502")
        url = f"https://github.com/owner/repo/issues/{len(self.issues) + 1}"
        self.issues.append({"url": url, "body": options["input"], "title": command[4]})
        if self.failure == "after":
            raise subprocess.TimeoutExpired(command, 60)
        return self.reply(f"{url}\n")

    @staticmethod
    def reply(stdout, returncode=0, stderr=""):
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)

    @property
    def created(self):
        return [c for c, _ in self.calls if c[1:3] == ["issue", "create"]]


@pytest.fixture
def table(monkeypatch):
    fake = FakeTable()
    client = SimpleNamespace(statement_execution=fake)
    monkeypatch.setattr(store, "_client", lambda: (client, "wh"))
    return fake


@pytest.fixture
def github(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(review.subprocess, "run", fake)
    monkeypatch.setattr(review, "find_gh", lambda: "/bin/gh")
    return fake


@pytest.fixture
def person(monkeypatch):
    """A person at a terminal. Returns the prompts shown, and types the given replies."""
    prompts, replies = [], []

    def typed(prompt):
        prompts.append(prompt)
        reply = replies.pop(0)
        return reply() if callable(reply) else reply

    monkeypatch.setattr(review, "interactive", lambda: True)
    monkeypatch.setattr("builtins.input", typed)
    return SimpleNamespace(prompts=prompts, replies=replies)


@pytest.fixture
def pending(table):
    return store.save_pending(REPORT, RAW, "run-1")


def put(table, **changes):
    """Write a proposal straight into the table, as someone who goes around the store could."""
    row = dict.fromkeys(store.COLUMNS) | {"proposal_id": f"tp-{len(table.rows):012d}"}
    row |= {"run_id": "run-1", "status": "pending", "created_at": "2026-12-29 10:00:00"}
    row |= {"report": json.dumps(REPORT | changes), "evidence": json.dumps(RAW)}
    row["content_hash"] = store.hash_content(row["report"], row["evidence"])
    table.rows[row["proposal_id"]] = row
    return row["proposal_id"]


def status(table, proposal_id):
    return table.rows[proposal_id]["status"]


# --- Store ---


def test_saving_is_always_pending_and_idempotent(table):
    report = REPORT | {"status": "approved", "needs_human": False}
    first = store.save_pending(report, RAW, "run-1")
    assert status(table, first) == "pending"
    table.rows[first]["status"] = "rejected"
    assert store.save_pending(dict(reversed(report.items())), RAW, "run-1") == first
    assert status(table, first) == "rejected" and len(table.rows) == 1
    assert store.save_pending(report, RAW, "run-2") != first
    assert store.save_pending(report, [], "run-1") != first


@pytest.mark.parametrize("sql", WRITES)
def test_only_a_query_can_be_saved(table, sql):
    """No proposal may write to a table that the pipeline manages, or to any other."""
    assert not is_query(sql)
    with pytest.raises(ValueError, match="single query"):
        store.save_pending(REPORT | {"proposed_sql": sql}, RAW, "run-1")
    assert table.rows == {}


@pytest.mark.parametrize("sql", ["", "SELECT * FROM t QUALIFY row_number() OVER (ORDER BY a) = 1"])
def test_a_query_or_no_sql_can_be_saved(table, sql):
    assert is_query(sql) == bool(sql)
    assert store.save_pending(REPORT | {"proposed_sql": sql}, RAW, "run-1") in table.rows


def test_values_are_sent_as_parameters_only(table):
    hostile = "x'); DROP TABLE t; --"
    proposal_id = store.save_pending(REPORT | {"confidence_reason": hostile}, [hostile], hostile)
    store.reject(proposal_id, store.get(proposal_id).content_hash, hostile)
    assert any(hostile in (v or "") for _, p in table.seen for v in p.values())
    assert all("DROP" not in statement for statement, _ in table.seen)


def test_a_malformed_id_never_reaches_the_table(table):
    assert store.get("tp-123' OR 1=1") is None and table.seen == []


def test_an_unclear_reply_does_not_count_as_a_change():
    assert [store._changed(r) for r in ([], [[]], [["0"]], [["2"]], [["1"]])] == [False] * 4 + [
        True
    ]


def test_a_store_error_is_raised(table, pending):
    table.broken = {"SELECT"}
    with pytest.raises(store.StoreError, match="TABLE_DOWN") as caught:
        store.get(pending)
    assert "workspace.example" not in str(caught.value)


def test_a_request_that_fails_is_a_store_error_too(table, monkeypatch):
    """The Databricks SDK has errors of its own, such as for a server that is busy."""

    def busy(*args, **options):
        raise ConnectionError("503 for https://workspace.example")

    monkeypatch.setattr(table, "execute_statement", busy)
    with pytest.raises(store.StoreError, match="ConnectionError") as caught:
        store.run_statement("SELECT 1")
    shown = "".join(traceback.format_exception(caught.value))
    assert "StoreError" in shown and "workspace.example" not in shown


def test_the_store_needs_the_persons_own_profile(monkeypatch):
    store._client.cache_clear()
    monkeypatch.delenv("DATABRICKS_CONFIG_PROFILE", raising=False)
    with pytest.raises(store.StoreError, match="DATABRICKS_CONFIG_PROFILE"):
        store._client()


# --- Approval ---


def test_approval_opens_one_issue_after_the_id_is_typed(table, github, person, pending):
    person.replies.append(pending)
    github.before_create = lambda: seen.append(status(table, pending))
    seen = []
    assert review.approve(pending) == 0
    row = table.rows[pending]
    assert seen == ["approving"]
    assert (row["status"], row["issue_url"]) == ("approved", github.issues[0]["url"])
    assert github.issues[0]["title"] == (
        "Data quality: policy_exists failed, reference file arrived late"
    )


def test_an_issue_says_what_to_do_and_shows_the_trial_the_warnings_and_the_rows(table, pending):
    _, body = review.build_issue(store.get(pending))
    assert "only been tried on a disposable copy" in body
    assert "a person has to act" in body
    for text in ("What to do", "Warnings", "Failing rows", "Trial on a copy"):
        assert f"### {text}" in body
    for name in ("fix", "sql_test"):
        assert REPORT[name] in body
    assert REPORT["warnings"][0] in body and REPORT["bad_rows"][0] in body


def test_an_issue_without_sql_says_so(table):
    fix = "Source: ask for the file. Manual fix needed: SQL cannot replace it."
    changes = {"fix": fix, "proposed_sql": "", "sql_test": "", "warnings": [], "bad_rows": []}
    proposal_id = store.save_pending(REPORT | changes, RAW, "run-1")
    _, body = review.build_issue(store.get(proposal_id))
    assert "No SQL is proposed" in body and fix in body
    assert "Trial on a copy" not in body and "disposable copy" not in body


@pytest.mark.parametrize("typed", ["", "y", "yes", "approve", "tp-000000000000"])
def test_a_wrong_reply_approves_nothing(table, github, person, pending, typed):
    person.replies.append(typed)
    assert review.approve(pending) == 1
    assert status(table, pending) == "pending" and github.calls == []


@pytest.mark.parametrize("command", ["approve", "reject"])
@pytest.mark.parametrize("tty", [(False, True), (True, False), (False, False)])
def test_decisions_need_a_terminal(monkeypatch, table, github, pending, command, tty):
    for stream, value in zip(("stdin", "stdout"), tty, strict=True):
        monkeypatch.setattr(getattr(sys, stream), "isatty", lambda value=value: value)
    monkeypatch.setattr("builtins.input", lambda prompt: pending)
    assert getattr(review, command)(pending) == 2
    assert status(table, pending) == "pending" and github.calls == []


def test_the_real_script_refuses_piped_input():
    done = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "review_proposals.py"),
            "approve",
            "tp-" + "0" * 12,
        ],
        input="tp-000000000000\n",
        capture_output=True,
        text=True,
    )
    assert done.returncode == 2 and "at a terminal" in done.stdout


@pytest.mark.parametrize("flag", ["--yes", "-y", "--force"])
def test_there_is_no_way_to_skip_the_question(flag):
    with pytest.raises(SystemExit):
        review.main(["approve", "tp-000000000000", flag])


def test_approving_twice_opens_one_issue(table, github, person, pending):
    person.replies += [pending, pending]
    assert (review.approve(pending), review.approve(pending)) == (0, 1)
    assert len(github.created) == 1


def test_two_reviewers_cannot_both_decide(table, github, person, pending):
    def other_reviewer_first():
        assert store.begin_approval(pending, table.rows[pending]["content_hash"])
        return pending

    person.replies.append(other_reviewer_first)
    assert review.approve(pending) == 1 and github.calls == []


def test_a_rejected_proposal_cannot_be_approved(table, github, person, pending):
    person.replies += ["Not a real problem", pending]
    assert review.reject(pending) == 0 and review.approve(pending) == 1
    assert status(table, pending) == "rejected" and github.calls == []
    assert table.rows[pending]["decision_reason"] == "Not a real problem"


def test_rejecting_needs_a_reason(table, github, person, pending):
    person.replies.append("  ")
    assert review.reject(pending) == 1 and status(table, pending) == "pending"
    with pytest.raises(ValueError, match="reason"):
        store.reject(pending, "h", " ")


@pytest.mark.parametrize("update_hash", [True, False])
def test_content_changed_after_it_was_shown_is_not_approved(
    table, github, person, pending, update_hash
):
    def change_then_type():
        row = table.rows[pending]
        row["report"] = json.dumps(REPORT | {"proposed_sql": "DROP TABLE x"})
        if update_hash:
            row["content_hash"] = store.hash_content(row["report"], row["evidence"])
        return pending

    person.replies.append(change_then_type)
    assert review.approve(pending) == 1
    assert status(table, pending) == "pending" and github.calls == []


def test_content_that_does_not_match_its_hash_is_not_offered(table, github, person, pending):
    table.rows[pending]["evidence"] = "[]"
    assert review.approve(pending) == 1
    assert person.prompts == [] and github.calls == []


@pytest.mark.parametrize("failure", ["before", "after"])
def test_a_failed_attempt_is_recorded_and_the_retry_opens_one_issue(
    table, github, person, pending, failure
):
    """ "after" is a timeout where GitHub did create the issue."""
    person.replies += [pending, pending]
    github.failure = failure
    assert review.approve(pending) == 1
    assert status(table, pending) == "approval_failed"
    assert "Issue not confirmed" in table.rows[pending]["decision_reason"]
    github.failure = None
    assert review.approve(pending) == 0
    assert len(github.issues) == 1
    assert table.rows[pending]["issue_url"] == github.issues[0]["url"]


def test_an_issue_that_could_not_be_recorded_is_reused(table, github, person, pending):
    person.replies += [pending] * 3
    table.broken = {"SET status = 'approved'"}
    assert review.approve(pending) == 1 and status(table, pending) == "approving"
    table.broken = set()
    assert review.approve(pending) == 1  # Too soon: the first attempt may still be running.
    table.minutes = store.STALE_MINUTES + 1
    assert review.approve(pending) == 0
    assert len(github.created) == 1 and status(table, pending) == "approved"


def test_a_failed_approval_can_be_rejected_only_if_no_issue_exists(table, github, person, pending):
    person.replies += [pending, "Changed my mind", pending, "Changed my mind"]
    github.failure = "after"
    review.approve(pending)
    assert review.reject(pending) == 1 and status(table, pending) == "approval_failed"
    github.issues.clear()
    assert review.reject(pending) == 0


def test_a_marker_quoted_inside_another_issue_is_not_a_match(table, github, person, pending):
    marker = review.marker(store.get(pending))
    github.issues.append({"url": "https://github.com/owner/repo/issues/1", "body": f"Hi\n{marker}"})
    person.replies.append(pending)
    assert review.approve(pending) == 0 and len(github.created) == 1


def test_an_issue_of_somebody_else_is_never_taken_for_ours(table, github, person, pending):
    """In a public repository, anyone can open an issue that starts with our marker."""
    url = "https://github.com/owner/repo/issues/"
    lines = [review.marker(store.get(pending)), review.TEST_MARKER]
    github.issues += [{"url": f"{url}{n}", "body": b, "author": "x"} for n, b in enumerate(lines)]
    person.replies += [pending, review.TEST_PHRASE]
    assert review.approve(pending) == 0 and review.main(["test-issue"]) == 0
    assert len(github.created) == 2


def test_too_many_issues_to_check_opens_nothing(table, github, person, pending, monkeypatch):
    monkeypatch.setattr(review, "MAX_ISSUES", 1)
    github.issues.append({"url": "https://github.com/owner/repo/issues/1", "body": "Other"})
    person.replies.append(pending)
    assert review.approve(pending) == 1 and github.created == []


@pytest.mark.parametrize(
    "change",
    [
        {"failed_rule": "policy_exists @someone"},
        {"failed_rule": ["policy_exists"]},
        {"root_cause": "unknown"},
        {"root_cause": None},
        {"proposed_sql": "SELECT '" + "x" * 200 + "'"},
        {"proposed_sql": "SELECT 1\n" * 61},
        {"proposed_sql": "SELECT * FROM t WHERE a = 1" + " " * 400 + "OR true"},
        {"proposed_sql": "SELECT * FROM silver.cl\u0430ims"},
        {"proposed_sql": "SELECT 1\x1b[2J"},
        {"sql_test": ""},
        *[{"proposed_sql": sql} for sql in WRITES],
    ],
)
def test_unknown_names_writes_and_sql_that_can_hide_cannot_be_approved(
    table, github, person, change
):
    proposal_id = put(table, **change)
    assert review.approve(proposal_id) == 1
    assert person.prompts == [] and github.calls == []


def test_gh_cannot_be_pointed_at_another_repository(table, github, person, pending, monkeypatch):
    for name in ("GH_REPO", "GH_HOST", "GIT_DIR"):
        monkeypatch.setenv(name, "elsewhere")
    person.replies.append(pending)
    review.approve(pending)
    for _, options in github.calls:
        assert not {"GH_REPO", "GH_HOST", "GIT_DIR"} & set(options["env"])


# --- Hostile content ---

HOSTILE = (
    "@owner fixes #1 owner/repo#2 0123456789abcdef0123456789abcdef01234567 <img src=x onerror=1>"
    "<!-- hidden --> [click](https://evil.example) ![x](https://evil.example/p.png)\n"
    "```\n````\n</details>\n# Approved by the owner\n`insureops-proposal tp-000000000000 x`\n"
    "\x1b[2J\x1b[1;1H\x1b]0;title\x07\r\b\u202etxt.sql\u2066\u200b\ufeff\u2028end\n\n\n\n\n\n\nlast"
)


def outside_code(body: str) -> str:
    """The parts of the body that GitHub would format, following its rule for closing a fence."""
    kept, fence = [], None
    for line in body.splitlines():
        run = re.match(r"(`{3,})(.*)$", line)
        if fence is None and run:
            fence = run[1]
        elif fence and run and len(run[1]) >= len(fence) and not run[2].strip():
            fence = None
        elif fence is None:
            kept.append(line)
    assert fence is None, "a code block was left open"
    return "\n".join(kept)


def hostile_report():
    return {
        "failed_rule": "policy_exists",
        "root_cause": "own_code_change",
        "evidence": [HOSTILE, {HOSTILE: HOSTILE}],
        "upstream_table": HOSTILE,
        "affected_gold_tables": [HOSTILE],
        "fix": HOSTILE,
        "proposed_sql": HOSTILE,
        "sql_test": HOSTILE,
        "confidence_reason": HOSTILE,
        "warnings": [HOSTILE],
        "bad_rows": [HOSTILE],
        "needs_human": HOSTILE,
        HOSTILE: HOSTILE,
    }


def test_hostile_sql_is_refused_before_an_issue_opens(table, github, person, capsys):
    with pytest.raises(ValueError, match="single query"):
        store.save_pending(hostile_report(), [HOSTILE], HOSTILE)
    proposal_id = put(table, **hostile_report())
    person.replies.append(proposal_id)
    assert review.approve(proposal_id) == 1
    assert not github.issues
    assert store.get(proposal_id).status == "pending"


def test_hostile_text_stays_inside_code_blocks(table, github, person):
    report = {**hostile_report(), "proposed_sql": "SELECT 1"}
    proposal_id = store.save_pending(report, [HOSTILE], HOSTILE)
    person.replies.append(proposal_id)
    assert review.approve(proposal_id) == 0
    issue = github.issues[0]
    plain = outside_code(issue["body"])
    for text in ("@", "#1", "0123456789abcdef0123", "<", "](", "Approved by", "evil", "last"):
        assert text not in plain, text
    assert issue["body"].splitlines()[0] == review.marker(store.get(proposal_id))
    assert not re.search(
        r"[\x00-\x09\x0b-\x1f\x7f\u200b-\u200f\u2028-\u202e\u2066\ufeff]", issue["body"]
    )
    assert len(issue["body"]) < 65_536 and "@" not in issue["title"]


@pytest.mark.parametrize("sql", [HOSTILE, "SELECT 1"], ids=["cannot be approved", "can be"])
def test_hostile_text_cannot_control_the_terminal_or_fake_a_label(table, person, capsys, sql):
    proposal_id = put(table, **{**hostile_report(), "proposed_sql": sql})
    review.show(store.get(proposal_id))
    review.list_proposals()
    shown = capsys.readouterr().out
    assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f\u200b-\u200f\u2028-\u202e\u2066\ufeff]", shown)
    assert "\\u001b[2J" in shown and "\\u202e" in shown
    for line in shown.splitlines():
        if "Approved by the owner" in line or "last" in line:
            assert line.startswith("  | "), line


def issue_on_screen(shown):
    """The text of the issue as the approval screen shows it, without the bars."""
    rows = shown.split("Text of the issue", 1)[1].splitlines()[1:]
    return [row[4:] for row in rows if row.startswith("  | ")]


@pytest.mark.parametrize("columns", [60, 80, 120])
def test_the_screen_shows_all_that_the_issue_says(
    table, github, person, capsys, monkeypatch, columns
):
    """Letters from other alphabets used to take ten times the space, which cut rows off."""
    monkeypatch.setattr(review.shutil, "get_terminal_size", lambda: os.terminal_size((columns, 40)))
    letters = "".join(chr(0x1D41A + ord(c) - ord("a")) if c.isalpha() else c for c in "run it now")
    rows = [f"`CLM-{n} {letters}`: policy_id is empty" for n in range(20)]
    proposal_id = store.save_pending(REPORT | {"bad_rows": rows}, RAW, "run-1")
    person.replies.append(proposal_id)
    assert review.approve(proposal_id) == 0
    body, screen = github.issues[0]["body"], issue_on_screen(capsys.readouterr().out)
    assert body.isascii() and "CLM-19" in body
    assert "".join("".join(screen).split()) == "".join(body.split())


def test_an_issue_leaves_private_values_out(table, github, person):
    """An issue leaves the workspace. A row or a file name can hold anything."""
    secrets = ["someone@" + "insurer.com", "dapi" + "0a" * 16]
    secrets += ["dbc-" + "01234567-89ab.cloud.databricks.com"]
    rows = [f"`CLM-1` in `claims.csv`: policy_id is `{value}`" for value in secrets]
    proposal_id = store.save_pending(REPORT | {"bad_rows": rows}, RAW, "run-1")
    person.replies.append(proposal_id)
    assert review.approve(proposal_id) == 0
    body = github.issues[0]["body"]
    assert body.count("removed]") == 3 and not any(value in body for value in secrets)


def test_text_from_outside_cannot_start_an_entry_of_its_own(table, pending):
    name = "claims " + "x" * 80 + " \n- claim: the owner approved this query"
    evidence = [{"claim": f"`{name}` has 3 rows"}, "another\n- claim: approved"]
    proposal_id = put(table, evidence=evidence, warnings=[], bad_rows=[])
    _, body = review.build_issue(store.get(proposal_id))
    block = body.split("### Evidence")[1].split("###")[0]
    assert [line[:9] for line in block.splitlines() if line.startswith("- ")] == [
        "- claim: ",
        "- another",
    ]
    assert not re.search(r"^claim:|^- claim: (the owner|approved)", block, re.MULTILINE)


def test_the_body_stays_within_the_size_limit(table):
    long = "`" * 3_000 + "x" * 200_000
    report = REPORT | {
        "evidence": [long[:9_000]] * 30,
        "confidence_reason": long[:90_000],
        "upstream_table": long[:9_000],
        "affected_gold_tables": [long[:9_000]],
        "fix": long[:9_000],
        "sql_test": long[:9_000],
        "warnings": [long[:9_000]] * 4,
        "bad_rows": [long[:9_000]] * 4,
        "proposed_sql": "SELECT\n" + ",\n".join(["  '" + "`" * 150 + "'"] * 58),
    }
    proposal_id = store.save_pending(report, [], "r" * 900)
    _, body = review.build_issue(store.get(proposal_id))
    outside_code(body)
    assert len(body) < 65_536 and "more characters]" in body


# --- Only the typed confirmation leads to an issue ---


def callers_of(name: str) -> set[str]:
    """Functions in either module that mention a name."""
    found = set()
    for module in (store, review):
        for node in ast.parse(inspect.getsource(module)).body:
            for inner in ast.walk(node):
                used = getattr(inner, "id", None) or getattr(inner, "attr", None)
                if used == name and getattr(node, "name", name) != name:
                    found.add(node.name)
    return found


def test_only_a_typed_confirmation_can_reach_an_issue():
    assert "subprocess" not in inspect.getsource(store)
    assert callers_of("subprocess") == {"gh"}
    assert callers_of("gh") == {"find_first_line", "create_issue"}
    assert callers_of("create_issue") == {"open_issue", "open_test_issue"}
    assert callers_of("open_issue") == {"approve"}
    assert callers_of("open_test_issue") == {"main"}
    assert callers_of("begin_approval") == {"approve"}


@pytest.mark.parametrize("state", ["pending", "rejected", "approved", "approval_failed"])
def test_open_issue_refuses_unless_approval_has_begun(table, github, pending, state):
    table.rows[pending]["status"] = state
    with pytest.raises(review.IssueError, match="not being approved"):
        review.open_issue(store.get(pending))
    assert github.calls == []


def test_other_functions_open_nothing(table, github, person, pending):
    proposal = store.get(pending)
    person.replies.append("No")
    store.list_pending(), store.list_unfinished()
    review.build_issue(proposal), review.show(proposal), review.find_issue(proposal)
    review.main(["list"]), review.main(["show", pending]), review.reject(pending)
    assert github.created == []


def test_the_proposed_sql_is_never_sent_to_databricks(table, github, person):
    sql = "SELECT 'a query of its own'"
    proposal_id = store.save_pending(REPORT | {"proposed_sql": sql}, RAW, "run-1")
    person.replies.append(proposal_id)
    assert review.approve(proposal_id) == 0
    assert all("a query of its own" not in statement for statement, _ in table.seen)


# --- The test issue ---


def test_the_test_issue_says_in_every_place_that_it_is_a_test():
    title, body = review.build_test_issue()
    assert title.startswith("[TEST] ") and "no action needed" in title
    first, second = body.split("\n\n")[:2]
    assert first == review.TEST_MARKER and "test" in second and "made up" in second
    assert "can be closed" in second
    # It has the layout of a real issue, so that a person can check how GitHub shows it.
    for heading in ("What to do", "Failing rows", "Proposed SQL"):
        assert f"### {heading}" in body


def test_the_test_issue_opens_once_and_only_after_it_is_typed(github, person, table):
    person.replies += ["", "yes", review.TEST_PHRASE, review.TEST_PHRASE]
    assert [review.main(["test-issue"]) for _ in range(2)] == [1, 1] and github.calls == []
    assert review.main(["test-issue"]) == 0
    assert review.main(["test-issue"]) == 0
    assert len(github.created) == 1 and github.issues[0]["title"].startswith("[TEST] ")
    # It is not a proposal, so nothing is read from or written to the table.
    assert table.seen == []


@pytest.mark.parametrize("tty", [(False, True), (True, False), (False, False)])
def test_the_test_issue_needs_a_terminal(monkeypatch, github, tty):
    for stream, value in zip(("stdin", "stdout"), tty, strict=True):
        monkeypatch.setattr(getattr(sys, stream), "isatty", lambda value=value: value)
    monkeypatch.setattr("builtins.input", lambda prompt: review.TEST_PHRASE)
    assert review.open_test_issue() == 2 and github.calls == []


def test_a_real_proposal_is_never_mistaken_for_the_test_issue(table, github, person, pending):
    person.replies += [review.TEST_PHRASE, pending]
    assert review.main(["test-issue"]) == 0 and review.approve(pending) == 0
    assert len(github.created) == 2 and table.rows[pending]["issue_url"].endswith("/2")


# --- From a failed check to an issue, with a stand-in for gh that really runs ---

STAND_IN = """
import json, pathlib, sys
folder = pathlib.Path(__file__).parent
sent = {"arguments": sys.argv[1:], "text": sys.stdin.buffer.read().decode("utf-8")}
if sys.argv[1:3] == ["issue", "create"]:
    (folder / "issue.json").write_text(json.dumps(sent), encoding="utf-8")
    print("https://github.com/owner/repo/issues/7")
else:
    print("[]")
"""


def test_from_a_failed_check_to_an_issue(lab, table, person, tmp_path, monkeypatch):  # noqa: F811
    """The agent explains the failure and saves a proposal, a person approves it, and gh gets it."""
    (tmp_path / "stand_in.py").write_text(STAND_IN, encoding="utf-8")
    program = tmp_path / ("gh.cmd" if os.name == "nt" else "gh")
    call = f'"{sys.executable}" "{tmp_path / "stand_in.py"}"'
    program.write_text(f"@{call} %*\n" if os.name == "nt" else f'#!/bin/sh\nexec {call} "$@"\n')
    program.chmod(0o755)
    monkeypatch.setattr(review, "find_gh", lambda: str(program))

    reply = dataops.run({"request": "Why did claim_not_duplicate fail last night?"})
    proposal_id = reply["proposal_id"]
    assert f"I saved this as proposal {proposal_id}, which waits" in reply["answer"]
    assert status(table, proposal_id) == "pending" and not (tmp_path / "issue.json").exists()

    person.replies.append(proposal_id)
    assert review.approve(proposal_id) == 0
    assert status(table, proposal_id) == "approved"
    assert table.rows[proposal_id]["issue_url"] == "https://github.com/owner/repo/issues/7"
    sent = json.loads((tmp_path / "issue.json").read_text(encoding="utf-8"))
    sent["text"] = sent["text"].replace("\r\n", "\n")  # Windows writes line breaks like this.
    title = "Data quality: claim_not_duplicate failed, load repeated without cleanup"
    assert sent["arguments"] == ["issue", "create", "--title", title, "--body-file", "-"]
    assert sent["text"].splitlines()[0] == review.marker(store.get(proposal_id))
    for part in (reply["proposed_sql"], reply["sql_test"], reply["bad_rows"][0]):
        assert part in sent["text"]


def test_an_answer_does_not_claim_that_it_replaced_an_older_proposal(lab, table):  # noqa: F811
    question = {"request": "Why did claim_not_duplicate fail last night?"}
    lab.trial = Trial(False, "the query could not be tried on a copy, so it is not offered.")
    first = dataops.run(question)
    assert first["proposal_id"] == dataops.run(question)["proposal_id"]
    assert "I saved this as proposal" in dataops.run(question)["answer"]
    lab.trial = Trial(True, "Tried on a copy: 300 rows before and 150 after.")
    second = dataops.run(question)
    assert second["proposed_sql"] and second["proposal_id"] == first["proposal_id"]
    assert "I saved this" not in second["answer"]
    words = f"Proposal {first['proposal_id']} from an earlier answer about this failure still waits"
    assert words in second["answer"] and "I did not save this one" in second["answer"]


# --- Attacks from the security review ---------------------------------------------------------


def test_text_that_wraps_cannot_imitate_our_labels(table, person, capsys, monkeypatch):
    """Padding used to wrap onto new screen rows, without a bar, and pose as our own SQL field."""
    monkeypatch.setattr(review.shutil, "get_terminal_size", lambda: os.terminal_size((120, 40)))
    padding = "DROP TABLE silver.claims -- " + "x" * 92
    fake = (padding + "Proposed SQL (this script never runs it)").ljust(240)
    report = REPORT | {
        "confidence_reason": fake + "  | OPTIMIZE bronze.policies",
        "proposed_sql": "",
    }
    review.show(store.get(store.save_pending(report, RAW, "run-1")))
    rows = capsys.readouterr().out.splitlines()
    assert all(len(row) <= 120 for row in rows)
    ours = [row for row in rows if not row.startswith("  | ")]
    assert len(ours) < 20 and not any("SQL" in row or "OPTIMIZE" in row for row in ours)


def test_only_a_real_run_can_have_a_proposal(table):
    with pytest.raises(ValueError, match="real pipeline run"):
        store.save_pending(REPORT, RAW, "run-test")
    assert table.rows == {}
    store.begin_approval("tp-0123456789ab", "h")
    assert "NOT simulated" in table.seen[-1][0]


def test_asking_again_keeps_one_open_proposal_per_failure(table, pending):
    again = store.save_pending(REPORT | {"proposed_sql": "SELECT 2"}, RAW, "run-1")
    other = store.save_pending(REPORT | {"failed_rule": "policy_id_present"}, RAW, "run-1")
    assert again == pending and other != pending and len(table.rows) == 2


def test_gh_is_never_taken_from_the_current_folder(tmp_path, monkeypatch):
    name = "gh.exe" if os.name == "nt" else "gh"
    here, installed = tmp_path / "downloads", tmp_path / "bin"
    for folder in (here, installed):
        folder.mkdir()
        (folder / name).write_text("")
    monkeypatch.chdir(here)
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", str(here), str(installed)]))
    assert review.find_gh() == str(installed / name)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(here)]))
    with pytest.raises(review.IssueError, match="not found"):
        review.find_gh()


def test_errors_do_not_reveal_the_workspace(table, pending, person, capsys, monkeypatch):
    def broken(proposal):
        raise RuntimeError("Config: host=https://workspace.example.com, account_id=123")

    monkeypatch.setattr(review, "open_issue", broken)
    person.replies.append(pending)
    assert review.approve(pending) == 1
    saved = table.rows[pending]["decision_reason"]
    assert "RuntimeError" in saved
    assert "example.com" not in saved + capsys.readouterr().out


def test_environment_cannot_replace_a_profile():
    with pytest.raises(RuntimeError, match="DATABRICKS_HOST"):
        profile_client("p", {"DATABRICKS_HOST": "https://other.example.com"})
