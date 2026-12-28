"""Review the DataOps agent's proposals. Only an approval here opens a GitHub issue.

    .venv\\Scripts\\python.exe scripts\\review_proposals.py list
    .venv\\Scripts\\python.exe scripts\\review_proposals.py show tp-0123456789ab
    .venv\\Scripts\\python.exe scripts\\review_proposals.py approve tp-0123456789ab
    .venv\\Scripts\\python.exe scripts\\review_proposals.py reject tp-0123456789ab

Approving shows the whole proposal and asks you to type its id. That works only in a terminal, and
there is no option to skip it. The proposed SQL is never run. Everything in a proposal is treated
as untrusted, because it comes from a model that read data rows.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pipeline")]

import dq_rules  # noqa: E402
from agent import proposals as store  # noqa: E402
from agent.safe_text import sql_action, sql_problem, visible, wrap  # noqa: E402

CAUSES = {
    "late_reference_file": "reference file arrived late",
    "file_sent_twice": "same file sent twice",
    "load_repeated_without_cleanup": "load repeated without cleanup",
    "source_format_changed": "source changed a format",
    "incomplete_file": "incomplete file",
    "own_code_change": "our own code change",
}
RULES = {
    rule
    for name, rules in vars(dq_rules).items()
    if name.endswith(("_FAIL", "_DROP", "_WARN"))
    for rule in rules
} | {"batch_row_count_normal"}

GH_TIMEOUT_SECONDS = 60
MAX_ISSUES = 1_000
MAX_FIELD = 4_000
MAX_ITEMS = 20
ISSUE_URL = re.compile(r"https://[\w.-]+/[\w.-]+/[\w.-]+/issues/\d+")


class IssueError(RuntimeError):
    """GitHub did not confirm that the issue exists."""


class NotReviewable(ValueError):
    """The proposal cannot be turned into a safe issue."""


# --- Untrusted text ---------------------------------------------------------------------------


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[cut: {len(text) - limit} more characters]"


def fenced(text: object, limit: int = MAX_FIELD) -> str:
    """Untrusted text as a code block, where GitHub ignores mentions, references, links and HTML.

    The fence is longer than any run of backticks inside, so the text cannot close it.
    """
    text = "\n".join(wrap(shorten(visible(text).strip(), limit))) or "(none)"
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def as_line(item: object) -> str:
    """One piece of evidence, which may be plain text or have named fields."""
    if isinstance(item, dict):
        return "; ".join(f"{k}: {v}" for k, v in item.items())
    return str(item)


def as_list(value: object) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


# --- Issue ------------------------------------------------------------------------------------


def read_report(proposal: store.Proposal) -> dict:
    try:
        report = json.loads(proposal.report)
    except ValueError:
        report = None
    if not isinstance(report, dict):
        raise NotReviewable("The stored report is not readable.")
    return report


def marker(proposal: store.Proposal) -> str:
    """First line of the issue. Untrusted text never appears on that line."""
    return f"`insureops-proposal {proposal.proposal_id} {proposal.content_hash}`"


def build_issue(proposal: store.Proposal) -> tuple[str, str]:
    """Title and body. The title uses only our own names for the rule and the cause."""
    report = read_report(proposal)
    rule, cause = report.get("failed_rule"), report.get("root_cause")
    if not isinstance(rule, str) or rule not in RULES:
        raise NotReviewable("The failed rule is not one of ours.")
    if not isinstance(cause, str) or cause not in CAUSES:
        raise NotReviewable(
            "The proposal names no known root cause, so there is nothing to approve."
        )
    sql = str(report.get("proposed_sql") or "")
    if sql_problem(sql):
        raise NotReviewable(f"The proposed SQL cannot be shown safely: {sql_problem(sql)}.")
    evidence = as_list(report.get("evidence"))
    lines = [visible(as_line(e)) for e in evidence[:MAX_ITEMS]]
    if len(evidence) > MAX_ITEMS:
        lines.append(f"[{len(evidence) - MAX_ITEMS} more not shown]")
    sections = [
        marker(proposal),
        "The DataOps agent proposed this and a person approved opening the issue. "
        "**The SQL below has not been run.** Text in code blocks comes from a model and from "
        "data rows: check it before relying on it.",
        f"**Failed rule:** `{rule}`\n**Likely cause:** {CAUSES[cause]}",
        f"### Run\n{fenced(proposal.run_id, 200)}",
        f"### Why\n{fenced(report.get('confidence_reason'))}",
        f"### Evidence\n{fenced(chr(10).join(lines), MAX_FIELD * 3)}",
        f"### Upstream table\n{fenced(report.get('upstream_table'), 300)}",
        "### Affected gold tables\n"
        + fenced("\n".join(map(str, as_list(report.get("affected_gold_tables")))), 1_000),
        f"### Proposed SQL (not run): `{sql_action(sql) if sql else 'none'}`\n"
        # Already checked by sql_problem, so it is shown exactly as it is.
        + (f"```sql\n{sql}\n```" if sql and "`" not in sql else fenced(sql)),
        "The full tool results are in the triage proposals table, not in this issue.",
    ]
    return f"Data quality: {rule} failed, {CAUSES[cause]}", "\n\n".join(sections) + "\n"


def find_gh() -> str:
    """Full path of the GitHub CLI, from PATH only.

    Windows would otherwise look in the current folder first, and run whatever gh.exe is there.
    """
    name = "gh.exe" if os.name == "nt" else "gh"
    here = {Path.cwd().resolve(), ROOT.resolve()}
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        path = Path(folder.strip('"'))
        if path.is_absolute() and path.resolve() not in here and (path / name).is_file():
            return str(path / name)
    raise IssueError("The GitHub CLI (gh) was not found on PATH")


def gh(arguments: list[str], text: str | None = None) -> str:
    """Run the GitHub CLI for the repository of this checkout, without a shell."""
    # These variables could point the command at another repository or host.
    env = {k: v for k, v in os.environ.items() if k not in ("GH_REPO", "GH_HOST")}
    env = {k: v for k, v in env.items() if not k.startswith("GIT_")} | {"GH_PROMPT_DISABLED": "1"}
    try:
        done = subprocess.run(
            [find_gh(), *arguments],
            input=text or "",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GH_TIMEOUT_SECONDS,
            cwd=ROOT,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise IssueError(f"gh did not finish: {type(error).__name__}") from error
    if done.returncode:
        raise IssueError(f"gh failed: {done.stderr.strip()[:300]}")
    return done.stdout


def find_issue(proposal: store.Proposal) -> str | None:
    """URL of the issue already opened for this proposal, open or closed.

    It lists issues rather than searching, because GitHub's search can miss a new issue. Only the
    first line counts, so text quoted inside another issue cannot be mistaken for the marker.
    """
    listing = gh(
        ["issue", "list", "--state", "all", "--limit", str(MAX_ISSUES), "--json", "url,body"]
    )
    try:
        issues = json.loads(listing)
        for issue in issues:
            if issue["body"].split("\n", 1)[0].strip() == marker(proposal):
                if not ISSUE_URL.fullmatch(issue["url"]):
                    raise IssueError("An existing issue has an unexpected address")
                return issue["url"]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise IssueError("gh returned an unreadable list of issues") from error
    if len(issues) >= MAX_ISSUES:
        raise IssueError("There are too many issues to be sure that this one is not already open.")
    return None


def open_issue(proposal: store.Proposal) -> str:
    """Return the proposal's issue, opening it if needed. Refuses unless approval has begun."""
    current = store.get(proposal.proposal_id)
    if (
        current is None
        or current.status != "approving"
        or current.content_hash != proposal.content_hash
        or not proposal.intact
    ):
        raise IssueError("The proposal is not being approved.")
    title, body = build_issue(proposal)
    existing = find_issue(proposal)
    if existing:
        return existing
    output = gh(["issue", "create", "--title", title, "--body-file", "-"], body)
    lines = output.strip().splitlines()
    if not lines or not ISSUE_URL.fullmatch(lines[-1].strip()):
        raise IssueError("gh did not return the address of the new issue")
    return lines[-1].strip()


# --- Terminal ---------------------------------------------------------------------------------


def interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def field(name: str, text: object) -> None:
    """Print untrusted text with a bar on every row, so that it cannot imitate our own labels.

    Rows are cut to fit the window. A longer one would continue at the left edge, without a bar.
    Only plain ASCII is printed, because other characters can be wider or look like letters.
    """
    text = visible(text if text not in (None, "") else "(none)")
    text = text.encode("ascii", "backslashreplace").decode()
    print(f"\n{name}")
    for line in wrap(text, max(20, shutil.get_terminal_size().columns - 6), 80):
        print(f"  | {line}")


def show(proposal: store.Proposal) -> None:
    report = read_report(proposal)
    print("=" * 78)
    print(f"Proposal {proposal.proposal_id}   status: {visible(proposal.status)}")
    try:
        # ASCII output keeps every special character in the raw results as a visible code.
        raw = json.dumps(json.loads(proposal.evidence), indent=2)
    except ValueError:
        raw = proposal.evidence
    field("Raw tool results", raw)
    field("Run", proposal.run_id)
    field("Created", proposal.created_at)
    field("Failed rule", report.get("failed_rule"))
    field("Root cause", report.get("root_cause"))
    field("Why", report.get("confidence_reason"))
    field("Evidence", "\n".join(as_line(e) for e in as_list(report.get("evidence"))))
    field("Upstream table", report.get("upstream_table"))
    gold = as_list(report.get("affected_gold_tables"))
    field("Affected gold tables", "\n".join(map(str, gold)))
    field("Needs a person", report.get("needs_human"))
    known = {"failed_rule", "root_cause", "confidence_reason", "evidence", "upstream_table"}
    known |= {"affected_gold_tables", "needs_human", "proposed_sql"}
    other = {k: v for k, v in report.items() if k not in known}
    if other:
        field("Other fields in the report", json.dumps(other, indent=2))
    sql = str(report.get("proposed_sql") or "")
    field("Proposed SQL (not run, and this script never runs it)", sql)
    if sql_problem(sql):
        print(f"\nWARNING: do not trust this SQL: {sql_problem(sql)}.")
    if proposal.decision_reason:
        field("Last decision note", proposal.decision_reason)
    if proposal.issue_url:
        field("Issue", proposal.issue_url)
    print("=" * 78)


def summary_line(proposal: store.Proposal) -> str:
    try:
        report = read_report(proposal)
    except NotReviewable:
        report = {}
    parts = [proposal.proposal_id, proposal.status, proposal.created_at[:19], proposal.run_id]
    parts += [report.get("failed_rule"), report.get("root_cause")]
    return "  ".join(visible(p).replace("\n", " ")[:60] for p in parts)


def list_proposals() -> int:
    pending, unfinished = store.list_pending(), store.list_unfinished()
    print(f"Waiting for a decision: {len(pending)}")
    for proposal in pending:
        print("  " + summary_line(proposal))
    if unfinished:
        print("Approval started, but no issue is recorded. Approve again to finish:")
        for proposal in unfinished:
            print("  " + summary_line(proposal))
    return 0


def load(proposal_id: str) -> store.Proposal | None:
    proposal = store.get(proposal_id)
    if proposal is None:
        print("There is no proposal with that id.")
    return proposal


def approve(proposal_id: str) -> int:
    if not interactive():
        print("Approving needs a person at a terminal.")
        return 2
    proposal = load(proposal_id)
    if proposal is None:
        return 1
    if proposal.status not in ("pending", "approving", "approval_failed"):
        print(f"This proposal is already {visible(proposal.status)}.")
        return 1
    if not proposal.intact:
        print("The stored content does not match its hash, so it was changed. Not approved.")
        return 1
    show(proposal)
    try:
        title, _ = build_issue(proposal)
    except NotReviewable as error:
        print(f"This proposal cannot be approved: {error}")
        return 1
    sql = str(read_report(proposal).get("proposed_sql") or "")
    kind = (
        f"{sql_action(sql)}, {len(sql.splitlines())} lines, shown in full above" if sql else "none"
    )
    print(f"Proposed SQL: {kind}")
    print(f"Approving opens a GitHub issue titled: {title}")
    if input("Type the proposal id to approve it, or press Enter to stop: ").strip() != proposal_id:
        print("The id does not match. Nothing was approved.")
        return 1
    if not store.begin_approval(proposal.proposal_id, proposal.content_hash):
        print("Not approved: someone else decided on it or is approving it, or it has changed.")
        print(
            f"An approval that stopped halfway can be retried after {store.STALE_MINUTES} minutes."
        )
        return 1
    try:
        url = open_issue(proposal)
    except Exception as error:
        # Other errors can carry hostnames and account IDs, so only their type is kept.
        detail = error if isinstance(error, IssueError) else type(error).__name__
        reason = f"Issue not confirmed: {detail}"
        print(visible(reason))
        try:
            recorded = store.fail_approval(proposal.proposal_id, proposal.content_hash, reason)
        except Exception:
            recorded = False
        if recorded:
            print("Recorded as approval_failed. Approve it again to retry: an issue that was")
            print("opened after all will be found and not opened twice.")
        else:
            print(f"The failure could not be recorded. Retry after {store.STALE_MINUTES} minutes.")
        return 1
    try:
        recorded = store.finish_approval(proposal.proposal_id, proposal.content_hash, url)
    except Exception:
        recorded = False
    print(f"Issue: {visible(url)}")
    if not recorded:
        print("The issue is open, but the approval could not be recorded.")
        print(f"Approve it again after {store.STALE_MINUTES} minutes: the issue will be reused.")
        return 1
    print("Approved.")
    return 0


def reject(proposal_id: str) -> int:
    if not interactive():
        print("Rejecting needs a person at a terminal.")
        return 2
    proposal = load(proposal_id)
    if proposal is None:
        return 1
    if proposal.status not in ("pending", "approval_failed"):
        print(f"This proposal is {visible(proposal.status)}, so it cannot be rejected.")
        return 1
    if proposal.status == "approval_failed":
        try:
            existing = find_issue(proposal)
        except IssueError as error:
            print(f"Could not check whether an issue was opened: {visible(error)}")
            return 1
        if existing:
            print(f"Its issue is already open: {visible(existing)}. Approve again to record it.")
            return 1
    show(proposal)
    reason = input("Reason for rejecting it, or press Enter to stop: ").strip()
    if not reason:
        print("No reason given. Nothing was rejected.")
        return 1
    if not store.reject(proposal.proposal_id, proposal.content_hash, reason):
        print("Not rejected: someone else decided on it, or it has changed.")
        return 1
    print("Rejected. No issue was opened.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review the DataOps agent's proposals.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show what is waiting for a decision")
    for name, text in (
        ("show", "Show one proposal"),
        ("approve", "Show it, ask you to type its id, then open a GitHub issue"),
        ("reject", "Show it and ask for a reason. Opens nothing"),
    ):
        commands.add_parser(name, help=text).add_argument("proposal_id")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    if args.command == "list":
        return list_proposals()
    if args.command == "approve":
        return approve(args.proposal_id)
    if args.command == "reject":
        return reject(args.proposal_id)
    proposal = load(args.proposal_id)
    if proposal is None:
        return 1
    show(proposal)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (store.StoreError, NotReviewable) as error:
        sys.exit(visible(error))
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nStopped.")
    except Exception as error:
        # A traceback or SDK message could show the workspace address.
        sys.exit(f"Failed: {type(error).__name__}")
