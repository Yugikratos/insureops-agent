"""Store for DataOps triage proposals: one row per proposal, with its decision.

    pending -> approving -> approved
    pending -> rejected
    approving -> approval_failed -> approving (retry) or rejected

Nothing here opens an issue or runs a proposed query, and only a query can be saved: a statement
that could change a table is refused. Every value goes to Databricks as a named parameter, because
reports and evidence contain text from a model and from data rows. The table is written with the
person's own CLI profile: the agent's identity must have no access to it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from functools import lru_cache

from pydantic import BaseModel

from agent.safe_text import error_code
from agent.settings import WrongIdentity, analyst_settings, dataops_settings, profile_client

TABLE = f"{dataops_settings().ops_schema}.triage_proposals"
RUNS = f"{dataops_settings().ops_schema}.dq_runs"
OPEN = "status IN ('pending', 'approving', 'approval_failed', 'approved')"
COLUMNS = (
    "proposal_id",
    "created_at",
    "run_id",
    "report",
    "evidence",
    "content_hash",
    "status",
    "decided_at",
    "decision_reason",
    "issue_url",
)
ID_PATTERN = re.compile(r"tp-[0-9a-f]{12}")
MAX_CONTENT = 500_000
MAX_REASON = 1_000
# An approval that stopped halfway, for example in a crash, can be taken over after this long.
STALE_MINUTES = 15


class StoreError(RuntimeError):
    """A statement did not run. The message is safe to show: it names the kind of error only."""


class Proposal(BaseModel):
    proposal_id: str
    created_at: str
    run_id: str
    report: str
    evidence: str
    content_hash: str
    status: str
    decided_at: str | None = None
    decision_reason: str | None = None
    issue_url: str | None = None

    @property
    def intact(self) -> bool:
        """Whether the stored content still matches its hash."""
        return hash_content(self.report, self.evidence) == self.content_hash

    def holds(self, report: BaseModel) -> bool:
        """Whether this is the proposal of exactly this report."""
        return self.report == _to_json(report)


def hash_content(report: str, evidence: str) -> str:
    # The stored JSON has no raw line breaks, so a line break separates the two unambiguously.
    return hashlib.sha256(f"{report}\n{evidence}".encode()).hexdigest()


def _to_json(value: object) -> str:
    """One fixed form for the same content, in plain ASCII."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        value = [v.model_dump(mode="json") if isinstance(v, BaseModel) else v for v in value]
    return json.dumps(value, sort_keys=True, default=str, allow_nan=False)


@lru_cache(maxsize=1)
def _client():
    profile = os.environ.get("DATABRICKS_CONFIG_PROFILE")
    if not profile:
        raise StoreError("Set DATABRICKS_CONFIG_PROFILE to your own CLI profile first.")
    try:
        w = profile_client(profile)
    except WrongIdentity as error:
        raise StoreError(str(error)) from None
    name = analyst_settings().sql_warehouse
    return w, next(x.id for x in w.warehouses.list() if x.name == name)


def run_statement(statement: str, timeout_seconds: int = 120, **values: str) -> list[list]:
    """Run a statement that our own code wrote. Values are only ever sent as parameters."""
    try:
        return _run(statement, timeout_seconds, values)
    except StoreError:
        raise
    except Exception as error:
        # The SDK has errors of its own, such as for a lost connection.
        raise StoreError(f"Databricks gave no answer ({type(error).__name__}).") from None


def _run(statement: str, timeout_seconds: int, values: dict[str, str]) -> list[list]:
    from databricks.sdk.service.sql import StatementParameterListItem

    w, warehouse = _client()
    parameters = [StatementParameterListItem(name=k, value=v) for k, v in values.items()]
    api = w.statement_execution
    result = api.execute_statement(statement, warehouse, parameters=parameters, wait_timeout="30s")
    deadline = time.monotonic() + timeout_seconds
    while result.status.state.value in ("PENDING", "RUNNING"):
        if time.monotonic() > deadline:
            api.cancel_execution(result.statement_id)
            raise StoreError(f"The statement took longer than {timeout_seconds} seconds.")
        time.sleep(1)
        result = api.get_statement(result.statement_id)
    if result.status.state.value != "SUCCEEDED":
        message = result.status.error.message if result.status.error else ""
        raise StoreError(f"The statement failed ({error_code(message)}).")
    return (result.result and result.result.data_array) or []


def _changed(rows: list[list]) -> bool:
    """Whether an UPDATE changed exactly one row. An unclear reply counts as no."""
    return bool(rows) and bool(rows[0]) and str(rows[0][0]) == "1"


def create_table_sql() -> str:
    return (
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "proposal_id STRING NOT NULL, created_at TIMESTAMP NOT NULL, run_id STRING NOT NULL, "
        "report STRING NOT NULL, evidence STRING NOT NULL, content_hash STRING NOT NULL, "
        "status STRING NOT NULL, decided_at TIMESTAMP, decision_reason STRING, issue_url STRING) "
        "COMMENT 'Fixes proposed by the DataOps agent, and the decision a person made on each'"
    )


def save_pending(report: BaseModel | dict, evidence: object, run_id: str) -> str:
    """Save a proposal for review and return its id.

    The status is always pending, whatever the report says. A failure that already has a
    proposal which nobody rejected keeps that one, so asking again does not pile up copies.
    Test scenarios are refused, so they can never become a real issue.
    """
    if not run_id:
        raise ValueError("run_id must not be empty")
    if not is_real_run(run_id):
        raise ValueError("Only a recorded, real pipeline run can have a proposal")
    # Imported here, because the job that only creates the table does not install the SQL parser.
    from agent.safe_sql import is_query

    report_json, evidence_json = _to_json(report), _to_json(evidence)
    content = json.loads(report_json)
    if (sql := content.get("proposed_sql")) and not is_query(str(sql)):
        raise ValueError("Only a single query can be proposed, and nothing that changes a table")
    rule = content.get("failed_rule")
    for earlier in _select(f"run_id = :run_id AND {OPEN}", run_id=run_id):
        if json.loads(earlier.report).get("failed_rule") == rule:
            return earlier.proposal_id
    if len(report_json) + len(evidence_json) > MAX_CONTENT:
        raise ValueError(f"The proposal is longer than {MAX_CONTENT} characters")
    content_hash = hash_content(report_json, evidence_json)
    digest = hashlib.sha256(f"{run_id}\n{content_hash}".encode()).hexdigest()
    proposal_id = f"tp-{digest[:12]}"
    run_statement(
        f"MERGE INTO {TABLE} t USING (SELECT :proposal_id AS proposal_id) s "
        "ON t.proposal_id = s.proposal_id WHEN NOT MATCHED THEN INSERT "
        "(proposal_id, created_at, run_id, report, evidence, content_hash, status) VALUES "
        "(:proposal_id, current_timestamp(), :run_id, :report, :evidence, :content_hash, "
        "'pending')",
        proposal_id=proposal_id,
        run_id=run_id,
        report=report_json,
        evidence=evidence_json,
        content_hash=content_hash,
    )
    return proposal_id


def _select(where: str, **values: str) -> list[Proposal]:
    columns = ", ".join(f"CAST({c} AS STRING)" for c in COLUMNS)
    rows = run_statement(
        f"SELECT {columns} FROM {TABLE} WHERE {where} ORDER BY created_at", **values
    )
    return [Proposal(**dict(zip(COLUMNS, row, strict=True))) for row in rows]


def is_real_run(run_id: str) -> bool:
    """Whether this is a recorded run of the real pipeline, and not a test scenario."""
    rows = run_statement(
        f"SELECT count(*) FROM {RUNS} WHERE run_id = :run_id AND NOT simulated", run_id=run_id
    )
    return _changed(rows)


def list_pending() -> list[Proposal]:
    """Proposals that nobody has decided on, oldest first."""
    return _select("status = 'pending'")


def list_unfinished() -> list[Proposal]:
    """Approvals that started but have no recorded issue yet."""
    return _select("status IN ('approving', 'approval_failed')")


def get(proposal_id: str) -> Proposal | None:
    if not ID_PATTERN.fullmatch(proposal_id):
        return None
    found = _select("proposal_id = :proposal_id", proposal_id=proposal_id)
    return found[0] if found else None


# Every decision checks the status and the content that the person was shown, in the same
# statement that changes them. The hash is also computed again from the stored content.
_SAME_CONTENT = (
    "proposal_id = :proposal_id AND content_hash = :content_hash "
    "AND sha2(concat(report, char(10), evidence), 256) = :content_hash"
)


def begin_approval(proposal_id: str, content_hash: str) -> bool:
    """Claim a proposal for approval. False if it was decided, claimed or changed meanwhile."""
    return _changed(
        run_statement(
            f"UPDATE {TABLE} SET status = 'approving', decided_at = current_timestamp(), "
            f"decision_reason = NULL WHERE {_SAME_CONTENT} AND "
            f"run_id IN (SELECT run_id FROM {RUNS} WHERE NOT simulated) AND "
            "(status IN ('pending', 'approval_failed') OR (status = 'approving' AND "
            f"decided_at < current_timestamp() - INTERVAL {STALE_MINUTES} MINUTES))",
            proposal_id=proposal_id,
            content_hash=content_hash,
        )
    )


def finish_approval(proposal_id: str, content_hash: str, issue_url: str) -> bool:
    """Record the issue that was opened for a claimed proposal."""
    return _changed(
        run_statement(
            f"UPDATE {TABLE} SET status = 'approved', decided_at = current_timestamp(), "
            f"issue_url = :issue_url WHERE {_SAME_CONTENT} AND status = 'approving'",
            proposal_id=proposal_id,
            content_hash=content_hash,
            issue_url=issue_url,
        )
    )


def fail_approval(proposal_id: str, content_hash: str, reason: str) -> bool:
    """Record that the issue may not have been opened, so that the approval can be retried."""
    return _changed(
        run_statement(
            f"UPDATE {TABLE} SET status = 'approval_failed', decided_at = current_timestamp(), "
            f"decision_reason = :reason WHERE {_SAME_CONTENT} AND status = 'approving'",
            proposal_id=proposal_id,
            content_hash=content_hash,
            reason=reason[:MAX_REASON],
        )
    )


def reject(proposal_id: str, content_hash: str, reason: str) -> bool:
    """Reject a proposal that is not approved or being approved."""
    if not reason.strip():
        raise ValueError("a rejection needs a reason")
    return _changed(
        run_statement(
            f"UPDATE {TABLE} SET status = 'rejected', decided_at = current_timestamp(), "
            f"decision_reason = :reason WHERE {_SAME_CONTENT} "
            "AND status IN ('pending', 'approval_failed')",
            proposal_id=proposal_id,
            content_hash=content_hash,
            reason=reason.strip()[:MAX_REASON],
        )
    )
