"""Calls the DataOps tools: Unity Catalog functions served by Databricks managed MCP."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import threading
from collections.abc import Mapping
from functools import lru_cache

from agent.safe_text import error_code
from agent.settings import IDENTITIES, WrongIdentity, dataops_settings, profile_client

TOOLS_SCHEMA = dataops_settings().tools_schema
# The only functions this client will call, whatever else the schema or a model may name.
TOOL_NAMES = frozenset(
    {
        "get_dq_failures",
        "profile_batches",
        "compare_with_raw",
        "sample_bad_rows",
        "trace_lineage",
    }
)
ATTEMPTS = 2
# The managed server gives up after 90 seconds. Waiting a little longer means that no call is
# abandoned while the server still works on it: abandoned calls were seen running again and again,
# and new calls then got no answer. One call at a time, for the same reason.
SECONDS_PER_CALL = 120
_one_at_a_time = threading.Lock()

INTEGER_COLUMNS = {
    "failed_rows",
    "new_rows",
    "old_rows",
    "new_batch_dates",
    "rows_in_file",
    "rows_loaded",
    "times_loaded",
    "rows_in_both",
    "good_batches",
    "wrong_in_raw",
    "right_in_raw",
    "not_in_raw",
    "copies_in_same_file",
    "copies_from_another_file",
    "copies_from_another_load",
    "policy_not_sent",
    "strange_policy_ids",
    "rows_like_this",
    "changed_rows",
    "depth",
}
DECIMAL_COLUMNS = {"usual_rows"}
BOOLEAN_COLUMNS = {"code_released_since_last_run", "is_new_batch", "is_new", "raw_is_wrong"}
TEXT_COLUMNS = {
    "run_id",
    "rule",
    "level",
    "checked_table",
    "first_new_batch",
    "last_new_batch",
    "compared_with",
    "entity",
    "batch_date",
    "source_file",
    "claim_id",
    "raw_row",
    "silver_row",
    "copy_of",
    "same_rows_in",
    "load_run_ids",
    "size_status",
    "column_checked",
    "raw_format",
    "usual_format",
    "format_changed_on",
    "readable_as",
    "status",
    "direction",
    "table_name",
}
KNOWN_COLUMNS = INTEGER_COLUMNS | DECIMAL_COLUMNS | BOOLEAN_COLUMNS | TEXT_COLUMNS


class ToolError(RuntimeError):
    """A tool failed, or returned something that is not a complete table of rows.

    The message never repeats what the server wrote, which can hold the workspace address.
    """


def dataops_profile(env: Mapping[str, str] | None = None) -> str:
    """CLI profile of the identity that may only run the DataOps tools."""
    env = os.environ if env is None else env
    return env.get("DATABRICKS_DATAOPS_PROFILE") or IDENTITIES["dataops"]


def functions_server_url(host: str, catalog: str, schema: str) -> str:
    """Managed MCP address that exposes every function in one schema as a tool."""
    return f"{host.rstrip('/')}/api/2.0/mcp/functions/{catalog}/{schema}"


@lru_cache(maxsize=1)
def _client():
    w = profile_client(dataops_profile(), identity=IDENTITIES["dataops"])
    from databricks_mcp import DatabricksMCPClient

    url = functions_server_url(w.config.host, *TOOLS_SCHEMA.split("."))
    return DatabricksMCPClient(server_url=url, workspace_client=w)


def call_tool(name: str, **arguments) -> list[dict]:
    """Run one of the DataOps tools and return its rows."""
    if name not in TOOL_NAMES:
        raise ValueError(
            f"{name} is not a DataOps tool. Use one of: {', '.join(sorted(TOOL_NAMES))}"
        )
    full_name = f"{TOOLS_SCHEMA.replace('.', '__')}__{name}"
    with _one_at_a_time:
        for attempt in range(ATTEMPTS):
            last = attempt + 1 == ATTEMPTS
            try:
                result = asyncio.run(_send(full_name, arguments))
            except WrongIdentity as error:
                raise ToolError(str(error)) from None
            except Exception as error:
                cause = _cause(error)
                # The tools only read, so a failed call is safe to repeat, but not one that the
                # server may still be running.
                if last or cause == "TimeoutError":
                    raise ToolError(f"The tool server could not be reached ({cause}).") from None
                continue
            if last or not _ran_out_of_time(result):
                return parse_result(result)
    raise AssertionError("unreachable")


async def _send(name: str, arguments: dict):
    return await asyncio.wait_for(_client().acall_tool(name, arguments), SECONDS_PER_CALL)


def _cause(error: BaseException) -> str:
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return type(error).__name__


def _ran_out_of_time(result) -> bool:
    """True if the server gave up waiting for compute to run the function."""
    texts = [getattr(c, "text", None) or "" for c in (getattr(result, "content", None) or [])]
    return bool(getattr(result, "isError", False)) and "timed out" in " ".join(texts)


def parse_result(result) -> list[dict]:
    """Turn an MCP tool result into rows, whichever way the server wrote the table.

    Accepts {"columns", "rows"}, {"format": "CSV", "value"}, a list of objects and CSV text.
    Anything else raises ToolError, and so does a cut-off table: a diagnosis must not rest on
    part of the evidence without saying so.
    """
    texts = [c.text for c in (getattr(result, "content", None) or []) if getattr(c, "text", None)]
    text = "\n".join(texts)
    if getattr(result, "isError", False):
        raise ToolError(f"The tool failed ({error_code(text)}).")
    payload = getattr(result, "structuredContent", None) or text
    return [_coerce(row) for row in _rows(payload)]


def _rows(payload) -> list[dict]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return _csv_rows(payload)
    if isinstance(payload, dict):
        if payload.get("error"):
            raise ToolError(f"The tool failed ({error_code(str(payload['error']))}).")
        if payload.get("truncated") or payload.get("is_truncated"):
            raise ToolError("The tool returned only part of its rows.")
        if "columns" in payload and "rows" in payload:
            names = [c["name"] if isinstance(c, dict) else c for c in payload["columns"]]
            return [
                row if isinstance(row, dict) else dict(zip(names, row, strict=True))
                for row in payload["rows"]
            ]
        for key in ("value", "result"):
            if key in payload:
                return _rows(payload[key])
    if isinstance(payload, list) and all(isinstance(row, dict) for row in payload):
        return payload
    raise ToolError("The tool returned something that is not a table.")


def _csv_rows(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text.strip()))
    if not reader.fieldnames or not set(reader.fieldnames) <= KNOWN_COLUMNS:
        raise ToolError("The tool returned something that is not a table.")
    # CSV has no null, so an empty cell is read as one.
    return [{k: v if v != "" else None for k, v in row.items()} for row in reader]


def _coerce(row: dict) -> dict:
    """Give booleans and integers their type. Text columns are left exactly as they are."""

    def value(column: str, cell):
        if not isinstance(cell, str):
            return cell
        if column in BOOLEAN_COLUMNS and cell.lower() in ("true", "false"):
            return cell.lower() == "true"
        if column in INTEGER_COLUMNS:
            try:
                return int(cell)
            except ValueError:
                raise ToolError(f"{column} should be a whole number.") from None
        if column in DECIMAL_COLUMNS:
            try:
                return float(cell)
            except ValueError:
                raise ToolError(f"{column} should be a number.") from None
        return cell

    return {column: value(column, cell) for column, cell in row.items()}
