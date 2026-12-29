import asyncio
import json
import traceback
from types import SimpleNamespace

import pytest

from agent import mcp_client
from agent.mcp_client import ToolError, call_tool, dataops_profile, parse_result
from agent.settings import WrongIdentity, profile_client
from tools import run_readonly_sql

ROWS = [
    {"rule": "policy_exists", "new_rows": 66, "code_released_since_last_run": False},
    {"rule": "claim_not_duplicate", "new_rows": None, "code_released_since_last_run": True},
]
AS_TEXT = [["policy_exists", "66", "false"], ["claim_not_duplicate", None, "true"]]
COLUMNS = list(ROWS[0])
CSV = "rule,new_rows,code_released_since_last_run\npolicy_exists,66,false\n"
CSV += "claim_not_duplicate,,true\n"


def result(text=None, **fields):
    content = [] if text is None else [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(**{"content": content, "isError": False} | fields)


@pytest.mark.parametrize(
    "reply",
    [
        result(json.dumps({"columns": COLUMNS, "rows": AS_TEXT})),
        result(json.dumps({"is_truncated": False, "columns": COLUMNS, "rows": AS_TEXT})),
        result(json.dumps({"columns": [{"name": c} for c in COLUMNS], "rows": AS_TEXT})),
        result(json.dumps(ROWS)),
        result(CSV),
        result(json.dumps({"format": "CSV", "value": CSV, "truncated": False})),
        result(structuredContent={"result": ROWS}),
        result("ignored", structuredContent={"columns": COLUMNS, "rows": AS_TEXT}),
    ],
)
def test_every_known_shape_gives_the_same_typed_rows(reply):
    assert parse_result(reply) == ROWS


@pytest.mark.parametrize(
    "reply",
    [
        result(json.dumps({"columns": COLUMNS, "rows": []})),
        result("[]"),
        result("rule,new_rows,code_released_since_last_run\n"),
    ],
)
def test_no_rows(reply):
    assert parse_result(reply) == []


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (result("PERMISSION_DENIED: no", isError=True), "PERMISSION_DENIED"),
        (result(json.dumps({"error": "[DIVIDE_BY_ZERO] 1/0"})), "DIVIDE_BY_ZERO"),
        (result("something new", isError=True), "no error code"),
        (result(json.dumps({"columns": COLUMNS, "rows": [], "truncated": True})), "only part"),
        (result("Something went wrong, sorry"), "not a table"),
        (result("42"), "not a table"),
        (result("[1, 2]"), "not a table"),
        (result(), "not a table"),
        (result(json.dumps([{"new_rows": "many"}])), "whole number"),
    ],
)
def test_anything_else_is_a_clear_error(reply, message):
    with pytest.raises(ToolError, match=message):
        parse_result(reply)


@pytest.mark.parametrize("error", [True, False])
@pytest.mark.parametrize("as_json", [str, lambda t: json.dumps({"error": t}), json.dumps])
def test_an_error_never_repeats_what_the_server_wrote(error, as_json):
    """The message can hold the workspace address, and it ends up in answers and result files."""
    with pytest.raises(ToolError) as caught:
        parse_result(result(as_json("No access for x on https://workspace.example"), isError=error))
    assert "workspace.example" not in str(caught.value)


def test_text_that_looks_like_a_number_or_boolean_stays_text():
    row = {"claim_id": "0012", "raw_row": '{"paid_amount": "1.00"}', "source_file": "true"}
    assert parse_result(result(json.dumps([row]))) == [row]


def test_call_uses_the_full_tool_name(monkeypatch):
    calls = []

    async def call(name, arguments):
        calls.append((name, arguments))
        return result("[]")

    monkeypatch.setattr(mcp_client, "_client", lambda: SimpleNamespace(acall_tool=call))
    assert call_tool("trace_lineage", table_name="c.s.t") == []
    assert calls == [("workspace__dev_insureops_tools__trace_lineage", {"table_name": "c.s.t"})]


@pytest.mark.parametrize("name", ["python_exec", "drop_everything", "", "GET_DQ_FAILURES"])
def test_only_the_dataops_tools_can_be_called(monkeypatch, name):
    monkeypatch.setattr(mcp_client, "_client", lambda: pytest.fail("must not connect"))
    with pytest.raises(ValueError, match="not a DataOps tool"):
        call_tool(name)


def test_profile_comes_from_the_environment():
    assert dataops_profile({}) == "insureops-dataops"
    assert dataops_profile({"DATABRICKS_DATAOPS_PROFILE": "other"}) == "other"


def test_a_setting_that_swaps_the_identity_is_named(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "https://other.example.com")
    mcp_client._client.cache_clear()
    with pytest.raises(ToolError, match="Unset DATABRICKS_HOST") as caught:
        call_tool("get_dq_failures", run_id="run-1")
    assert "example.com" not in str(caught.value)


def test_the_agents_use_their_restricted_identities_only(monkeypatch):
    """Other settings can swap the identity as well, so Databricks is asked who is calling."""
    who = SimpleNamespace(me=lambda: SimpleNamespace(display_name="A person"))
    client = SimpleNamespace(current_user=who)
    monkeypatch.setattr("databricks.sdk.WorkspaceClient", lambda profile: client)
    for module in (mcp_client, run_readonly_sql):
        module._client.cache_clear()
    with pytest.raises(ToolError, match="does not sign in as insureops-dataops"):
        call_tool("get_dq_failures", run_id="run-1")
    with pytest.raises(WrongIdentity, match="does not sign in as insureops-readonly"):
        run_readonly_sql._client()
    who.me = lambda: SimpleNamespace(display_name="insureops-dataops")
    assert profile_client("insureops-dataops", {}, identity="insureops-dataops") is client


class FlakyServer:
    """Gives each outcome in turn: an exception to raise, a result to return, or None to hang."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    async def acall_tool(self, name, arguments):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            await asyncio.sleep(60)
        return outcome


def reply(text, error=False):
    return SimpleNamespace(
        content=[SimpleNamespace(text=text)], isError=error, structuredContent=None
    )


def lost():
    inner = ConnectionError("504 for url https://workspace.example/api")
    return ExceptionGroup("unhandled errors in a TaskGroup", [inner])


ONE_ROW = '{"is_truncated": false, "columns": ["run_id"], "rows": [["run-1"]]}'
OUT_OF_TIME = "Error: Execution timed out after 90 seconds."


@pytest.mark.parametrize("first", [lost(), reply(OUT_OF_TIME, error=True)])
def test_a_lost_call_is_repeated(monkeypatch, first):
    server = FlakyServer(first, reply(ONE_ROW))
    monkeypatch.setattr(mcp_client, "_client", lambda: server)
    assert mcp_client.call_tool("get_dq_failures", run_id="run-1") == [{"run_id": "run-1"}]
    assert server.calls == 2


def test_a_server_that_stays_away_is_a_tool_error_without_its_address(monkeypatch):
    server = FlakyServer(lost(), lost())
    monkeypatch.setattr(mcp_client, "_client", lambda: server)
    with pytest.raises(mcp_client.ToolError, match="ConnectionError") as caught:
        mcp_client.call_tool("trace_lineage", table_name="a.b.c")
    shown = "".join(traceback.format_exception(caught.value))
    assert "ToolError" in shown and "workspace.example" not in shown


def test_an_error_from_the_tool_itself_is_not_repeated(monkeypatch):
    server = FlakyServer(reply("[DIVIDE_BY_ZERO] division by zero", error=True))
    monkeypatch.setattr(mcp_client, "_client", lambda: server)
    with pytest.raises(mcp_client.ToolError, match="DIVIDE_BY_ZERO"):
        mcp_client.call_tool("get_dq_failures", run_id="run-1")
    assert server.calls == 1


def test_a_call_that_never_returns_is_not_sent_again(monkeypatch):
    server = FlakyServer(None, reply(ONE_ROW))
    monkeypatch.setattr(mcp_client, "_client", lambda: server)
    monkeypatch.setattr(mcp_client, "SECONDS_PER_CALL", 0.05)
    with pytest.raises(mcp_client.ToolError, match="TimeoutError"):
        mcp_client.call_tool("get_dq_failures", run_id="run-1")
    assert server.calls == 1
