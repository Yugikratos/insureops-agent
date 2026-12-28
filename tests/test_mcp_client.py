import json
from types import SimpleNamespace

import pytest

from agent import mcp_client
from agent.mcp_client import ToolError, call_tool, dataops_profile, parse_result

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
        (result(json.dumps({"error": "boom"})), "boom"),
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


def test_text_that_looks_like_a_number_or_boolean_stays_text():
    row = {"claim_id": "0012", "raw_row": '{"paid_amount": "1.00"}', "source_file": "true"}
    assert parse_result(result(json.dumps([row]))) == [row]


def test_call_uses_the_full_tool_name(monkeypatch):
    calls = []

    def call(name, arguments):
        calls.append((name, arguments))
        return result("[]")

    monkeypatch.setattr(mcp_client, "_client", lambda: SimpleNamespace(call_tool=call))
    assert call_tool("trace_lineage", table_name="c.s.t") == []
    assert calls == [("workspace__dev_insureops_tools__trace_lineage", {"table_name": "c.s.t"})]


@pytest.mark.parametrize("name", ["python_exec", "drop_everything", "", "GET_DQ_FAILURES"])
def test_only_the_four_tools_can_be_called(monkeypatch, name):
    monkeypatch.setattr(mcp_client, "_client", lambda: pytest.fail("must not connect"))
    with pytest.raises(ValueError, match="not a DataOps tool"):
        call_tool(name)


def test_profile_comes_from_the_environment():
    assert dataops_profile({}) == "insureops-dataops"
    assert dataops_profile({"DATABRICKS_DATAOPS_PROFILE": "other"}) == "other"
