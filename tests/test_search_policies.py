import asyncio
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP

from agent.settings import rag_settings
from tools import search_policies as tool


class FakeIndexes:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def query_index(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(result=SimpleNamespace(data_array=self.rows))


@pytest.fixture
def indexes(monkeypatch):
    fake = FakeIndexes([["qm-x/a", "Doc A", "1. First", "Text A", 0.9]])
    monkeypatch.setattr(tool, "_indexes", lambda: fake)
    return fake


def test_returns_chunks_with_source_details(indexes):
    (chunk,) = tool.search_policies("theft", top_k=3)

    assert chunk.model_dump() == {
        "chunk_id": "qm-x/a",
        "doc": "Doc A",
        "section": "1. First",
        "content": "Text A",
        "score": 0.9,
    }
    (call,) = indexes.calls
    assert call["index_name"] == rag_settings().policy_index
    assert (call["query_text"], call["num_results"]) == ("theft", 3)


def test_no_matches_gives_an_empty_list(indexes):
    indexes.rows = None
    assert tool.search_policies("theft") == []


@pytest.mark.parametrize("args", [("  ", 5), ("theft", 0), ("theft", 21)])
def test_bad_arguments_are_rejected_before_searching(indexes, args):
    with pytest.raises(ValueError):
        tool.search_policies(*args)
    assert indexes.calls == []


def test_can_be_registered_as_an_mcp_tool(indexes):
    server = FastMCP("test")
    server.add_tool(tool.search_policies)
    (spec,) = asyncio.run(server.list_tools())

    assert spec.name == "search_policies"
    assert set(spec.inputSchema["properties"]) == {"query", "top_k"}
    assert spec.inputSchema["required"] == ["query"]
    result = asyncio.run(server.call_tool("search_policies", {"query": "theft"}))
    assert "qm-x/a" in str(result)
