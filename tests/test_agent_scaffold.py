import pytest

from agent import supervisor
from agent.mcp_client import functions_server_url
from agent.settings import LLMSettings


@pytest.mark.parametrize(
    ("env", "provider"),
    [
        ({}, "databricks"),
        ({"LLM_PROVIDER": ""}, "databricks"),
        ({"LLM_PROVIDER": "databricks"}, "databricks"),
        ({"LLM_PROVIDER": " Claude "}, "claude"),
    ],
)
def test_provider_switch(env, provider):
    assert LLMSettings.from_env(env).provider == provider


def test_search_and_answer_models_are_set_separately():
    models = {"databricks": "small", "claude": "other"}
    assert LLMSettings.from_env({}, models).model == "small"
    assert LLMSettings.from_env({"LLM_PROVIDER": "claude"}, models).model == "other"


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        LLMSettings.from_env({"LLM_PROVIDER": "other"})


def test_mcp_url_handles_trailing_slash():
    url = functions_server_url("https://example.com/", "cat", "ops")
    assert url == "https://example.com/api/2.0/mcp/functions/cat/ops"


@pytest.mark.parametrize("name", ["analyst", "policy", "dataops"])
def test_graph_sends_request_to_the_routed_agent(monkeypatch, name):
    for agent in supervisor.AGENTS:
        monkeypatch.setitem(supervisor.AGENTS, agent, lambda state, a=agent: {"answer": a})
    result = supervisor.build_graph(lambda state: name).invoke({"request": "hello"})
    assert result["answer"] == name
