import pytest

from agent import supervisor


@pytest.fixture
def agents(monkeypatch):
    """Replace the agents with fakes. Returns the replies, which a test can change."""
    replies = {n: {"answer": f"{n} says", "refused": False} for n in supervisor.AGENTS}
    for name in supervisor.AGENTS:
        monkeypatch.setitem(supervisor.AGENTS, name, lambda state, n=name: replies[n])
    return replies


def ask(*names):
    return supervisor.ask("Q?", lambda question: {"agents": list(names), "reason": "because"})


@pytest.mark.parametrize("name", ["analyst", "policy", "dataops"])
def test_one_agent_is_passed_through(agents, name):
    state = ask(name)
    assert (state["answer"], state["refused"]) == (f"{name} says", False)
    assert list(state["results"]) == [name]
    assert state["plan"] == {"agents": [name], "reason": "because"}


def test_two_agents_are_combined_under_headings(agents):
    state = ask("policy", "analyst")
    assert state["answer"] == (
        "From the claims data: analyst says\n\nFrom the policy documents: policy says"
    )
    assert set(state["results"]) == {"analyst", "policy"}


def test_combined_reply_is_refused_only_when_every_part_is(agents):
    agents["policy"]["refused"] = True
    assert ask("analyst", "policy")["refused"] is False
    agents["analyst"]["refused"] = True
    assert ask("analyst", "policy")["refused"] is True


def test_agents_sharing_a_question_are_told_their_part(monkeypatch):
    seen = {}

    def fake(name):
        def run(state):
            seen[name] = state["request"]
            return {"answer": "A", "refused": False}

        return run

    for name in supervisor.AGENTS:
        monkeypatch.setitem(supervisor.AGENTS, name, fake(name))
    ask("analyst")
    assert seen == {"analyst": "Q?"}
    ask("analyst", "policy")
    assert "only the part about figures" in seen["analyst"]
    assert "only the part about rules" in seen["policy"]


def test_no_agents_means_a_refusal(agents):
    state = ask()
    assert state["refused"] and state["answer"] == supervisor.REFUSAL


def test_unknown_and_repeated_agents(agents):
    with pytest.raises(ValueError, match="unknown agents: billing"):
        ask("billing")
    assert ask("policy", "policy")["plan"]["agents"] == ["policy"]


def test_routing_is_left_to_the_owner():
    with pytest.raises(NotImplementedError):
        supervisor.route("Q?")
    assert "agents" in supervisor.route.__doc__ and "reason" in supervisor.route.__doc__
