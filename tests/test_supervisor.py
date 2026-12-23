import pytest

from agent import supervisor
from agent.supervisor import RouteSignals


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


def test_one_broken_agent_does_not_lose_the_other_answer(agents, monkeypatch):
    def broken(state):
        raise ConnectionError("warehouse down")

    monkeypatch.setitem(supervisor.AGENTS, "analyst", broken)
    state = ask("analyst", "policy")
    assert "ConnectionError" in state["answer"] and "policy says" in state["answer"]
    assert state["refused"] is False


def test_no_agents_means_a_refusal(agents):
    state = ask()
    assert state["refused"] and state["answer"] == supervisor.REFUSAL


def test_unknown_and_repeated_agents(agents):
    with pytest.raises(ValueError, match="unknown agents: billing"):
        ask("billing")
    assert ask("policy", "policy")["plan"]["agents"] == ["policy"]


@pytest.fixture
def routing_model(monkeypatch):
    """Replace the routing model. Returns a function that sets its reply, and its calls."""
    calls = []

    class Model:
        reply = None

        def with_structured_output(self, schema, method):
            assert (schema, method) == (RouteSignals, "json_schema")
            return self

        def invoke(self, messages):
            calls.append(messages)
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply

    model = Model()
    monkeypatch.setattr(supervisor, "get_chat_model", lambda settings: model)

    def reply(figures=False, rule=False, pipeline=False):
        model.reply = RouteSignals(
            reason="because",
            needs_figures=figures,
            needs_policy_rule=rule,
            is_pipeline_problem=pipeline,
        )

    model.set, model.calls = reply, calls
    return model


@pytest.mark.parametrize(
    ("signals", "expected"),
    [
        ({"figures": True}, ["analyst"]),
        ({"rule": True}, ["policy"]),
        ({"figures": True, "rule": True}, ["analyst", "policy"]),
        ({"pipeline": True}, ["dataops"]),
        ({"pipeline": True, "figures": True, "rule": True}, ["dataops"]),
        ({}, []),
    ],
)
def test_code_maps_the_signals_to_agents(routing_model, signals, expected):
    routing_model.set(**signals)
    assert supervisor.route("Q?") == {"agents": expected, "reason": "because"}
    assert routing_model.calls[0][1] == ("user", "Q?")


@pytest.mark.parametrize("word", ["delete", "UPDATE", "Drop", "insert", "alter", "truncate"])
def test_opening_write_command_is_refused_without_the_model(routing_model, word):
    plan = supervisor.route(f"  {word} the claims table")
    assert plan["agents"] == [] and word.lower() in plan["reason"]
    assert routing_model.calls == []


@pytest.mark.parametrize("request_", ["Update the claim amounts", "Drop the claims table"])
def test_real_write_requests_are_still_refused(routing_model, request_):
    assert supervisor.route(request_)["agents"] == []
    assert routing_model.calls == []


@pytest.mark.parametrize(
    "question",
    [
        "Does a policy update change the deductible?",
        "Which claims were hit by the drop in premiums?",
        "Updated totals for the West, please?",
        "Update me on the loss ratio",
        "Update us on open claims",
        "Update on claims in the North?",
        "Drop in premiums last month, how big was it?",
    ],
)
def test_the_same_words_elsewhere_are_routed_normally(routing_model, question):
    routing_model.set(rule=True)
    assert supervisor.route(question)["agents"] == ["policy"]
    assert len(routing_model.calls) == 1


def test_a_failed_model_call_uses_both_agents_and_says_so(routing_model):
    routing_model.reply = TimeoutError("slow")
    plan = supervisor.route("Q?")
    assert plan["agents"] == ["analyst", "policy"]
    assert "failed" in plan["reason"] and "TimeoutError" in plan["reason"]
