"""LangGraph supervisor: plumbing only. The routing decision is owner-written.

The graph plans a route, runs the chosen agents (in parallel when there are two), then combines
their results into one reply. The whole run is one MLflow trace.
"""

from __future__ import annotations

import mlflow
from mlflow.entities import SpanType

from agent.agents import analyst, dataops, policy
from agent.state import AgentName, AgentState, RoutePlan

AGENTS = {"analyst": analyst.run, "policy": policy.run, "dataops": dataops.run}
REFUSAL = "I can't help with that. I answer questions about claims data and policy documents."
HEADINGS = {"analyst": "From the claims data", "policy": "From the policy documents"}
# Added to the request when several agents share a question. Without it, an agent refuses the
# whole question because it cannot answer the other agent's part.
SHARES = {
    "analyst": "figures from the claims data",
    "policy": "rules and wording from the policy documents",
    "dataops": "data-quality checks and pipeline problems",
}


def route(question: str) -> RoutePlan:
    """Decide which agents should handle a question.

    Input:
        question: the user's message, as typed.

    Output, a RoutePlan with two keys:
        agents: list of agent names to call, from "analyst", "policy" and "dataops".
            - ["analyst"]: needs figures from the gold claims data.
            - ["policy"]: needs a rule or wording from the policy documents.
            - ["analyst", "policy"]: needs both. They run in parallel and are combined.
            - ["dataops"]: about a failed data-quality check or broken pipeline data.
            - []: none of the agents can help, so the supervisor refuses.
        reason: one sentence saying why, which is recorded in the trace.

    evals/golden/routing.yaml has draft cases, scored by routing_accuracy.
    """
    # TODO(owner): write the routing logic. See the ownership rule in CLAUDE.md.
    raise NotImplementedError("Supervisor routing is written by the repository owner")


def check_plan(plan: RoutePlan) -> RoutePlan:
    """Reject unknown agents, so a routing mistake fails clearly instead of being ignored."""
    unknown = [a for a in plan["agents"] if a not in AGENTS]
    if unknown:
        raise ValueError(f"route() returned unknown agents: {', '.join(unknown)}")
    return {"agents": list(dict.fromkeys(plan["agents"])), "reason": plan["reason"]}


def request_for(name: AgentName, state: AgentState) -> str:
    """The user's question, plus the agent's share of it when other agents are also answering."""
    if len(state["plan"]["agents"]) == 1:
        return state["request"]
    return (
        f"{state['request']}\n\n(Answer only the part about {SHARES[name]}. "
        "Another assistant answers the rest, so do not treat it as missing.)"
    )


def run_agent(name: AgentName, state: AgentState) -> dict:
    with mlflow.start_span(name=f"node_{name}", span_type=SpanType.AGENT) as span:
        request = request_for(name, state)
        span.set_inputs({"request": request})
        output = AGENTS[name]({**state, "request": request})
        span.set_outputs(output)
    return {"results": {name: output}}


def combine(state: AgentState) -> dict:
    """Merge the agents' results into one reply. No model is involved, so nothing is reworded.

    One agent: its answer is passed through. Two agents: each answer keeps its own heading, and
    a part that was refused says so. The reply is a refusal only if every part was refused.
    """
    with mlflow.start_span(name="combine", span_type=SpanType.CHAIN) as span:
        results = {name: state["results"][name] for name in AGENTS if name in state["results"]}
        span.set_inputs({"agents": list(results)})
        if not results:
            reply = {"answer": REFUSAL, "refused": True}
        elif len(results) == 1:
            (only,) = results.values()
            reply = {"answer": only["answer"], "refused": only["refused"]}
        else:
            parts = [f"{HEADINGS.get(n, n)}: {r['answer']}" for n, r in results.items()]
            refused = all(r["refused"] for r in results.values())
            reply = {"answer": "\n\n".join(parts), "refused": refused}
        span.set_outputs(reply)
    return reply


def build_graph(route_fn=route):
    """Compile the graph: plan, then the chosen agents, then combine."""
    from langgraph.graph import END, START, StateGraph

    def plan(state: AgentState) -> dict:
        with mlflow.start_span(name="route", span_type=SpanType.CHAIN) as span:
            span.set_inputs({"request": state["request"]})
            chosen = check_plan(route_fn(state["request"]))
            span.set_outputs(chosen)
        return {"plan": chosen, "results": {}}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("combine", combine)
    graph.add_edge(START, "plan")
    for name in AGENTS:
        graph.add_node(name, lambda state, name=name: run_agent(name, state))
        graph.add_edge(name, "combine")
    graph.add_conditional_edges(
        "plan", lambda state: state["plan"]["agents"] or ["combine"], [*AGENTS, "combine"]
    )
    graph.add_edge("combine", END)
    return graph.compile()


def ask(question: str, route_fn=route) -> AgentState:
    """Answer one question through the whole graph, as a single MLflow trace."""
    with mlflow.start_span(name="supervisor", span_type=SpanType.AGENT) as span:
        span.set_inputs({"question": question})
        state = build_graph(route_fn).invoke({"request": question})
        span.set_outputs({k: state[k] for k in ("plan", "answer", "refused")})
    return state
