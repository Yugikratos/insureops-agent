"""LangGraph supervisor: wiring only. The routing decision is owner-written."""

from __future__ import annotations

from agent.agents import analyst, dataops, policy
from agent.state import AgentName, AgentState

AGENTS = {"analyst": analyst.run, "policy": policy.run, "dataops": dataops.run}


def route(state: AgentState) -> AgentName:
    """Choose the agent for this request."""
    # TODO(owner): write the routing logic. See the ownership rule in CLAUDE.md.
    raise NotImplementedError("Supervisor routing is written by the repository owner")


def build_graph(route_fn=route):
    """Compile the graph: supervisor, then exactly one agent, then end."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(AgentState)
    graph.add_node("supervisor", lambda state: {"next_agent": route_fn(state)})
    graph.add_edge(START, "supervisor")
    for name, run in AGENTS.items():
        graph.add_node(name, run)
        graph.add_edge(name, END)
    graph.add_conditional_edges("supervisor", lambda s: s["next_agent"], list(AGENTS))
    return graph.compile()
