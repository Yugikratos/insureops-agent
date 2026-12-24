"""State shared by the supervisor and the agents."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

AgentName = Literal["analyst", "policy", "dataops"]


class RoutePlan(TypedDict):
    agents: list[AgentName]
    reason: str


def merge_results(left: dict, right: dict) -> dict:
    """Let agents that run in parallel each add their own result."""
    return {**(left or {}), **(right or {})}


class AgentState(TypedDict, total=False):
    request: str
    plan: RoutePlan
    # Each agent's full structured output, by agent name.
    results: Annotated[dict[str, dict], merge_results]
    answer: str
    refused: bool
