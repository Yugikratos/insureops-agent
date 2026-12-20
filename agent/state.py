"""State shared by the supervisor and the agents."""

from __future__ import annotations

from typing import Literal, TypedDict

AgentName = Literal["analyst", "policy", "dataops"]


class AgentState(TypedDict, total=False):
    request: str
    next_agent: AgentName
    answer: str
    citations: list[dict]
    confidence: str
    refused: bool
    proposed_fix_sql: str
