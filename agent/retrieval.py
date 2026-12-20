"""Find the policy sections for a question."""

from __future__ import annotations

from tools.search_policies import PolicyChunk, search_policies

TOP_K = 5


def retrieve(question: str) -> list[PolicyChunk]:
    """Return the best sections for a question, best first."""
    return search_policies(question, TOP_K)
