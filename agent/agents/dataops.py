"""DataOps agent: triage of failed data-quality expectations (stub).

Planned flow: read failures, trace lineage upstream, sample bad rows, diagnose the
root cause, propose a SQL fix, then wait for a human before opening an issue.
"""

from agent.state import AgentState


def run(state: AgentState) -> AgentState:
    # TODO(owner): write the triage reasoning. See the ownership rule in CLAUDE.md.
    raise NotImplementedError("DataOps triage is written by the repository owner")
