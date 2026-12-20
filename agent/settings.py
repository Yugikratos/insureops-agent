"""Environment-driven settings for the agents."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

# Both were confirmed callable with tools, or listed as current, in Phase 1.
# See docs/workspace-check.md for the other usable endpoints.
DEFAULT_MODELS = {
    "databricks": "databricks-gpt-oss-120b",
    "claude": "claude-opus-5-5",
}


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMSettings:
        env = os.environ if env is None else env
        provider = (env.get("LLM_PROVIDER") or "databricks").strip().lower()
        if provider not in DEFAULT_MODELS:
            options = ", ".join(DEFAULT_MODELS)
            raise ValueError(f"LLM_PROVIDER must be one of: {options}. Got {provider!r}")
        return cls(provider, DEFAULT_MODELS[provider])
