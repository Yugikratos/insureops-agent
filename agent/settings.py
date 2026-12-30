"""Settings for the agents: the model provider from the environment, search names from config."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

RAG_CONFIG = Path(__file__).parents[1] / "config" / "rag.yml"

# Both were confirmed callable with tools, or listed as current, in Phase 1.
# See docs/workspace-check.md for the other usable endpoints.
DEFAULT_MODELS = {
    "databricks": "databricks-gpt-oss-120b",
    "claude": "claude-opus-5-5",
}


# Rewriting and reranking are simpler than answering, so a smaller model does them. Free Edition
# limits this one to a few calls a minute, so agent/retrieval.py falls back to the main model.
SEARCH_MODELS = {
    "databricks": "databricks-gemma-3-12b",
    "claude": "claude-opus-5-5",
}


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        models: Mapping[str, str] = DEFAULT_MODELS,
    ) -> LLMSettings:
        env = os.environ if env is None else env
        provider = (env.get("LLM_PROVIDER") or "databricks").strip().lower()
        if provider not in DEFAULT_MODELS:
            options = ", ".join(DEFAULT_MODELS)
            raise ValueError(f"LLM_PROVIDER must be one of: {options}. Got {provider!r}")
        return cls(provider, models[provider])


@dataclass(frozen=True)
class RagSettings:
    policy_index: str
    search_query_type: str
    mlflow_experiment: str


ANALYST_CONFIG = RAG_CONFIG.parent / "analyst.yml"


@dataclass(frozen=True)
class AnalystSettings:
    sql_warehouse: str
    gold_schema: str
    glossary_table: str


@lru_cache(maxsize=1)
def analyst_settings() -> AnalystSettings:
    variables = yaml.safe_load(ANALYST_CONFIG.read_text(encoding="utf-8"))["variables"]
    return AnalystSettings(
        **{name: variables[name]["default"] for name in AnalystSettings.__dataclass_fields__}
    )


DATAOPS_CONFIG = RAG_CONFIG.parent / "dataops.yml"


@dataclass(frozen=True)
class DataOpsSettings:
    tools_schema: str
    ops_schema: str
    scratch_schema: str


@lru_cache(maxsize=1)
def dataops_settings() -> DataOpsSettings:
    variables = yaml.safe_load(DATAOPS_CONFIG.read_text(encoding="utf-8"))["variables"]
    return DataOpsSettings(
        **{name: variables[name]["default"] for name in DataOpsSettings.__dataclass_fields__}
    )


# The service principals of the agents (scripts/setup_readonly_principal.py). Each one shares its
# name with a local CLI profile.
IDENTITIES = {"analyst": "insureops-readonly", "dataops": "insureops-dataops"}
# These replace a CLI profile's own values without any warning.
OVERRIDES = ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_CLIENT_ID")


class WrongIdentity(RuntimeError):
    """A profile would act as someone else. The message is safe to show."""


def profile_client(profile: str, env: Mapping[str, str] | None = None, *, identity: str = ""):
    """A workspace client that is certain to use the named profile's identity.

    ``identity`` is the name of the service principal that it must be. Databricks itself is asked,
    because other settings, such as another configuration file, can swap the identity as well.
    """
    env = os.environ if env is None else env
    found = [name for name in OVERRIDES if env.get(name)]
    if found:
        raise WrongIdentity(f"Unset {', '.join(found)}: it would override the profile {profile}.")
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient(profile=profile)
    if identity and w.current_user.me().display_name != identity:
        raise WrongIdentity(f"The profile {profile} does not sign in as {identity}.")
    return w


def readonly_profile(env: Mapping[str, str] | None = None) -> str:
    """CLI profile of the read-only service principal (see scripts/setup_readonly_principal.py)."""
    env = os.environ if env is None else env
    return env.get("DATABRICKS_READONLY_PROFILE") or IDENTITIES["analyst"]


@lru_cache(maxsize=1)
def rag_settings() -> RagSettings:
    """Read the names from the same file the bundle uses, so they cannot drift apart."""
    variables = yaml.safe_load(RAG_CONFIG.read_text(encoding="utf-8"))["variables"]
    return RagSettings(
        **{name: variables[name]["default"] for name in RagSettings.__dataclass_fields__}
    )
