"""Client for Unity Catalog functions served by Databricks managed MCP (Phase 2 stub)."""

from __future__ import annotations


def functions_server_url(host: str, catalog: str, schema: str) -> str:
    """Managed MCP address that exposes every function in one schema as a tool."""
    return f"{host.rstrip('/')}/api/2.0/mcp/functions/{catalog}/{schema}"


def load_tools(catalog: str, schema: str) -> list:
    """Return the schema's functions as LangChain tools."""
    raise NotImplementedError("Phase 2: connect with databricks-mcp and the CLI profile")
