# Workspace check

Checked on 2026-12-20 against a Databricks Free Edition workspace, using a CLI profile.
Hostnames, IDs and tokens are left out on purpose.

| Check | Result |
|---|---|
| Databricks CLI | v1.32.0, OAuth profile valid |
| Catalogs | `workspace` (managed), plus `system` and `samples` |
| SQL warehouse | One serverless warehouse, 2X-Small |
| Managed MCP servers | Enabled: the functions and SQL servers both listed their tools |

## Models

Every listed endpoint was called once. Chat models were also given a tool to call.

| Endpoint | Type | Usable | Tool calling |
|---|---|---|---|
| `databricks-gpt-oss-120b` (default) | Chat | Yes | Yes |
| `databricks-gpt-oss-20b` | Chat | Yes | Yes |
| `databricks-qwen35-122b-a10b` | Chat | Yes | Yes |
| `databricks-qwen3-next-80b-a3b-instruct` | Chat | Yes | Yes |
| `databricks-meta-llama-3-3-70b-instruct` | Chat | Yes | Yes |
| `databricks-llama-4-maverick` | Chat | Yes | Yes |
| `databricks-gemma-3-12b` | Chat | Yes | Yes |
| `databricks-meta-llama-3-1-8b-instruct` | Chat | **No**: deprecated, returns 400 | No |
| `databricks-gte-large-en` | Embedding, 1,024 dimensions | Yes | n/a |
| `databricks-bge-large-en` | Embedding, 1,024 dimensions | Yes | n/a |
| `databricks-qwen3-embedding-0-6b` | Embedding, 1,024 dimensions | Yes | n/a |

An endpoint's `READY` state is not proof that it works: the deprecated model also reports
`READY`. One successful tool call shows that the feature works, not how reliable it is.

No Claude model is served in this workspace, so `LLM_PROVIDER=claude` needs an Anthropic
API key. Free Edition also limits outbound internet access to trusted domains, so check that
the Claude API can be reached from a Databricks App before relying on it there.
