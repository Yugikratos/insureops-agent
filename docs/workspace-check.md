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

## AI Search (phase 2)

| Check | Result |
|---|---|
| Endpoint | One standard endpoint, created by the bundle. Free Edition allows no more |
| Index | Delta Sync, triggered, 41 chunks, embedded by `databricks-gte-large-en` |
| Hybrid search | Supported, and used by default. Vector-only search also works |
| First build | About 20 minutes, mostly waiting for the new endpoint's compute |
| Later syncs | A few minutes, even with no changes, because each one starts pipeline compute |

No Free Edition limit blocked this phase. The single endpoint is now in use, so any later index has
to share it.

Hybrid scores are rank-based: the best match scored 1.0 in both test queries. They cannot be used to
tell a good match from a poor one, so refusal is decided by the model and not by a score cut-off.
