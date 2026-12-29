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

## Semantic and gateway features (phase 3)

Checked on 2026-12-24 with one read-only call each. IDs and hostnames are left out.

| Feature | Call | Result |
|---|---|---|
| Unity Catalog metric views | `DESCRIBE FUNCTION measure` on the SQL warehouse | Available. The warehouse runs DBSQL 2026.49 |
| Domains | `databricks domains list-domains` | Available (Public Preview). Only the default General domain exists |
| Glossary (Pages) | `GET /api/2.0/knowledge/pages` | Responds with no pages. Status not confirmed in official docs |
| Unity Ontology / Ontology Manager | `GET /api/2.0/ontology/domains` | 404. No separate API was found. Ontology Manager is a UI over domains and pages, and was not checked |
| Genie One MCP | MCP `initialize` on `/ai-gateway/mcp-services/system.ai.genie_one_mcp` | Available. The old Beta path `/api/2.0/mcp/genie` also still answers, although its documented end of life was 2026-11-30 |
| Unity Gateway | `databricks ai-gateway list-mcp-services` and `list-model-services` | Available. Lists MCP services and the Foundation Model services |

This project uses metric views and a glossary table, because they can be created and queried with
SQL. Domains, Pages and Genie One are not used yet.

## Functions as MCP tools (phase 4)

Checked on 2026-12-29.

| Check | Result |
|---|---|
| Functions server | `/api/2.0/mcp/functions/{catalog}/{schema}` works with an identity that only has `EXECUTE` |
| Normal speed | About 5 seconds per call, 6 to 21 after a quiet spell. The SQL itself takes under a second |
| Sessions | Every call opens its own Spark session, and the server keeps it for about 11 minutes |
| Stalls | With about 20 sessions open, a new call gets no answer until one of them ends. The server then returns "Provisioning resources for function execution" or a 504 |
| Abandoned calls | The query history shows the server running them again for many minutes, which uses up more sessions |
| Function parameters | Cannot be used in `QUALIFY`, or in a subquery inside `EXISTS`. Rank in a subquery, or join |
| Lineage of raw tables | `system.access.table_lineage` lists them with an empty source, because they are loaded from files |
| File paths | The pipeline stores `/Volumes/...` for a file, and a direct read of the same file reports `dbfs:/Volumes/...` |
| Default grants | Every workspace user, including a new service principal, can create tables in `workspace.default` |

No such limit was found in the Databricks documentation. It is measured: in 290 calls on one day, no 10.5
minutes ever held more than 20, and calls became fast again about 11 minutes after a burst. A diagnosis
needs five calls, so three in a row are no problem. The eval runner makes many more, so it sends at most 18
in 11 minutes.

The client sends one call at a time, waits longer than the server does, and does not repeat a call that it gave
up on. Only the eval runner does, up to five times, after pauses of 30 seconds to 4 minutes. If a tool stays unreachable, the agent reports it as unavailable, which is not the same as too little
evidence.
