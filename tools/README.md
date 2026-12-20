# Agent tools

Each `.sql` file defines one Unity Catalog function. Databricks managed MCP exposes every
function in a schema as a tool, so no separate MCP server is needed.

These are stubs: the signatures and comments are in place, and each body returns no rows.
Replace `{{catalog}}` and `{{schema}}` before running them. The bundle does not deploy them yet.

| Function | Purpose | Planned source |
|---|---|---|
| `get_dq_failures` | Failed expectations per rule and update | `pipeline_event_log` in the ops schema |
| `trace_lineage` | Upstream tables of a table | `system.access.table_lineage` |
| `sample_bad_rows` | Example rows that failed a rule | `claims_quarantine` in the silver schema |
| `run_readonly_sql` | Ad hoc read-only query | See the note below |

A Unity Catalog SQL function cannot run a query passed in as text. `run_readonly_sql` will
therefore need either a Python implementation or the managed SQL MCP server restricted to
reads. That choice is open for the next phase.
