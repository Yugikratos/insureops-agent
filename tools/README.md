# Agent tools

## `search_policies`

`search_policies.py` searches the policy documents and returns the best sections with their
document title, section and chunk ID. It takes and returns typed values, so an MCP server can
register it as it is. No server is deployed yet: the Policy agent calls it as a Python function.

## SQL function stubs

Each `.sql` file defines one Unity Catalog function. Databricks managed MCP exposes every
function in a schema as a tool, so no separate MCP server is needed.

These are stubs: the signatures and comments are in place, and each body returns no rows.
Replace `{{catalog}}` and `{{schema}}` before running them. The bundle does not deploy them yet.

| Function | Purpose | Planned source |
|---|---|---|
| `get_dq_failures` | Failed expectations per rule and update | `pipeline_event_log` in the ops schema |
| `trace_lineage` | Upstream tables of a table | `system.access.table_lineage` |
| `sample_bad_rows` | Example rows that failed a rule | `claims_quarantine` in the silver schema |

## Decision: `run_readonly_sql`

A Unity Catalog SQL function cannot run a query passed in as text, so this is a Python tool,
`run_readonly_sql.py`. It takes and returns typed values, so an MCP server can register it. The tool:

1. Parses the text with `sqlglot` and rejects anything it cannot parse.
2. Allows exactly one statement, which must be a `SELECT`.
3. Allows only tables in the gold schema, including inside subqueries and CTEs.
4. Adds `LIMIT 200` if the query has no limit.
5. Runs the query through the SQL Statement Execution API, as an identity whose only data
   permission is `SELECT` on the gold schema.

The parser gives clear errors early. For tables, the grants are the real safeguard: they still hold
if a query gets past the parser. Grants on tables do not cover functions, and Databricks lets every account user
run those in `system.ai`, such as `python_exec`. So for functions the parser is the safeguard.

It therefore uses an allowlist: `MEASURE`, and the aggregate, date, string, maths, conditional, cast and
window functions that the Analyst needs. Any other function is rejected by name. To add one, put it in
`ALLOWED_FUNCTIONS` or `ALLOWED_NAMES`, after checking that it only computes a value from its arguments.

The parser also rejects the pipeline's internal `__` tables. Metric views live in the gold schema, so they
are allowed.

The identity is a service principal, created once by a workspace admin:

```powershell
python scripts/setup_readonly_principal.py --admin-profile insureops
```

The script stores the secret in a local CLI profile, `insureops-readonly`. Set
`DATABRICKS_READONLY_PROFILE` to use another name. The secret expires after 90 days.

`sql_catalog.py` reads the glossary and the gold schema for the Analyst with fixed queries, as the
same identity. The glossary is in the ops schema, so the identity also has `SELECT` on that one table.

## Lineage delay

`system.access.table_lineage` lags behind the pipeline: a few minutes after the first run, new
tables were missing from it while the lineage REST API already showed them. `trace_lineage` should
not read an empty result as "no upstream tables".

## Counting failures

`silver.claims` is a materialized view, so its expectation counts in the event log can cover every
claim so far, not only the new batch. `get_dq_failures` should compare an update with the previous
one, or count `claims_quarantine` rows by `batch_date`, to find what is new.
