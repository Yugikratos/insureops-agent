# Agent tools

## `search_policies`

`search_policies.py` searches the policy documents and returns the best sections with their
document title, section and chunk ID. It takes and returns typed values, so an MCP server can
register it as it is. No server is deployed yet: the Policy agent calls it as a Python function.

## DataOps functions

Each `.sql` file defines one Unity Catalog function. Databricks managed MCP exposes every function in a
schema as a tool, so no separate MCP server is needed. `databricks bundle run triage_tools` creates
them. The names in double braces are filled in from `config/dataops.yml`.

| Function | Returns | Reads |
|---|---|---|
| `get_dq_failures` | Failed checks of one run, with new and old failures counted separately | `dq_runs`, `dq_failures` |
| `profile_batches` | For each file of the last 14 batch dates: rows sent and loaded, the runs that loaded it, another file with the same rows, and the usual size | `dq_runs`, `dq_batches` |
| `compare_with_raw` | For all new failures, and for each of the 20 files with the most: how many were already wrong in the raw layer, where copies come from, which policies no file holds, and since when a column is written differently | `dq_runs`, `dq_failures`, `dq_batches` |
| `sample_bad_rows` | Up to 20 failing rows, new ones first, as they arrived and one layer later | `dq_runs`, `dq_failures` |
| `trace_lineage` | Tables up to three steps upstream and downstream, or `lineage not available yet`. Raw tables have `source files` upstream | `dq_runs`, `table_lineage` |

All of these tables are in the ops schema. The evidence task of the daily job fills them, and
`triage_scenarios` adds the test incidents. `triage_tools` also copies the lineage links.

The functions run with their owner's permissions, so the agent's identity needs only `EXECUTE`. Create it
once, as a workspace admin:

```powershell
python scripts/setup_readonly_principal.py --identity dataops --admin-profile insureops
```

The script stores the secret in a local CLI profile, `insureops-dataops`. If you rename it, set
`DATABRICKS_DATAOPS_PROFILE`. The secret expires after 90 days. To renew it, delete the profile and run the
script again.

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
python scripts/setup_readonly_principal.py --identity analyst --admin-profile insureops
```

The script stores the secret in a local CLI profile, `insureops-readonly`. Set
`DATABRICKS_READONLY_PROFILE` to use another name. The secret expires after 90 days.

`sql_catalog.py` reads the glossary and the gold schema for the Analyst with fixed queries, as the
same identity. The glossary is in the ops schema, so the identity also has `SELECT` on that one table.

## Lineage delay

`system.access.table_lineage` lags behind the pipeline: a few minutes after the first run, new tables
were missing from it while the lineage REST API already showed them. So `trace_lineage` never
returns an empty result. It says `lineage not available yet`, and the agent then refuses to name a cause.

That table is also slow to read, about 15 seconds per query. The evidence task and `triage_tools` copy this
project's links, and the function reads the copy.

## Telling a repeated load from a file sent twice

Both leave the same duplicates in our tables, so the evidence has to show where each copy came from:

- **A repeated load:** one file, loaded by two or more of our own runs (`times_loaded`, `load_run_ids`).
- **A file sent twice:** two files with different names and the same rows (`same_rows_in`, `rows_in_both`).

The pipeline does not store which run loaded a row. The evidence task works it out from the load time and
the start and end of each run in the pipeline's event log. A load from before the log begins is named after its time.

## New and old failures

`silver.claims` is recomputed over every claim so far, so an expectation keeps counting old failures.
The evidence task therefore gives each failing row a key and compares it with the previous real run.
On the first run there is nothing to compare with, so failures in the newest batch count as new.
