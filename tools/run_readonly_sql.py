"""Read-only SQL tool for the Analyst agent, as decided in tools/README.md.

A query must parse, be exactly one SELECT, and touch only tables, views and metric views in the
gold schema. LIMIT 200 is added if the query has none. It then runs through the SQL Statement
Execution API as the read-only service principal, whose only data permission is SELECT on gold.
The grants are the real safeguard for tables. They do not cover functions: every account user may
run built-in ones such as system.ai.python_exec, so blocking those is up to the parser.

``run_readonly_sql`` takes and returns plain typed values, so an MCP server can register it.
"""

from __future__ import annotations

import time
from decimal import Decimal
from functools import lru_cache

import mlflow
import sqlglot
from mlflow.entities import SpanType
from pydantic import BaseModel
from sqlglot import exp

from agent.settings import analyst_settings, readonly_profile

DIALECT = "databricks"
LIMIT = 200
# Functions that read files, call out to services, read secrets or reach the JVM.
BLOCKED_FUNCTIONS = {
    "cloud_files_state",
    "event_log",
    "http_request",
    "java_method",
    "list_secrets",
    "read_files",
    "read_kafka",
    "read_kinesis",
    "read_pubsub",
    "read_pulsar",
    "read_statestore",
    "reflect",
    "secret",
    "try_reflect",
    "try_secret",
    "vector_search",
}
NUMERIC_TYPES = {"BYTE", "SHORT", "INT", "LONG", "FLOAT", "DOUBLE", "DECIMAL"}


class QueryRejected(ValueError):
    """The query broke a rule before it was sent to the warehouse."""


class QueryFailed(RuntimeError):
    """The warehouse rejected or failed to run the query."""


class QueryResult(BaseModel):
    sql: str
    columns: list[str]
    rows: list[list[str | float | int | None]]
    row_count: int
    truncated: bool


def _function_name(node: exp.Func) -> str:
    return (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()


def check_query(sql: str, gold_schema: str | None = None) -> str:
    """Return the query as it will run, or raise QueryRejected with the reason."""
    gold = (gold_schema or analyst_settings().gold_schema).lower()
    catalog, schema = gold.split(".")
    try:
        parsed = sqlglot.parse(sql, read=DIALECT)
        # A comment after the final semicolon is parsed as an empty statement.
        statements = [s for s in parsed if s is not None and not isinstance(s, exp.Semicolon)]
    except sqlglot.errors.SqlglotError as error:
        raise QueryRejected(f"The query could not be parsed: {error}") from None
    if len(statements) != 1:
        raise QueryRejected(f"Send exactly one statement, not {len(statements)}.")
    (query,) = statements
    if not isinstance(query, exp.Select):
        raise QueryRejected(f"Only SELECT is allowed, not {query.key.upper()}.")

    for node in query.walk():
        if isinstance(node, (exp.DML, exp.DDL, exp.Command, exp.Into)):
            raise QueryRejected(f"The query contains a {node.key.upper()}, which is not allowed.")
        if isinstance(node, (exp.Parameter, exp.Placeholder)):
            raise QueryRejected("Write values into the query. Parameters are not allowed.")
        if isinstance(node, exp.Dot) and isinstance(node.expression, exp.Func):
            raise QueryRejected("Functions from a schema are not allowed, only built-in ones.")
        if isinstance(node, exp.Func) and (
            _function_name(node) in BLOCKED_FUNCTIONS or _function_name(node).startswith("ai_")
        ):
            raise QueryRejected(f"The function {_function_name(node)} is not allowed.")

    ctes = {cte.alias_or_name.lower() for cte in query.find_all(exp.CTE)}
    if len(ctes) != len(query.ctes):
        # A nested WITH moves to the top of the generated SQL, where it could hide a real table.
        raise QueryRejected("Put every WITH clause at the start of the query, with unique names.")
    for table in query.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise QueryRejected("Table functions are not allowed in FROM.")
        name = table.name.lower()
        for part in ("db", "catalog"):
            # IDENTIFIER('...') and similar would otherwise look like a missing schema.
            if not isinstance(table.args.get(part) or exp.to_identifier("x"), exp.Identifier):
                raise QueryRejected("Write the catalog and schema as plain names.")
        if name.startswith("__"):
            raise QueryRejected(f"{name} is an internal pipeline table.")
        if not table.db and name in ctes:
            continue
        where = f"{(table.catalog or catalog).lower()}.{(table.db or schema).lower()}"
        if where != gold:
            raise QueryRejected(f"Only tables in {gold} are allowed, not {where}.{name}.")

    if query.args.get("limit") is None:
        query = query.limit(LIMIT)
    return query.sql(dialect=DIALECT)


@lru_cache(maxsize=1)
def _client():
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient(profile=readonly_profile())
    name = analyst_settings().sql_warehouse
    warehouse = next(x.id for x in w.warehouses.list() if x.name == name)
    return w, warehouse


def _value(text: str | None, type_name: str):
    if text is None or type_name not in NUMERIC_TYPES:
        return text
    number = Decimal(text)
    if not number.is_finite():
        return text
    return (
        int(number) if number == number.to_integral_value() and "." not in text else float(number)
    )


def _unique(names: list[str]) -> list[str]:
    """Number repeated column names, so that no column is lost when rows become dicts."""
    seen: dict[str, int] = {}
    unique = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return unique


def execute(sql: str, timeout_seconds: int = 120) -> QueryResult:
    """Run an already-checked query as the read-only principal."""
    w, warehouse = _client()
    catalog, schema = analyst_settings().gold_schema.split(".")
    result = w.statement_execution.execute_statement(
        sql, warehouse, catalog=catalog, schema=schema, wait_timeout="30s", row_limit=LIMIT
    )
    deadline = time.monotonic() + timeout_seconds
    while result.status.state.value in ("PENDING", "RUNNING"):
        if time.monotonic() > deadline:
            w.statement_execution.cancel_execution(result.statement_id)
            raise QueryFailed(f"The query took longer than {timeout_seconds} seconds.")
        time.sleep(1)
        result = w.statement_execution.get_statement(result.statement_id)
    if result.status.error:
        raise QueryFailed(result.status.error.message)
    columns = result.manifest.schema.columns or []
    data = (result.result and result.result.data_array) or []
    rows = [[_value(v, c.type_name.value) for v, c in zip(r, columns, strict=True)] for r in data]
    return QueryResult(
        sql=sql,
        columns=_unique([c.name for c in columns]),
        rows=rows,
        row_count=len(rows),
        # The added LIMIT stops at the same number, and then the API does not report a cut.
        truncated=bool(result.manifest.truncated) or len(rows) >= LIMIT,
    )


def run_readonly_sql(query: str) -> QueryResult:
    """Run one read-only SELECT on the gold tables and metric views, and return the rows.

    Use fully qualified names. For a metric view, write MEASURE(name) and GROUP BY its
    dimensions. At most 200 rows come back, and truncated says whether there may be more. The
    result includes the exact SQL that ran.

    Args:
        query: A single Databricks SQL SELECT statement.
    """
    with mlflow.start_span(name="run_readonly_sql", span_type=SpanType.TOOL) as span:
        span.set_inputs({"query": query})
        sql = check_query(query)
        span.set_attributes({"final_sql": sql})
        result = execute(sql)
        span.set_outputs({"row_count": result.row_count, "truncated": result.truncated})
    return result
