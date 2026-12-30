"""Read-only SQL tool for the Analyst agent, as decided in tools/README.md.

A query must parse, be exactly one SELECT, and touch only tables, views and metric views in the
gold schema. LIMIT 200 is added if the query has none. It then runs through the SQL Statement
Execution API as the read-only service principal, whose only data permission is SELECT on gold.
The grants are the real safeguard for tables. They do not cover functions: every account user may
run system.ai.python_exec, for example. So the parser allows only the functions on a short list.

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

from agent.settings import IDENTITIES, analyst_settings, profile_client, readonly_profile

DIALECT = "databricks"
LIMIT = 200
# Everything the Analyst may call. Anything else is rejected, including functions that Databricks
# adds later. The list holds sqlglot's node types, because sqlglot renames functions as it parses:
# YEAR(x) also contains a TsOrDsToDate, and MAX_BY becomes ArgMax.
ALLOWED_FUNCTIONS = {
    # Logic that sqlglot treats as functions
    *(exp.And, exp.Or, exp.Exists),
    # Aggregate
    *(exp.Count, exp.CountIf, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Median, exp.AnyValue),
    *(exp.Quantile, exp.ApproxQuantile, exp.ApproxDistinct, exp.ArgMax, exp.ArgMin),
    *(exp.Stddev, exp.StddevSamp, exp.StddevPop, exp.Variance, exp.VariancePop),
    # Date
    *(exp.CurrentDate, exp.TimestampTrunc, exp.DateTrunc, exp.Year, exp.Quarter, exp.Month),
    *(exp.Day, exp.DayOfMonth, exp.DayOfWeek, exp.WeekOfYear, exp.AddMonths, exp.TsOrDsAdd),
    *(exp.TimestampAdd, exp.DateDiff, exp.MonthsBetween, exp.LastDay, exp.TsOrDsToDate),
    *(exp.TimeToStr, exp.TimeStrToTime, exp.Extract),
    # String
    *(exp.Lower, exp.Upper, exp.Trim, exp.Concat, exp.ConcatWs, exp.Substring, exp.Left),
    *(exp.Right, exp.Length, exp.Replace, exp.Initcap, exp.Contains, exp.StartsWith, exp.EndsWith),
    # Maths
    *(exp.Round, exp.Abs, exp.Ceil, exp.Floor, exp.Sqrt, exp.Pow, exp.Ln, exp.Log, exp.Sign),
    *(exp.Greatest, exp.Least, exp.SafeDivide),
    # Conditional and cast
    *(exp.Coalesce, exp.Nullif, exp.If, exp.Case, exp.Cast, exp.TryCast),
    # Window
    *(exp.RowNumber, exp.Rank, exp.DenseRank, exp.PercentRank, exp.CumeDist, exp.Ntile),
    *(exp.Lag, exp.Lead, exp.FirstValue, exp.LastValue),
}
# Functions that sqlglot has no type for, by name.
ALLOWED_NAMES = {"measure", "mean", "make_date", "date_part"}
# Syntax that calls something without looking like a function. TRANSFORM ... USING runs an
# operating-system command. The others are written out as calls that are not on the list.
REJECTED_SYNTAX = (
    exp.QueryTransform,
    exp.AtTimeZone,
    exp.BitwiseLeftShift,
    exp.BitwiseRightShift,
)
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


def _is_allowed(node: exp.Func) -> bool:
    if isinstance(node, exp.Anonymous):
        return node.name.lower() in ALLOWED_NAMES
    return type(node) in ALLOWED_FUNCTIONS


def _reject_function(node: exp.Expression) -> None:
    name = node.sql(dialect=DIALECT).split("(")[0].replace("`", "").lower()
    raise QueryRejected(
        f"The function {name} is not allowed. Use only MEASURE and common aggregate, date, "
        "string, maths, conditional, cast and window functions."
    )


def _parse_select(sql: str, gold: str) -> exp.Select:
    """Parse a query and check every part of it."""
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
        if isinstance(node, REJECTED_SYNTAX):
            raise QueryRejected(f"{node.sql(dialect=DIALECT)[:60]!r} is not allowed.")
        if isinstance(node, exp.CTE) and not isinstance(node.this, exp.Query):
            raise QueryRejected("A WITH clause may contain only SELECT queries.")
        if isinstance(node, (exp.Parameter, exp.Placeholder)):
            raise QueryRejected("Write values into the query. Parameters are not allowed.")
        # A function from a schema, such as system.ai.python_exec, is never allowed.
        if isinstance(node, exp.Dot) and isinstance(node.expression, exp.Func):
            _reject_function(node)
        if isinstance(node, exp.Func) and not _is_allowed(node):
            _reject_function(node)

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

    return query


def check_query(sql: str, gold_schema: str | None = None) -> str:
    """Return the query as it will run, or raise QueryRejected with the reason.

    The generated SQL is checked again, because sqlglot can write some syntax as a function call
    that was not in the original, and only the generated SQL is ever sent.
    """
    gold = (gold_schema or analyst_settings().gold_schema).lower()
    query = _parse_select(sql, gold)
    if query.args.get("limit") is None:
        query = query.limit(LIMIT)
    final = query.sql(dialect=DIALECT)
    if _parse_select(final, gold).sql(dialect=DIALECT) != final:
        raise QueryRejected("The query could not be checked reliably. Write it more simply.")
    return final


@lru_cache(maxsize=1)
def _client():
    w = profile_client(readonly_profile(), identity=IDENTITIES["analyst"])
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
