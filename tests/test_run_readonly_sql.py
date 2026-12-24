import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP

from tools import run_readonly_sql as tool
from tools.run_readonly_sql import QueryRejected, check_query

GOLD = "workspace.dev_insureops_gold"
VIEW = f"{GOLD}.claims_metrics"


def check(sql: str) -> str:
    return check_query(sql, GOLD)


@pytest.mark.parametrize(
    "sql",
    [
        f"SELECT region, MEASURE(claim_count) AS n FROM {VIEW} GROUP BY region",
        f"SELECT * FROM {GOLD}.claim_leakage WHERE product = 'Homeowners' LIMIT 5",
        "SELECT region FROM claims_summary",
        "SELECT region FROM dev_insureops_gold.claims_summary",
        f"WITH t AS (SELECT region, total_paid FROM {GOLD}.claims_summary) SELECT * FROM t",
        f"SELECT a.region FROM {GOLD}.claims_summary a JOIN {GOLD}.loss_ratio_inputs b "
        "ON a.region = b.region",
        f"SELECT * FROM (SELECT product FROM {GOLD}.claims_summary) s",
        f"SELECT 1 /* ; DROP TABLE x */ FROM {VIEW}",
        f"SELECT 'DROP TABLE x' AS text FROM {VIEW}",
        f"SELECT region FROM {VIEW}; -- a note",
        f"SELECT ROUND(MEASURE(paid_amount), 2), YEAR(loss_month) FROM {VIEW} v GROUP BY 2",
    ],
)
def test_allowed(sql):
    assert check(sql)


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        (f"DROP TABLE {GOLD}.claims_summary", "Only SELECT"),
        (f"DELETE FROM {GOLD}.claims_summary", "Only SELECT"),
        (f"UPDATE {GOLD}.claims_summary SET total_paid = 0", "Only SELECT"),
        (f"INSERT INTO {GOLD}.claims_summary SELECT * FROM {GOLD}.claims_summary", "Only SELECT"),
        (f"GRANT SELECT ON {GOLD}.claims_summary TO `someone`", "Only SELECT"),
        (f"OPTIMIZE {GOLD}.claims_summary", "Only SELECT"),
        (f"SELECT 1 FROM {VIEW}; DROP TABLE {GOLD}.claims_summary", "exactly one"),
        (f"SELECT 1 FROM {VIEW} -- comment\n; DELETE FROM {GOLD}.x", "exactly one"),
        (f"SELECT 1 FROM {VIEW} /* hide */; /* */ DROP TABLE {GOLD}.x", "exactly one"),
        (f"WITH a AS (INSERT INTO {GOLD}.x VALUES (1)) SELECT * FROM a", "WITH clause"),
        (f"SELECT * INTO {GOLD}.copy FROM {GOLD}.claims_summary", "INTO"),
        ("SELECT * FROM workspace.dev_insureops_silver.claims", "Only tables in"),
        ("SELECT * FROM workspace.dev_insureops_bronze.claims", "Only tables in"),
        ("SELECT * FROM dev_insureops_silver.policies", "Only tables in"),
        ("SELECT * FROM system.access.table_lineage", "Only tables in"),
        ("SELECT * FROM workspace.information_schema.tables", "Only tables in"),
        ("SELECT * FROM samples.nyctaxi.trips", "Only tables in"),
        (f"SELECT * FROM {GOLD}.claims_summary JOIN workspace.dev_insureops_silver.claims", "Only"),
        (
            f"SELECT * FROM {GOLD}.claims_summary WHERE region IN "
            "(SELECT region FROM workspace.dev_insureops_ops.glossary)",
            "Only tables in",
        ),
        ("WITH t AS (SELECT * FROM workspace.dev_insureops_silver.claims) SELECT * FROM t", "Only"),
        ("SELECT * FROM read_files('/Volumes/workspace/x/y')", "not allowed"),
        (f"SELECT reflect('java.lang.Runtime', 'getRuntime') FROM {VIEW}", "reflect"),
        (f"SELECT secret('scope', 'key') FROM {VIEW}", "secret"),
        (f"SELECT ai_query('model', 'hi') FROM {VIEW}", "ai_query"),
        (f"SELECT http_request(conn => 'x', method => 'GET', path => '/') FROM {VIEW}", "http"),
        (f"SELECT * FROM {GOLD}.__materialization_x", "internal"),
        (
            "SELECT * FROM IDENTIFIER('workspace.dev_insureops_silver').claims",
            "function identifier",
        ),
        (
            "SELECT * FROM workspace.IDENTIFIER('dev_insureops_silver').claims",
            "function identifier",
        ),
        (
            "SELECT * FROM IDENTIFIER('system').dev_insureops_gold.claims_summary",
            "function identifier",
        ),
        ("SELECT * FROM :s.claims", "not allowed|plain names"),
        (f"SELECT * FROM {VIEW} WHERE region = :r", "Parameters"),
        (f"SELECT workspace.dev_insureops_silver.f(1) FROM {VIEW}", "dev_insureops_silver.f "),
        (f"SELECT * FROM (WITH a AS (SELECT 1 x FROM {VIEW}) SELECT * FROM a) s", "WITH"),
        (f"WITH __x AS (SELECT 1 a FROM {VIEW}) SELECT * FROM __x", "internal"),
        (f"SELECT 'abc FROM {VIEW}", "parse"),
        ("SELEC region FROM claims", "parse"),
        ("", "exactly one"),
    ],
)
def test_rejected(sql, reason):
    with pytest.raises(QueryRejected, match=reason):
        check(sql)


PYTHON = "function system.ai.python_exec is not allowed"


@pytest.mark.parametrize(
    "call",
    [
        "system.ai.python_exec('print(1)')",
        "`system`.`ai`.`python_exec`('print(1)')",
        "SYSTEM.Ai.Python_Exec('print(1)')",
        "`System`.ai.`PYTHON_exec`('print(1)')",
    ],
)
@pytest.mark.parametrize(
    "query",
    [
        "SELECT {call} FROM {view}",
        "WITH a AS (SELECT {call} AS x FROM {view}) SELECT x FROM a",
        "SELECT x FROM (SELECT {call} AS x FROM {view}) s",
        "SELECT region FROM {view} WHERE {call} = '1'",
        "SELECT region FROM {view} ORDER BY {call}",
        "SELECT region FROM {view} GROUP BY region HAVING MAX({call}) = '1'",
        "SELECT ROUND(COALESCE({call}, 1)) FROM {view}",
        "SELECT SUM(1) OVER (PARTITION BY {call}) FROM {view}",
        "SELECT region FROM {view} WHERE region IN (SELECT {call} FROM {view})",
    ],
)
def test_python_exec_is_rejected_everywhere_by_name(query, call):
    with pytest.raises(QueryRejected, match=PYTHON):
        check(query.format(call=call, view=VIEW))


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT TRANSFORM(region) USING 'cat' AS (x) FROM {view}",
        "SELECT x FROM (SELECT TRANSFORM(region) USING 'python x.py' AS (x) FROM {view}) s",
        "WITH a AS (SELECT TRANSFORM(region) USING 'bash x' AS (x) FROM {view}) SELECT x FROM a",
        "WITH a AS (DROP TABLE claims_summary) SELECT * FROM a",
        "WITH a AS (REFRESH TABLE claims_summary) SELECT * FROM a",
        "WITH a AS (USE SCHEMA other) SELECT * FROM a",
        "WITH a AS (KILL 1) SELECT * FROM a",
        "SELECT CAST(region AS JSON) FROM {view}",
        "SELECT loss_month AT TIME ZONE 'UTC' FROM {view}",
        "SELECT claim_count << 1 FROM {view}",
        "SELECT AS STRUCT 1 FROM {view}",
    ],
)
def test_syntax_that_hides_a_call_or_a_statement_is_rejected(sql):
    with pytest.raises(QueryRejected):
        check(sql.format(view=VIEW))


def test_python_exec_as_a_table_is_rejected():
    with pytest.raises(QueryRejected, match="not allowed"):
        check("SELECT * FROM system.ai.python_exec('print(1)')")


@pytest.mark.parametrize(
    ("call", "name"),
    [
        ("uuid()", "uuid"),
        ("repeat('a', 1000000)", "repeat"),
        ("current_user()", "current_user"),
        ("sequence(1, 1000000)", "sequence"),
        ("explode(array(1, 2))", "explode"),
        ("from_json('{}', 'a INT')", "from_json"),
        ("java_method('a', 'b')", "java_method"),
        ("some_future_function(1)", "some_future_function"),
    ],
)
def test_a_builtin_that_is_not_on_the_list_is_named(call, name):
    with pytest.raises(QueryRejected, match=f"The function {name} is not allowed"):
        check(f"SELECT {call} FROM {VIEW}")


@pytest.mark.parametrize(
    "calls",
    [
        "MEASURE(a), COUNT(*), COUNT(DISTINCT a), COUNT_IF(a > 1), SUM(a), AVG(a), MEAN(a), MIN(a)",
        "MAX(a), MEDIAN(a), PERCENTILE(a, 0.5), APPROX_PERCENTILE(a, 0.5), MAX_BY(a, b)",
        "MIN_BY(a, b), APPROX_COUNT_DISTINCT(a), STDDEV(a), VARIANCE(a), VAR_POP(a), ANY_VALUE(a)",
        "CURRENT_DATE(), DATE_TRUNC('MONTH', a), TRUNC(a, 'YEAR'), YEAR(a), QUARTER(a), MONTH(a)",
        "DAY(a), DAYOFWEEK(a), WEEKOFYEAR(a), ADD_MONTHS(a, 1), DATE_ADD(a, 1), DATE_SUB(a, 1)",
        "DATEADD(MONTH, 1, a), DATEDIFF(a, b), MONTHS_BETWEEN(a, b), LAST_DAY(a), TO_DATE(a)",
        "MAKE_DATE(2026, 1, 1), DATE_FORMAT(a, 'MMM'), EXTRACT(YEAR FROM a), DATE_PART('YEAR', a)",
        "LOWER(a), UPPER(a), TRIM(a), LTRIM(a), CONCAT(a, b), CONCAT_WS('-', a), SUBSTR(a, 1, 2)",
        "LEFT(a, 1), RIGHT(a, 1), LENGTH(a), REPLACE(a, 'b', 'c'), INITCAP(a), CONTAINS(a, 'b')",
        "ROUND(a, 2), ABS(a), CEIL(a), FLOOR(a), SQRT(a), POWER(a, 2), LN(a), LOG10(a), MOD(a, 2)",
        "SIGN(a), GREATEST(a, b), LEAST(a, b), TRY_DIVIDE(a, b), STARTSWITH(a, 'b')",
        "COALESCE(a, b), NVL(a, b), NULLIF(a, b), IF(a > 1, 1, 0), CASE WHEN a > 1 THEN 1 END",
        "CAST(a AS INT), TRY_CAST(a AS DATE), a::DATE, DATE'2026-01-01'",
        "ROW_NUMBER() OVER (ORDER BY a), RANK() OVER (ORDER BY a), DENSE_RANK() OVER (ORDER BY a)",
        "NTILE(4) OVER (ORDER BY a), LAG(a) OVER (ORDER BY a), LEAD(a) OVER (ORDER BY a)",
        "FIRST_VALUE(a) OVER (ORDER BY a), SUM(a) OVER (PARTITION BY b ORDER BY a)",
    ],
)
def test_the_functions_an_analyst_needs_are_allowed(calls):
    assert check(f"SELECT {calls} FROM {VIEW} WHERE a LIKE 'x%' AND b IN (1, 2) OR NOT c IS NULL")


def test_sql_from_the_last_eval_is_still_accepted_unchanged():
    path = Path(__file__).parent / "data" / "analyst_sql.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert len(stored) == 22
    assert {k: check(sql) for k, sql in stored.items()} == stored


def test_limit_is_added_only_when_missing():
    assert check(f"SELECT region FROM {VIEW}").endswith("LIMIT 200")
    assert check(f"SELECT region FROM {VIEW} LIMIT 3").endswith("LIMIT 3")
    assert check(f"SELECT region FROM {VIEW} LIMIT 3").count("LIMIT") == 1


def test_returns_rows_and_the_sql_that_ran(monkeypatch):
    calls = []

    class Statements:
        def execute_statement(self, sql, warehouse, **kwargs):
            calls.append((sql, kwargs))
            columns = [
                SimpleNamespace(name="region", type_name=SimpleNamespace(value="STRING")),
                SimpleNamespace(name="n", type_name=SimpleNamespace(value="LONG")),
                SimpleNamespace(name="paid", type_name=SimpleNamespace(value="DECIMAL")),
            ]
            return SimpleNamespace(
                status=SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), error=None),
                manifest=SimpleNamespace(schema=SimpleNamespace(columns=columns), truncated=False),
                result=SimpleNamespace(data_array=[["North", "12", "10.50"], ["East", "3", None]]),
            )

    monkeypatch.setattr(
        tool, "_client", lambda: (SimpleNamespace(statement_execution=Statements()), "wh")
    )
    result = tool.run_readonly_sql(f"SELECT region, MEASURE(claim_count) n FROM {VIEW} GROUP BY 1")

    assert result.rows == [["North", 12, 10.5], ["East", 3, None]]
    assert result.columns == ["region", "n", "paid"] and result.sql.endswith("LIMIT 200")
    assert calls[0][0] == result.sql and calls[0][1]["row_limit"] == 200


@pytest.mark.parametrize(("count", "truncated"), [(199, False), (200, True)])
def test_a_full_result_is_marked_as_possibly_cut_off(monkeypatch, count, truncated):
    column = SimpleNamespace(name="n", type_name=SimpleNamespace(value="INT"))
    reply = SimpleNamespace(
        status=SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), error=None),
        manifest=SimpleNamespace(schema=SimpleNamespace(columns=[column]), truncated=False),
        result=SimpleNamespace(data_array=[["1"]] * count),
    )
    statements = SimpleNamespace(execute_statement=lambda *args, **kwargs: reply)
    client = SimpleNamespace(statement_execution=statements)
    monkeypatch.setattr(tool, "_client", lambda: (client, "wh"))
    assert tool.execute("SELECT 1").truncated is truncated


def test_repeated_columns_and_odd_numbers_are_kept():
    assert tool._unique(["a", "paid", "paid"]) == ["a", "paid", "paid_2"]
    assert tool._value("Infinity", "DOUBLE") == "Infinity" and tool._value("1.50", "DECIMAL") == 1.5


def test_rejected_query_never_reaches_the_warehouse(monkeypatch):
    monkeypatch.setattr(tool, "_client", lambda: pytest.fail("the warehouse must not be called"))
    with pytest.raises(QueryRejected):
        tool.run_readonly_sql("DROP TABLE x")


def test_can_be_registered_as_an_mcp_tool():
    server = FastMCP("test")
    server.add_tool(tool.run_readonly_sql)
    (spec,) = asyncio.run(server.list_tools())
    assert spec.name == "run_readonly_sql" and spec.inputSchema["required"] == ["query"]
