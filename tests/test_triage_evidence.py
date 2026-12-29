"""From files to answers: the evidence job, the tools' own SQL and the agent, on a local Spark.

The model is a stand-in that sees every cause, so the answers show what the checks decide.

Needs pyspark and Java. CI runs it in a job of its own, and elsewhere it is skipped:
    pip install -e ".[dev,spark]"
"""

import json
import re
from datetime import date
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlglot
import yaml

pytest.importorskip("pyspark")
import evidence  # noqa: E402
import lab  # noqa: E402
from pyspark.errors import PySparkException  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402

from agent import sql_trial  # noqa: E402
from agent.agents import dataops  # noqa: E402
from agent.causes import Cause  # noqa: E402
from agent.fixes import READERS, Fix, one_row_per_claim, reader_sql  # noqa: E402
from generator.incidents import build, parse, write  # noqa: E402
from preview_incident import facts  # noqa: E402
from triage_scorers import claim_is_valid  # noqa: E402

ROOT = Path(__file__).parents[1]
CASES = yaml.safe_load((ROOT / "evals" / "golden" / "triage.yaml").read_text(encoding="utf-8"))
P = "workspace.dev_insureops_"
LINKS = [
    ("source files", "bronze.claims"),
    ("source files", "bronze.policies"),
    ("source files", "bronze.customers"),
    ("bronze.claims", "silver.claims"),
    ("bronze.policies", "silver.policies"),
    ("bronze.customers", "silver.customers"),
    ("silver.policies", "silver.claims"),
    ("silver.claims", "gold.claims_summary"),
    ("silver.policies", "gold.claims_summary"),
]

REFUSED = dataops.NOT_ENOUGH


def event(kind, **fields):
    return {"type": kind, **fields}


def again(**fields):
    return event("file_sent_again", source="claims", **fields)


def short(source, keep, **fields):
    return event("file_cut_short", source=source, keep=keep, **fields)


def written(column, format, **fields):
    return event("column_reformatted", column=column, format=format, **fields)


LATE = event("file_missing", source="policies")
LOADED = event("file_loaded_again", source="claims", day=2, times=2)
# More incidents, for these tests only: the events, the answer, its table and words of the report.
MORE = {
    # Two checks, each with its own cause. Only the one with most new failures is explained.
    "late and a repeated load": (
        [LATE, LOADED],
        Cause.LOAD_REPEATED,
        "bronze.claims",
        "Other checks have new failures too: policy_exists (",
    ),
    "sent again and a repeated load": (
        [again(day=1, arrives=0), LOADED],
        REFUSED,
        "",
        "more than one cause: that the same file was sent twice and that a load was repeated",
    ),
    "sent again later": ([again(day=2, arrives=0)], Cause.FILE_SENT_TWICE, "bronze.claims", ""),
    "corrected file": ([again(day=3, arrives=0, changed_rows=10)], REFUSED, "", "None of the six"),
    "loaded three times": ([LOADED], Cause.LOAD_REPEATED, "bronze.claims", "3 times"),
    "day and month swapped": (
        [written("loss_date", "2026-31-12", from_day=1)],
        Cause.SOURCE_FORMAT_CHANGED,
        "bronze.claims",
        "Manual fix needed",
    ),
    "capital IDs": (
        [written("policy_id", "pol-20261231-00001", share=0.5)],
        Cause.SOURCE_FORMAT_CHANGED,
        "bronze.claims",
        "Manual fix needed",
    ),
    "IDs left empty": (
        [written("policy_id", "empty")],
        Cause.SOURCE_FORMAT_CHANGED,
        "bronze.claims",
        "Manual fix needed: the policy_id values are not in the file",
    ),
    "short claims": ([short("claims", 0.3)], Cause.INCOMPLETE_FILE, "bronze.claims", "46 rows"),
    "short policies": (
        [short("policies", 0.3)],
        Cause.INCOMPLETE_FILE,
        "bronze.policies",
        "36 rows",
    ),
    "low policies": ([short("policies", 0.6)], REFUSED, "", "not small enough to call it"),
    "short history": ([short("policies", 0.2)], REFUSED, "", "not enough history"),
    "bug that doubles rows": (
        [event("code_bug", bug="double_rows")],
        Cause.OWN_CODE_CHANGE,
        "silver.claims",
        "Our own code was released",
    ),
    "bug without a release": (
        [event("code_bug", bug="cut_policy_id")],
        REFUSED,
        "",
        "our code was not released",
    ),
    "four rows": (
        [event("bad_rows", fault="missing_policy_id", count=4)],
        REFUSED,
        "",
        "fewer than 5",
    ),
    "no raw rows": ([LOADED, event("raw_rows_unavailable")], REFUSED, "", "raw rows"),
    "no lineage": ([LOADED, event("lineage_unavailable")], REFUSED, "", "lineage"),
    "late and a new ID": (
        [LATE, written("policy_id", "pol-20261231-00001")],
        REFUSED,
        "",
        "more than one cause",
    ),
    "nothing new": ([], None, "", ""),
}
SETTINGS = {
    "short history": {"days": 3},
    "bug that doubles rows": {"released": True},
}


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    builder = SparkSession.builder.master("local[*]").config(
        "spark.sql.warehouse.dir", tmp_path_factory.mktemp("warehouse").as_uri()
    )
    # The tables are tiny, so nearly all the time goes into planning and starting small tasks.
    settings = {
        "spark.ui.enabled": "false",
        "spark.sql.shuffle.partitions": "1",
        "spark.sql.adaptive.enabled": "false",
        "spark.sql.codegen.wholeStage": "false",
        "spark.sql.codegen.factoryMode": "NO_CODEGEN",
        "spark.sql.sources.parallelPartitionDiscovery.threshold": "10000",
    }
    for name, value in settings.items():
        builder = builder.config(name, value)
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def install_tools(spark):
    """Create the tools from their own SQL files, as temporary functions."""
    names = [s if s == "source files" else P + s for s, _ in LINKS]
    pairs = ", ".join(f"('{s}', '{P}{t}')" for s, (_, t) in zip(names, LINKS, strict=True))
    spark.sql(
        "CREATE OR REPLACE TEMPORARY VIEW table_lineage AS "
        f"SELECT * FROM VALUES {pairs} AS t(source_table, target_table)"
    )
    for path in (ROOT / "tools").glob("*.sql"):
        sql = path.read_text(encoding="utf-8").strip().removesuffix(";")
        sql = sql.replace("{{ops}}.", "").replace("{{tools}}.", "").replace("{{prefix}}", P)
        spark.sql(sql.replace("CREATE OR REPLACE FUNCTION", "CREATE OR REPLACE TEMPORARY FUNCTION"))


def produce(spark, incidents, folder):
    """Write the files of these incidents and add their evidence to the tables."""
    built = [(i, write(i, folder)) for i in incidents]
    for name, df in lab.evidence_of(spark, built, folder.as_uri()).items():
        # Counting computes the table once, so that a mistake stops the tests here.
        df = df.repartition(1).cache()
        assert df.count(), name
        if spark.catalog.tableExists(name):
            df = spark.table(name).unionByName(df)
        df.createOrReplaceTempView(name)
    install_tools(spark)


def call(spark, tool, **arguments):
    """The rows that a tool returns, with every date as text, like the real tool server."""
    values = ", ".join(str(v) if isinstance(v, int) else f"'{v}'" for v in arguments.values())
    found = spark.sql(f"SELECT * FROM {tool}({values})")
    return [dict.fromkeys(found.columns) | json.loads(r) for r in found.toJSON().collect()]


def run_locally(spark, statement, **values):
    """Run a statement of the trial. Its copies become views, which need no storage."""
    if "QUALIFY" in statement:  # Only Databricks knows this word.
        statement = sqlglot.transpile(statement, read="databricks", write="spark")[0]
    for schema in (sql_trial.SCRATCH, sql_trial.SCENARIO_CLAIMS.removesuffix(".scenario_claims")):
        statement = statement.replace(f"{schema}.", "")
    if made := re.match(r"CREATE TABLE (\S+) AS (.*)", statement, re.DOTALL):
        try:
            spark.sql(made[2], args=values).createOrReplaceTempView(made[1])
        except PySparkException as error:
            raise sql_trial.store.StoreError(str(error)) from None
        return []
    if dropped := re.match(r"DROP TABLE IF EXISTS (\S+)", statement):
        spark.catalog.dropTempView(dropped[1])
        return []
    return [list(row) for row in spark.sql(statement).collect()]


@pytest.fixture(scope="session")
def development(spark, tmp_path_factory):
    incidents = {c["id"]: parse(c["id"], c["incident"]) for c in CASES}
    produce(spark, incidents.values(), tmp_path_factory.mktemp("files"))
    return incidents


@pytest.fixture(scope="session")
def more(spark, tmp_path_factory):
    incidents = {}
    for n, (name, (events, *_)) in enumerate(MORE.items()):
        described = {"seed": 900 + n, "events": events} | SETTINGS.get(name, {})
        incidents[name] = parse(name, described)
    produce(spark, incidents.values(), tmp_path_factory.mktemp("more"))
    return incidents


@pytest.fixture
def local(spark, monkeypatch):
    """Point the agent and the trial of its queries at the local tables."""
    every_cause = dataops.Diagnosis(causes_that_fit=list(Cause), confidence_reason="")
    model = SimpleNamespace(invoke=lambda messages: every_cause)
    model.with_structured_output = lambda *args, **kwargs: model
    monkeypatch.setattr(dataops, "call_tool", partial(call, spark))
    monkeypatch.setattr(dataops, "get_chat_model", lambda settings: model)
    monkeypatch.setattr(sql_trial.store, "is_real_run", lambda run_id: False)
    monkeypatch.setattr(sql_trial.store, "run_statement", partial(run_locally, spark))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_new_failures_match_an_independent_count(spark, development, case):
    """preview_incident.py applies the same rules in plain Python and SQLite."""
    incident = development[case["id"]]
    expected = facts(incident)
    found = call(spark, "get_dq_failures", run_id=incident.run_id)
    rows = {f["rule"]: f["new_rows"] for f in found if f["level"] == "row" and f["new_rows"]}
    short = {re.sub(r".*\.", "", f["checked_table"]) for f in found if f["level"] == "batch"}
    assert rows == expected["new_rows"]
    assert short == {name.split()[0] for name in expected["short_or_missing_files"]}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_every_file_is_described_as_it_was_sent_and_loaded(spark, development, case):
    incident = development[case["id"]]
    found = call(spark, "profile_batches", run_id=incident.run_id)
    loads = build(incident).extra_loads
    expected = {
        (f["source"], str(f["day"]), "" if f["file"].startswith("(") else f["file"]): (
            f["rows"],
            f["loads"],
            f["status"],
        )
        for f in facts(incident)["files"]
    }
    assert {
        (b["entity"], b["batch_date"], (b["source_file"] or "").split("/")[-1]): (
            b["rows_in_file"],
            b["times_loaded"],
            b["size_status"],
        )
        for b in found
    } == expected
    assert sum(b["times_loaded"] > 1 for b in found) == len(loads)


# --- The agent


def answer(incident):
    """The agent's report, after checking that its evidence shows every claim in it."""
    report, items = dataops.triage_with_evidence(incident.run_id)
    by_id = {e.id: e.model_dump(mode="json") for e in items}
    assert [claim_is_valid(c.model_dump(), by_id) for c in report.evidence if c] == [""] * len(
        report.evidence
    )
    assert bool(report.proposed_sql) == ("Tried on a copy" in report.sql_test)
    return report


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_the_checks_reach_the_expected_answer(local, development, case):
    report, expected = answer(development[case["id"]]), case["expected"]
    assert (report.failed_rule, report.root_cause) == (
        expected["failed_rule"],
        expected["root_cause"],
    )
    assert report.upstream_table.removeprefix(P) == expected["upstream_table"]


@pytest.mark.parametrize("name", MORE)
def test_the_checks_on_more_incidents(local, more, name):
    _, cause, table, words = MORE[name]
    report = answer(more[name])
    assert report.root_cause == (cause or dataops.NO_NEW_FAILURES if cause else REFUSED)
    assert report.upstream_table.removeprefix(P) == table
    assert words in json.dumps(report.model_dump(), ensure_ascii=False)
    assert report.bad_rows or report.failed_rule == "batch_row_count_normal"


# --- The trial of a query


def tried(incident, query):
    return sql_trial.try_query(Fix("", query), incident.run_id, "")


def test_one_row_per_claim_is_kept_and_only_exact_copies_go(local, spark, more):
    incident = more["loaded three times"]
    found = tried(incident, one_row_per_claim)
    rows, left = map(int, re.findall(r"(\d+) rows before and (\d+) after", found.text)[0])
    claims = spark.table("scenario_claims").where(f"run_id = '{incident.run_id}'")
    assert found.passed and rows == claims.count()
    assert left == claims.select("claim_id").distinct().count() < rows
    assert not [r for r in spark.sql("SHOW TABLES").collect() if "trial_" in r["tableName"]]


@pytest.mark.parametrize(
    ("name", "query", "words"),
    [
        ("corrected file", one_row_per_claim, "10 claims have copies with different values"),
        ("loaded three times", lambda t: f"SELECT * FROM {t}", "exactly one row"),
        ("loaded three times", lambda t: f"SELECT * FROM {t} LIMIT 9", "exactly one row"),
        (
            "sent again later",
            lambda t: one_row_per_claim(t).replace("BY batch_date,", "BY batch_date DESC,"),
            "exactly one row",
        ),
        ("loaded three times", lambda t: f"SELECT nothing FROM {t}", "could not be tried"),
    ],
)
def test_a_query_that_loses_or_keeps_the_wrong_rows_is_stopped(local, more, name, query, words):
    found = tried(more[name], query)
    assert not found.passed and words in found.text


@pytest.mark.parametrize(
    ("column", "layout", "text"),
    [
        ("loss_date", "dd/MM/yyyy", "31/12/2026"),
        ("loss_date", "MM/dd/yyyy", "12/31/2026"),
        ("loss_date", "dd.MM.yyyy", "31.12.2026"),
        ("loss_date", "dd-MM-yyyy", "31-12-2026"),
        ("loss_date", "MM-dd-yyyy", "12-31-2026"),
        ("reported_date", "yyyyMMdd", "20261231"),
        ("claim_amount", "decimal comma", "1234,56"),
        ("paid_amount", "thousands comma", "1,234.56"),
    ],
)
def test_each_reader_reads_only_its_own_format(spark, column, layout, text):
    right = date(2026, 12, 31) if column.endswith("_date") else 1234.56
    read = {name: reader_sql(column, name, f"'{text}'") for name in READERS[column]}
    (row,) = spark.sql(
        "SELECT " + ", ".join(f"{sql} AS `{name}`" for name, sql in read.items())
    ).collect()
    values = {k: float(v) if k.endswith("comma") and v else v for k, v in row.asDict().items()}
    assert values == dict.fromkeys(values) | {layout: right}
    usual = "2026-12-31" if column.endswith("_date") else "1234.56"
    plain = [reader_sql(column, name, f"'{usual}'") for name in READERS[column]]
    assert set(spark.sql(f"SELECT {', '.join(plain)}").first()) == {None}


# --- Files and their rows

FILE = "/Volumes/main/bronze/landing/claims/batch_date=2026-11-01/claims.csv"


def profile_of_one_file(spark, loaded_by, counted):
    """The profile of a file with three rows. ``counted`` maps paths to the rows found in them."""
    claims = spark.createDataFrame(
        [("run-1", "2026-11-01", FILE, run, f"C{n}") for run in loaded_by for n in range(3)],
        "run_id STRING, batch_date STRING, _source_file STRING, load_run_id STRING, "
        "claim_id STRING",
    )
    file_rows = spark.createDataFrame(
        [("run-1", "claims", *found) for found in counted.items()],
        "run_id STRING, entity STRING, _source_file STRING, rows_in_file BIGINT",
    )
    (file,) = evidence.profile({"claims": claims}, file_rows).collect()
    return file


def test_a_file_is_counted_although_two_readers_write_its_path_differently(spark):
    """The pipeline stores /Volumes/..., and a direct read of the file says dbfs:/Volumes/..."""
    file = profile_of_one_file(spark, ["run-a"], {f"dbfs:{FILE}": 5})
    assert (file["rows_in_file"], file["rows_loaded"]) == (5, 3)


def test_a_loaded_file_that_is_no_longer_there_is_not_called_missing(spark):
    file = profile_of_one_file(spark, ["run-a", "run-b"], {"/another/file.csv": 9})
    assert (file["rows_in_file"], file["rows_loaded"], file["times_loaded"]) == (3, 6, 2)
    assert file["size_status"] == "not enough history"


# --- Which run loaded a row


def test_a_load_is_named_after_the_run_that_made_it(spark):
    log = spark.sql(
        "SELECT named_struct('update_id', id) AS origin, to_timestamp(t) AS timestamp FROM VALUES "
        "('0a1b2c3d-4e5f-0000', '2026-11-07 06:00:00'), "
        "('0a1b2c3d-4e5f-0000', '2026-11-07 06:09:00'), "
        "('ffff0000-1111-0000', '2026-11-07 08:00:00') AS v(id, t)"
    )
    loads = spark.sql(
        "SELECT to_timestamp(t) AS _ingested_at FROM VALUES "
        "('2026-11-07 06:05:00'), ('2026-11-07 06:05:00'), ('2026-11-01 00:00:00') AS v(t)"
    )
    found = evidence.loaded_by(loads, log).orderBy("_ingested_at").collect()
    names = [r["load_run_id"] for r in found]
    assert names == ["load-20261101-000000", "run-0a1b2c3d4e", "run-0a1b2c3d4e"]
