"""Turn one pipeline run into evidence tables for the DataOps agent.

Real runs (snapshot.py) and test scenarios (lab.py) both come through here, so the agent sees
the same kind of evidence for both. Several runs can be processed at once: every DataFrame has a
run_id, and nothing is compared across runs.
"""

from __future__ import annotations

from functools import reduce

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

import dq_rules as rules

ROW_RULES = {**rules.CLAIMS_DROP, **rules.CLAIMS_WARN}
SHOWN = (
    "claim_id",
    "policy_id",
    "loss_date",
    "reported_date",
    "cause_of_loss",
    "claim_status",
    "claim_amount",
    "assessed_amount",
    "paid_amount",
)
MAX_CELL = 200
IDS = {"customers": "customer_id", "policies": "policy_id", "claims": "claim_id"}

RUNS = (
    "run_id STRING, run_time TIMESTAMP, previous_run_id STRING, code_version STRING, "
    "previous_code_version STRING, simulated BOOLEAN"
)
FAILURES = (
    "run_id STRING, rule STRING, level STRING, checked_table STRING, failure_key STRING, "
    "is_new BOOLEAN, claim_id STRING, batch_date DATE, source_file STRING, raw_row STRING, "
    "silver_row STRING, copies_loaded_from_file BIGINT, files_containing_claim BIGINT"
)
BATCHES = (
    "run_id STRING, entity STRING, batch_date DATE, source_file STRING, rows_in_file BIGINT, "
    "rows_loaded BIGINT, times_loaded BIGINT, distinct_ids BIGINT, usual_rows DOUBLE, "
    "is_new_batch BOOLEAN"
)
TABLES = {"dq_runs": RUNS, "dq_failures": FAILURES, "dq_batches": BATCHES}
LINEAGE = "source_table STRING, target_table STRING, recorded_at TIMESTAMP"


def short_path(column: str):
    """Entity, batch folder and file name: enough to find the file, without the full path."""
    return F.regexp_extract(column, r"([^/]+/batch_date=[^/]+/[^/]+)$", 1)


def shown_row():
    """The columns worth comparing, as JSON.

    Each value is cut on its own, so that one very long value cannot push the others out of the
    part that the agent sees.
    """
    cells = [F.left(F.col(c).cast("string"), F.lit(MAX_CELL)).alias(c) for c in SHOWN]
    return F.to_json(F.struct(*cells), {"ignoreNullFields": "false"})


def row_failures(silver: DataFrame, bronze: DataFrame) -> DataFrame:
    """One row per claim and rule it fails, with the same claim as it arrived.

    ``silver`` holds every checked claim, kept or rejected. The raw values come from bronze, so
    the two can be compared.
    """
    copy = Window.partitionBy("run_id", "rule", "claim_id", "_source_file").orderBy(F.lit(1))
    failed = (
        silver.withColumn("rule", F.explode(F.expr(rules.failed_rules(ROW_RULES))))
        .withColumn("silver_row", shown_row())
        .withColumn("copy", F.row_number().over(copy))
        .select("run_id", "rule", "claim_id", "batch_date", "_source_file", "silver_row", "copy")
    )
    raw = bronze.groupBy("run_id", "claim_id", "_source_file").agg(
        F.first(shown_row()).alias("raw_row"),
        F.count("*").alias("copies_loaded_from_file"),
    )
    files = bronze.groupBy("run_id", "claim_id").agg(
        F.countDistinct("_source_file").alias("files_containing_claim")
    )
    return (
        failed.join(raw, ["run_id", "claim_id", "_source_file"], "left")
        .join(files, ["run_id", "claim_id"], "left")
        .select(
            "run_id",
            "rule",
            F.lit("row").alias("level"),
            F.lit("silver.claims").alias("checked_table"),
            F.concat_ws("|", "rule", "claim_id", short_path("_source_file"), "copy").alias(
                "failure_key"
            ),
            "claim_id",
            "batch_date",
            short_path("_source_file").alias("source_file"),
            "raw_row",
            "silver_row",
            "copies_loaded_from_file",
            "files_containing_claim",
        )
    )


def profile(bronze: dict[str, DataFrame], file_rows: DataFrame) -> DataFrame:
    """One row per source file, plus one for each batch whose file never arrived.

    ``file_rows`` counts the rows in the files themselves (run_id, entity, _source_file,
    rows_in_file), which shows when a file was loaded more than once.
    """
    loaded = reduce(
        DataFrame.unionByName,
        [
            df.select(
                "run_id",
                F.lit(entity).alias("entity"),
                F.to_date("batch_date").alias("batch_date"),
                "_source_file",
                "_ingested_at",
                F.col(IDS[entity]).alias("id"),
            )
            for entity, df in bronze.items()
        ],
    )
    files = (
        loaded.groupBy("run_id", "entity", "batch_date", "_source_file")
        .agg(
            F.count("*").alias("rows_loaded"),
            F.countDistinct("_ingested_at").alias("times_loaded"),
            F.countDistinct("id").alias("distinct_ids"),
        )
        .join(file_rows, ["run_id", "entity", "_source_file"], "left")
    )
    expected = (
        loaded.select("run_id", "batch_date")
        .distinct()
        .crossJoin(loaded.select("entity").distinct())
    )
    complete = expected.join(files, ["run_id", "entity", "batch_date"], "left").fillna(
        0, ["rows_loaded", "times_loaded", "distinct_ids", "rows_in_file"]
    )
    totals = complete.groupBy("run_id", "entity", "batch_date").agg(
        F.sum("rows_loaded").alias("batch_rows")
    )
    usual = totals.groupBy("run_id", "entity").agg(F.median("batch_rows").alias("usual_rows"))
    newest = Window.partitionBy("run_id")
    return (
        complete.join(usual, ["run_id", "entity"])
        .join(totals, ["run_id", "entity", "batch_date"])
        .withColumn("is_new_batch", F.col("batch_date") == F.max("batch_date").over(newest))
        .withColumn("source_file", F.nullif(short_path("_source_file"), F.lit("")))
        .drop("_source_file")
    )


def batch_failures(batches: DataFrame) -> DataFrame:
    """Batches that hold far fewer rows than usual."""
    low = batches.where(F.col("batch_rows") < rules.MIN_SHARE_OF_USUAL_ROWS * F.col("usual_rows"))
    return (
        low.select("run_id", "entity", "batch_date")
        .distinct()
        .select(
            "run_id",
            F.lit(rules.BATCH_ROW_COUNT_RULE).alias("rule"),
            F.lit("batch").alias("level"),
            F.concat(F.lit("bronze."), "entity").alias("checked_table"),
            F.concat_ws("|", F.lit(rules.BATCH_ROW_COUNT_RULE), "entity", "batch_date").alias(
                "failure_key"
            ),
            "batch_date",
        )
    )


def failures(silver: DataFrame, bronze: DataFrame, batches: DataFrame) -> DataFrame:
    return row_failures(silver, bronze).unionByName(
        batch_failures(batches), allowMissingColumns=True
    )


def mark_new(found: DataFrame, earlier: DataFrame) -> DataFrame:
    """Mark failures that the previous run did not have. ``earlier`` has run_id, failure_key."""
    known = earlier.select("run_id", "failure_key").distinct().withColumn("known", F.lit(True))
    return (
        found.join(known, ["run_id", "failure_key"], "left")
        .withColumn("is_new", F.col("known").isNull())
        .drop("known")
    )


def create_tables(spark: SparkSession, ops: str) -> None:
    for name, columns in TABLES.items():
        spark.sql(f"CREATE TABLE IF NOT EXISTS {ops}.{name} ({columns})")
    spark.sql(f"CREATE TABLE IF NOT EXISTS {ops}.table_lineage ({LINEAGE})")


def record_lineage(spark: SparkSession, ops: str) -> int:
    """Copy this project's lineage from Unity Catalog, and return the number of links.

    The system table is slow, and reading it from several tool calls at once blocked the tool
    server for minutes. It also lags behind the pipeline, so a new table can be missing.
    """
    prefix = ops.removesuffix("ops")
    source, target = F.col("source_table_full_name"), F.col("target_table_full_name")
    ours = [c.startswith(prefix) & ~c.contains(".__") for c in (source, target)]
    links = (
        spark.table("system.access.table_lineage")
        .where(ours[0] & ours[1] & (source != target))
        .select(source.alias("source_table"), target.alias("target_table"))
        .distinct()
        .withColumn("recorded_at", F.current_timestamp())
    )
    links.write.mode("overwrite").saveAsTable(f"{ops}.table_lineage")
    return spark.table(f"{ops}.table_lineage").count()


def save(spark: SparkSession, ops: str, name: str, df: DataFrame, run_ids: list[str]) -> None:
    """Replace these runs' rows, so that repeating a run does not add them twice."""
    columns = [c.split()[0] for c in TABLES[name].split(", ")]
    condition = ", ".join(f"'{r}'" for r in run_ids)
    df.select(*columns).write.mode("overwrite").option(
        "replaceWhere", f"run_id IN ({condition})"
    ).saveAsTable(f"{ops}.{name}")
