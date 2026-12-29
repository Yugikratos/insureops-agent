"""Turn one pipeline run into evidence tables for the DataOps agent.

Real runs (snapshot.py) and test incidents (lab.py) both come through here, so the agent sees the
same kind of evidence for both. Several runs can be processed at once: every DataFrame has a
run_id, and nothing is compared across runs.

Every raw row needs run_id, batch_date, _source_file, _ingested_at and load_run_id, the pipeline run
that loaded it. The same file under two load_run_ids was loaded twice. Two files with the same
rows were sent twice.
"""

from __future__ import annotations

from collections import defaultdict
from functools import reduce

import column_changes
from batch_sizes import FAILED, judge
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

import dq_rules as rules
from agent.fixes import READERS, RESCUED, reader_sql
from agent.safe_text import identifier

ROW_RULES = {**rules.CLAIMS_DROP, **rules.CLAIMS_WARN}
DUPLICATES = "claim_not_duplicate"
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
MAX_RUNS_LISTED = 5
IDS = {"customers": "customer_id", "policies": "policy_id", "claims": "claim_id"}
# What our side adds to a raw row. Every other column is the source's.
OURS = {"run_id", "batch_date", "load_run_id", "scenario", "phase"}

RUNS = (
    "run_id STRING, run_time TIMESTAMP, previous_run_id STRING, code_version STRING, "
    "previous_code_version STRING, simulated BOOLEAN, lineage_recorded BOOLEAN"
)
FAILURES = (
    "run_id STRING, rule STRING, level STRING, checked_table STRING, failure_key STRING, "
    "is_new BOOLEAN, claim_id STRING, batch_date DATE, source_file STRING, raw_row STRING, "
    "silver_row STRING, wrong_in_raw BOOLEAN, copy_of STRING, policy_sent BOOLEAN, "
    "strange_policy_id BOOLEAN, "
    "column_checked STRING, raw_format STRING, usual_format STRING, format_changed_on DATE, "
    "readable_as STRING"
)
BATCHES = (
    "run_id STRING, entity STRING, batch_date DATE, source_file STRING, rows_in_file BIGINT, "
    "rows_loaded BIGINT, times_loaded BIGINT, load_run_ids STRING, same_rows_in STRING, "
    "rows_in_both BIGINT, usual_rows DOUBLE, good_batches BIGINT, size_status STRING, "
    "is_new_batch BOOLEAN"
)
# The raw claims of the test incidents, laid out like bronze.claims, so that a proposed query can be
# tried on a copy of them.
SCENARIO_CLAIMS = (
    "run_id STRING, claim_id STRING, policy_id STRING, loss_date STRING, reported_date STRING, "
    "cause_of_loss STRING, claim_status STRING, claim_amount STRING, assessed_amount STRING, "
    "paid_amount STRING, adjuster_id STRING, batch_date STRING, _source_file STRING, "
    "_ingested_at TIMESTAMP"
)
TABLES = {
    "dq_runs": RUNS,
    "dq_failures": FAILURES,
    "dq_batches": BATCHES,
    "scenario_claims": SCENARIO_CLAIMS,
}
LINEAGE = "source_table STRING, target_table STRING, recorded_at TIMESTAMP"
# Unity Catalog names no source for a table that is loaded from files, so this name is ours.
FILES = "source files"


# --- Helpers

# A folder can have a name that is no date. Its rows must not stop the job.
DAY = "try_cast(batch_date AS DATE)"


def short_path(column: str) -> Column:
    """Entity, batch folder and file name: enough to find the file, without the full path."""
    return F.regexp_extract(column, r"([^/]+/batch_date=[^/]+/[^/]+)$", 1)


def shown_row() -> Column:
    """The columns worth comparing, as JSON.

    Each value is cut on its own, so that one very long value cannot push the others out of the
    part that the agent sees.
    """
    cells = [F.left(F.col(c).cast("string"), F.lit(MAX_CELL)).alias(c) for c in SHOWN]
    return F.to_json(F.struct(*cells), {"ignoreNullFields": "false"})


def content(df: DataFrame) -> Column:
    """A fingerprint of a row as the source sent it, the same for every copy of the row."""
    names = sorted(c for c in df.columns if c not in OURS and not c.startswith("_"))
    cells = [F.col(identifier(name)).alias(name) for name in names]
    if "_rescued_data" in df.columns:
        cells.append(F.expr(RESCUED).alias("_rescued_data"))
    return F.sha2(F.to_json(F.struct(*cells), {"ignoreNullFields": "false"}), 256)


def format_of(column: str) -> Column:
    """The shape of a raw value: N for digits, A for capitals and a for small letters.

    A minus sign in front is left out, because it changes the value and not the format.
    """
    shape = F.regexp_replace(F.regexp_replace(column, "[A-Z]+", "A"), "[a-z]+", "a")
    shape = F.left(F.regexp_replace(F.regexp_replace(shape, "[0-9]+", "N"), "^-", ""), F.lit(40))
    if column.endswith("_date"):
        unreadable = (shape == "N-N-N") & F.expr(f"try_cast({column} AS DATE) IS NULL")
        shape = F.when(unreadable, F.lit("N-N-N, not a date")).otherwise(shape)
    return F.when(F.coalesce(F.trim(column), F.lit("")) == "", F.lit("empty")).otherwise(shape)


def rows_to_df(spark: SparkSession, rows: list[tuple], schema: str) -> DataFrame:
    return spark.createDataFrame(rows, schema)


# --- Rows


def raw_claims(claims: DataFrame, policies: DataFrame) -> DataFrame:
    """One line per claim and file as they arrived, with what the raw checks say about it."""
    valid = policies.where(rules.RAW_POLICY_VALID)
    # We drop a policy with unreadable terms, but the source did send it.
    arrived = policies.where("policy_id IS NOT NULL")
    known = valid.select("run_id", "policy_id", F.lit(True).alias("raw_policy_found")).distinct()
    # The same policy with its ID written differently, such as POL1 for pol-1. It tells an ID in a
    # new format from a policy that no file holds.
    plain_id = F.upper(F.regexp_replace("policy_id", "[^A-Za-z0-9]", ""))
    sent = arrived.select(
        "run_id", plain_id.alias("plain_id"), F.lit(True).alias("policy_sent")
    ).distinct()
    # What an ID looks like without its numbers, such as POL#. A missing file can only be blamed for
    # IDs that look like those in the files that did arrive.
    kind = F.regexp_replace(plain_id, "[0-9]+", "#")
    kinds = arrived.select("run_id", kind.alias("kind"), F.lit(True).alias("kind_known")).distinct()
    results = [
        F.struct(
            F.lit(rule).alias("rule"),
            F.lit(column).alias("column_checked"),
            (~F.coalesce(F.expr(condition), F.lit(False))).alias("wrong"),
            format_of(column).alias("raw_format"),
        )
        for rule, columns in rules.RAW_CHECKS.items()
        for column, condition in columns.items()
    ]
    row = Window.partitionBy("run_id", "claim_id", "content")
    claim = Window.partitionBy("run_id", "claim_id")
    return (
        claims.withColumn("content", content(claims))
        .withColumn("plain_id", plain_id)
        .withColumn("kind", kind)
        .join(known, ["run_id", "policy_id"], "left")
        .join(sent, ["run_id", "plain_id"], "left")
        .join(F.broadcast(kinds), ["run_id", "kind"], "left")
        .withColumn("strange_policy_id", F.expr("kind IS NOT NULL AND kind_known IS NULL"))
        .fillna(False, ["raw_policy_found", "policy_sent"])
        .withColumn("checks", F.array(*results))
        .withColumn("raw_row", shown_row())
        .withColumn("files_with_row", F.size(F.collect_set("_source_file").over(row)))
        .withColumn("first_file", F.min(F.struct(F.expr(DAY), "_source_file")).over(claim))
        .groupBy("run_id", "claim_id", "batch_date", "_source_file")
        .agg(
            F.count("*").alias("raw_copies"),
            (F.count("*") / F.countDistinct("load_run_id")).alias("copies_per_load"),
            F.max("files_with_row").alias("files_with_row"),
            F.first(F.col("first_file._source_file")).alias("first_file"),
            F.min_by("checks", "content").alias("first_checks"),
            # A file can hold a claim more than once, with other values each time.
            F.sort_array(
                F.collect_list(
                    F.struct(
                        "content",
                        "raw_row",
                        "checks",
                        "policy_sent",
                        "strange_policy_id",
                        *[F.col(c).alias(f"raw_{c}") for c in READERS],
                    )
                )
            ).alias("raw_rows"),
        )
    )


COPY_OF = """
CASE
  WHEN raw_copies IS NULL THEN NULL
  WHEN _source_file = first_file AND copy < copies_per_load THEN 'a row in the same file'
  WHEN _source_file <> first_file AND copy <= copies_per_load THEN
    if(files_with_row > 1, 'a row in another file', 'a claim in another file, with other values')
  WHEN copy <= raw_copies - if(_source_file = first_file, 1, 0) THEN
    'the same file, loaded by another run'
  ELSE 'nothing in the raw layer'
END
"""


FAILS = "exists(r.checks, c -> c.rule = rule AND c.wrong)"
# Our copies of a claim carry no mark of the raw row they came from. So the n-th failing copy is
# compared with the n-th raw row, starting with those that fail the same rule.
OWN_ROW = f"""
coalesce(
  get(concat(filter(raw_rows, r -> {FAILS}), filter(raw_rows, r -> NOT {FAILS})), copy - 1),
  get(raw_rows, 0)
)
"""


def row_failures(silver: DataFrame, claims: DataFrame, policies: DataFrame) -> DataFrame:
    """One row per claim and rule it fails, with the same claim as it arrived.

    ``silver`` holds every checked claim, kept or rejected. The raw values come from bronze and are
    checked on their own, so that a wrong source value can be told from a mistake of ours.
    """
    copy = Window.partitionBy("run_id", "rule", "claim_id", "_source_file").orderBy(F.lit(1))
    failed = (
        silver.withColumn("rule", F.explode(F.expr(rules.failed_rules(ROW_RULES))))
        .withColumn("silver_row", shown_row())
        .withColumn("copy", F.row_number().over(copy))
        .select("run_id", "rule", "claim_id", "_source_file", "silver_row", "copy")
    )
    raw = raw_claims(claims, policies)
    # The files are known even if a row cannot be found in the raw layer any more.
    days = claims.select("run_id", "_source_file", F.expr(DAY).alias("batch_date")).distinct()
    found = (
        failed.join(raw.drop("batch_date"), ["run_id", "claim_id", "_source_file"], "left")
        .withColumn("own_row", F.expr(OWN_ROW))
        .select("*", "own_row.*")
        .join(days, ["run_id", "_source_file"], "left")
        # A rule on several columns failed because of the first one that is wrong in the raw row.
        .withColumn("own", F.expr("filter(checks, c -> c.rule = rule)"))
        .withColumn("check", F.expr("coalesce(get(filter(own, c -> c.wrong), 0), get(own, 0))"))
        .withColumn("copy_of", F.when(F.col("rule") == DUPLICATES, F.expr(COPY_OF)))
        .withColumn(
            "wrong_in_raw",
            F.when(
                F.col("rule") == DUPLICATES, F.col("copy_of") != "nothing in the raw layer"
            ).otherwise(F.col("check.wrong")),
        )
        .withColumns(
            {
                c: F.when(F.col("rule") == "policy_exists", F.col(c))
                for c in ("policy_sent", "strange_policy_id")
            }
        )
        .withColumn("column_checked", F.col("check.column_checked"))
        .withColumn("raw_format", F.col("check.raw_format"))
    )
    return with_changes(found, raw).select(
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
        "wrong_in_raw",
        "copy_of",
        "policy_sent",
        "strange_policy_id",
        "column_checked",
        "raw_format",
        "usual_format",
        "format_changed_on",
        "readable_as",
    )


def with_changes(found: DataFrame, raw: DataFrame) -> DataFrame:
    """Add since when the source writes the column differently, and how it can be read."""
    key = ["run_id", "rule", "column_checked"]
    counted = (
        raw.select("run_id", F.expr(DAY).alias("day"), F.explode("first_checks").alias("c"))
        .select("run_id", "day", "c.*")
        .groupBy(*key, "day", "raw_format")
        .agg(F.count("*").alias("rows"), F.count_if("wrong").alias("wrong"))
    )
    columns = defaultdict(dict)
    for r in counted.where("day IS NOT NULL").collect():
        columns[(r["run_id"], r["rule"], r["column_checked"])][(r["day"], r["raw_format"])] = (
            column_changes.Count(r["rows"], r["wrong"])
        )
    rows = [
        (*column, day, written_as, first, column_changes.usual_format(counts, first))
        for column, counts in columns.items()
        for (day, written_as), first in column_changes.changes(
            # A policy can also be unknown because its own file is missing.
            counts,
            by_format_only=column[1] == "policy_exists",
        ).items()
    ]
    changed = rows_to_df(
        found.sparkSession,
        rows,
        "run_id STRING, rule STRING, column_checked STRING, batch_date DATE, raw_format STRING, "
        "format_changed_on DATE, usual_format STRING",
    )
    new_values = Window.partitionBy(*key, "raw_format", "format_changed_on")
    # The names of the known formats that can read every one of the new values.
    names = [
        F.when(
            (F.col("column_checked") == column)
            & (
                F.count("*").over(new_values)
                == F.count(F.expr(reader_sql(column, name, f"raw_{column}"))).over(new_values)
            ),
            F.lit(name),
        )
        for column, readers in READERS.items()
        for name in readers
    ]
    return (
        found.join(F.broadcast(changed), [*key, "batch_date", "raw_format"], "left")
        .withColumn("names", F.when(F.col("format_changed_on").isNotNull(), F.array(*names)))
        .withColumn("names", F.expr("filter(names, n -> n IS NOT NULL)"))
        # If two formats can read them, such as 05/06/2026, nobody can tell which one is right.
        .withColumn("readable_as", F.when(F.size("names") == 1, F.get("names", F.lit(0))))
    )


# --- Files and batches


def loaded_by(df: DataFrame, event_log: DataFrame) -> DataFrame:
    """Add load_run_id, the pipeline run that loaded each row, from the time it was loaded.

    The pipeline does not store its run with a row. A load outside every run in the event log, which
    does not go back forever, is named after its own time.
    """
    runs = event_log.groupBy(F.col("origin.update_id").alias("update_id")).agg(
        F.min("timestamp").alias("started"), F.max("timestamp").alias("ended")
    )
    times = df.select("_ingested_at").distinct()
    known = (
        times.join(F.broadcast(runs), F.expr("_ingested_at BETWEEN started AND ended"), "left")
        .groupBy("_ingested_at")
        .agg(F.min("update_id").alias("update_id"))
        .select(
            "_ingested_at",
            F.coalesce(
                F.concat(F.lit("run-"), F.left(F.replace("update_id", F.lit("-")), F.lit(10))),
                F.date_format("_ingested_at", "'load-'yyyyMMdd-HHmmss"),
            ).alias("load_run_id"),
        )
    )
    return df.join(F.broadcast(known), "_ingested_at")


def shared_rows(rows: DataFrame) -> DataFrame:
    """For each file, the other file of the same source that holds most of its rows."""
    held = rows.groupBy("run_id", "entity", "_source_file", "content").agg(F.count("*").alias("n"))
    other = held.select("run_id", "entity", "content", F.col("_source_file").alias("other_file"))
    best = Window.partitionBy("run_id", "entity", "_source_file").orderBy(
        F.desc("rows_in_both"), "other_file"
    )
    return (
        held.join(other, ["run_id", "entity", "content"])
        .where("_source_file <> other_file")
        .groupBy("run_id", "entity", "_source_file", "other_file")
        .agg(F.sum("n").alias("rows_in_both"))
        .withColumn("place", F.row_number().over(best))
        .where("place = 1")
        .drop("place")
    )


def profile(bronze: dict[str, DataFrame], file_rows: DataFrame) -> DataFrame:
    """One row per source file, plus one for each batch whose file never arrived. Every source sends
    a file every day, so a day without any file counts too. A longer gap than the batches we compare
    is not filled: then a folder probably has a wrong date.

    ``file_rows`` counts the rows in the files themselves (run_id, entity, _source_file,
    rows_in_file). A loaded file that is no longer there cannot be counted, so the rows that one
    load brought stand in for it. It must never look like a file that did not arrive.
    """
    file = ["run_id", "entity", "_source_file"]
    # Readers write the same path differently, such as /Volumes/... and dbfs:/Volumes/...
    named = short_path("_source_file").alias("_source_file")
    loaded = reduce(
        DataFrame.unionByName,
        [
            df.select(
                "run_id",
                F.lit(entity).alias("entity"),
                F.expr(DAY).alias("batch_date"),
                named,
                "load_run_id",
                F.min("load_run_id")
                .over(Window.partitionBy("run_id", "_source_file"))
                .alias("one"),
                content(df).alias("content"),
            )
            for entity, df in bronze.items()
        ],
    )
    counted = file_rows.select("run_id", "entity", named, "rows_in_file")
    files = (
        loaded.groupBy(*file, "batch_date")
        .agg(
            F.count("*").alias("rows_loaded"),
            F.count_if(F.expr("load_run_id = one")).alias("rows_in_one_load"),
            F.countDistinct("load_run_id").alias("times_loaded"),
            F.array_join(
                F.slice(F.sort_array(F.collect_set("load_run_id")), 1, MAX_RUNS_LISTED), ", "
            ).alias("load_run_ids"),
        )
        .join(counted, file, "left")
        .withColumn("rows_in_file", F.coalesce("rows_in_file", "rows_in_one_load"))
    )
    size = files.select(
        "run_id",
        "entity",
        F.col("_source_file").alias("other_file"),
        F.col("rows_in_file").alias("other_rows"),
        F.col("batch_date").alias("other_date"),
    )
    files = (
        files.join(shared_rows(loaded.where("load_run_id = one")), file, "left")
        .join(size, ["run_id", "entity", "other_file"], "left")
        # A full copy of an earlier file brings no rows of its own.
        .withColumn(
            "own_rows",
            F.expr(
                "if(other_date IS NOT NULL AND other_file < _source_file "
                "AND rows_in_both = rows_in_file AND other_rows = rows_in_file, 0, rows_in_file)"
            ),
        )
    )
    following = F.lead("batch_date").over(Window.partitionBy("run_id").orderBy("batch_date"))
    days = (
        loaded.where("batch_date IS NOT NULL")
        .select("run_id", "batch_date")
        .distinct()
        .withColumn("gap", F.datediff(following, "batch_date"))
        .withColumn("last", F.when(F.col("gap") <= rules.RECENT_BATCHES, F.col("gap") - 1))
        .withColumn("last", F.expr("date_add(batch_date, coalesce(last, 0))"))
        .select("run_id", F.sequence("batch_date", "last").alias("days"))
    )
    expected = days.select("run_id", F.explode("days").alias("batch_date")).crossJoin(
        loaded.select("entity").distinct()
    )
    complete = expected.join(files, ["run_id", "entity", "batch_date"], "left").fillna(
        0, ["rows_loaded", "times_loaded", "rows_in_file", "own_rows"]
    )
    newest = Window.partitionBy("run_id")
    return (
        complete.join(F.broadcast(batch_sizes(complete)), ["run_id", "entity", "batch_date"])
        .withColumn("is_new_batch", F.col("batch_date") == F.max("batch_date").over(newest))
        .withColumnsRenamed({"_source_file": "source_file", "other_file": "same_rows_in"})
    )


def batch_sizes(files: DataFrame) -> DataFrame:
    """How big each batch is, compared with the batches of the same source before it."""
    sent = defaultdict(dict)
    batches = files.groupBy("run_id", "entity", "batch_date").agg(F.sum("own_rows").alias("rows"))
    for r in batches.collect():
        sent[(r["run_id"], r["entity"])][r["batch_date"]] = int(r["rows"] or 0)
    rows = [
        (*source, day, size.usual_rows, size.good_batches, size.status)
        for source, rows_by_day in sent.items()
        for day, size in judge(rows_by_day).items()
    ]
    return rows_to_df(
        files.sparkSession,
        rows,
        "run_id STRING, entity STRING, batch_date DATE, usual_rows DOUBLE, good_batches BIGINT, "
        "size_status STRING",
    )


def batch_failures(batches: DataFrame) -> DataFrame:
    """Batches that never arrived, or that hold far fewer rows than usual."""
    return (
        batches.where(F.col("size_status").isin(*FAILED))
        .select("run_id", "entity", "batch_date")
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


def failures(silver: DataFrame, bronze: dict[str, DataFrame], batches: DataFrame) -> DataFrame:
    return row_failures(silver, bronze["claims"], bronze["policies"]).unionByName(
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


def mark_new_batches(batches: DataFrame, earlier: DataFrame) -> DataFrame:
    """Mark the files that the previous run did not have. ``earlier`` is its profile."""
    key = ["entity", "batch_date", "file"]
    named = F.coalesce("source_file", F.lit("")).alias("file")
    known = earlier.select("entity", "batch_date", named).distinct()
    return (
        batches.withColumn("file", named)
        .join(known.withColumn("known", F.lit(True)), key, "left")
        .withColumn("is_new_batch", F.col("known").isNull())
        .drop("known", "file")
    )


# --- Tables


def create_tables(spark: SparkSession, ops: str) -> None:
    """Create the evidence tables, or add the columns that an older version did not have."""
    for name, columns in TABLES.items():
        spark.sql(f"CREATE TABLE IF NOT EXISTS {ops}.{name} ({columns})")
        known = set(spark.table(f"{ops}.{name}").columns)
        if new := [c for c in columns.split(", ") if c.split()[0] not in known]:
            spark.sql(f"ALTER TABLE {ops}.{name} ADD COLUMNS ({', '.join(new)})")
    spark.sql(f"CREATE TABLE IF NOT EXISTS {ops}.table_lineage ({LINEAGE})")


def record_lineage(spark: SparkSession, ops: str) -> int:
    """Copy this project's lineage from Unity Catalog, and return the number of links.

    The system table is slow, and reading it from several tool calls at once blocked the tool
    server for minutes. It also lags behind the pipeline, so a new table can be missing.

    The first tables of the pipeline are loaded from files. Unity Catalog lists them without a
    source, and here that becomes a link from FILES. Otherwise they would look like tables whose
    lineage is not known yet.
    """
    prefix = ops.removesuffix("ops")
    source, target = F.col("source_table_full_name"), F.col("target_table_full_name")
    ours = [c.startswith(prefix) & ~c.contains(".__") for c in (source, target)]
    from_files = source.isNull() & target.startswith(f"{prefix}bronze.")
    links = (
        spark.table("system.access.table_lineage")
        .where(ours[1] & ((ours[0] & (source != target)) | from_files))
        .select(
            F.coalesce(source, F.lit(FILES)).alias("source_table"), target.alias("target_table")
        )
        .distinct()
        .withColumn("recorded_at", F.current_timestamp())
    )
    links.write.mode("overwrite").saveAsTable(f"{ops}.table_lineage")
    return spark.table(f"{ops}.table_lineage").count()


def save(spark: SparkSession, table: str, df: DataFrame, run_ids: list[str]) -> None:
    """Replace these runs' rows, so that repeating a run does not add them twice."""
    condition = ", ".join(f"'{r}'" for r in run_ids)
    # A table can still have columns that an older version filled. They stay empty for new rows.
    columns = [
        F.col(c) if c in df.columns else F.lit(None).cast(t).alias(c)
        for c, t in spark.table(table).dtypes
    ]
    df.select(*columns).write.mode("overwrite").option(
        "replaceWhere", f"run_id IN ({condition})"
    ).saveAsTable(table)
