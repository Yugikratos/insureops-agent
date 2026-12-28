"""Job task: produce the triage scenarios on demand and record their evidence.

The generator writes each scenario's files to the volume. They are loaded, typed and checked by
the pipeline's own code (pipeline/claim_checks.py and dq_rules.py), and the evidence is recorded
exactly as for a real run. The pipeline's own tables are not touched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--root", "--ops", "--volume"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    sys.path[:0] = [f"{args.root}/{d}" for d in ("triage", "pipeline", "data")]

    import evidence
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql import functions as F

    import dq_rules as rules
    from claim_checks import POLICY_AMOUNTS, POLICY_DATES, check_claims, typed
    from generator.scenarios import LAST, SCENARIOS, write

    spark = SparkSession.builder.getOrCreate()
    evidence.create_tables(spark, args.ops)
    files = sum(write(s, Path(args.volume)) for s in SCENARIOS)
    print(f"{len(SCENARIOS)} scenarios, {files} files")

    # Each scenario is loaded twice: "before" is the previous run, without the incident.
    repeats = spark.createDataFrame(
        [
            (s.run_id, f"{entity}/batch_date={day}/{name}")
            for s in SCENARIOS
            for entity, day, name in s.loaded_twice
        ],
        "scenario STRING, repeated_file STRING",
    )
    bugs = spark.createDataFrame(
        [(s.run_id, s.bug) for s in SCENARIOS], "scenario STRING, bug STRING"
    )

    def load(entity: str) -> DataFrame:
        paths = [f"{args.volume}/{s.run_id}/{entity}" for s in SCENARIOS]
        raw = (
            spark.read.option("header", "true")
            .option("recursiveFileLookup", "true")
            .csv(paths)
            .withColumn("_source_file", F.col("_metadata.file_path"))
            .withColumn("scenario", F.regexp_extract("_source_file", r"(run-[0-9a-f]{10})/", 1))
            .withColumn("batch_date", F.regexp_extract("_source_file", r"batch_date=([\d-]+)/", 1))
            .withColumn("_ingested_at", F.to_timestamp("batch_date"))
        )
        after = raw.withColumn("phase", F.lit("after"))
        again = (
            after.withColumn("repeated_file", evidence.short_path("_source_file"))
            .join(F.broadcast(repeats), ["scenario", "repeated_file"])
            .drop("repeated_file")
            .withColumn("_ingested_at", F.expr("_ingested_at + INTERVAL 1 HOUR"))
        )
        before = raw.where(F.col("batch_date") < str(LAST)).withColumn("phase", F.lit("before"))
        both = after.unionByName(again).unionByName(before)
        return both.withColumn("run_id", F.concat_ws(":", "scenario", "phase"))

    def break_code(df: DataFrame) -> DataFrame:
        """Apply a scenario's bug to our typed values. The raw values stay as they arrived."""
        after = F.col("phase") == "after"
        swapped = F.expr(
            "try_cast(try_to_timestamp(date_format(loss_date, 'yyyy-MM-dd'), 'yyyy-dd-MM') AS DATE)"
        )
        return (
            df.join(F.broadcast(bugs), "scenario")
            .withColumn(
                "loss_date",
                F.when(after & (F.col("bug") == "swap_day_month"), swapped).otherwise(
                    F.col("loss_date")
                ),
            )
            .withColumn(
                "claim_amount",
                F.when(after & (F.col("bug") == "flip_sign"), -F.col("claim_amount")).otherwise(
                    F.col("claim_amount")
                ),
            )
        )

    bronze = {entity: load(entity) for entity in evidence.IDS}
    policies = typed(bronze["policies"], POLICY_DATES, POLICY_AMOUNTS).where(
        rules.all_pass({**rules.POLICIES_FAIL, **rules.POLICIES_DROP})
    )
    silver = check_claims(bronze["claims"], policies, keys=["run_id"], after_typing=break_code)
    file_rows = None
    for entity, df in bronze.items():
        once = (
            df.where("phase = 'after'")
            .groupBy("scenario", "_source_file", "_ingested_at")
            .agg(F.count("*").alias("n"))
            .groupBy("scenario", "_source_file")
            .agg(F.min("n").alias("rows_in_file"))
            .withColumn("entity", F.lit(entity))
        )
        file_rows = once if file_rows is None else file_rows.unionByName(once)
    phases = spark.createDataFrame([("before",), ("after",)], "phase STRING")
    file_rows = (
        file_rows.crossJoin(phases)
        .withColumn("run_id", F.concat_ws(":", "scenario", "phase"))
        .drop("scenario", "phase")
    )

    batches = evidence.profile(bronze, file_rows)
    found = evidence.failures(silver, bronze["claims"], batches)

    def only(df: DataFrame, phase: str) -> DataFrame:
        return df.where(F.col("run_id").endswith(f":{phase}")).withColumn(
            "run_id", F.split("run_id", ":")[0]
        )

    runs = [
        (s.run_id, None, f"{s.run_id}-previous", s.releases[1], s.releases[0], True)
        for s in SCENARIOS
    ]
    runs = spark.createDataFrame(runs, evidence.RUNS).withColumn(
        "run_time", F.to_timestamp(F.lit(str(LAST)))
    )
    ids = [s.run_id for s in SCENARIOS]
    marked = evidence.mark_new(only(found, "after"), only(found, "before"))
    evidence.save(spark, args.ops, "dq_failures", marked, ids)
    evidence.save(spark, args.ops, "dq_batches", only(batches, "after"), ids)
    evidence.save(spark, args.ops, "dq_runs", runs, ids)

    saved = spark.table(f"{args.ops}.dq_failures").where(F.col("run_id").isin(ids))
    for row in (
        saved.where("is_new").groupBy("run_id", "rule").count().orderBy("run_id", F.desc("count"))
    ).collect():
        print(*row)


if __name__ == "__main__":
    main()
