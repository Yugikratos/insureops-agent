"""Job task: record evidence for the latest real pipeline run.

Runs after the pipeline. A failure is new if the previous recorded run did not have it. On the
first run there is nothing to compare with, so failures in the newest batch count as new.
"""

from __future__ import annotations

import argparse
import sys
from functools import reduce


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--root", "--bronze", "--silver", "--ops", "--landing", "--code-version"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    sys.path[:0] = [args.root, f"{args.root}/triage", f"{args.root}/pipeline"]

    import evidence
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql import functions as F

    spark = SparkSession.builder.getOrCreate()
    evidence.create_tables(spark, args.ops)

    log = spark.table(f"{args.ops}.pipeline_event_log")
    update = (
        log.where("event_type = 'update_progress' AND details:update_progress.state = 'COMPLETED'")
        .orderBy(F.desc("timestamp"))
        .selectExpr("origin.update_id AS update_id", "timestamp")
        .first()
    )
    if update is None:
        raise SystemExit("The pipeline has not completed a run yet.")
    run_id = f"run-{update['update_id'].replace('-', '')[:10]}"
    previous = (
        spark.table(f"{args.ops}.dq_runs")
        .where(F.expr("NOT simulated") & (F.col("run_id") != run_id))
        .where(F.col("run_time") < F.lit(update["timestamp"]))
        .orderBy(F.desc("run_time"))
        .first()
    )

    def with_run(df: DataFrame) -> DataFrame:
        return df.withColumn("run_id", F.lit(run_id))

    bronze = {
        entity: with_run(evidence.loaded_by(spark.table(f"{args.bronze}.{entity}"), log))
        for entity in evidence.IDS
    }
    silver = with_run(
        spark.table(f"{args.silver}.claims").unionByName(
            spark.table(f"{args.silver}.claims_quarantine"), allowMissingColumns=True
        )
    )
    file_rows = reduce(
        DataFrame.unionByName,
        [
            with_run(
                spark.read.option("header", "true")
                # Only the rows are counted. With a schema, an empty folder is no error.
                .schema("first_column STRING")
                .csv(f"{args.landing}/{entity}")
                .groupBy(F.col("_metadata.file_path").alias("_source_file"))
                .agg(F.count("*").alias("rows_in_file"))
            ).withColumn("entity", F.lit(entity))
            for entity in evidence.IDS
        ],
    )
    batches = evidence.profile(bronze, file_rows)
    found = evidence.failures(silver, bronze, batches)
    if previous:
        earlier = with_run(
            spark.table(f"{args.ops}.dq_failures")
            .where(F.col("run_id") == previous["run_id"])
            .select("failure_key")
        )
        found = evidence.mark_new(found, earlier)
        batches = evidence.mark_new_batches(
            batches,
            spark.table(f"{args.ops}.dq_batches").where(F.col("run_id") == previous["run_id"]),
        )
    else:
        newest = batches.agg(F.max("batch_date")).first()[0]
        # A failing row whose batch date cannot be read counts as new too.
        newest = F.coalesce(F.col("batch_date") == F.lit(newest), F.lit(True))
        found = found.withColumn("is_new", newest)

    # If a run is recorded again, our code may have been released in the meantime.
    recorded = spark.table(f"{args.ops}.dq_runs").where(F.col("run_id") == run_id).first()
    links = evidence.record_lineage(spark, args.ops)
    run = [
        (
            run_id,
            update["timestamp"],
            previous["run_id"] if previous else None,
            recorded["code_version"] if recorded else args.code_version,
            previous["code_version"] if previous else None,
            False,
            links > 0,
        )
    ]
    tables = {
        "dq_failures": found,
        "dq_batches": batches,
        "dq_runs": spark.createDataFrame(run, evidence.RUNS),
    }
    for table, df in tables.items():
        evidence.save(spark, f"{args.ops}.{table}", df, [run_id])
    counts = spark.table(f"{args.ops}.dq_failures").where(F.col("run_id") == run_id)
    for row in counts.groupBy("rule").agg(F.count("*"), F.count_if("is_new")).collect():
        print(tuple(row))
    print("lineage links:", links)


if __name__ == "__main__":
    main()
