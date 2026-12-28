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
    sys.path[:0] = [f"{args.root}/triage", f"{args.root}/pipeline"]

    import evidence
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql import functions as F

    spark = SparkSession.builder.getOrCreate()
    evidence.create_tables(spark, args.ops)

    update = (
        spark.table(f"{args.ops}.pipeline_event_log")
        .where("event_type = 'update_progress' AND details:update_progress.state = 'COMPLETED'")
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

    bronze = {e: with_run(spark.table(f"{args.bronze}.{e}")) for e in evidence.IDS}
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
                .csv(f"{args.landing}/{entity}")
                .groupBy(F.col("_metadata.file_path").alias("_source_file"))
                .agg(F.count("*").alias("rows_in_file"))
            ).withColumn("entity", F.lit(entity))
            for entity in evidence.IDS
        ],
    )
    batches = evidence.profile(bronze, file_rows)
    found = evidence.failures(silver, bronze["claims"], batches)
    if previous:
        earlier = with_run(
            spark.table(f"{args.ops}.dq_failures")
            .where(F.col("run_id") == previous["run_id"])
            .select("failure_key")
        )
        found = evidence.mark_new(found, earlier)
    else:
        newest = batches.agg(F.max("batch_date")).first()[0]
        found = found.withColumn("is_new", F.col("batch_date") == F.lit(newest))

    run = [
        (
            run_id,
            update["timestamp"],
            previous["run_id"] if previous else None,
            args.code_version,
            previous["code_version"] if previous else None,
            False,
        )
    ]
    evidence.save(spark, args.ops, "dq_failures", found, [run_id])
    evidence.save(spark, args.ops, "dq_batches", batches, [run_id])
    evidence.save(spark, args.ops, "dq_runs", spark.createDataFrame(run, evidence.RUNS), [run_id])
    counts = spark.table(f"{args.ops}.dq_failures").where(F.col("run_id") == run_id)
    for row in counts.groupBy("rule").agg(F.count("*"), F.count_if("is_new")).collect():
        print(tuple(row))
    print("lineage links:", evidence.record_lineage(spark, args.ops))


if __name__ == "__main__":
    main()
