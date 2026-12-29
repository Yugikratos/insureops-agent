"""Job task: produce the test incidents and record their evidence.

The cases describe their incidents as data (data/generator/incidents.py). Their files are written to
a volume and then loaded, typed and checked by the pipeline's own code (pipeline/claim_checks.py and
dq_rules.py). The evidence is recorded exactly as for a real run. The pipeline's own tables are not
touched.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

CASES = {"development": "triage.yaml", "heldout": "triage_heldout.yaml"}
# What the evidence can only know from the raw rows.
FROM_RAW = (
    "raw_row",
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


def loading_run(*parts: object) -> str:
    """An opaque ID for another run of ours, such as the one that loaded an earlier batch."""
    return "run-" + hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:10]


def loads_of(built: list) -> list[tuple]:
    """One line for each time a file was loaded: (incident, phase, file, loading run, repeat).

    "before" is what the previous run saw: every batch except the newest, each loaded once.
    """
    from generator.incidents import NEWEST

    lines = []
    for incident, delivery in built:
        for key in delivery.files:
            source, day, name = key
            file = f"{source}/batch_date={day}/{name}"
            run = incident.run_id if day == NEWEST else loading_run(incident.run_id, day)
            lines.append((incident.run_id, "after", file, run, 0))
            if day < NEWEST:
                lines.append((incident.run_id, "before", file, run, 0))
            for repeat in range(1, delivery.extra_loads.get(key, 0) + 1):
                again = loading_run(incident.run_id, file, repeat)
                lines.append((incident.run_id, "after", file, again, repeat))
    return lines


def evidence_of(spark, built: list, folder: str) -> dict:
    """The evidence for these incidents, as DataFrames by table name.

    ``built`` has (incident, delivery) pairs whose files are under folder/<run ID>.
    """
    import evidence
    from pyspark.sql import DataFrame
    from pyspark.sql import functions as F

    import dq_rules as rules
    from claim_checks import POLICY_AMOUNTS, POLICY_DATES, check_claims, typed
    from generator.incidents import NEWEST

    loads = spark.createDataFrame(
        loads_of(built),
        "incident STRING, phase STRING, file STRING, load_run_id STRING, repeat INT",
    )
    bugs = spark.createDataFrame(
        [(i.run_id, ",".join(d.bugs)) for i, d in built], "incident STRING, bugs STRING"
    )

    def read(entity: str) -> DataFrame:
        # Exactly these files, because the folder can still hold some of an older version.
        paths = [
            f"{folder}/{incident.run_id}/{source}/batch_date={day}/{name}"
            for incident, delivery in built
            for source, day, name in delivery.files
            if source == entity
        ]
        return (
            spark.read.option("header", "true")
            .csv(paths)
            .withColumn("_source_file", F.col("_metadata.file_path"))
            .withColumn("incident", F.regexp_extract("_source_file", r"(run-[0-9a-f]{10})/", 1))
            .withColumn("batch_date", F.regexp_extract("_source_file", r"batch_date=([\d-]+)/", 1))
            .withColumn("file", evidence.short_path("_source_file"))
        )

    def load(entity: str) -> DataFrame:
        # A file is loaded on its own day. Repeats came after the previous run.
        day = f"to_timestamp(if(repeat = 0, batch_date, '{NEWEST}'))"
        time = f"{day} + make_interval(0, 0, 0, 0, repeat)"
        return (
            read(entity)
            .join(F.broadcast(loads), ["incident", "file"])
            .withColumn("_ingested_at", F.expr(time))
            .withColumn("run_id", F.concat_ws(":", "incident", "phase"))
            .drop("file", "repeat")
        )

    def break_code(df: DataFrame) -> DataFrame:
        """Apply our own bugs to the typed values. The raw values stay as they arrived."""

        def has(bug: str) -> str:
            return f"phase = 'after' AND array_contains(split(bugs, ','), '{bug}')"

        values = {
            "loss_date": f"""CASE
                WHEN {has("swap_day_month")} THEN try_cast(
                    try_to_timestamp(date_format(loss_date, 'yyyy-MM-dd'), 'yyyy-dd-MM') AS DATE)
                WHEN {has("add_a_year")} THEN date_add(loss_date, 365)
                ELSE loss_date END""",
            "claim_amount": f"if({has('flip_sign')}, -claim_amount, claim_amount)",
            "policy_id": f"""CASE
                WHEN {has("cut_policy_id")} THEN left(policy_id, length(policy_id) - 1)
                WHEN {has("lose_policy_id")} THEN NULL
                ELSE policy_id END""",
            "copies": f"explode(if({has('double_rows')}, array(1, 2), array(1)))",
        }
        broken = df.join(F.broadcast(bugs), "incident")
        for column, value in values.items():
            broken = broken.withColumn(column, F.expr(value))
        return broken.drop("copies", "bugs")

    bronze = {entity: load(entity) for entity in evidence.IDS}
    policies = typed(bronze["policies"], POLICY_DATES, POLICY_AMOUNTS).where(
        rules.all_pass({**rules.POLICIES_FAIL, **rules.POLICIES_DROP})
    )
    silver = check_claims(bronze["claims"], policies, keys=["run_id"], after_typing=break_code)
    file_rows = None
    for entity in evidence.IDS:
        rows = (
            read(entity)
            .groupBy("incident", "_source_file")
            .agg(F.count("*").alias("rows_in_file"))
            .withColumn("entity", F.lit(entity))
            .withColumn("phase", F.explode(F.array(F.lit("before"), F.lit("after"))))
            .withColumn("run_id", F.concat_ws(":", "incident", "phase"))
            .drop("incident", "phase")
        )
        file_rows = rows if file_rows is None else file_rows.unionByName(rows)

    batches = evidence.profile(bronze, file_rows)
    found = evidence.failures(silver, bronze, batches)

    def only(df: DataFrame, phase: str) -> DataFrame:
        return df.where(F.col("run_id").endswith(f":{phase}")).withColumn(
            "run_id", F.split("run_id", ":")[0]
        )

    failures = evidence.mark_new(only(found, "after"), only(found, "before"))
    unknown = F.col("run_id").isin([i.run_id for i, d in built if not d.raw_rows_available])
    for column in FROM_RAW:
        failures = failures.withColumn(column, F.when(~unknown, F.col(column)))
    runs = [
        (
            incident.run_id,
            loading_run(incident.run_id, "previous"),
            incident.releases[1],
            incident.releases[0],
            True,
            delivery.lineage_available,
        )
        for incident, delivery in built
    ]
    without_time = evidence.RUNS.replace("run_time TIMESTAMP, ", "")
    return {
        "dq_failures": failures,
        "dq_batches": only(batches, "after"),
        "dq_runs": spark.createDataFrame(runs, without_time).withColumn(
            "run_time", F.to_timestamp(F.lit(str(NEWEST)))
        ),
        # The raw claims, so that a proposed query can be tried on a copy of them.
        "scenario_claims": only(bronze["claims"], "after").select(
            *[column.split()[0] for column in evidence.SCENARIO_CLAIMS.split(", ")]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--root", "--ops", "--volume"):
        parser.add_argument(name, required=True)
    parser.add_argument("--set", choices=CASES, default="development")
    args = parser.parse_args()
    sys.path[:0] = [args.root, *(f"{args.root}/{d}" for d in ("triage", "pipeline", "data"))]

    import evidence
    import yaml
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    from generator.incidents import parse, write

    path = Path(args.root) / "evals" / "golden" / CASES[args.set]
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    if args.set == "heldout" and any(c["status"] != "APPROVED" for c in cases):
        raise SystemExit("The owner has not approved the held-out cases yet.")
    incidents = [parse(c["id"], c["incident"]) for c in cases]
    built = [(i, write(i, Path(args.volume))) for i in incidents]
    print(f"{len(built)} incidents, {sum(len(d.files) for _, d in built)} files")

    spark = SparkSession.builder.getOrCreate()
    evidence.create_tables(spark, args.ops)
    ids = [i.run_id for i in incidents]
    for table, df in evidence_of(spark, built, args.volume).items():
        evidence.save(spark, f"{args.ops}.{table}", df, ids)
    if args.set == "development":  # What is in the held-out cases is never printed.
        saved = spark.table(f"{args.ops}.dq_failures").where(F.col("run_id").isin(ids))
        counts = saved.where("is_new").groupBy("run_id", "rule").count()
        for row in counts.orderBy("run_id", F.desc("count")).collect():
            print(*row)


if __name__ == "__main__":
    main()
