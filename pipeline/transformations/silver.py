"""Silver: typed, validated records. Rules live in dq_rules.py."""

from pyspark import pipelines as dp
from pyspark.sql import Window
from pyspark.sql import functions as F

import dq_rules as rules

BRONZE = spark.conf.get("insureops.bronze_schema")
SILVER = spark.conf.get("insureops.silver_schema")


def typed(df, dates=(), decimals=()):
    columns = {c: F.to_date(c) for c in ("batch_date", *dates)}
    columns |= {c: F.col(c).cast("decimal(18,2)") for c in decimals}
    return df.withColumns(columns).drop("_rescued_data")


@dp.table(
    name=f"{SILVER}.customers",
    comment="Policyholders with typed columns.",
    table_properties={"quality": "silver"},
)
@dp.expect_all_or_fail(rules.CUSTOMERS_FAIL)
@dp.expect_all(rules.CUSTOMERS_WARN)
def customers():
    return typed(
        spark.readStream.table(f"{BRONZE}.customers"), dates=("date_of_birth", "created_date")
    )


@dp.table(
    name=f"{SILVER}.policies",
    comment="Policies with typed terms, limits and deductibles.",
    table_properties={"quality": "silver"},
)
@dp.expect_all_or_fail(rules.POLICIES_FAIL)
@dp.expect_all_or_drop(rules.POLICIES_DROP)
def policies():
    return typed(
        spark.readStream.table(f"{BRONZE}.policies"),
        dates=("effective_date", "expiry_date"),
        decimals=("annual_premium", "coverage_limit", "deductible"),
    )


@dp.temporary_view(name="claims_checked")
def claims_checked():
    """Typed claims plus the two facts a row-level rule cannot see on its own."""
    claims = typed(
        spark.read.table(f"{BRONZE}.claims"),
        dates=("loss_date", "reported_date"),
        decimals=("claim_amount", "assessed_amount", "paid_amount"),
    )
    first_seen = Window.partitionBy("claim_id").orderBy("batch_date", "_source_file")
    known = (
        spark.read.table(f"{SILVER}.policies")
        .select("policy_id")
        .distinct()
        .withColumn("policy_found", F.lit(True))
    )
    return (
        claims.withColumn("duplicate_rank", F.row_number().over(first_seen))
        .join(known, "policy_id", "left")
        .withColumn("policy_found", F.coalesce("policy_found", F.lit(False)))
    )


@dp.materialized_view(
    name=f"{SILVER}.claims",
    comment="Validated claims. Rejected rows are in claims_quarantine.",
    table_properties={"quality": "silver"},
)
@dp.expect_all_or_fail(rules.CLAIMS_FAIL)
@dp.expect_all_or_drop(rules.CLAIMS_DROP)
@dp.expect_all(rules.CLAIMS_WARN)
def claims():
    return spark.read.table("claims_checked").withColumn(
        "is_amount_valid", F.expr(rules.all_pass(rules.CLAIMS_WARN))
    )


@dp.materialized_view(
    name=f"{SILVER}.claims_quarantine",
    comment="Claims rejected by silver.claims, with the names of the rules they failed.",
    table_properties={"quality": "quarantine"},
)
def claims_quarantine():
    return (
        spark.read.table("claims_checked")
        .where(f"NOT ({rules.all_pass(rules.CLAIMS_DROP)})")
        .withColumn("failed_rules", F.expr(rules.failed_rules(rules.CLAIMS_DROP)))
    )
