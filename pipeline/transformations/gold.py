"""Gold: business tables for reporting and for the Analyst agent."""

from pyspark import pipelines as dp
from pyspark.sql import functions as F

SILVER = spark.conf.get("insureops.silver_schema")
GOLD = spark.conf.get("insureops.gold_schema")


@dp.materialized_view(
    name=f"{GOLD}.claims_summary",
    comment=(
        "Claims by policy region, product and loss month. Amounts exclude claims "
        "whose claim_amount failed validation; those are counted in flagged_claims."
    ),
    table_properties={"quality": "gold"},
)
def claims_summary():
    claims = spark.read.table(f"{SILVER}.claims")
    policies = spark.read.table(f"{SILVER}.policies").select("policy_id", "region", "product")
    valid = F.col("is_amount_valid")
    return (
        claims.join(policies, "policy_id")
        .groupBy("region", "product", F.trunc("loss_date", "month").alias("loss_month"))
        .agg(
            F.count("*").alias("claim_count"),
            F.count_if(F.col("claim_status") == "Open").alias("open_claims"),
            F.count_if(F.col("claim_status") == "Closed").alias("closed_claims"),
            F.count_if(F.col("claim_status") == "Denied").alias("denied_claims"),
            F.count_if(~valid).alias("flagged_claims"),
            F.coalesce(F.sum(F.when(valid, F.col("claim_amount"))), F.lit(0)).alias(
                "total_claimed"
            ),
            F.coalesce(F.sum(F.when(valid, F.col("paid_amount"))), F.lit(0)).alias("total_paid"),
            F.round(F.avg(F.when(valid, F.col("claim_amount"))), 2).alias("avg_claim_amount"),
        )
    )


@dp.materialized_view(
    name=f"{GOLD}.claim_leakage",
    comment=(
        "Claims paid above the policy entitlement. Entitlement is the assessed loss less "
        "the deductible, capped at the coverage limit, and zero for denied claims."
    ),
    table_properties={"quality": "gold"},
)
def claim_leakage():
    claims = spark.read.table(f"{SILVER}.claims").where("is_amount_valid")
    policies = spark.read.table(f"{SILVER}.policies").select(
        "policy_id", "region", "product", "coverage_limit", "deductible"
    )
    return (
        claims.join(policies, "policy_id")
        .withColumn(
            "entitled_amount",
            F.expr(
                "CASE WHEN claim_status = 'Denied' THEN 0 "
                "ELSE greatest(0, least(assessed_amount - deductible, coverage_limit)) END"
            ).cast("decimal(18,2)"),
        )
        .where("claim_status <> 'Open' AND paid_amount > entitled_amount")
        .withColumn("leakage_amount", F.expr("paid_amount - entitled_amount"))
        .withColumn(
            "leakage_type",
            F.expr(
                "CASE WHEN claim_status = 'Denied' THEN 'paid_on_denied_claim' "
                "WHEN paid_amount = least(assessed_amount, coverage_limit) "
                "THEN 'deductible_not_applied' "
                "ELSE 'overpayment' END"
            ),
        )
        .select(
            "claim_id",
            "policy_id",
            "region",
            "product",
            "loss_date",
            "claim_status",
            "cause_of_loss",
            "adjuster_id",
            "assessed_amount",
            "deductible",
            "coverage_limit",
            "entitled_amount",
            "paid_amount",
            "leakage_amount",
            "leakage_type",
        )
    )


@dp.materialized_view(
    name=f"{GOLD}.loss_ratio_inputs",
    comment=(
        "Written premium and paid claims per policy region and product, for the loss ratio. "
        "Premium counts every policy written, including cancelled ones. Paid amounts leave out "
        "claims whose claim_amount failed validation."
    ),
    table_properties={"quality": "gold"},
)
def loss_ratio_inputs():
    policies = spark.read.table(f"{SILVER}.policies")
    premium = policies.groupBy("region", "product").agg(
        F.count("*").alias("policy_count"),
        F.sum("annual_premium").alias("written_premium"),
    )
    paid = (
        spark.read.table(f"{SILVER}.claims")
        .where("is_amount_valid")
        .join(policies.select("policy_id", "region", "product"), "policy_id")
        .groupBy("region", "product")
        .agg(F.count("*").alias("claim_count"), F.sum("paid_amount").alias("paid_amount"))
    )
    return premium.join(paid, ["region", "product"], "left").fillna(
        0, ["claim_count", "paid_amount"]
    )
