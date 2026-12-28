"""How raw claims are typed and checked. Shared by the pipeline and the triage scenarios.

The functions take and return DataFrames and know nothing about tables, so a scenario runs
through the same logic as real data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

CLAIM_DATES = ("loss_date", "reported_date")
CLAIM_AMOUNTS = ("claim_amount", "assessed_amount", "paid_amount")
POLICY_DATES = ("effective_date", "expiry_date")
POLICY_AMOUNTS = ("annual_premium", "coverage_limit", "deductible")


def typed(df: DataFrame, dates: Sequence[str] = (), decimals: Sequence[str] = ()) -> DataFrame:
    """Give raw text columns their types.

    A value that cannot be read becomes null, and the quality rules then report it. A plain cast
    would raise an error instead and stop the whole update.
    """
    columns = {c: F.expr(f"try_cast({c} AS DATE)") for c in ("batch_date", *dates)}
    columns |= {c: F.expr(f"try_cast({c} AS DECIMAL(18, 2))") for c in decimals}
    return df.withColumns(columns).drop("_rescued_data")


def check_claims(
    claims: DataFrame,
    policies: DataFrame,
    keys: Sequence[str] = (),
    after_typing: Callable[[DataFrame], DataFrame] = lambda df: df,
) -> DataFrame:
    """Typed claims plus the two facts a row-level rule cannot see on its own.

    ``keys`` keeps independent data sets apart when several are checked at once.
    """
    checked = after_typing(typed(claims, CLAIM_DATES, CLAIM_AMOUNTS))
    first_seen = Window.partitionBy(*keys, "claim_id").orderBy("batch_date", "_source_file")
    known = policies.select(*keys, "policy_id").distinct().withColumn("policy_found", F.lit(True))
    return (
        checked.withColumn("duplicate_rank", F.row_number().over(first_seen))
        .join(known, [*keys, "policy_id"], "left")
        .withColumn("policy_found", F.coalesce("policy_found", F.lit(False)))
    )
