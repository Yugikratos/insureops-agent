"""Bronze: raw CSV batches loaded incrementally with Auto Loader, all columns as strings."""

from pyspark import pipelines as dp
from pyspark.sql import functions as F

BRONZE = spark.conf.get("insureops.bronze_schema")
LANDING = spark.conf.get("insureops.landing_path")


def bronze_table(entity: str) -> None:
    @dp.table(
        name=f"{BRONZE}.{entity}",
        comment=f"Raw {entity} batches as received, with file lineage columns.",
        table_properties={"quality": "bronze"},
    )
    @dp.expect("no_rescued_data", "_rescued_data IS NULL")
    def load():
        return (
            spark.readStream.format("cloudFiles")
            .option("cloudFiles.format", "csv")
            .option("cloudFiles.inferColumnTypes", "false")
            .option("cloudFiles.partitionColumns", "batch_date")
            .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
            .option("rescuedDataColumn", "_rescued_data")
            .option("header", "true")
            .load(f"{LANDING}/{entity}")
            .withColumn("_source_file", F.col("_metadata.file_path"))
            .withColumn("_ingested_at", F.current_timestamp())
        )


for name in ("customers", "policies", "claims"):
    bronze_table(name)
