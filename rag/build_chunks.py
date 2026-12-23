"""Job task: load policy chunks into a Delta table with Change Data Feed enabled.

Safe to rerun. Only sections that were added, edited or removed change the table, so
only those are embedded again by the index.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from pathlib import Path

from chunking import Chunk, chunk_folder

COLUMNS = [f.name for f in fields(Chunk)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--table", required=True)
    args = parser.parse_args()

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    chunks = chunk_folder(args.docs)

    columns = ", ".join(f"{c} STRING NOT NULL" for c in COLUMNS)
    spark.sql(
        f"CREATE TABLE IF NOT EXISTS {args.table} ({columns}) "
        "COMMENT 'Policy document sections for AI Search' "
        "TBLPROPERTIES (delta.enableChangeDataFeed = true)"
    )
    schema = ", ".join(f"{c} STRING" for c in COLUMNS)
    spark.createDataFrame([asdict(c) for c in chunks], schema).createOrReplaceTempView("new_chunks")
    result = spark.sql(
        f"MERGE INTO {args.table} t USING new_chunks s ON t.chunk_id = s.chunk_id "
        "WHEN MATCHED AND (t.content_hash <> s.content_hash OR t.source_file <> s.source_file) "
        "THEN UPDATE SET * "
        "WHEN NOT MATCHED THEN INSERT * "
        "WHEN NOT MATCHED BY SOURCE THEN DELETE"
    ).first()
    print(f"{len(chunks)} chunks from {args.docs.name}: {result.asDict()}")


if __name__ == "__main__":
    main()
