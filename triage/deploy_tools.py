"""Job task: create the evidence and proposals tables, and the DataOps agent's functions.

Safe to rerun. The functions run with their owner's permissions, so the agent's identity needs
only EXECUTE on them and never sees the tables behind them.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def function_statements(folder: Path, tools: str, ops: str) -> dict[str, str]:
    """The CREATE FUNCTION statement of each tools/*.sql file, with the schemas filled in."""
    # Table names in lineage and evidence start with this, such as workspace.dev_insureops_.
    values = {"tools": tools, "ops": ops, "prefix": ops.removesuffix("ops")}
    statements = {}
    for path in sorted(folder.glob("*.sql")):
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], path.read_text(encoding="utf-8"))
        statements[path.stem] = text.strip().removesuffix(";")
    return statements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--root", "--tools", "--ops", "--warehouse"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    sys.path[:0] = [args.root, f"{args.root}/triage", f"{args.root}/pipeline"]

    import evidence
    from databricks.sdk import WorkspaceClient
    from pyspark.sql import SparkSession

    from agent.proposals import create_table_sql

    spark = SparkSession.builder.getOrCreate()
    evidence.create_tables(spark, args.ops)
    spark.sql(create_table_sql())
    print("lineage links:", evidence.record_lineage(spark, args.ops))
    w = WorkspaceClient()
    warehouse = next(x.id for x in w.warehouses.list() if x.name == args.warehouse)
    for name, statement in function_statements(
        Path(args.root) / "tools", args.tools, args.ops
    ).items():
        result = w.statement_execution.execute_statement(statement, warehouse, wait_timeout="50s")
        while result.status.state.value in ("PENDING", "RUNNING"):
            result = w.statement_execution.get_statement(result.statement_id)
        if result.status.error:
            raise RuntimeError(f"{name}: {result.status.error.message}")
        print(f"created {args.tools}.{name}")


if __name__ == "__main__":
    main()
