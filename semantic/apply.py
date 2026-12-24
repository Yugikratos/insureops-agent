"""Job task: create the metric views and load the glossary table. Safe to rerun.

Statements run on the SQL warehouse, because metric view DDL needs a recent DBSQL version.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

# Serverless job tasks do not define __file__, so the job passes the folder with --root.
HERE = Path(globals().get("__file__", ".")).parent


def metric_view_statements(gold: str, root: Path = HERE) -> list[str]:
    statements = []
    for path in sorted((root / "metric_views").glob("*.yaml")):
        body = path.read_text(encoding="utf-8").replace("{gold}", gold)
        yaml.safe_load(body)  # Fail here, with the file name, rather than on the warehouse.
        statements.append(
            f"CREATE OR REPLACE VIEW {gold}.{path.stem}\n"
            f"WITH METRICS\nLANGUAGE YAML\nAS $$\n{body}$$"
        )
    return statements


def glossary_statements(table: str, root: Path = HERE) -> list[str]:
    terms = yaml.safe_load((root / "glossary.yaml").read_text(encoding="utf-8"))

    def literal(text: str) -> str:
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"

    rows = ",\n".join(
        f"({literal(t['term'])}, {literal(t['definition'])}, {literal(t['metric_view'])}, "
        f"array({', '.join(literal(s) for s in t['synonyms'])}))"
        for t in terms
    )
    return [
        f"CREATE TABLE IF NOT EXISTS {table} (term STRING NOT NULL, definition STRING NOT NULL, "
        "metric_view STRING, synonyms ARRAY<STRING>) "
        "COMMENT 'Business terms used by the Analyst agent. Source: semantic/glossary.yaml'",
        f"INSERT OVERWRITE {table} VALUES\n{rows}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True, help="catalog.schema of the gold layer")
    parser.add_argument("--glossary", required=True, help="catalog.schema.table for the glossary")
    parser.add_argument("--warehouse", required=True, help="SQL warehouse name")
    parser.add_argument("--root", type=Path, default=HERE, help="Folder of this script")
    args = parser.parse_args()

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    warehouse = next(x.id for x in w.warehouses.list() if x.name == args.warehouse)
    statements = metric_view_statements(args.gold, args.root)
    for statement in statements + glossary_statements(args.glossary, args.root):
        result = w.statement_execution.execute_statement(statement, warehouse, wait_timeout="50s")
        while result.status.state.value in ("PENDING", "RUNNING"):
            result = w.statement_execution.get_statement(result.statement_id)
        if result.status.error:
            raise RuntimeError(f"{result.status.error.message}\n--- statement:\n{statement}")
        print(json.dumps({"ok": statement.splitlines()[0][:100]}))


if __name__ == "__main__":
    main()
