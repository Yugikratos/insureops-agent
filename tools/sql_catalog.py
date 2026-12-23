"""What the Analyst agent knows about the data: glossary terms and the gold schema.

Both are read as the read-only service principal with fixed queries, so they do not go through
run_readonly_sql. The glossary lives in the ops schema, which run_readonly_sql does not allow.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import mlflow
import yaml
from mlflow.entities import SpanType
from pydantic import BaseModel

from agent.settings import analyst_settings
from tools.run_readonly_sql import execute

METRIC_VIEWS = Path(__file__).parents[1] / "semantic" / "metric_views"


class GlossaryEntry(BaseModel):
    term: str
    definition: str
    metric_view: str
    synonyms: list[str]


@lru_cache(maxsize=1)
def glossary() -> tuple[GlossaryEntry, ...]:
    table = analyst_settings().glossary_table
    result = execute(f"SELECT term, definition, metric_view, to_json(synonyms) FROM {table}")
    return tuple(
        GlossaryEntry(
            term=term, definition=definition, metric_view=view or "", synonyms=yaml.safe_load(syn)
        )
        for term, definition, view, syn in result.rows
    )


def _mentions(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", text) is not None


def lookup_terms(question: str, entries: tuple[GlossaryEntry, ...] | None = None) -> list:
    """Glossary entries whose term or a synonym appears in the question."""
    entries = glossary() if entries is None else entries
    text = question.lower()
    with mlflow.start_span(name="lookup_terms", span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({"question": question})
        found = [e for e in entries if any(_mentions(text, p) for p in [e.term, *e.synonyms])]
        span.set_outputs({"terms": [e.term for e in found]})
    return found


def describe_metric_views() -> str:
    """Dimensions and measures of each metric view, with their business comments."""
    gold = analyst_settings().gold_schema
    parts = []
    for path in sorted(METRIC_VIEWS.glob("*.yaml")):
        view = yaml.safe_load(path.read_text(encoding="utf-8"))
        lines = [f"Metric view {gold}.{path.stem}: {' '.join(view['comment'].split())}"]
        lines += [f"  dimension {d['name']}: {d['comment']}" for d in view["dimensions"]]
        lines += [
            f"  measure {m['name']}: {' '.join(m['comment'].split())}" for m in view["measures"]
        ]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


@lru_cache(maxsize=1)
def describe_gold_tables() -> str:
    """Columns of the gold tables that are not metric views."""
    catalog, schema = analyst_settings().gold_schema.split(".")
    views = {p.stem for p in METRIC_VIEWS.glob("*.yaml")}
    result = execute(
        f"SELECT table_name, column_name, data_type FROM {catalog}.information_schema.columns "
        f"WHERE table_schema = '{schema}' AND NOT startswith(table_name, '__') "
        "ORDER BY table_name, ordinal_position"
    )
    tables: dict[str, list[str]] = {}
    for table, column, data_type in result.rows:
        if table not in views:
            tables.setdefault(table, []).append(f"{column} {data_type}")
    return "\n".join(
        f"Table {catalog}.{schema}.{table}: {', '.join(cols)}" for table, cols in tables.items()
    )
