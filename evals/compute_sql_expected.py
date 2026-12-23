"""Compute the expected results for evals/golden/sql.yaml from the current gold data.

Runs each reference_sql through run_readonly_sql and writes sql_expected.json. Rerun it after
new batches are loaded, because the figures change with the data. The claim count is stored as
a fingerprint, so run_evals.py can refuse to score against out-of-date results.

Example: python evals/compute_sql_expected.py
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import yaml

from tools.run_readonly_sql import run_readonly_sql

GOLDEN = Path(__file__).parent / "golden"
EXPECTED = GOLDEN / "sql_expected.json"


def claim_count() -> int:
    """Identifies the state of the gold data."""
    return run_readonly_sql("SELECT MEASURE(claim_count) FROM claims_metrics").rows[0][0]


def main() -> None:
    cases = yaml.safe_load((GOLDEN / "sql.yaml").read_text(encoding="utf-8"))
    cases = [c for c in cases if c["type"] != "refuse"]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda c: run_readonly_sql(c["reference_sql"]), cases))
    empty = [c["id"] for c, r in zip(cases, results, strict=True) if not r.rows]
    if empty:
        raise SystemExit(f"These reference queries returned nothing: {', '.join(empty)}")
    record = {
        "computed": date.today().isoformat(),
        "claim_count": claim_count(),
        "results": {c["id"]: r.rows for c, r in zip(cases, results, strict=True)},
    }
    EXPECTED.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(cases)} expected results for {record['claim_count']} claims.")


if __name__ == "__main__":
    main()
