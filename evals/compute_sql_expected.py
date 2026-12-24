"""Compute the expected results for evals/golden/sql.yaml from the current gold data.

Runs each reference_sql through run_readonly_sql and writes sql_expected.json. Rerun it after
the data changes. A fingerprint of the data is stored with the results, so run_evals.py can
refuse to score against out-of-date ones.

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


def data_fingerprint() -> dict[str, float]:
    """Totals that identify the state of the gold data."""
    claims = "SELECT MEASURE(claim_count), MEASURE(paid_amount) FROM claims_metrics"
    premium = "SELECT MEASURE(written_premium) FROM loss_ratio_metrics"
    values = run_readonly_sql(claims).rows[0] + run_readonly_sql(premium).rows[0]
    return dict(zip(("claim_count", "paid_amount", "written_premium"), values, strict=True))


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
        "data": data_fingerprint(),
        "results": {c["id"]: r.rows for c, r in zip(cases, results, strict=True)},
    }
    EXPECTED.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(cases)} expected results for {record['data']}.")


if __name__ == "__main__":
    main()
