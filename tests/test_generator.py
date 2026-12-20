import csv
import random
from collections import Counter
from dataclasses import asdict
from datetime import date, timedelta

import pytest

import generate
from generator.config import GeneratorConfig, IssueLimits
from generator.core import InsuranceGenerator, entitled_amount, inject_issues
from generator.writer import next_batch_day, write_batches

START = date(2026, 1, 1)
DAY = START + timedelta(days=3)


def make(issues: IssueLimits | None = None, **kwargs) -> InsuranceGenerator:
    config = GeneratorConfig(issues=issues or IssueLimits.none(), **kwargs)
    return InsuranceGenerator(config, START)


def known_policies(gen: InsuranceGenerator, day: date) -> dict:
    days = (START + timedelta(days=n) for n in range((day - START).days + 1))
    return {p["policy_id"]: p for d in days for p in gen.policies(d)}


def test_same_seed_gives_same_batch():
    assert make().claims(DAY).rows == make().claims(DAY).rows


def test_different_seed_gives_different_batch():
    assert make(seed=1).claims(DAY).rows != make(seed=2).claims(DAY).rows


def test_clean_batch_has_no_issues():
    gen = make()
    batch = gen.claims(DAY)
    policies = known_policies(gen, DAY)

    assert sum(batch.injected.values()) == 0
    assert len({r["claim_id"] for r in batch.rows}) == len(batch.rows)
    for row in batch.rows:
        policy = policies[row["policy_id"]]
        assert policy["effective_date"] <= row["loss_date"] <= policy["expiry_date"]
        assert row["loss_date"] <= row["reported_date"] <= DAY
        assert row["claim_amount"] > 0


def test_policies_reference_existing_customers():
    gen = make()
    days = [START + timedelta(days=n) for n in range(4)]
    customers = {c["customer_id"] for d in days for c in gen.customers(d)}
    assert {p["customer_id"] for p in gen.policies(DAY)} <= customers


def test_injected_counts_match_the_data():
    gen = make()
    counts = {
        "null_policy_id": 10,
        "duplicate_claim": 8,
        "future_loss_date": 6,
        "orphan_policy": 4,
        "negative_amount": 2,
    }
    batch = inject_issues(gen.claims(DAY).rows, counts, random.Random(0), DAY)
    policies = known_policies(gen, DAY)
    ids = Counter(r["claim_id"] for r in batch.rows)

    found = {
        "null_policy_id": sum(r["policy_id"] is None for r in batch.rows),
        "duplicate_claim": sum(n - 1 for n in ids.values()),
        "future_loss_date": sum(r["loss_date"] > DAY for r in batch.rows),
        "orphan_policy": sum(
            r["policy_id"] is not None and r["policy_id"] not in policies for r in batch.rows
        ),
        "negative_amount": sum(r["claim_amount"] < 0 for r in batch.rows),
    }
    assert found == batch.injected == counts


def test_issue_counts_vary_by_day_within_limits_and_are_reproducible():
    limits = IssueLimits(5, 4, 3, 2, 0)
    days = [START + timedelta(days=n) for n in range(60)]
    counts = [make(limits).issue_counts(d) for d in days]

    assert counts == [make(limits).issue_counts(d) for d in days]
    for issue, limit in asdict(limits).items():
        assert {c[issue] for c in counts} == set(range(limit + 1))


def test_negative_limit_is_rejected():
    with pytest.raises(ValueError, match="0 or more"):
        IssueLimits(null_policy_id=-1)


def test_limits_above_the_daily_claims_are_rejected():
    with pytest.raises(ValueError, match="claims_per_day"):
        make(IssueLimits(null_policy_id=11), claims_per_day=10)


def test_day_before_book_start_is_rejected():
    with pytest.raises(ValueError, match="before the book start"):
        make().claims(START - timedelta(days=1))


@pytest.mark.parametrize(("assessed", "expected"), [(5_000, 4_000), (500, 0), (90_000, 50_000)])
def test_entitled_amount(assessed, expected):
    assert entitled_amount(assessed, deductible=1_000, limit=50_000) == expected


def test_files_are_written_per_day_and_entity(tmp_path):
    gen = make(IssueLimits(5, 0, 0, 0, 0), claims_per_day=50)
    written, injected = write_batches(gen, tmp_path, START, days=2)

    assert len(list(tmp_path.rglob("*.csv"))) == 6
    blanks = 0
    for path in (tmp_path / "claims").rglob("*.csv"):
        with path.open() as f:
            blanks += sum(r["policy_id"] == "" for r in csv.DictReader(f))
    assert written["claims"] == 100
    assert blanks == injected["null_policy_id"] > 0


def test_each_run_adds_the_next_day_and_leaves_earlier_files_alone(tmp_path):
    run = ["--out", str(tmp_path), "--book-start", START.isoformat()]
    first = tmp_path / "claims" / f"batch_date={START}" / "claims.csv"

    generate.main([*run, "--days", "2"])
    marked = first.read_bytes() + b"marker"
    first.write_bytes(marked)
    generate.main(run)

    folders = sorted(p.name for p in (tmp_path / "claims").iterdir())
    assert folders == [f"batch_date=2026-01-0{n}" for n in (1, 2, 3)]
    assert first.read_bytes() == marked


def test_partly_written_day_is_generated_again(tmp_path):
    write_batches(make(), tmp_path, START, days=1)
    (tmp_path / "customers" / "batch_date=2026-01-02").mkdir()
    assert next_batch_day(tmp_path, START) == START + timedelta(days=1)
