import csv
from collections import Counter
from datetime import date, timedelta

import pytest

from generator.config import GeneratorConfig, IssueRates
from generator.core import InsuranceGenerator, entitled_amount
from generator.writer import write_batches

START = date(2026, 1, 1)
DAY = START + timedelta(days=3)


def make(issues: IssueRates | None = None, **kwargs) -> InsuranceGenerator:
    config = GeneratorConfig(issues=issues or IssueRates.none(), **kwargs)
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
    rates = IssueRates(0.05, 0.04, 0.03, 0.02, 0.01)
    gen = make(rates, claims_per_day=200)
    batch = gen.claims(DAY)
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
    assert found == batch.injected
    assert found == {
        "null_policy_id": 10,
        "duplicate_claim": 8,
        "future_loss_date": 6,
        "orphan_policy": 4,
        "negative_amount": 2,
    }


@pytest.mark.parametrize("kwargs", [{"null_policy_id": -0.1}, {"duplicate_claim": 1.1}])
def test_rates_outside_range_are_rejected(kwargs):
    with pytest.raises(ValueError, match="between 0 and 1"):
        IssueRates(**kwargs)


def test_rates_summing_over_one_are_rejected():
    with pytest.raises(ValueError, match="sum to 1"):
        IssueRates(null_policy_id=0.6, duplicate_claim=0.6)


def test_day_before_book_start_is_rejected():
    with pytest.raises(ValueError, match="before the book start"):
        make().claims(START - timedelta(days=1))


@pytest.mark.parametrize(("assessed", "expected"), [(5_000, 4_000), (500, 0), (90_000, 50_000)])
def test_entitled_amount(assessed, expected):
    assert entitled_amount(assessed, deductible=1_000, limit=50_000) == expected


def test_files_are_written_per_day_and_entity(tmp_path):
    gen = make(IssueRates(0.1, 0, 0, 0, 0), claims_per_day=50)
    written, injected = write_batches(gen, tmp_path, START, days=2)

    assert len(list(tmp_path.rglob("*.csv"))) == 6
    with (tmp_path / "claims" / "batch_date=2026-01-01" / "claims.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert written["claims"] == 100
    assert injected["null_policy_id"] == 10
    assert sum(r["policy_id"] == "" for r in rows) == 5
