"""Synthetic data for Quillmark Mutual, an invented insurer.

Each day's rows depend only on (seed, entity, day), so any batch can be
regenerated on its own without storing state between runs.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from itertools import islice

from faker import Faker

from generator.config import GeneratorConfig

Row = dict[str, object]

REGIONS = ("North", "South", "East", "West", "Central")
SEGMENTS = ("Personal", "Small Business", "Commercial")
CHANNELS = ("Agent", "Broker", "Online")


@dataclass(frozen=True)
class Product:
    causes: tuple[str, ...]
    premium: tuple[int, int]
    limits: tuple[int, ...]
    deductibles: tuple[int, ...]
    typical_loss: int


PRODUCTS: dict[str, Product] = {
    "Personal Auto": Product(
        ("Collision", "Theft", "Hail", "Glass"),
        (600, 2400),
        (25_000, 50_000, 100_000),
        (250, 500, 1_000),
        4_000,
    ),
    "Homeowners": Product(
        ("Water Damage", "Fire", "Wind", "Theft"),
        (800, 3500),
        (200_000, 350_000, 500_000),
        (500, 1_000, 2_500),
        9_000,
    ),
    "Commercial Property": Product(
        ("Fire", "Water Damage", "Wind", "Equipment Breakdown"),
        (3_000, 25_000),
        (500_000, 1_000_000, 2_000_000),
        (2_500, 5_000, 10_000),
        30_000,
    ),
    "General Liability": Product(
        ("Slip and Fall", "Property Damage", "Product Defect"),
        (1_200, 12_000),
        (300_000, 1_000_000),
        (1_000, 2_500, 5_000),
        18_000,
    ),
}


@dataclass
class ClaimsBatch:
    rows: list[Row]
    injected: dict[str, int] = field(default_factory=dict)


def entitled_amount(assessed: float, deductible: float, limit: float) -> float:
    """What the policy should pay: assessed loss less deductible, capped at the limit."""
    return round(max(0.0, min(assessed - deductible, limit)), 2)


class InsuranceGenerator:
    """Generates daily batches for a book of business that opens on ``book_start``."""

    def __init__(self, config: GeneratorConfig, book_start: date) -> None:
        self.config = config
        self.book_start = book_start
        # Claims look back at earlier policies, so cache the regenerated days.
        self.customers = lru_cache(maxsize=None)(self._customers)
        self.policies = lru_cache(maxsize=None)(self._policies)

    def _rng(self, entity: str, day: date) -> random.Random:
        return random.Random(f"{self.config.seed}:{entity}:{day.isoformat()}")

    def _random_day(self, rng: random.Random, day: date) -> date:
        if day < self.book_start:
            raise ValueError(f"{day} is before the book start {self.book_start}")
        return self.book_start + timedelta(days=rng.randint(0, (day - self.book_start).days))

    def _customers(self, day: date) -> tuple[Row, ...]:
        rng = self._rng("customers", day)
        fake = Faker("en_US")
        fake.seed_instance(rng.getrandbits(32))
        return tuple(
            {
                "customer_id": f"CUS-{day:%Y%m%d}-{i:05d}",
                "first_name": fake.first_name(),
                "last_name": fake.last_name(),
                "email": fake.safe_email(),
                "date_of_birth": day - timedelta(days=rng.randint(21 * 365, 85 * 365)),
                "segment": rng.choices(SEGMENTS, weights=(70, 20, 10))[0],
                "region": rng.choice(REGIONS),
                "city": fake.city(),
                "postal_code": fake.postcode(),
                "created_date": day,
            }
            for i in range(1, self.config.customers_per_day + 1)
        )

    def _policies(self, day: date) -> tuple[Row, ...]:
        rng = self._rng("policies", day)
        rows = []
        for i in range(1, self.config.policies_per_day + 1):
            customer = rng.choice(self.customers(self._random_day(rng, day)))
            name = rng.choice(tuple(PRODUCTS))
            product = PRODUCTS[name]
            # Backdated so that new claims have an in-force period to fall in.
            effective = day - timedelta(days=rng.randint(30, 330))
            rows.append(
                {
                    "policy_id": f"POL-{day:%Y%m%d}-{i:05d}",
                    "customer_id": customer["customer_id"],
                    "product": name,
                    "region": customer["region"],
                    "channel": rng.choice(CHANNELS),
                    "effective_date": effective,
                    "expiry_date": effective + timedelta(days=365),
                    "annual_premium": round(rng.uniform(*product.premium), 2),
                    "coverage_limit": rng.choice(product.limits),
                    "deductible": rng.choice(product.deductibles),
                    "policy_status": rng.choices(("Active", "Cancelled"), weights=(94, 6))[0],
                }
            )
        return tuple(rows)

    def _paid_amount(self, rng: random.Random, status: str, assessed: float, policy: Row) -> float:
        """Usually the entitled amount, with occasional claim leakage."""
        limit, deductible = float(policy["coverage_limit"]), float(policy["deductible"])
        if status == "Open":
            return 0.0
        if status == "Denied":
            return round(assessed * 0.5, 2) if rng.random() < 0.04 else 0.0
        entitled = entitled_amount(assessed, deductible, limit)
        roll = rng.random()
        if roll < 0.05:  # deductible not applied
            return round(min(assessed, limit), 2)
        if roll < 0.08:  # overpayment
            return round(entitled * rng.uniform(1.05, 1.30), 2)
        return entitled

    def issue_counts(self, day: date) -> dict[str, int]:
        """Draw the day's count for each issue, between 0 and its limit.

        Each issue has its own random stream, so changing one limit leaves the
        other counts as they were.
        """
        return {
            issue: self._rng(f"count:{issue}", day).randint(0, limit)
            for issue, limit in asdict(self.config.issues).items()
        }

    def claims(self, day: date) -> ClaimsBatch:
        rng = self._rng("claims", day)
        rows: list[Row] = []
        for i in range(1, self.config.claims_per_day + 1):
            policy = rng.choice(self.policies(self._random_day(rng, day)))
            product = PRODUCTS[str(policy["product"])]
            effective, expiry = policy["effective_date"], policy["expiry_date"]
            latest_loss = min(day, expiry)
            loss = effective + timedelta(days=rng.randint(0, (latest_loss - effective).days))
            claim_amount = round(product.typical_loss * rng.lognormvariate(0, 0.8), 2)
            assessed = round(claim_amount * rng.uniform(0.7, 1.0), 2)
            status = rng.choices(("Open", "Closed", "Denied"), weights=(30, 60, 10))[0]
            rows.append(
                {
                    "claim_id": f"CLM-{day:%Y%m%d}-{i:05d}",
                    "policy_id": policy["policy_id"],
                    "loss_date": loss,
                    "reported_date": min(day, loss + timedelta(days=rng.randint(0, 30))),
                    "cause_of_loss": rng.choice(product.causes),
                    "claim_status": status,
                    "claim_amount": claim_amount,
                    "assessed_amount": assessed,
                    "paid_amount": self._paid_amount(rng, status, assessed, policy),
                    "adjuster_id": f"ADJ-{rng.randint(1, 40):03d}",
                }
            )
        return inject_issues(rows, self.issue_counts(day), self._rng("issues", day), day)


def inject_issues(
    rows: list[Row], counts: dict[str, int], rng: random.Random, day: date
) -> ClaimsBatch:
    """Corrupt the given number of claims. Each source row receives at most one issue."""
    rows = [dict(r) for r in rows]
    order = list(range(len(rows)))
    rng.shuffle(order)
    remaining = iter(order)
    injected: dict[str, int] = {}

    def take(issue: str) -> list[Row]:
        picked = [rows[i] for i in islice(remaining, counts.get(issue, 0))]
        injected[issue] = len(picked)
        return picked

    for row in take("null_policy_id"):
        row["policy_id"] = None
    for row in take("future_loss_date"):
        row["loss_date"] = day + timedelta(days=rng.randint(1, 365))
    for n, row in enumerate(take("orphan_policy"), start=1):
        row["policy_id"] = f"POL-MISSING-{day:%Y%m%d}-{n:05d}"
    for row in take("negative_amount"):
        row["claim_amount"] = -abs(float(row["claim_amount"]))
    rows.extend([dict(r) for r in take("duplicate_claim")])
    return ClaimsBatch(rows, injected)
