"""Generator settings: batch sizes and injected data-quality issue limits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields


@dataclass(frozen=True)
class IssueLimits:
    """Largest number of claims per day that receive each injected issue.

    The actual count for a day is drawn between 0 and this limit. A claim receives
    at most one issue, so injected counts can be compared directly with expectation
    results.
    """

    null_policy_id: int = 15
    duplicate_claim: int = 15
    future_loss_date: int = 10
    orphan_policy: int = 10
    negative_amount: int = 8

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if value < 0:
                raise ValueError(f"{name} must be 0 or more, got {value}")

    @classmethod
    def none(cls) -> IssueLimits:
        return cls(**{f.name: 0 for f in fields(cls)})


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    customers_per_day: int = 200
    policies_per_day: int = 1200
    claims_per_day: int = 400
    issues: IssueLimits = field(default_factory=IssueLimits)

    def __post_init__(self) -> None:
        for name in ("customers_per_day", "policies_per_day", "claims_per_day"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if sum(asdict(self.issues).values()) > self.claims_per_day:
            raise ValueError("issue limits must not add up to more than claims_per_day")
