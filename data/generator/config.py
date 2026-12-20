"""Generator settings: batch sizes and injected data-quality issue rates."""

from __future__ import annotations

from dataclasses import dataclass, field, fields


@dataclass(frozen=True)
class IssueRates:
    """Share of claim rows (0 to 1) that receive each injected issue.

    A row receives at most one issue, so the rates must sum to 1 or less and
    the injected counts can be compared directly with expectation results.
    """

    null_policy_id: float = 0.02
    duplicate_claim: float = 0.02
    future_loss_date: float = 0.015
    orphan_policy: float = 0.015
    negative_amount: float = 0.01

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not 0 <= value <= 1:
                raise ValueError(f"{f.name} must be between 0 and 1, got {value}")
        total = sum(getattr(self, f.name) for f in fields(self))
        if total > 1:
            raise ValueError(f"issue rates must sum to 1 or less, got {total}")

    @classmethod
    def none(cls) -> IssueRates:
        return cls(**{f.name: 0.0 for f in fields(cls)})


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    customers_per_day: int = 200
    policies_per_day: int = 300
    claims_per_day: int = 400
    issues: IssueRates = field(default_factory=IssueRates)

    def __post_init__(self) -> None:
        for name in ("customers_per_day", "policies_per_day", "claims_per_day"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
