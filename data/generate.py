"""Command line entry point for the generator, used locally and by the bundle job.

Example: python data/generate.py --out data/out --book-start 2026-12-01 --days 14
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from datetime import date
from pathlib import Path

from generator.config import GeneratorConfig, IssueRates
from generator.core import InsuranceGenerator
from generator.writer import write_batches


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Target folder or /Volumes path")
    p.add_argument("--book-start", type=date.fromisoformat, required=True)
    p.add_argument(
        "--first-day", type=date.fromisoformat, help="First batch to write (default: book start)"
    )
    p.add_argument("--days", type=int, default=1)
    p.add_argument("--seed", type=int, default=GeneratorConfig.seed)
    for f in fields(IssueRates):
        p.add_argument(f"--{f.name.replace('_', '-')}-rate", type=float, default=f.default)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rates = IssueRates(**{f.name: getattr(args, f"{f.name}_rate") for f in fields(IssueRates)})
    config = GeneratorConfig(seed=args.seed, issues=rates)
    generator = InsuranceGenerator(config, args.book_start)
    written, injected = write_batches(
        generator, args.out, args.first_day or args.book_start, args.days
    )
    print(json.dumps({"rows_written": written, "issues_injected": injected}, indent=2))


if __name__ == "__main__":
    main()
