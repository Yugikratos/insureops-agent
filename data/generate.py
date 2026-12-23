"""Command line entry point for the generator, used locally and by the bundle job.

By default it writes the day after the latest batch found in --out, so repeated runs
add new days. Pass --first-day to rewrite or backfill a chosen day.

Example: python data/generate.py --out data/out --book-start 2026-12-01 --days 14
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from datetime import date
from pathlib import Path

from generator.config import GeneratorConfig, IssueLimits
from generator.core import InsuranceGenerator
from generator.writer import next_batch_day, write_batches


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Target folder or /Volumes path")
    p.add_argument("--book-start", type=date.fromisoformat, required=True)
    p.add_argument(
        "--first-day", type=date.fromisoformat, help="First batch to write (default: next day)"
    )
    p.add_argument("--days", type=int, default=1)
    p.add_argument("--seed", type=int, default=GeneratorConfig.seed)
    for f in fields(IssueLimits):
        p.add_argument(f"--max-{f.name.replace('_', '-')}", type=int, default=f.default)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    limits = IssueLimits(**{f.name: getattr(args, f"max_{f.name}") for f in fields(IssueLimits)})
    config = GeneratorConfig(seed=args.seed, issues=limits)
    generator = InsuranceGenerator(config, args.book_start)
    first_day = args.first_day or next_batch_day(args.out, args.book_start)
    written, injected = write_batches(generator, args.out, first_day, args.days)
    report = {"first_day": str(first_day), "days": args.days}
    print(json.dumps(report | {"rows_written": written, "issues_injected": injected}, indent=2))


if __name__ == "__main__":
    main()
