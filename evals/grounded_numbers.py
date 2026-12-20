"""Deterministic check that the figures in an answer appear in the chunks it cites.

Three things are compared: numbers, currencies, and the unit that follows a number. Number words
count as numbers, so "two years" matches "2 years". "One" is skipped because it is usually not a
figure. "Business days" and "days" are different units.

Document codes and clause numbers, such as QM-CL-01 or section 4.1, are compared separately.
Otherwise the heading "3. Renewal" would make an invented "3 days" look correct.
"""

from __future__ import annotations

import re
from decimal import Decimal

WORDS = [
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
WORD_VALUES = {word: n for n, word in enumerate(WORDS, start=2)}
WORD_VALUES |= {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70}
WORD_VALUES |= {"eighty": 80, "ninety": 90, "hundred": 100}

CURRENCIES = {
    "USD": r"\$|\busd\b|\bdollars?\b",
    "EUR": r"€|\beur\b|\beuros?\b",
    "GBP": r"£|\bgbp\b|\bpounds?\b",
    "INR": r"₹|\binr\b|\brupees?\b",
    "JPY": r"¥|\bjpy\b|\byen\b",
}
UNIT = r"(?:business|working|calendar)[ -]days?|minutes?|hours?|days?|weeks?|months?|years?|percent"
UNIT_AFTER = re.compile(rf"[ -]*({UNIT})\b")
ANY_UNIT = re.compile(rf"\b({UNIT})\b")
NUMBER = re.compile(rf"\d[\d,]*(?:\.\d+)?|\b(?:{'|'.join(WORD_VALUES)})\b")

DOC_CODE = re.compile(r"\b(qm-[a-z]{2}-\d+)(?:,? (?:section |clause )?(\d+\.\d+))?")
NAMED_CLAUSE = re.compile(r"(?:\b(?:section|clause|paragraph) |§ ?)(\d+(?:\.\d+)*)")
CLAUSE_LABEL = re.compile(r"\*\*(\d+(?:\.\d+)+)\*\*|^(\d+(?:\.\d+)*)\.? ", re.MULTILINE)


def _clean(text: str) -> str:
    """Lower-case, with special hyphens and spaces made plain and % written as a word."""
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"[\u00a0\u2007\u2009\u202f]", " ", text)
    return text.replace("%", " percent").lower()


def _take(pattern: re.Pattern, text: str) -> tuple[set[str], str]:
    """Return the groups matched by a pattern, and the text with the matches removed."""
    found = {g for match in pattern.finditer(text) for g in match.groups() if g}
    return found, pattern.sub(" ", text)


def _number(raw: str) -> str:
    """One normal form for a number: "50,000" and "50000" match, as do "two" and "2"."""
    value = WORD_VALUES.get(raw) or raw.replace(",", "")
    return f"{Decimal(value).normalize():f}"


def _unit(raw: str) -> str:
    return raw.replace("-", " ").removesuffix("s")


def figures(text: str, *, is_source: bool) -> dict[str, set[str]]:
    """Find the figures in a text, by kind.

    A source may mention a unit anywhere. In an answer, a unit counts only after a number.
    """
    text = _clean(text)
    codes, text = _take(DOC_CODE, text)
    clauses, text = _take(CLAUSE_LABEL if is_source else NAMED_CLAUSE, text)
    numbers = list(NUMBER.finditer(text))
    if is_source:
        units = ANY_UNIT.findall(text)
    else:
        units = [m[1] for n in numbers if (m := UNIT_AFTER.match(text, n.end()))]
    return {
        "number": {_number(n[0]) for n in numbers},
        "currency": {name for name, pattern in CURRENCIES.items() if re.search(pattern, text)},
        "unit": {_unit(u) for u in units},
        "reference": codes | clauses,
    }


def ungrounded_figures(answer: str, cited_text: str) -> list[str]:
    """List the figures in the answer that the cited text does not contain."""
    claimed = figures(answer, is_source=False)
    source = figures(cited_text, is_source=True)
    return [
        f"{kind} {v}" for kind, values in claimed.items() for v in sorted(values - source[kind])
    ]


def has_figures(answer: str) -> bool:
    return any(figures(answer, is_source=False).values())
