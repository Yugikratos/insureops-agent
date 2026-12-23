"""Deterministic check that the figures in an answer appear in the chunks it cites.

Three things are compared: numbers, currencies, and the unit that follows a number. Number words
count as numbers, so "two years" matches "2 years". "One" is skipped because it is usually not a
figure. "Business days" and "days" are different units.

A number also passes if the question gives it, or if the answer shows how it was calculated, as in
"50% of 350,000 is 175,000". Each operand must appear word for word in the question, or be in a
cited chunk, and operands from chunks must all be in the same one. Currencies and units
must be in the cited chunks: the question and arithmetic do not excuse them.
"""

from __future__ import annotations

import re
from decimal import Decimal
from fractions import Fraction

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
WORD_VALUES |= {"eighty": 80, "ninety": 90, "hundred": 100, "twice": 2, "double": 2}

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
NUMBER_TEXT = rf"(?:\d[\d,]*(?:\.\d+)?|\b(?:{'|'.join(WORD_VALUES)})\b)"
NUMBER = re.compile(NUMBER_TEXT)

# A written calculation, with up to three words after the first number, such as
# "5,000 loss minus the 1,000". The lookahead lets calculations overlap: "9 - 2 - 1".
CALCULATION = re.compile(
    rf"(?<![\d,.])(?=(?P<a>{NUMBER_TEXT})(?P<percent> percent)?(?: [a-z]+){{0,3}}? *"
    r"(?P<op>[-+*/\u00d7\u00f7]|\b(?:x|plus|minus|less|times|of|multiplied by|divided by)\b) *"
    rf"(?:the |an? )?(?P<b>{NUMBER_TEXT}))"
)
ADD, SUBTRACT, DIVIDE = {"+", "plus"}, {"-", "minus", "less"}, {"/", "\u00f7", "divided by"}

DOC_CODE = re.compile(r"\b(qm-[a-z]{2}-\d+)(?:,? (?:section |clause )?(\d+\.\d+))?")
NAMED_CLAUSE = re.compile(r"(?:\b(?:section|clause|paragraph) |§ ?)(\d+(?:\.\d+)*)")
CLAUSE_LABEL = re.compile(r"\*\*(\d+(?:\.\d+)+)\*\*|(?:^|> )(\d+(?:\.\d+)*)\.? ", re.MULTILINE)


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


def _in_question(raw: str, question: str) -> bool:
    return re.search(rf"(?<![\d,.]){re.escape(raw)}(?![\d]|[,.]\d)", question) is not None


def _result(a: Fraction, op: str, b: Fraction, percent: bool) -> Fraction | None:
    if op in ADD:
        return a + b
    if op in SUBTRACT:
        return a - b
    if op not in DIVIDE:
        return a * b / 100 if percent else a * b
    return a / b if b else None


def calculations(answer: str, cited: list[str], question: str = "") -> list[dict]:
    """The calculations written in the answer whose operands are accounted for.

    Each operand is tagged with where it came from: the question, or a cited chunk.
    """
    chunk_numbers = [figures(text, is_source=True)["number"] for text in cited]
    question = _clean(question)
    found = []
    for match in CALCULATION.finditer(re.sub(r"[$€£₹¥]", "", _clean(answer))):
        raw = [match["a"].rstrip(","), match["b"].rstrip(",")]
        sources = ["question" if _in_question(r, question) else "cited chunk" for r in raw]
        from_chunks = {_number(r) for r, s in zip(raw, sources, strict=True) if s == "cited chunk"}
        if from_chunks and not any(from_chunks <= numbers for numbers in chunk_numbers):
            continue
        a, b = (Fraction(_number(r)) for r in raw)
        result = _result(a, match["op"], b, bool(match["percent"]))
        if result is not None:
            found.append(
                {
                    "expression": f"{raw[0]}{match['percent'] or ''} {match['op']} {raw[1]}",
                    "result": f"{Decimal(result.numerator) / Decimal(result.denominator):f}",
                    "operands": [
                        {"value": r, "source": s} for r, s in zip(raw, sources, strict=True)
                    ],
                }
            )
    return found


def shown_results(answer: str, cited: list[str], question: str = "") -> set[Fraction]:
    return {Fraction(c["result"]) for c in calculations(answer, cited, question)}


def ungrounded_figures(answer: str, cited: list[str], question: str = "") -> list[str]:
    """List the figures in the answer that the cited chunks and question do not account for."""
    claimed = figures(answer, is_source=False)
    source = figures("\n\n".join(cited), is_source=True)
    source["number"] |= figures(question, is_source=False)["number"]
    calculated = shown_results(answer, cited, question)
    claimed["number"] = {n for n in claimed["number"] if Fraction(n) not in calculated}
    return [
        f"{kind} {v}" for kind, values in claimed.items() for v in sorted(values - source[kind])
    ]


def has_figures(answer: str) -> bool:
    return any(figures(answer, is_source=False).values())
