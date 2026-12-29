"""Make text from outside safe to show to a person who is about to approve something.

File names and rows come from outsiders. They may not hide part of themselves, imitate our own
labels or push anything out of sight. Only the standard library is imported, because the evidence
job uses this too.
"""

from __future__ import annotations

import re
import unicodedata

WIDTH = 100
MAX_QUOTED = 200
# Control, format, unassigned and separator characters, and marks that attach to a letter.
HIDDEN = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Zs", "Mn", "Me"}
# Letters and symbols that draw nothing.
BLANK = set("\u115f\u1160\u2800\u3164\uffa0")
# Values that must not leave the workspace, or get into this repository.
PRIVATE = {
    "workspace address": re.compile(
        r"(?:dbc-[0-9a-f]{8}-[0-9a-f]{4}|adb-\d{10,})[\w.-]*\.(?:cloud\.databricks|azuredatabricks)"
    ),
    "Databricks token": re.compile(r"\bdapi[0-9a-f]{32}"),
    "Databricks OAuth secret": re.compile(r"\bdose[0-9a-f]{32}"),
    "Anthropic key": re.compile(r"\bsk-ant-[\w-]{20,}"),
    "GitHub token": re.compile(r"\b(?:gh[opsu]_\w{36}|github_pat_\w{40,})"),
    "email address": re.compile(
        r"\b[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w-]+\.(?:com|org|net|in|io|co)\b"
    ),
}


def visible(text: object) -> str:
    """Show control, invisible, blank and text-direction characters as codes."""
    text = str(text).replace("\r\n", "\n").replace("\t", "    ")
    return "".join(
        c
        if c in " \n" or (unicodedata.category(c) not in HIDDEN and c not in BLANK)
        else f"\\u{ord(c):04x}"
        for c in text
    )


def in_ascii(text: str) -> str:
    """Show every other character as a code, because it can be wider or look like one of ours."""
    return text.encode("ascii", "backslashreplace").decode()


def quoted(value: object, limit: int = MAX_QUOTED) -> str:
    """A value from outside, on one line and inside code marks, so that it stays plain text."""
    if value is None or str(value).strip() == "":
        return "empty"
    text = visible(value).replace("\n", "\\n").replace("`", "'")
    return f"`{text[:limit]}{'...' if len(text) > limit else ''}`"


def listing(names: list[str]) -> str:
    """Names in a sentence, each one once: a, b and c."""
    *most, last = dict.fromkeys(names)
    return f"{', '.join(most)} and {last}" if most else last


def identifier(name: str) -> str:
    """A column name as it is written in SQL. New names come from the header of a source file."""
    return f"`{name.replace('`', '``')}`"


def without_private(text: str) -> str:
    """Take out addresses, tokens and the like, for text that leaves the workspace."""
    for name, pattern in PRIVATE.items():
        text = pattern.sub(f"[{name} removed]", text)
    return text


def error_code(message: str | None) -> str:
    """The code of a Databricks error. The rest of the message can hold addresses and IDs."""
    if "timed out" in (message or ""):
        return "it ran out of time"
    found = re.search(r"\b[A-Z][A-Z0-9]*(?:[_.][A-Z0-9]+)+\b", message or "")
    return found[0] if found else "no error code"


def wrap(text: str, width: int = WIDTH, max_lines: int = 200) -> list[str]:
    """Cut text into lines that fit, so that none of it is off to the right or below.

    The rest of a cut line is indented, so that it cannot pass as an entry of its own.
    """
    lines = []
    for line in text.split("\n"):
        # A long gap has no meaning here, and could move text out of sight.
        line = re.sub(r"(?<=\S) {9,}", lambda m: f" [{len(m[0])} spaces] ", line.rstrip())
        while len(line) > width:
            # Between two words if possible. The space stays, so that no character is lost.
            cut = line.rfind(" ", width // 2, width) + 1 or width
            lines.append(line[:cut])
            line = "  " + line[cut:]
        lines.append(line)
    shown = [x for i, x in enumerate(lines) if x or (i and lines[i - 1])]
    if len(shown) > max_lines:
        cut = len(shown) - max_lines
        shown = [*shown[:max_lines], f"[cut: {cut} more lines]"]
    return shown
