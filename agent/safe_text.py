"""Make untrusted text safe to show to a person who is about to approve something.

Rows come from outside and SQL comes from a model that read those rows. Neither may hide part of
itself, imitate our own labels or push anything out of sight.
"""

from __future__ import annotations

import re
import unicodedata

import sqlglot
from sqlglot import exp

DIALECT = "databricks"
MAX_SQL_LINES = 60
MAX_SQL_WIDTH = 160
WIDTH = 100
# Control, format, unassigned and separator characters, and marks that attach to a letter.
HIDDEN = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Zs", "Mn", "Me"}
# Letters and symbols that draw nothing.
BLANK = set("\u115f\u1160\u2800\u3164\uffa0")


def visible(text: object) -> str:
    """Show control, invisible, blank and text-direction characters as codes."""
    text = str(text).replace("\r\n", "\n").replace("\t", "    ")
    return "".join(
        c
        if c in " \n" or (unicodedata.category(c) not in HIDDEN and c not in BLANK)
        else f"\\u{ord(c):04x}"
        for c in text
    )


def wrap(text: str, width: int = WIDTH, max_lines: int = 200) -> list[str]:
    """Cut text into lines that fit, so that none of it is off to the right or below."""
    lines = []
    for line in text.split("\n"):
        # A long gap has no meaning here, and could move text out of sight.
        line = re.sub(r"(?<=\S) {9,}", lambda m: f" [{len(m[0])} spaces] ", line.rstrip())
        while len(line) > width:
            # Between two words if possible. The space stays, so that no character is lost.
            cut = line.rfind(" ", width // 2, width) + 1 or width
            lines.append(line[:cut])
            line = line[cut:]
        lines.append(line)
    shown = [x for i, x in enumerate(lines) if x or (i and lines[i - 1])]
    if len(shown) > max_lines:
        cut = len(shown) - max_lines
        shown = [*shown[:max_lines], f"[cut: {cut} more lines]"]
    return shown


def plain_sql(sql: str) -> str:
    """Rewrite one SQL statement in a plain layout without comments, or return an empty string.

    What a person approves is this version, so comments, spacing and line breaks in the original
    cannot mislead them.
    """
    try:
        statements = [
            s
            for s in sqlglot.parse(sql, read=DIALECT)
            if s is not None and not isinstance(s, exp.Semicolon)
        ]
        # sqlglot falls back to Command for text that it does not understand.
        if len(statements) != 1 or isinstance(statements[0], exp.Command):
            return ""
        text = statements[0].sql(dialect=DIALECT, pretty=True, comments=False)
    except sqlglot.errors.SqlglotError:
        return ""
    return "" if sql_problem(text) else text


def sql_problem(sql: str) -> str:
    """Why this SQL is not safe to show for approval, or an empty string."""
    lines = sql.split("\n")
    if not sql.isascii():
        return "it has non-ASCII characters, which can look like ordinary letters"
    if any(ord(c) < 32 and c != "\n" for c in sql) or "\x7f" in sql:
        return "it has control characters"
    if len(lines) > MAX_SQL_LINES or any(len(line) > MAX_SQL_WIDTH for line in lines):
        return "it is too long to check by eye"
    if any(re.search(r"\S {9,}", line) for line in lines):
        return "it has a wide gap that could move text out of sight"
    return ""


def is_query(sql: str) -> bool:
    """Whether this is one SELECT. Everything else could change a table, so it is never proposed."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
    except sqlglot.errors.SqlglotError:
        return False
    return len(statements) == 1 and isinstance(statements[0], exp.Select)


def sql_action(sql: str) -> str:
    """What the statement does, such as DELETE, from the parser and not from the text."""
    try:
        return sqlglot.parse_one(sql, read=DIALECT).key.upper()
    except sqlglot.errors.SqlglotError:
        return "UNKNOWN"


def names_not_in(sql: str, text: str) -> list[str]:
    """Tables, columns and paths that the SQL uses but the text does not show."""
    tree = sqlglot.parse_one(sql, read=DIALECT)
    made_here = {a.alias.lower() for a in tree.find_all(exp.Alias, exp.CTE, exp.Subquery)}
    names = [t.sql(dialect=DIALECT, comments=False) for t in tree.find_all(exp.Table) if t.db]
    names += [c.name for c in tree.find_all(exp.Column) if c.name.lower() not in made_here]
    names += [s.name for s in tree.find_all(exp.Literal) if s.is_string and "/" in s.name]
    # An alias after a table name is not part of the name.
    names = [re.split(r"\s+AS\s+", n)[0].replace("`", "") for n in names]
    words = text.lower()
    shown = lambda n: re.search(rf"(?<![\w]){re.escape(n.lower())}(?![\w])", words)  # noqa: E731
    return [n for n in dict.fromkeys(names) if n and not shown(n)]


def removes_rows(sql: str) -> bool:
    """Whether the statement deletes rows or replaces a table's contents."""
    tree = sqlglot.parse_one(sql, read=DIALECT)
    if tree.find(exp.Delete, exp.Drop, exp.TruncateTable):
        return True
    if isinstance(tree, exp.Merge):
        return "DELETE" in sql.upper()
    return bool(tree.args.get("replace") or tree.args.get("overwrite"))
