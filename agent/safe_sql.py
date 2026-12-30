"""Checks on the SQL of a proposal, before a person is asked to approve it."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

DIALECT = "databricks"
MAX_SQL_LINES = 60
MAX_SQL_WIDTH = 160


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
