"""Fails when a tracked or new file holds a workspace URL, a token or a real email address."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
PATTERNS = {
    "workspace URL": re.compile(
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


def repo_files():
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    return [ROOT / p for p in out.split("\0") if p and (ROOT / p).is_file()]


def test_no_private_values_in_repo():
    files = repo_files()
    assert files
    hits = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{path.relative_to(ROOT)}: {n}" for n, p in PATTERNS.items() if p.search(text)]
    assert not hits, hits
