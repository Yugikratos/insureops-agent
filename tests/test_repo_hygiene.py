"""Fails when a tracked or new file holds a workspace URL, a token or a real email address."""

import subprocess
from pathlib import Path

from agent.safe_text import PRIVATE

ROOT = Path(__file__).parents[1]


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
        hits += [f"{path.relative_to(ROOT)}: {n}" for n, p in PRIVATE.items() if p.search(text)]
    assert not hits, hits
