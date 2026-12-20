import os
import subprocess
import sys
from pathlib import Path

import pytest

HELPER = Path(__file__).parents[1] / "scripts" / "commit.py"
CONFIG = """repos:
  - repo: local
    hooks:
      - id: check
        name: check
        entry: python -c "import sys; sys.exit({code})"
        language: system
        always_run: true
        pass_filenames: false
"""


@pytest.mark.parametrize(("hook_exit_code", "commits"), [(0, 1), (1, 0)])
def test_commits_only_when_the_hooks_pass(tmp_path, hook_exit_code, commits):
    # Git sets GIT_* variables while a hook runs, which would point at the real repository.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"SKIP": "check", "PRE_COMMIT_HOME": str(tmp_path / "cache")}
    repo = tmp_path / "repo"

    def git(*args):
        command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
        return subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True)

    repo.mkdir()
    git("init")
    git("config", "user.name", "t")
    git("config", "user.email", "t@example.com")
    (repo / ".pre-commit-config.yaml").write_text(CONFIG.format(code=hook_exit_code))
    git("add", ".")
    result = subprocess.run(
        [sys.executable, str(HELPER), "-m", "Test"], cwd=repo, env=env, capture_output=True
    )

    assert (result.returncode == 0) == bool(commits)
    assert len(git("log", "--oneline").stdout.splitlines()) == commits
