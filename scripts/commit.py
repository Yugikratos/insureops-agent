"""Commit staged changes, but only if every pre-commit hook passes.

It installs the git hook first, so a plain `git commit` is blocked in the same way.
Stage files with `git add`, then run: python scripts/commit.py -m "Message"
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--message", required=True)
    message = parser.parse_args(argv).message

    # The hooks run `python`, so put this interpreter's folder first on the PATH.
    env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    env.pop("SKIP", None)  # pre-commit skips any hook named in SKIP.
    for command in (
        [sys.executable, "-m", "pre_commit", "install"],
        ["git", "commit", "-m", message],
    ):
        code = subprocess.run(command, env=env).returncode
        if code:
            print("Not committed: a check failed.", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
