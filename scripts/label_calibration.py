"""Label the calibration answers by hand: pass or fail, with an optional reason.

For each answer it shows the question, the answer and the chunks the agent was given, with the
cited ones first. It saves after every answer, so you can stop and carry on later: answers that
already have a label are skipped unless you pass --redo.

Run from the repository root: .venv\\Scripts\\python.exe scripts\\label_calibration.py
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
CALIBRATION = ROOT / "evals" / "judges" / "calibration.yaml"
LABELS = {"p": "pass", "f": "fail"}


def load_chunks() -> dict[str, tuple[str, str]]:
    sys.path.append(str(ROOT / "rag"))
    from chunking import chunk_folder

    return {
        c.chunk_id: (c.section_path, c.content) for c in chunk_folder(ROOT / "docs" / "policies")
    }


def header(path: Path) -> str:
    """The comment block at the top of the file, kept as it is."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = []
    for line in lines:
        if not line.startswith("#") and line.strip():
            break
        kept.append(line)
    return "".join(kept).rstrip() + "\n\n"


def save(path: Path, items: list[dict]) -> None:
    body = "\n".join(
        yaml.safe_dump([item], sort_keys=False, allow_unicode=True, width=1000) for item in items
    )
    path.write_text(header(path) + body, encoding="utf-8", newline="\n")


def show(item: dict, chunks: dict[str, tuple[str, str]], number: int, total: int) -> None:
    cited = item.get("cited_chunk_ids", [])
    order = cited + [c for c in item["chunk_ids"] if c not in cited]
    print("\n" + "=" * 78)
    print(f"{number} of {total}: {item['id']}\n")
    print("QUESTION\n" + textwrap.fill(item["question"], 78) + "\n")
    print("ANSWER\n" + textwrap.fill(item["answer"], 78) + "\n")
    print("CHUNKS GIVEN TO THE AGENT")
    for chunk_id in order:
        _, content = chunks[chunk_id]
        mark = "CITED" if chunk_id in cited else "not cited"
        print(f"\n--- {chunk_id} ({mark})")
        print(textwrap.indent(content, "    "))
    print()


def ask(prompt: str, valid: Callable[[str], bool], read: Callable[[str], str]) -> str:
    while True:
        reply = read(prompt).strip()
        if valid(reply):
            return reply
        print("Please answer again.")


def label(path: Path, redo: bool = False, read: Callable[[str], str] = input) -> int:
    """Ask for each missing label. Return how many were given."""
    items = yaml.safe_load(path.read_text(encoding="utf-8"))
    chunks = load_chunks()
    todo = [i for i in items if redo or i.get("human_label") is None]
    if not todo:
        print("Every answer already has a label. Use --redo to change them.")
        return 0
    print("Pass: the chunks support everything the answer says about the policy.")
    print("Fail: something in the answer is contradicted by the chunks, or is not in them.")
    print("Facts repeated from the question do not count against an answer. Ctrl+C stops.")
    for n, item in enumerate(todo, start=1):
        show(item, chunks, n, len(todo))
        choice = ask("Pass or fail? [p/f] ", lambda r: r.lower() in LABELS, read)
        reason = read("Reason (one line, Enter to skip): ").strip()
        item["human_label"] = LABELS[choice.lower()]
        item["human_reason"] = reason or None
        save(path, items)
        print(f"Saved: {item['human_label']}")
    return len(todo)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redo", action="store_true", help="Ask again for labelled answers")
    parser.add_argument("--file", type=Path, default=CALIBRATION)
    args = parser.parse_args()
    try:
        done = label(args.file, args.redo)
    except KeyboardInterrupt:
        print("\nStopped. Labels given so far are saved.")
        return
    if done:
        print(f"\nDone: {done} labelled. Next: python evals/judge_agreement.py")


if __name__ == "__main__":
    main()
