"""Add the owner's questions to evals/golden/rag.yaml, one at a time.

For each question it asks whether the agent must refuse it, its type, and the sections that hold
the answer, picked from a numbered list. Each question is saved as soon as it is complete, with
status OWNER and the next free id (owner-01, owner-02, ...).

Run from the repository root: .venv\\Scripts\\python.exe scripts\\add_owner_questions.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
GOLDEN = ROOT / "evals" / "golden" / "rag.yaml"
TYPES = {
    "1": ("single", "one section"),
    "2": ("multi", "sections from more than one document"),
    "3": ("numeric", "an amount or limit"),
    "4": ("false_premise", "the question assumes something false"),
    "5": ("partial", "the documents answer only part of it"),
}
DRAFTS_START = "\n# --- DRAFT:"

Section = tuple[str, str]


def load_sections() -> list[Section]:
    sys.path.append(str(ROOT / "rag"))
    from chunking import chunk_folder

    return [(c.doc_title, c.section_path) for c in chunk_folder(ROOT / "docs" / "policies")]


def ask(prompt: str, valid: Callable[[str], bool], read: Callable[[str], str]) -> str:
    while True:
        reply = read(prompt).strip()
        if valid(reply):
            return reply
        print("Please answer again.")


def pick_sections(sections: list[Section], read: Callable[[str], str], minimum_docs: int) -> list:
    print()
    doc = None
    for n, (title, section) in enumerate(sections, start=1):
        if title != doc:
            print(f"  {title}")
            doc = title
        print(f"    {n:2}. {section}")

    def valid(reply: str) -> bool:
        numbers = re.findall(r"\d+", reply)
        if not numbers or any(not 1 <= int(n) <= len(sections) for n in numbers):
            return False
        docs = {sections[int(n) - 1][0] for n in numbers}
        if len(docs) < minimum_docs:
            print(f"Pick sections from at least {minimum_docs} different documents.")
            return False
        return True

    reply = ask("Numbers of the sections that hold the answer, such as 3, 17: ", valid, read)
    chosen = dict.fromkeys(int(n) for n in re.findall(r"\d+", reply))
    return [sections[n - 1] for n in chosen]


def next_ids(cases: list[dict], count: int) -> list[str]:
    used = [int(m[1]) for c in cases if (m := re.fullmatch(r"owner-(\d+)", c["id"]))]
    start = max(used, default=0) + 1
    return [f"owner-{n:02d}" for n in range(start, start + count)]


def to_yaml(case: dict) -> str:
    lines = [f"- id: {case['id']}", "  status: OWNER", f"  type: {case['type']}"]
    lines.append(f"  question: {json.dumps(case['question'], ensure_ascii=False)}")
    if case["expected"]:
        lines.append("  expected:")
        for doc, section in case["expected"]:
            lines.append(f"    - {{doc: {json.dumps(doc)}, section: {json.dumps(section)}}}")
    else:
        lines.append("  expected: []")
    for key in ("correction", "missing"):
        if case.get(key):
            lines.append(f"  {key}: {json.dumps(case[key], ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def append(path: Path, case: dict) -> None:
    """Insert the question at the end of the OWNER block, above the first draft section."""
    text = path.read_text(encoding="utf-8")
    at = text.index(DRAFTS_START)
    text = text[:at] + "\n" + to_yaml(case) + text[at:]
    yaml.safe_load(text)  # Refuse to save a file that no longer parses.
    path.write_text(text, encoding="utf-8", newline="\n")


def ask_case(case_id: str, sections: list[Section], read: Callable[[str], str]) -> dict:
    question = ask("\nQuestion: ", bool, read)
    refuse = ask("Must the agent refuse it? [y/n] ", lambda r: r.lower() in ("y", "n"), read)
    if refuse.lower() == "y":
        return {"id": case_id, "type": "unanswerable", "question": question, "expected": []}
    print("Type:")
    for key, (_, description) in TYPES.items():
        print(f"  {key}. {TYPES[key][0]}: {description}")
    kind = TYPES[ask("Type number: ", lambda r: r in TYPES, read)][0]
    case = {"id": case_id, "type": kind, "question": question}
    case["expected"] = pick_sections(sections, read, minimum_docs=2 if kind == "multi" else 1)
    if kind == "false_premise":
        case["correction"] = ask("What is actually true? (the judge checks this) ", bool, read)
    if kind == "partial":
        case["missing"] = read("What do the documents not say? (Enter to skip) ").strip()
    return case


def add(path: Path, count: int, read: Callable[[str], str] = input) -> list[dict]:
    sections = load_sections()
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    added = []
    for n, case_id in enumerate(next_ids(cases, count), start=1):
        print(f"\n=== Question {n} of {count} ({case_id})")
        case = ask_case(case_id, sections, read)
        append(path, case)
        added.append(case)
        print(f"Saved {case_id}.")
    return added


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--file", type=Path, default=GOLDEN)
    args = parser.parse_args()
    try:
        add(args.file, args.count)
    except KeyboardInterrupt:
        print("\nStopped. Questions finished so far are saved.")
        return
    print("\nDone. Next: python evals/run_evals.py rag --status OWNER")


if __name__ == "__main__":
    main()
