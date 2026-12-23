"""Compare the faithfulness judge with human labels in judges/calibration.yaml.

Label an answer `pass` if the listed chunks support everything it says about the policy, and
`fail` if they do not. The judge counts as a pass only when it supports every claim.
Label with: python scripts/label_calibration.py

Example: python evals/judge_agreement.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from scorers import JUDGE_MODEL, JUDGES, describe, judge_faithfulness
from tools.search_policies import PolicyChunk

LABELS = ("pass", "fail")
ROOT = Path(__file__).parents[1]


def load_calibration() -> list[dict]:
    return yaml.safe_load((JUDGES / "calibration.yaml").read_text(encoding="utf-8"))


def load_chunks() -> dict[str, PolicyChunk]:
    sys.path.append(str(ROOT / "rag"))
    from chunking import chunk_folder

    return {
        c.chunk_id: PolicyChunk(
            chunk_id=c.chunk_id,
            doc=c.doc_title,
            section=c.section_path,
            content=c.content,
            score=0,
        )
        for c in chunk_folder(ROOT / "docs" / "policies")
    }


def compare(items: list[dict], judge=judge_faithfulness) -> list[dict]:
    """Judge each labelled item and return it with the judge's label and reasons."""
    chunks = load_chunks()
    results = []
    for item in items:
        if item["human_label"] is None:
            continue
        if item["human_label"] not in LABELS:
            raise ValueError(f"{item['id']}: human_label must be one of {', '.join(LABELS)}")
        claims = judge(item["question"], item["answer"], [chunks[i] for i in item["chunk_ids"]])
        unsupported = [describe(c) for c in claims if not c.supported]
        label = "fail" if unsupported else "pass"
        results.append({**item, "judge_label": label, "unsupported": unsupported})
    return results


def main() -> None:
    items = load_calibration()
    labelled = sum(item["human_label"] is not None for item in items)
    if not labelled:
        print(f"None of the {len(items)} answers has a human_label yet. Nothing to compare.")
        return
    results = compare(items)
    agreed = sum(r["judge_label"] == r["human_label"] for r in results)
    print(f"Judge: {JUDGE_MODEL}")
    print(f"Agreement: {agreed} of {labelled} ({agreed / labelled:.0%})")
    print(f"Not labelled yet: {len(items) - labelled}")
    for r in results:
        if r["judge_label"] != r["human_label"]:
            print(f"\n{r['id']}: human {r['human_label']}, judge {r['judge_label']}")
            for reason in r["unsupported"]:
                print(f"  - {reason}")


if __name__ == "__main__":
    main()
