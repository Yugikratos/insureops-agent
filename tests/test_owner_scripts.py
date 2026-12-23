import re
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import add_owner_questions as owner  # noqa: E402
import label_calibration as calibration  # noqa: E402

from run_evals import load_cases  # noqa: E402


def replies(*answers):
    queue = list(answers)
    return lambda prompt: queue.pop(0)


@pytest.fixture
def calibration_copy(tmp_path):
    """A copy of the calibration set with every label removed."""
    path = tmp_path / "calibration.yaml"
    shutil.copy(calibration.CALIBRATION, path)
    items = yaml.safe_load(path.read_text(encoding="utf-8"))
    for item in items:
        item["human_label"] = None
        item.pop("human_reason", None)
    calibration.save(path, items)
    return path


def test_labels_are_saved_with_reasons_and_comments_are_kept(calibration_copy):
    before = calibration_copy.read_text(encoding="utf-8")
    original = yaml.safe_load(before)
    answers = ["x", "p", ""] + ["f", "Adds a currency"] * 9
    assert calibration.label(calibration_copy, read=replies(*answers)) == 10

    items = yaml.safe_load(calibration_copy.read_text(encoding="utf-8"))
    assert [i["human_label"] for i in items] == ["pass"] + ["fail"] * 9
    assert items[0]["human_reason"] is None and items[1]["human_reason"] == "Adds a currency"
    assert calibration_copy.read_text(encoding="utf-8").startswith(before.split("- id:")[0])
    for old, new in zip(original, items, strict=True):
        assert {k: new[k] for k in old if k != "human_label"} == {
            k: v for k, v in old.items() if k != "human_label"
        }


def test_labelled_answers_are_skipped_unless_redone(calibration_copy):
    calibration.label(calibration_copy, read=replies(*["p", ""] * 10))
    assert calibration.label(calibration_copy, read=replies()) == 0
    assert calibration.label(calibration_copy, redo=True, read=replies(*["f", ""] * 10)) == 10


@pytest.fixture
def golden_copy(tmp_path):
    """A copy of the golden set without the owner's questions."""
    path = tmp_path / "rag.yaml"
    text = owner.GOLDEN.read_text(encoding="utf-8")
    text = re.sub(r"\n- id: owner-.*?(?=\n- id: |\n+# )", "", text, flags=re.DOTALL)
    assert "\n- id: owner-" not in text and owner.DRAFTS_START in text
    path.write_text(text, encoding="utf-8")
    return path


def test_owner_questions_are_added_in_the_owner_block(golden_copy, monkeypatch):
    sections = owner.load_sections()
    number = {s: str(n) for n, s in enumerate(sections, start=1)}
    deductible = number[("Personal Auto Policy", "2. Deductible")]
    endorsements = number[("Endorsements Guide", "2. Personal endorsements")]
    auto_cover = number[("Personal Auto Policy", "1. What is covered")]
    answers = [
        "Is a chip repair free?", "n", "1", deductible,
        "Do we cover pets?", "y",
        "Delivery driver: covered, and what fixes it?", "n", "2", f"{deductible}, {auto_cover}",
        f"{deductible} {endorsements}",
        "Glass replacement is free, right?", "n", "4", deductible, "Replacement has a deductible",
        "Refund and when?", "n", "5", "99", deductible, "",
    ]  # fmt: skip
    added = owner.add(golden_copy, 5, read=replies(*answers))

    assert [c["id"] for c in added] == [f"owner-0{n}" for n in range(1, 6)]
    assert [c["type"] for c in added] == [
        "single", "unanswerable", "multi", "false_premise", "partial",
    ]  # fmt: skip
    monkeypatch.setattr("run_evals.GOLDEN", golden_copy.parent)
    cases = {c["id"]: c for c in load_cases("rag")}
    drafts = [c for c in load_cases("rag") if c["status"] == "DRAFT"]
    assert len(cases) == len(drafts) + 5 and cases["owner-01"]["status"] == "OWNER"
    assert cases["owner-02"]["expected"] == []
    assert cases["owner-04"]["correction"] == "Replacement has a deductible"
    assert "missing" not in cases["owner-05"]
    text = golden_copy.read_text(encoding="utf-8")
    assert text.index("id: owner-05") < text.index("# --- DRAFT: First set")


def test_owner_ids_continue_after_existing_ones():
    assert owner.next_ids([{"id": "owner-02"}, {"id": "rag-01"}], 2) == ["owner-03", "owner-04"]
