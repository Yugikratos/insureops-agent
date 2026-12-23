from pathlib import Path

import pytest

from chunking import chunk_document, chunk_folder

DOCS = Path(__file__).parents[1] / "docs" / "policies"
DOC = """# Boat Policy

**Document ID:** QM-BT-01

## 1. Cover

Hull damage is covered.

### 1.1 Engines

Engines are covered for five years.

## 2. Empty section

## 3. Exclusions

Racing is excluded.
"""


def test_one_chunk_per_heading_with_title_and_path():
    chunks = chunk_document(DOC, "boat.md")

    assert [(c.chunk_id, c.section_path) for c in chunks] == [
        ("qm-bt-01/cover", "1. Cover"),
        ("qm-bt-01/cover/engines", "1. Cover > 1.1 Engines"),
        ("qm-bt-01/exclusions", "3. Exclusions"),
    ]
    assert {c.doc_title for c in chunks} == {"Boat Policy"}
    assert chunks[0].content == "Boat Policy (QM-BT-01) > 1. Cover\n\nHull damage is covered."


def test_chunk_id_survives_edits_and_renumbering_but_hash_does_not():
    before = chunk_document(DOC, "boat.md")[-1]
    edited = DOC.replace("3. Exclusions", "4. Exclusions").replace("Racing", "Towing")
    after = chunk_document(edited, "boat.md")[-1]

    assert after.chunk_id == before.chunk_id
    assert after.content_hash != before.content_hash


def test_same_input_gives_same_chunks():
    assert chunk_folder(DOCS) == chunk_folder(DOCS)


def test_document_without_id_is_rejected():
    with pytest.raises(ValueError, match="Document ID"):
        chunk_document("# Title\n\n## Section\n\nText", "bad.md")


def test_duplicate_ids_are_rejected(tmp_path):
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(DOC, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        chunk_folder(tmp_path)


def test_every_policy_document_is_chunked():
    chunks = chunk_folder(DOCS)
    assert {c.source_file for c in chunks} == {p.name for p in DOCS.glob("*.md")}
