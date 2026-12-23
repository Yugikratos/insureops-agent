"""Split policy documents into one chunk per heading."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
DOC_ID = re.compile(r"\*\*Document ID:\*\*\s*(\S+)")
SECTION_NUMBER = re.compile(r"^\d+(\.\d+)*\.?\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section_path: str
    content: str
    source_file: str
    content_hash: str


def slug(text: str) -> str:
    """Heading as an ID part. The section number is dropped so renumbering keeps the ID."""
    return re.sub(r"[^a-z0-9]+", "-", SECTION_NUMBER.sub("", text).lower()).strip("-")


def chunk_document(text: str, source_file: str) -> list[Chunk]:
    """Return one chunk for each heading below the title that has text under it.

    The chunk ID is built from the document ID and headings, not from position or
    content, so editing a section updates its row instead of replacing it.
    """
    title = ""
    path: list[tuple[int, str]] = []
    sections: list[tuple[list[str], list[str]]] = []
    preamble: list[str] = []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match is None:
            (sections[-1][1] if sections else preamble).append(line)
            continue
        level, heading = len(match[1]), match[2]
        if level == 1:
            if title:
                raise ValueError(f"{source_file}: more than one title")
            title = heading
            continue
        path = [p for p in path if p[0] < level] + [(level, heading)]
        sections.append(([h for _, h in path], []))

    doc_id = DOC_ID.search("\n".join(preamble))
    if not title or doc_id is None:
        raise ValueError(f"{source_file}: needs a title and a Document ID before the first section")

    chunks = []
    for headings, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        section_path = " > ".join(headings)
        # The title and heading are embedded with the text, so a clause such as
        # "the deductible is 500" still says which policy it belongs to.
        content = f"{title} ({doc_id[1]}) > {section_path}\n\n{body}"
        chunks.append(
            Chunk(
                chunk_id="/".join([doc_id[1].lower(), *map(slug, headings)]),
                doc_id=doc_id[1],
                doc_title=title,
                section_path=section_path,
                content=content,
                source_file=source_file,
                content_hash=hashlib.sha256(content.encode()).hexdigest(),
            )
        )
    return chunks


def chunk_folder(folder: Path) -> list[Chunk]:
    """Chunk every markdown file in a folder and check that the IDs are unique."""
    chunks = [
        chunk
        for path in sorted(folder.glob("*.md"))
        for chunk in chunk_document(path.read_text(encoding="utf-8"), path.name)
    ]
    if not chunks:
        raise ValueError(f"No policy sections found in {folder}")
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise ValueError(f"Duplicate chunk ID {chunk.chunk_id} in {chunk.source_file}")
        seen.add(chunk.chunk_id)
    return chunks
