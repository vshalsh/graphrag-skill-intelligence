"""Hierarchical chunker for resumes and structured corporate documents."""

from __future__ import annotations

import re
import uuid

from pydantic import BaseModel, Field

SECTION_HEADERS = (
    "EXPERIENCE",
    "SKILLS",
    "PROJECTS",
    "EDUCATION",
    "CERTIFICATIONS",
    "SUMMARY",
)

_HEADER_RE = re.compile(
    r"^(?P<header>" + "|".join(SECTION_HEADERS) + r")\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


class Chunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    section: str
    text: str


class HierarchicalChunker:
    """Splits documents by section headers, with a fixed-window fallback."""

    def __init__(self, max_chunk_chars: int = 1200, overlap: int = 100) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.overlap = overlap

    def chunk(self, document: str, source_id: str) -> list[Chunk]:
        document = document.strip()
        if not document:
            return []

        sections = self._split_by_sections(document)
        chunks: list[Chunk] = []
        for section_name, body in sections:
            for piece in self._window(body):
                chunks.append(
                    Chunk(source_id=source_id, section=section_name, text=piece)
                )
        return chunks

    def _split_by_sections(self, document: str) -> list[tuple[str, str]]:
        matches = list(_HEADER_RE.finditer(document))
        if not matches:
            return [("BODY", document)]

        sections: list[tuple[str, str]] = []
        if matches[0].start() > 0:
            preamble = document[: matches[0].start()].strip()
            if preamble:
                sections.append(("PREAMBLE", preamble))

        for i, match in enumerate(matches):
            name = match.group("header").upper()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(document)
            body = document[start:end].strip()
            if body:
                sections.append((name, body))
        return sections

    def _window(self, text: str) -> list[str]:
        if len(text) <= self.max_chunk_chars:
            return [text]
        pieces: list[str] = []
        step = max(1, self.max_chunk_chars - self.overlap)
        for start in range(0, len(text), step):
            piece = text[start : start + self.max_chunk_chars]
            if piece:
                pieces.append(piece)
            if start + self.max_chunk_chars >= len(text):
                break
        return pieces
