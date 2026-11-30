"""Heading-aware recursive chunker with overlap and deterministic ids.

Markdown headings become a section tree. Each section is split on paragraph,
line, sentence, and word boundaries, in that order, and then packed up to
``chunk_size`` characters. Overlap is carried as whole units so a window does
not start mid-token unless the unit itself had to be hard-cut.

Chunk ids are the first 20 hex chars of SHA-256 over document id, span, and
text. The same input always yields the same id.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from hybrid_rag.errors import IngestError
from hybrid_rag.types import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(\S.*?)\s*$")
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = 800
    chunk_overlap: int = 100
    min_chunk_chars: int = 40

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise IngestError("chunk_size must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise IngestError("chunk_overlap must be >= 0 and smaller than chunk_size")
        if self.min_chunk_chars < 1:
            raise IngestError("min_chunk_chars must be positive")


@dataclass(frozen=True)
class _Section:
    heading_path: tuple[str, ...]
    text: str
    start_char: int


def content_hash(text: str) -> str:
    """Hash normalized retrieval text so the same body under the same headings collapses."""
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def chunk_id(document_id: str, start: int, end: int, text: str) -> str:
    payload = f"{document_id}|{start}|{end}|{text}".encode()
    return hashlib.sha256(payload).hexdigest()[:20]


class RecursiveChunker:
    def __init__(self, config: ChunkConfig | None = None) -> None:
        self.config = config or ChunkConfig()

    def chunk_document(self, document: Document) -> list[Chunk]:
        sections = _parse_sections(document.text)
        chunks: list[Chunk] = []
        for section in sections:
            for start, end in _spans(
                document.text,
                section,
                self.config.chunk_size,
                self.config.chunk_overlap,
            ):
                text = document.text[start:end]
                if not text:
                    continue
                chunks.append(_make_chunk(document, text, start, end, section.heading_path))
        if len(chunks) > 1:
            kept = [chunk for chunk in chunks if len(chunk.text) >= self.config.min_chunk_chars]
            chunks = kept or chunks[:1]
        if not chunks and document.text.strip():
            text = document.text.strip()
            start = document.text.find(text)
            chunks.append(_make_chunk(document, text, start, start + len(text), ()))
        return chunks


def _make_chunk(
    document: Document,
    text: str,
    start: int,
    end: int,
    heading_path: tuple[str, ...],
) -> Chunk:
    metadata: dict[str, Any] = {}
    for key, value in document.metadata.items():
        metadata[key] = list(value) if isinstance(value, list) else value
    metadata["document_id"] = document.id
    metadata["heading_path"] = list(heading_path)
    metadata["section"] = heading_path[-1] if heading_path else ""
    metadata.setdefault("tags", [])
    breadcrumb = " > ".join(heading_path)
    indexed = f"{breadcrumb}\n{text}" if heading_path else text
    return Chunk(
        id=chunk_id(document.id, start, end, text),
        document_id=document.id,
        text=text,
        metadata=metadata,
        start_char=start,
        end_char=end,
        heading_path=heading_path,
        content_hash=content_hash(indexed),
    )


def _parse_sections(text: str) -> list[_Section]:
    lines = text.splitlines(keepends=True)
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    path: tuple[str, ...] = ()
    section_start = 0
    pos = 0
    buffer_start: int | None = None

    def flush() -> None:
        nonlocal buffer, buffer_start
        if buffer_start is None:
            buffer = []
            return
        body = "".join(buffer)
        stripped = body.strip()
        if stripped:
            lead = len(body) - len(body.lstrip())
            trail = len(body) - len(body.rstrip())
            start = buffer_start + lead
            end = buffer_start + len(body) - trail
            sections.append(_Section(path, text[start:end], start))
        buffer = []
        buffer_start = None

    for line in lines:
        heading = _HEADING.match(line.rstrip("\r\n"))
        if heading and not line.startswith((" ", "\t")):
            flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = tuple(item[1] for item in stack)
            pos += len(line)
            section_start = pos
            continue
        if buffer_start is None:
            buffer_start = pos
            section_start = pos
        buffer.append(line)
        pos += len(line)
    flush()
    del section_start
    if not sections and text.strip():
        stripped = text.strip()
        start = text.find(stripped)
        sections.append(_Section((), text[start : start + len(stripped)], start))
    return sections


def _spans(
    document_text: str,
    section: _Section,
    chunk_size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    units = _atomize(section.text, section.start_char, chunk_size, overlap, _SEPARATORS)
    merged = _merge(units, chunk_size, overlap)
    spans: list[tuple[int, int]] = []
    for start, end in merged:
        trimmed = _trim(document_text, start, end)
        if trimmed is not None:
            spans.append(trimmed)
    return spans


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    if start < 0 or end > len(text) or start > end:
        return None
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _atomize(
    text: str,
    base: int,
    chunk_size: int,
    overlap: int,
    separators: tuple[str, ...],
) -> list[tuple[int, int]]:
    if not text:
        return []
    if len(text) <= chunk_size:
        return [(base, base + len(text))]

    sep_at: int | None = None
    for index, separator in enumerate(separators):
        if separator and separator in text:
            sep_at = index
            break
    if sep_at is None:
        return _hard_windows(text, base, chunk_size, overlap)

    separator = separators[sep_at]
    finer = separators[sep_at + 1 :] or ("",)
    units: list[tuple[int, int]] = []
    cursor = 0
    while cursor < len(text):
        found = text.find(separator, cursor)
        if found == -1:
            piece_start, piece_end = cursor, len(text)
            cursor = len(text)
        else:
            piece_end = found + len(separator)
            piece_start = cursor
            cursor = piece_end
        if piece_end <= piece_start:
            continue
        piece = text[piece_start:piece_end]
        if len(piece) > chunk_size:
            units.extend(_atomize(piece, base + piece_start, chunk_size, overlap, finer))
        else:
            units.append((base + piece_start, base + piece_end))
    return units


def _hard_windows(text: str, base: int, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + chunk_size)
        spans.append((base + start, base + end))
        if end >= length:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return spans


def _merge(spans: list[tuple[int, int]], chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if not spans:
        return []
    merged: list[tuple[int, int]] = []
    index = 0
    count = len(spans)
    while index < count:
        start = spans[index][0]
        end = spans[index][1]
        cursor = index + 1
        while cursor < count and spans[cursor][1] - start <= chunk_size:
            end = spans[cursor][1]
            cursor += 1
        merged.append((start, end))
        if cursor >= count:
            break
        next_index = index + 1
        for lookback in range(cursor - 1, index, -1):
            if end - spans[lookback][0] <= overlap:
                next_index = lookback
            else:
                break
        if next_index <= index:
            next_index = index + 1
        index = next_index
    return merged
