"""Load Markdown, plain text, and JSON into normalized documents.

JSON records are rendered to Markdown so the chunker can keep section headings.
A small frontmatter subset (scalars and inline or indented lists) is parsed
without a YAML dependency. Offsets later refer to this normalized text, not to
the original file bytes, because frontmatter is removed and JSON is rendered.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from hybrid_rag.errors import IngestError
from hybrid_rag.types import Document

_FRONTMATTER = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*\r?\n", re.DOTALL)
_HEADING = re.compile(r"^#{1,6}\s+(\S.*?)\s*$", re.MULTILINE)
_ID = re.compile(r"[^A-Za-z0-9._:-]+")
_TEXT_SUFFIXES = {".txt", ".text"}
_MARKDOWN_SUFFIXES = {".md", ".markdown"}


def safe_id(value: str) -> str:
    cleaned = _ID.sub("-", value.strip()).strip("-")
    if not cleaned:
        raise IngestError("document id is empty")
    return cleaned


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, text
    return _parse_simple_yaml(match.group(1)), text[match.end() :]


def load_path(path: Path) -> list[Document]:
    if not path.is_file():
        raise IngestError(f"path is not a file: {path}")
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestError(f"file is not valid UTF-8: {path}") from exc
    suffix = path.suffix.lower()
    source = path.as_posix()
    if suffix in _MARKDOWN_SUFFIXES:
        return [load_markdown_text(raw, default_id=path.stem, default_source=source)]
    if suffix in _TEXT_SUFFIXES:
        return [load_plain_text(raw, default_id=path.stem, default_source=source)]
    if suffix == ".json":
        return load_json_text(raw, default_id=path.stem, default_source=source)
    raise IngestError(f"unsupported file type {suffix or '<none>'}: {path}")


def load_directory(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise IngestError(f"corpus path is not a directory: {directory}")
    paths = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in _MARKDOWN_SUFFIXES | _TEXT_SUFFIXES | {".json"}
    ]
    documents: list[Document] = []
    for path in sorted(paths, key=lambda item: item.as_posix()):
        documents.extend(load_path(path))
    return documents


def load_markdown_text(raw: str, *, default_id: str, default_source: str) -> Document:
    meta, body = split_frontmatter(raw)
    if not body.strip():
        raise IngestError(f"markdown document {default_id!r} has an empty body")
    title = _as_str(meta.get("title")) or _first_heading(body) or default_id
    doc_id = safe_id(_as_str(meta.get("id")) or default_id)
    metadata = _base_metadata(
        title=title,
        source=_as_str(meta.get("source")) or default_source,
        tags=_as_tags(meta.get("tags")),
        timestamp=meta.get("timestamp"),
        content_type="markdown",
    )
    return Document(id=doc_id, text=body, metadata=metadata, content_type="markdown")


def load_plain_text(raw: str, *, default_id: str, default_source: str) -> Document:
    body = raw.strip()
    if not body:
        raise IngestError(f"text document {default_id!r} is empty")
    title = body.splitlines()[0].strip()[:120] or default_id
    text = body + "\n"
    return Document(
        id=safe_id(default_id),
        text=text,
        metadata=_base_metadata(
            title=title,
            source=default_source,
            tags=[],
            timestamp=None,
            content_type="text",
        ),
        content_type="text",
    )


def load_json_text(raw: str, *, default_id: str, default_source: str) -> list[Document]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IngestError(f"invalid JSON in {default_source}: {exc.msg}") from exc
    records = _json_records(data)
    documents: list[Document] = []
    for index, record in enumerate(records):
        fallback = default_id if len(records) == 1 else f"{default_id}-{index}"
        documents.append(
            document_from_record(record, default_id=fallback, default_source=default_source)
        )
    return documents


def document_from_record(
    record: dict[str, Any],
    *,
    default_id: str,
    default_source: str,
) -> Document:
    title = _as_str(record.get("title")) or default_id
    parts: list[str] = [f"# {title}", ""]
    body = record.get("text") or record.get("body")
    if isinstance(body, str) and body.strip():
        parts.append(body.strip())
        parts.append("")
    sections = record.get("sections") or []
    if isinstance(sections, list):
        for section in sections:
            if not isinstance(section, dict):
                continue
            heading = _as_str(section.get("heading") or section.get("title")) or "Section"
            section_body = _as_str(section.get("text") or section.get("body")).strip()
            parts.append(f"## {heading}")
            parts.append("")
            if section_body:
                parts.append(section_body)
                parts.append("")
    text = "\n".join(parts).strip() + "\n"
    doc_id = safe_id(_as_str(record.get("id")) or default_id)
    timestamp = record.get("timestamp")
    if timestamp is None:
        timestamp = record.get("created_at")
    metadata = _base_metadata(
        title=title,
        source=_as_str(record.get("source")) or default_source,
        tags=_as_tags(record.get("tags")),
        timestamp=timestamp,
        content_type="json",
    )
    extra = record.get("metadata")
    if isinstance(extra, dict):
        for key, value in extra.items():
            metadata.setdefault(str(key), value)
    return Document(id=doc_id, text=text, metadata=metadata, content_type="json")


def load_inline(
    *,
    text: str | None,
    content_type: str,
    default_id: str,
    default_source: str,
    title: str | None = None,
    source: str | None = None,
    tags: list[str] | None = None,
    timestamp: str | None = None,
    sections: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Document:
    origin = source or default_source
    if content_type == "json":
        if text and text.strip():
            documents = load_json_text(text, default_id=default_id, default_source=origin)
            if len(documents) != 1:
                raise IngestError("inline JSON ingest accepts a single document object")
            document = documents[0]
        else:
            document = document_from_record(
                {
                    "id": default_id,
                    "title": title,
                    "source": source,
                    "tags": tags or [],
                    "timestamp": timestamp,
                    "sections": sections or [],
                    "metadata": metadata or {},
                },
                default_id=default_id,
                default_source=origin,
            )
    elif content_type == "markdown":
        if not text or not text.strip():
            raise IngestError("markdown document text is empty")
        document = load_markdown_text(text, default_id=default_id, default_source=origin)
    elif content_type == "text":
        if not text or not text.strip():
            raise IngestError("text document is empty")
        document = load_plain_text(text, default_id=default_id, default_source=origin)
    else:
        raise IngestError(f"unsupported content type {content_type!r}")
    return _overlay(
        document,
        title=title,
        source=source,
        tags=tags,
        timestamp=timestamp,
        metadata=metadata,
    )


def _overlay(
    document: Document,
    *,
    title: str | None,
    source: str | None,
    tags: list[str] | None,
    timestamp: str | None,
    metadata: dict[str, Any] | None,
) -> Document:
    merged = dict(document.metadata)
    if title:
        merged["title"] = title
    if source:
        merged["source"] = source
    if tags:
        merged["tags"] = list(tags)
    if timestamp:
        merged["timestamp"] = timestamp
    if metadata:
        for key, value in metadata.items():
            merged.setdefault(str(key), value)
    return Document(
        id=document.id,
        text=document.text,
        metadata=merged,
        content_type=document.content_type,
    )


def _json_records(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict) and isinstance(data.get("documents"), list):
        records = data["documents"]
    elif isinstance(data, dict):
        records = [data]
    else:
        raise IngestError('JSON document must be an object, a list, or {"documents": [...]}')
    normalized: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            raise IngestError("each JSON document must be an object")
        normalized.append(record)
    if not normalized:
        raise IngestError("JSON document list is empty")
    return normalized


def _base_metadata(
    *,
    title: str,
    source: str,
    tags: list[str],
    timestamp: Any,
    content_type: str,
) -> dict[str, Any]:
    stamp = None if timestamp is None else str(timestamp)
    return {
        "title": title,
        "source": source,
        "tags": tags,
        "timestamp": stamp,
        "content_type": content_type,
    }


def _first_heading(text: str) -> str | None:
    match = _HEADING.search(text)
    if not match:
        return None
    return match.group(1).strip()


def _as_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _parse_simple_yaml(block: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    lines = block.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip() or line.lstrip().startswith("#"):
            index += 1
            continue
        if line.startswith((" ", "\t")) or ":" not in line:
            index += 1
            continue
        key, _, raw_value = line.partition(":")
        key = key.strip()
        raw_value = raw_value.strip()
        if raw_value == "":
            items: list[Any] = []
            index += 1
            while index < len(lines) and lines[index].lstrip().startswith("- "):
                items.append(_scalar(lines[index].strip()[2:].strip()))
                index += 1
            result[key] = items
            continue
        result[key] = _parse_flow(raw_value)
        index += 1
    return result


def _parse_flow(value: str) -> Any:
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_scalar(part.strip()) for part in inner.split(",") if part.strip()]
    return _scalar(value)


def _scalar(value: str) -> Any:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"null", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return value
