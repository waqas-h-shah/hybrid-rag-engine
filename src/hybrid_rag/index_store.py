"""JSON snapshot of chunks and vectors so the CLI can ingest and query in separate processes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_rag.errors import IngestError
from hybrid_rag.types import Chunk

_VERSION = 1


def dump_index(
    path: Path,
    *,
    chunks: list[Chunk],
    vectors: list[list[float]],
    embedding_provider: str,
    dim: int,
) -> None:
    if len(chunks) != len(vectors):
        raise IngestError("cannot save an index whose vectors do not match its chunks")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _VERSION,
        "embedding_provider": embedding_provider,
        "dim": dim,
        "chunks": [_chunk_dict(chunk) for chunk in chunks],
        "vectors": vectors,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_index(path: Path) -> tuple[list[Chunk], list[list[float]], str, int]:
    if not path.is_file():
        raise IngestError(f"index not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IngestError(f"index file is not valid JSON: {path}") from exc
    if not isinstance(payload, dict) or payload.get("version") != _VERSION:
        raise IngestError(f"unsupported index version in {path}")
    raw_chunks = payload.get("chunks")
    raw_vectors = payload.get("vectors")
    provider = payload.get("embedding_provider")
    dim = payload.get("dim")
    if not isinstance(raw_chunks, list) or not isinstance(raw_vectors, list):
        raise IngestError("index file is missing chunks or vectors")
    if not isinstance(provider, str) or not isinstance(dim, int):
        raise IngestError("index file is missing embedder metadata")
    if len(raw_chunks) != len(raw_vectors):
        raise IngestError("index chunks and vectors differ in length")
    chunks = [_chunk_from(item) for item in raw_chunks]
    vectors = [_vector_from(item, dim) for item in raw_vectors]
    return chunks, vectors, provider, dim


def _chunk_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "document_id": chunk.document_id,
        "text": chunk.text,
        "metadata": chunk.metadata,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "heading_path": list(chunk.heading_path),
        "content_hash": chunk.content_hash,
    }


def _chunk_from(item: Any) -> Chunk:
    if not isinstance(item, dict):
        raise IngestError("index chunk is not an object")
    heading = item.get("heading_path") or []
    if not isinstance(heading, list):
        raise IngestError("index chunk heading_path is invalid")
    metadata = item.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise IngestError("index chunk metadata is invalid")
    return Chunk(
        id=str(item["id"]),
        document_id=str(item["document_id"]),
        text=str(item["text"]),
        metadata=metadata,
        start_char=int(item["start_char"]),
        end_char=int(item["end_char"]),
        heading_path=tuple(str(part) for part in heading),
        content_hash=str(item["content_hash"]),
    )


def _vector_from(item: Any, dim: int) -> list[float]:
    if not isinstance(item, list) or len(item) != dim:
        raise IngestError("index vector has an unexpected dimension")
    return [float(value) for value in item]
