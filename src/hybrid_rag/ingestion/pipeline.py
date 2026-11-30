"""Turn files or in-memory documents into deduplicated chunks."""

from __future__ import annotations

from pathlib import Path

from hybrid_rag.ingestion.chunker import ChunkConfig, RecursiveChunker
from hybrid_rag.ingestion.loaders import load_directory, load_path
from hybrid_rag.types import ChunkBatch, Document


def chunk_documents(documents: list[Document], config: ChunkConfig | None = None) -> ChunkBatch:
    """Chunk in document-id order. Identical normalized text keeps the first copy."""
    chunker = RecursiveChunker(config)
    batch = ChunkBatch()
    seen: set[str] = set()
    for document in sorted(documents, key=lambda item: item.id):
        for chunk in chunker.chunk_document(document):
            if chunk.content_hash in seen:
                batch.duplicates_skipped += 1
                continue
            seen.add(chunk.content_hash)
            batch.chunks.append(chunk)
    return batch


def load_documents(paths: list[Path]) -> list[Document]:
    documents: list[Document] = []
    for path in paths:
        if path.is_dir():
            documents.extend(load_directory(path))
        else:
            documents.extend(load_path(path))
    return documents
