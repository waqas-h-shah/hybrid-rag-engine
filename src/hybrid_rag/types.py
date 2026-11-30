"""Shared records passed between ingestion, retrieval, and generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """Normalized document. ``text`` is the body chunking and offsets refer to."""

    id: str
    text: str
    metadata: dict[str, Any]
    content_type: str


@dataclass(frozen=True)
class Chunk:
    """A retrieval unit with a stable id and a character span into ``Document.text``."""

    id: str
    document_id: str
    text: str
    metadata: dict[str, Any]
    start_char: int
    end_char: int
    heading_path: tuple[str, ...]
    content_hash: str

    @property
    def retrieval_text(self) -> str:
        """Text indexed and embedded. Heading breadcrumbs stay with the body."""
        if not self.heading_path:
            return self.text
        return f"{' > '.join(self.heading_path)}\n{self.text}"


@dataclass(frozen=True)
class IngestResult:
    documents: int
    chunks_written: int
    duplicates_skipped: int
    chunk_ids: tuple[str, ...]
    index_size: int


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    sparse_score: float | None = None
    dense_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class Citation:
    index: int
    chunk_id: str
    document_id: str
    source: str | None
    title: str | None
    heading_path: tuple[str, ...]
    score: float
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class GroundingReport:
    citation_precision: float
    faithfulness: float
    cited_indices: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    unsupported_sentences: tuple[str, ...]
    abstained: bool


@dataclass(frozen=True)
class LatencyBreakdown:
    sparse_ms: float
    dense_ms: float
    fusion_ms: float
    rerank_ms: float
    generate_ms: float
    verify_ms: float
    total_ms: float


@dataclass(frozen=True)
class QueryResult:
    question: str
    answer: str
    citations: tuple[Citation, ...]
    chunks: tuple[ScoredChunk, ...]
    grounding: GroundingReport
    latency: LatencyBreakdown


@dataclass
class ChunkBatch:
    chunks: list[Chunk] = field(default_factory=list)
    duplicates_skipped: int = 0
