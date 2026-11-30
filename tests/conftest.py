"""Shared fixtures. Engines built here stay on the offline hash embedder."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.types import Chunk, Document

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "sample_corpus"
QUESTIONS = ROOT / "data" / "eval_questions.json"


@pytest.fixture(autouse=True)
def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("HYBRID_RAG_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("HYBRID_RAG_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("HYBRID_RAG_GENERATOR", raising=False)
    monkeypatch.delenv("HYBRID_RAG_PRELOAD_CORPUS", raising=False)
    monkeypatch.delenv("HYBRID_RAG_VECTOR_STORE", raising=False)


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "embedding_provider": "hash",
        "generator": "template",
        "vector_store": "memory",
        "reranker": "lexical",
        "preload_corpus": False,
        "embedding_dim": 64,
        "corpus_dir": str(CORPUS),
        "eval_questions_path": str(QUESTIONS),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def make_engine(**overrides: object) -> HybridRAGEngine:
    return HybridRAGEngine(make_settings(**overrides))


def make_document(
    doc_id: str,
    text: str,
    *,
    tags: list[str] | None = None,
    source: str | None = None,
) -> Document:
    return Document(
        id=doc_id,
        text=text,
        metadata={
            "title": doc_id,
            "source": source or f"{doc_id}.md",
            "tags": list(tags or []),
            "timestamp": None,
            "content_type": "markdown",
        },
        content_type="markdown",
    )


def make_chunk(
    text: str,
    *,
    doc_id: str = "doc",
    chunk_id: str | None = None,
    tags: list[str] | None = None,
    heading: tuple[str, ...] = (),
) -> Chunk:
    metadata = {
        "title": doc_id,
        "source": f"{doc_id}.md",
        "tags": list(tags or []),
        "timestamp": None,
        "section": heading[-1] if heading else "",
        "heading_path": list(heading),
        "document_id": doc_id,
    }
    start = 0
    end = len(text)
    identifier = chunk_id or f"{doc_id}-{abs(hash(text)) % 10**12}"
    return Chunk(
        id=identifier,
        document_id=doc_id,
        text=text,
        metadata=metadata,
        start_char=start,
        end_char=end,
        heading_path=heading,
        content_hash=identifier,
    )
