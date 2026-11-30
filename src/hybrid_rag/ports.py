"""Extension points. New embedders, stores, rerankers, and generators implement these."""

from __future__ import annotations

from typing import Any, Protocol

from hybrid_rag.types import Chunk


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def replace_all(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None: ...

    def search(
        self,
        vector: list[float],
        top_k: int,
        *,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]: ...


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[Chunk],
        top_k: int,
    ) -> list[tuple[Chunk, float]]: ...


class Generator(Protocol):
    def generate(self, question: str, contexts: list[Chunk]) -> str: ...
