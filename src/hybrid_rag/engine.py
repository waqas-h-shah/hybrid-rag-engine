"""Orchestrates ingest, hybrid retrieval, grounded generation, and citation checks."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from hybrid_rag.config import Settings
from hybrid_rag.errors import IngestError, QueryError
from hybrid_rag.factory import build_embedder, build_generator, build_reranker, build_vector_store
from hybrid_rag.generation.citations import build_citations, verify
from hybrid_rag.generation.prompts import ABSTENTION
from hybrid_rag.index_store import dump_index, load_index
from hybrid_rag.ingestion.chunker import ChunkConfig
from hybrid_rag.ingestion.pipeline import chunk_documents, load_documents
from hybrid_rag.log_config import get_logger
from hybrid_rag.ports import Embedder, Generator, Reranker, VectorStore
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.embeddings import HashEmbedder
from hybrid_rag.retrieval.hybrid import retrieve
from hybrid_rag.retrieval.reranker import IdentityReranker
from hybrid_rag.types import Chunk, Document, IngestResult, LatencyBreakdown, QueryResult

logger = get_logger("engine")


class HybridRAGEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
        generator: Generator | None = None,
        embedding_name: str | None = None,
        store_name: str | None = None,
    ) -> None:
        self.settings = settings or Settings()
        if embedder is None:
            embedder, inferred_name = build_embedder(self.settings)
            embedding_name = embedding_name or inferred_name
        self.embedder = embedder
        self.embedding_provider = embedding_name or self.settings.resolved_embedding_provider()
        if store is None:
            store, inferred_store = build_vector_store(self.settings, embedder.dim)
            store_name = store_name or inferred_store
        self.store = store
        self.vector_store = store_name or self.settings.vector_store
        self.reranker = reranker or build_reranker(self.settings)
        self.generator = generator or build_generator(self.settings)
        self._lock = threading.Lock()
        self._chunks: dict[str, Chunk] = {}
        self._by_hash: dict[str, Chunk] = {}
        self._doc_chunks: dict[str, list[str]] = {}
        self._bm25 = BM25Index([], [])
        self._vectors: list[list[float]] = []
        self._identity = IdentityReranker()

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def document_count(self) -> int:
        return len(self._doc_chunks)

    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks.values())

    def ingest_directory(self, directory: str | Path) -> IngestResult:
        return self.ingest_paths([Path(directory)])

    def ingest_paths(self, paths: list[Path]) -> IngestResult:
        documents = load_documents(paths)
        return self.ingest_documents(documents)

    def ingest_documents(self, documents: list[Document]) -> IngestResult:
        if not documents:
            raise IngestError("no documents to ingest")
        seen_ids: set[str] = set()
        for document in documents:
            if document.id in seen_ids:
                raise IngestError(f"duplicate document id in batch: {document.id}")
            seen_ids.add(document.id)
            if not document.text.strip():
                raise IngestError(f"document {document.id} is empty")

        config = ChunkConfig(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            min_chunk_chars=self.settings.min_chunk_chars,
        )
        batch = chunk_documents(documents, config)
        with self._lock:
            for document in documents:
                self._drop_document(document.id)
            written: list[Chunk] = []
            duplicates = batch.duplicates_skipped
            for chunk in batch.chunks:
                owner = self._by_hash.get(chunk.content_hash)
                if owner is not None and owner.document_id != chunk.document_id:
                    duplicates += 1
                    continue
                written.append(chunk)
            for chunk in written:
                self._chunks[chunk.id] = chunk
                self._by_hash[chunk.content_hash] = chunk
                self._doc_chunks.setdefault(chunk.document_id, []).append(chunk.id)
            self._rebuild_indexes()
            result = IngestResult(
                documents=len(documents),
                chunks_written=len(written),
                duplicates_skipped=duplicates,
                chunk_ids=tuple(chunk.id for chunk in written),
                index_size=len(self._chunks),
            )
        logger.info(
            "ingest complete",
            extra={
                "event": {
                    "documents": result.documents,
                    "chunks_written": result.chunks_written,
                    "duplicates_skipped": result.duplicates_skipped,
                    "index_size": result.index_size,
                }
            },
        )
        return result

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        filters: dict[str, Any] | None = None,
        rerank: bool = True,
    ) -> QueryResult:
        cleaned = question.strip()
        if not cleaned:
            raise QueryError("question is empty")
        top_k = top_k or self.settings.top_k
        candidate_k = candidate_k or self.settings.candidate_k
        total_started = time.perf_counter()
        with self._lock:
            reranker = self.reranker if rerank else self._identity
            retrieved, timings = retrieve(
                cleaned,
                chunks=self._chunks,
                bm25=self._bm25,
                embedder=self.embedder,
                store=self.store,
                reranker=reranker,
                top_k=top_k,
                candidate_k=candidate_k,
                rrf_k=self.settings.rrf_k,
                sparse_weight=self.settings.rrf_sparse_weight,
                dense_weight=self.settings.rrf_dense_weight,
                filters=filters,
            )
        contexts = [item.chunk for item in retrieved]
        generate_started = time.perf_counter()
        if not contexts:
            answer = ABSTENTION
        else:
            answer = self.generator.generate(cleaned, contexts).strip() or ABSTENTION
        generate_ms = (time.perf_counter() - generate_started) * 1000.0

        verify_started = time.perf_counter()
        grounding = verify(
            answer,
            contexts,
            support_threshold=self.settings.support_threshold,
        )
        citations = build_citations(answer, retrieved)
        verify_ms = (time.perf_counter() - verify_started) * 1000.0
        latency = LatencyBreakdown(
            sparse_ms=timings["sparse_ms"],
            dense_ms=timings["dense_ms"],
            fusion_ms=timings["fusion_ms"],
            rerank_ms=timings["rerank_ms"],
            generate_ms=round(generate_ms, 3),
            verify_ms=round(verify_ms, 3),
            total_ms=round((time.perf_counter() - total_started) * 1000.0, 3),
        )
        logger.info(
            "query complete",
            extra={
                "event": {
                    "question_chars": len(cleaned),
                    "chunks": len(retrieved),
                    "abstained": grounding.abstained,
                    "citation_precision": grounding.citation_precision,
                    "faithfulness": grounding.faithfulness,
                    "total_ms": latency.total_ms,
                }
            },
        )
        return QueryResult(
            question=cleaned,
            answer=answer,
            citations=citations,
            chunks=tuple(retrieved),
            grounding=grounding,
            latency=latency,
        )

    def _drop_document(self, document_id: str) -> None:
        for chunk_id in self._doc_chunks.pop(document_id, []):
            chunk = self._chunks.pop(chunk_id, None)
            if chunk is None:
                continue
            owner = self._by_hash.get(chunk.content_hash)
            if owner is not None and owner.id == chunk.id:
                del self._by_hash[chunk.content_hash]

    def _rebuild_indexes(self) -> None:
        chunks = list(self._chunks.values())
        texts = [chunk.retrieval_text for chunk in chunks]
        vectors = self.embedder.embed_documents(texts) if texts else []
        self._install(chunks, vectors)

    def _install(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        ids = [chunk.id for chunk in chunks]
        texts = [chunk.retrieval_text for chunk in chunks]
        self._bm25 = BM25Index(
            ids,
            texts,
            k1=self.settings.bm25_k1,
            b=self.settings.bm25_b,
            delta=self.settings.bm25_delta,
        )
        if isinstance(self.embedder, HashEmbedder):
            self.embedder.fit(texts)
        payloads: list[dict[str, Any]] = []
        for chunk in chunks:
            payloads.append(
                {
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "metadata": dict(chunk.metadata),
                }
            )
        self.store.replace_all(ids, vectors, payloads)
        self._vectors = vectors

    def save(self, path: str | Path) -> None:
        with self._lock:
            chunks = list(self._chunks.values())
            dump_index(
                Path(path),
                chunks=chunks,
                vectors=list(self._vectors),
                embedding_provider=self.embedding_provider,
                dim=self.embedder.dim,
            )

    def load(self, path: str | Path) -> IngestResult:
        chunks, vectors, provider, dim = load_index(Path(path))
        if provider != self.embedding_provider or dim != self.embedder.dim:
            raise IngestError(
                "saved index was built with "
                f"{provider} dim={dim}, but this process is "
                f"{self.embedding_provider} dim={self.embedder.dim}. Re-ingest the corpus."
            )
        with self._lock:
            self._chunks = {}
            self._by_hash = {}
            self._doc_chunks = {}
            for chunk in chunks:
                self._chunks[chunk.id] = chunk
                self._by_hash[chunk.content_hash] = chunk
                self._doc_chunks.setdefault(chunk.document_id, []).append(chunk.id)
            self._install(chunks, vectors)
            return IngestResult(
                documents=len(self._doc_chunks),
                chunks_written=len(chunks),
                duplicates_skipped=0,
                chunk_ids=tuple(chunk.id for chunk in chunks),
                index_size=len(chunks),
            )
