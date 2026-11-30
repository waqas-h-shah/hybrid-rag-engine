"""Retrieve with BM25 and dense search, fuse with weighted RRF, then rerank."""

from __future__ import annotations

import time
from typing import Any

from hybrid_rag.ports import Embedder, Reranker, VectorStore
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.filters import metadata_matches
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.types import Chunk, ScoredChunk


def retrieve(
    query: str,
    *,
    chunks: dict[str, Chunk],
    bm25: BM25Index,
    embedder: Embedder,
    store: VectorStore,
    reranker: Reranker,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    sparse_weight: float,
    dense_weight: float,
    filters: dict[str, Any] | None = None,
) -> tuple[list[ScoredChunk], dict[str, float]]:
    """Return ranked chunks and a latency map in milliseconds."""
    started = time.perf_counter()
    candidate_k = max(candidate_k, top_k)
    allowed = [
        chunk_id for chunk_id, chunk in chunks.items() if metadata_matches(chunk.metadata, filters)
    ]
    allow_set = set(allowed)
    if not allow_set:
        return [], _latency(started, sparse=0.0, dense=0.0, fusion=0.0, rerank=0.0)

    sparse_started = time.perf_counter()
    sparse_hits = bm25.search(query, candidate_k, allow_ids=allow_set)
    sparse_ms = _ms(sparse_started)

    dense_started = time.perf_counter()
    query_vector = embedder.embed_query(query)
    dense_hits = store.search(query_vector, candidate_k, filters=filters)
    dense_hits = [(chunk_id, score) for chunk_id, score in dense_hits if chunk_id in allow_set]
    dense_ms = _ms(dense_started)

    fusion_started = time.perf_counter()
    fused = reciprocal_rank_fusion(
        [[chunk_id for chunk_id, _ in sparse_hits], [chunk_id for chunk_id, _ in dense_hits]],
        k=rrf_k,
        weights=[sparse_weight, dense_weight],
    )
    fusion_ms = _ms(fusion_started)
    sparse_scores = dict(sparse_hits)
    dense_scores = dict(dense_hits)
    fusion_scores = dict(fused)

    shortlist = [chunks[chunk_id] for chunk_id, _ in fused[:candidate_k] if chunk_id in chunks]
    rerank_started = time.perf_counter()
    reranked = reranker.rerank(query, shortlist, top_k)
    rerank_ms = _ms(rerank_started)

    results: list[ScoredChunk] = []
    for chunk, rerank_score in reranked:
        results.append(
            ScoredChunk(
                chunk=chunk,
                score=rerank_score,
                sparse_score=sparse_scores.get(chunk.id),
                dense_score=dense_scores.get(chunk.id),
                fusion_score=fusion_scores.get(chunk.id),
                rerank_score=rerank_score,
            )
        )
    timings = _latency(
        started,
        sparse=sparse_ms,
        dense=dense_ms,
        fusion=fusion_ms,
        rerank=rerank_ms,
    )
    return results, timings


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _latency(
    started: float,
    *,
    sparse: float,
    dense: float,
    fusion: float,
    rerank: float,
) -> dict[str, float]:
    return {
        "sparse_ms": round(sparse, 3),
        "dense_ms": round(dense, 3),
        "fusion_ms": round(fusion, 3),
        "rerank_ms": round(rerank, 3),
        "retrieve_ms": round(_ms(started), 3),
    }
