"""Exact in-memory cosine store.

Vectors are stored L2-normalized, so cosine similarity is a dot product. A zero
vector compares as 0. Filtering happens before ranking and does not change scores.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hybrid_rag.errors import IngestError
from hybrid_rag.retrieval.filters import metadata_matches


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None
        self._payloads: list[dict[str, Any]] = []

    def replace_all(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise IngestError("ids, vectors, and payloads must have the same length")
        if len(set(ids)) != len(ids):
            raise IngestError("vector ids must be unique")
        if not ids:
            self._ids = []
            self._matrix = None
            self._payloads = []
            return
        matrix = np.asarray(vectors, dtype=np.float64)
        if matrix.ndim != 2:
            raise IngestError("vectors must be a 2-d matrix")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        self._ids = list(ids)
        self._matrix = safe
        self._payloads = [dict(payload) for payload in payloads]

    def search(
        self,
        vector: list[float],
        top_k: int,
        *,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k < 1 or self._matrix is None or not self._ids:
            return []
        query = np.asarray(vector, dtype=np.float64)
        if query.shape != (self._matrix.shape[1],):
            raise IngestError(
                f"query dim {query.shape[0]} does not match index dim {self._matrix.shape[1]}"
            )
        norm = float(np.linalg.norm(query))
        if norm == 0.0:
            return []
        query = query / norm
        scores = self._matrix @ query
        order = np.argsort(-scores, kind="mergesort")
        hits: list[tuple[str, float]] = []
        for position in order:
            index = int(position)
            payload = self._payloads[index]
            metadata = payload.get("metadata", payload)
            if not isinstance(metadata, dict):
                metadata = {}
            if not metadata_matches(metadata, filters):
                continue
            hits.append((self._ids[index], float(scores[index])))
            if len(hits) >= top_k:
                break
        return hits
