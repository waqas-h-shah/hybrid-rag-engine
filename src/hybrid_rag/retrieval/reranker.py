"""Rerankers.

``LexicalOverlapReranker`` is the offline default. It scores query-term coverage,
Jaccard overlap, and a small prior from the fused rank, then squashes the mix
with a fixed logistic so scores sit in (0, 1) without fitting a model.

``CrossEncoderReranker`` and ``LLMReranker`` are optional adapters. They are not
used unless selected, and neither is imported as a hard dependency.
"""

from __future__ import annotations

import math
from typing import Any

from hybrid_rag.errors import ConfigurationError, ProviderError
from hybrid_rag.retrieval.tokenize import tokenize
from hybrid_rag.types import Chunk


def _logistic(raw: float) -> float:
    # Centered so a modest lexical match (~0.35) lands near 0.5.
    return 1.0 / (1.0 + math.exp(-8.0 * (raw - 0.35)))


class LexicalOverlapReranker:
    def rerank(
        self,
        query: str,
        candidates: list[Chunk],
        top_k: int,
    ) -> list[tuple[Chunk, float]]:
        if top_k < 1 or not candidates:
            return []
        query_terms = set(tokenize(query))
        scored: list[tuple[Chunk, float]] = []
        for rank, chunk in enumerate(candidates):
            doc_terms = set(tokenize(chunk.retrieval_text))
            if not query_terms or not doc_terms:
                coverage = 0.0
                jaccard = 0.0
            else:
                overlap = query_terms & doc_terms
                coverage = len(overlap) / len(query_terms)
                jaccard = len(overlap) / len(query_terms | doc_terms)
            prior = 1.0 / (rank + 1)
            raw = 0.70 * coverage + 0.20 * jaccard + 0.10 * prior
            scored.append((chunk, _logistic(raw)))
        scored.sort(key=lambda item: (-item[1], item[0].id))
        return scored[:top_k]


class IdentityReranker:
    """Keep fused order. The reported score is the reciprocal of rank, in (0, 1]."""

    def rerank(
        self,
        query: str,
        candidates: list[Chunk],
        top_k: int,
    ) -> list[tuple[Chunk, float]]:
        del query
        if top_k < 1:
            return []
        return [(chunk, 1.0 / (index + 1)) for index, chunk in enumerate(candidates[:top_k])]


class CrossEncoderReranker:
    """sentence-transformers cross-encoder. Order follows the raw model score."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ConfigurationError(
                    "sentence-transformers is not installed. "
                    "Install hybrid-rag-engine[cross-encoder] to use CrossEncoderReranker."
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[Chunk],
        top_k: int,
    ) -> list[tuple[Chunk, float]]:
        if top_k < 1 or not candidates:
            return []
        model = self._load()
        pairs = [(query, chunk.retrieval_text) for chunk in candidates]
        raw_scores = model.predict(pairs)
        order = sorted(
            range(len(candidates)),
            key=lambda index: (-float(raw_scores[index]), candidates[index].id),
        )
        ranked: list[tuple[Chunk, float]] = []
        for index in order[:top_k]:
            raw = float(raw_scores[index])
            calibrated = 1.0 / (1.0 + math.exp(-raw))
            ranked.append((candidates[index], calibrated))
        return ranked


class LLMReranker:
    """Ask a chat model for a JSON score per candidate.

    Expected content: ``{"scores": [0.1, 0.9, ...]}`` aligned with candidate order.
    A malformed reply falls back to lexical overlap so a provider glitch cannot
    drop an otherwise valid ranking.
    """

    def __init__(self, client: Any, *, model: str) -> None:
        self._client = client
        self._model = model
        self._fallback = LexicalOverlapReranker()

    def rerank(
        self,
        query: str,
        candidates: list[Chunk],
        top_k: int,
    ) -> list[tuple[Chunk, float]]:
        if top_k < 1 or not candidates:
            return []
        numbered = "\n\n".join(
            f"[{index}] {chunk.retrieval_text}" for index, chunk in enumerate(candidates)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Score how well each passage answers the question. "
                    'Reply with JSON only: {"scores": [<float>, ...]} '
                    "with one score in [0, 1] per passage, same order. Do not add passages."
                ),
            },
            {"role": "user", "content": f"Question: {query}\n\nPassages:\n{numbered}"},
        ]
        try:
            content = self._client.chat(self._model, messages, temperature=0.0)
            scores = _parse_scores(content, len(candidates))
        except (ProviderError, ValueError, TypeError):
            return self._fallback.rerank(query, candidates, top_k)
        ranked = list(zip(candidates, scores, strict=True))
        ranked.sort(key=lambda item: (-item[1], item[0].id))
        return ranked[:top_k]


def _parse_scores(content: str, expected: int) -> list[float]:
    import json

    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("reranker response did not contain a JSON object")
    payload = json.loads(content[start : end + 1])
    raw = payload.get("scores") if isinstance(payload, dict) else None
    if not isinstance(raw, list) or len(raw) != expected:
        raise ValueError("reranker scores do not match the candidate list")
    scores: list[float] = []
    for value in raw:
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("reranker score is not finite")
        scores.append(min(1.0, max(0.0, score)))
    return scores
