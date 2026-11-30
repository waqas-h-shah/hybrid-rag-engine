"""BM25+ over an in-memory corpus.

Score for a query term that occurs in the document (Lv and Zhai, BM25+):

    idf * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl)) + delta)

``idf`` is the non-negative Lucene form ``log(1 + (N - df + 0.5) / (df + 0.5))``.
Query terms are unique: repeating a word in the question does not multiply the score.
Documents that contain none of the query terms score 0 and are omitted.
"""

from __future__ import annotations

import math
from collections import Counter

from hybrid_rag.retrieval.tokenize import tokenize


class BM25Index:
    def __init__(
        self,
        doc_ids: list[str],
        texts: list[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 1.0,
    ) -> None:
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have the same length")
        self.doc_ids = list(doc_ids)
        self.k1 = k1
        self.b = b
        self.delta = delta
        self._docs: list[list[str]] = [tokenize(text) for text in texts]
        self._tf: list[Counter[str]] = [Counter(doc) for doc in self._docs]
        self._dl: list[int] = [len(doc) for doc in self._docs]
        self.n = len(self._docs)
        total_len = sum(self._dl)
        self.avgdl = (total_len / self.n) if self.n else 0.0
        df: Counter[str] = Counter()
        for doc in self._tf:
            df.update(doc.keys())
        self._idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def score(self, query: str, doc_index: int) -> float:
        if self.n == 0 or self.avgdl == 0:
            return 0.0
        return self._score_tokens(set(tokenize(query)), doc_index)

    def _score_tokens(self, terms: set[str], doc_index: int) -> float:
        if not terms or self.avgdl == 0:
            return 0.0
        tf = self._tf[doc_index]
        dl = self._dl[doc_index]
        total = 0.0
        norm = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
        for term in terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf.get(term, 0.0)
            saturated = (freq * (self.k1 + 1.0)) / (freq + norm)
            total += idf * (saturated + self.delta)
        return total

    def search(
        self,
        query: str,
        top_k: int,
        *,
        allow_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k < 1 or self.n == 0:
            return []
        terms = set(tokenize(query))
        if not terms:
            return []
        scored: list[tuple[str, float]] = []
        for index, doc_id in enumerate(self.doc_ids):
            if allow_ids is not None and doc_id not in allow_ids:
                continue
            value = self._score_tokens(terms, index)
            if value > 0:
                scored.append((doc_id, value))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
