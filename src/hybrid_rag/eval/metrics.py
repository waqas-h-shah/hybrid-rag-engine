"""Ranking metrics over an ordered list of ids and a set of relevant ids.

Recall, MRR, and NDCG are passage-level: an id is relevant when the caller says
so. NDCG uses binary gains. The ideal list is the best ordering of the known
relevant set, truncated to k, not a reordering of whatever happened to be retrieved.
"""

from __future__ import annotations

import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    found = set(retrieved[:k]) & relevant
    return len(found) / len(relevant)


def mean_reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for index, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    gains = [1.0 if item in relevant else 0.0 for item in retrieved[:k]]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def phrase_recall(answer: str, phrases: list[str] | tuple[str, ...]) -> float:
    if not phrases:
        return 0.0
    folded = answer.casefold()
    hits = sum(1 for phrase in phrases if phrase.casefold() in folded)
    return hits / len(phrases)
