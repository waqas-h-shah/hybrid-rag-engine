"""Weighted reciprocal rank fusion.

    score(d) = sum_i weight_i / (k + rank_i(d))

Ranks are 1-based. A document missing from a list contributes nothing for that list.
Ties break on document id so the same inputs always produce the same order.
"""

from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    if k < 0:
        raise ValueError("k cannot be negative")
    if not rankings:
        return []
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if weight == 0:
            continue
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    ranked = list(scores.items())
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked
