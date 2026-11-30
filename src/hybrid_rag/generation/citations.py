"""Check that every ``[n]`` resolves to a retrieved chunk and that the claim overlaps it.

Citation precision is the fraction of markers whose index is in range and whose
sentence shares at least ``support_threshold`` of its content tokens with that
chunk. Faithfulness is the fraction of substantive sentences that are supported
by at least one valid citation. The fixed abstention string is treated as fully
grounded because it makes no claim.
"""

from __future__ import annotations

import re

from hybrid_rag.generation.prompts import ABSTENTION
from hybrid_rag.retrieval.tokenize import tokenize
from hybrid_rag.types import Chunk, Citation, GroundingReport, ScoredChunk

_CITE = re.compile(r"\[(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_MIN_CLAIM_TOKENS = 4


def split_sentences(text: str) -> list[str]:
    pieces: list[str] = []
    for block in re.split(r"\n+", text.strip()):
        block = block.strip()
        if not block:
            continue
        parts = [part.strip() for part in _SENTENCE.split(block) if part.strip()]
        pieces.extend(parts or [block])
    return pieces


def cited_indices(answer: str) -> list[int]:
    seen: list[int] = []
    for raw in _CITE.findall(answer):
        number = int(raw)
        if number not in seen:
            seen.append(number)
    return seen


def verify(
    answer: str,
    contexts: list[Chunk],
    *,
    support_threshold: float = 0.34,
) -> GroundingReport:
    stripped = answer.strip()
    if not stripped or stripped == ABSTENTION:
        return GroundingReport(
            citation_precision=1.0,
            faithfulness=1.0,
            cited_indices=(),
            invalid_citations=(),
            unsupported_sentences=(),
            abstained=True,
        )

    sentences = split_sentences(stripped)
    invalid: list[int] = []
    used: list[int] = []
    unsupported: list[str] = []
    supported_citations = 0
    total_citations = 0
    claim_count = 0

    for sentence in sentences:
        numbers = [int(raw) for raw in _CITE.findall(sentence)]
        bare = _CITE.sub(" ", sentence).strip()
        tokens = set(tokenize(bare))
        substantive = len(tokens) >= _MIN_CLAIM_TOKENS
        if substantive:
            claim_count += 1
        sentence_supported = False
        if not numbers and substantive:
            unsupported.append(bare)
            continue
        for number in numbers:
            if number not in used:
                used.append(number)
            total_citations += 1
            if number < 1 or number > len(contexts):
                invalid.append(number)
                continue
            chunk_tokens = set(tokenize(contexts[number - 1].retrieval_text))
            overlap = (len(tokens & chunk_tokens) / len(tokens)) if tokens else 0.0
            if overlap >= support_threshold:
                supported_citations += 1
                sentence_supported = True
        if substantive and numbers and not sentence_supported:
            unsupported.append(bare)

    if total_citations == 0:
        precision = 0.0 if claim_count else 1.0
    else:
        precision = supported_citations / total_citations
    faithfulness = 1.0 if claim_count == 0 else (claim_count - len(unsupported)) / claim_count

    return GroundingReport(
        citation_precision=_clamp(precision),
        faithfulness=_clamp(faithfulness),
        cited_indices=tuple(used),
        invalid_citations=tuple(invalid),
        unsupported_sentences=tuple(unsupported),
        abstained=False,
    )


def build_citations(answer: str, scored: list[ScoredChunk]) -> tuple[Citation, ...]:
    contexts = [item.chunk for item in scored]
    citations: list[Citation] = []
    for index in cited_indices(answer):
        if index < 1 or index > len(contexts):
            continue
        item = scored[index - 1]
        chunk = item.chunk
        source = chunk.metadata.get("source")
        title = chunk.metadata.get("title")
        citations.append(
            Citation(
                index=index,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                source=str(source) if source is not None else None,
                title=str(title) if title is not None else None,
                heading_path=chunk.heading_path,
                score=item.score,
                text=chunk.text,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )
        )
    return tuple(citations)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
