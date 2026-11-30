"""Grounded prompt. The model may only use numbered sources and must cite them."""

from __future__ import annotations

from hybrid_rag.types import Chunk

ABSTENTION = "I don't have enough information in the provided context to answer that."

_SYSTEM = f"""You answer questions using only the numbered sources.
Rules:
- Every factual claim must end with one or more citations like [1] or [2].
- Citation numbers must refer to the sources below. Do not invent a number.
- Do not use outside knowledge. If the sources do not contain the answer, reply exactly:
{ABSTENTION}
- Do not add a bibliography. The inline markers are the citations.
"""


def build_messages(
    question: str,
    contexts: list[Chunk],
    *,
    excerpt_chars: int = 2000,
) -> list[dict[str, str]]:
    blocks: list[str] = []
    for index, chunk in enumerate(contexts, start=1):
        excerpt = source_excerpt(chunk, excerpt_chars)
        source = chunk.metadata.get("source") or chunk.document_id
        title = chunk.metadata.get("title") or ""
        blocks.append(f"[{index}] source={source} title={title} chunk_id={chunk.id}\n{excerpt}")
    sources = "\n\n".join(blocks) if blocks else "(no sources)"
    user = f"Sources:\n{sources}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user},
    ]


def source_excerpt(chunk: Chunk, limit: int = 2000) -> str:
    text = chunk.retrieval_text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"
