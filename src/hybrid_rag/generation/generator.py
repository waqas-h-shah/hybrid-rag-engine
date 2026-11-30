"""Answer generators.

``TemplateGenerator`` is extractive: it copies the sentences that cover the
question and cites the chunk they came from. It cannot invent a fact that is
not in the retrieved text, which makes offline evals reproducible.

``OpenAIGenerator`` uses the grounded prompt. Its output still goes through the
citation verifier.
"""

from __future__ import annotations

import re
from typing import Any

from hybrid_rag.errors import ProviderError
from hybrid_rag.generation.citations import split_sentences
from hybrid_rag.generation.prompts import ABSTENTION, build_messages
from hybrid_rag.retrieval.tokenize import tokenize
from hybrid_rag.types import Chunk

_MIN_SENTENCE_OVERLAP = 0.34
_MAX_SENTENCES = 3


class TemplateGenerator:
    def generate(self, question: str, contexts: list[Chunk]) -> str:
        if not contexts:
            return ABSTENTION
        query_terms = set(tokenize(question))
        if not query_terms:
            return ABSTENTION

        selected: list[tuple[float, int, str]] = []
        covered: set[str] = set()
        for index, chunk in enumerate(contexts, start=1):
            best: tuple[float, str] | None = None
            for sentence in split_sentences(chunk.text):
                cleaned = re.sub(r"\s+", " ", sentence).strip()
                terms = set(tokenize(cleaned))
                if not terms:
                    continue
                overlap_terms = query_terms & terms
                if not overlap_terms:
                    continue
                coverage = len(overlap_terms) / len(query_terms)
                novel = len(overlap_terms - covered)
                score = coverage + 0.15 * novel
                if coverage >= _MIN_SENTENCE_OVERLAP and (best is None or score > best[0]):
                    best = (score, cleaned)
            if best is None:
                continue
            selected.append((best[0], index, best[1]))
            covered |= query_terms & set(tokenize(best[1]))
            if len(selected) >= _MAX_SENTENCES:
                break

        if not selected:
            return ABSTENTION
        selected.sort(key=lambda item: (-item[0], item[1]))
        return " ".join(f"{sentence} [{index}]" for _, index, sentence in selected[:_MAX_SENTENCES])


class OpenAIGenerator:
    def __init__(self, client: Any, *, model: str, temperature: float = 0.0) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        if not contexts:
            return ABSTENTION
        messages = build_messages(question, contexts)
        content = self._client.chat(self._model, messages, temperature=self._temperature)
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("generator returned an empty answer")
        return content.strip()
