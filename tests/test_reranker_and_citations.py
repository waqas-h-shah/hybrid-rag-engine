import pytest

from hybrid_rag.errors import ConfigurationError, ProviderError
from hybrid_rag.generation.citations import verify
from hybrid_rag.generation.generator import TemplateGenerator
from hybrid_rag.generation.prompts import ABSTENTION, build_messages
from hybrid_rag.retrieval.reranker import (
    CrossEncoderReranker,
    LexicalOverlapReranker,
    LLMReranker,
)
from tests.conftest import make_chunk


def test_lexical_reranker_promotes_the_overlapping_chunk() -> None:
    chunks = [
        make_chunk("The cafeteria serves soup on Tuesdays.", chunk_id="cafe", doc_id="cafe"),
        make_chunk(
            "AetherDB encrypts data at rest with AES-256-GCM.",
            chunk_id="sec",
            doc_id="sec",
        ),
    ]
    ranked = LexicalOverlapReranker().rerank(
        "How does AetherDB encrypt data at rest?",
        chunks,
        top_k=2,
    )
    assert ranked[0][0].id == "sec"
    assert ranked[0][1] > ranked[1][1]
    assert 0.0 < ranked[0][1] < 1.0


def test_llm_reranker_uses_scores_and_falls_back_when_they_are_invalid() -> None:
    chunks = [
        make_chunk("first passage about widgets", chunk_id="a"),
        make_chunk("second passage about widgets", chunk_id="b"),
    ]

    class GoodClient:
        def chat(self, model: str, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
            del model, messages, temperature
            return '{"scores": [0.1, 0.9]}'

    class BadClient:
        def chat(self, model: str, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
            del model, messages, temperature
            raise ProviderError("boom")

    promoted = LLMReranker(GoodClient(), model="fake").rerank("widgets", chunks, top_k=2)
    assert [chunk.id for chunk, _ in promoted] == ["b", "a"]

    fallback = LLMReranker(BadClient(), model="fake").rerank("widgets", chunks, top_k=1)
    assert fallback[0][0].id == "a"


def test_cross_encoder_reports_a_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def guarded(name: str, *args: object, **kwargs: object) -> object:
        if name == "sentence_transformers" or name.startswith("sentence_transformers."):
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    chunk = make_chunk("A passage.", chunk_id="p")
    with pytest.raises(ConfigurationError):
        CrossEncoderReranker().rerank("query", [chunk], top_k=1)


def test_template_generator_cites_the_supporting_sentence() -> None:
    chunk = make_chunk(
        "Audit logs are retained for 400 days and are immutable after ingestion.",
        chunk_id="audit",
        doc_id="security",
    )
    answer = TemplateGenerator().generate("How long are audit logs retained?", [chunk])
    assert "[1]" in answer
    assert "400 days" in answer
    report = verify(answer, [chunk])
    assert report.citation_precision == 1.0
    assert report.faithfulness == 1.0
    assert report.abstained is False
    assert report.invalid_citations == ()


def test_citation_verifier_rejects_unknown_and_unsupported_markers() -> None:
    chunk = make_chunk(
        "Audit logs are retained for 400 days and are immutable after ingestion.",
        chunk_id="audit",
    )
    invalid = verify("The moon is made of cheese according to the archive [9].", [chunk])
    assert 9 in invalid.invalid_citations
    assert invalid.citation_precision == 0.0

    unsupported = verify("The moon is made of green cheese and orbits quietly [1].", [chunk])
    assert unsupported.citation_precision == 0.0
    assert unsupported.faithfulness == 0.0
    assert unsupported.unsupported_sentences

    abstained = verify(ABSTENTION, [chunk])
    assert abstained.abstained is True
    assert abstained.faithfulness == 1.0


def test_prompt_requires_grounding_and_numbers_sources() -> None:
    chunk = make_chunk("Keys are rotated every 90 days.", chunk_id="k", doc_id="sec")
    messages = build_messages("How often are keys rotated?", [chunk])
    assert messages[0]["role"] == "system"
    assert ABSTENTION in messages[0]["content"]
    assert "[1]" in messages[1]["content"]
    assert "chunk_id=k" in messages[1]["content"]
    assert "90 days" in messages[1]["content"]
