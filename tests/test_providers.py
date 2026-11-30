import json

import httpx
import pytest

from hybrid_rag.errors import ConfigurationError, ProviderError
from hybrid_rag.factory import build_embedder, build_generator
from hybrid_rag.generation.openai_client import OpenAICompatibleClient
from hybrid_rag.retrieval.embeddings import OpenAIEmbedder
from hybrid_rag.retrieval.qdrant_store import QdrantVectorStore, chunk_point_id
from tests.conftest import make_settings


def test_auto_provider_uses_hash_without_a_key_and_openai_with_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder, name = build_embedder(make_settings(embedding_provider="auto"))
    assert name == "hash"
    assert embedder.dim == 64

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings = make_settings(embedding_provider="auto", generator="auto", embedding_dim=32)
    selected, provider = build_embedder(settings)
    assert provider == "openai"
    assert isinstance(selected, OpenAIEmbedder)
    from hybrid_rag.generation.generator import OpenAIGenerator

    assert isinstance(build_generator(settings), OpenAIGenerator)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        build_embedder(make_settings(embedding_provider="openai"))


def test_openai_client_sorts_embeddings_and_reads_chat() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if request.url.path.endswith("/embeddings"):
            assert body["dimensions"] == 2
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Keys are rotated every 90 days [1]."}}]},
        )

    client = OpenAICompatibleClient(
        api_key="sk-test",
        base_url="https://example.invalid/v1",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    vectors = client.embeddings("text-embedding-3-small", ["a", "b"], dimensions=2)
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert "90 days" in client.chat("gpt-4o-mini", [{"role": "user", "content": "hi"}])


def test_openai_client_surfaces_http_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(400, text="bad request")

    client = OpenAICompatibleClient(
        api_key="sk-test",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProviderError):
        client.chat("gpt-4o-mini", [{"role": "user", "content": "hi"}])


def test_qdrant_adapter_requires_the_client_and_point_ids_are_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert chunk_point_id("abc") == chunk_point_id("abc")
    assert chunk_point_id("abc") != chunk_point_id("abd")

    import builtins

    real_import = builtins.__import__

    def guarded(name: str, *args: object, **kwargs: object) -> object:
        if name == "qdrant_client" or name.startswith("qdrant_client."):
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ConfigurationError):
        QdrantVectorStore(url="http://127.0.0.1:6333", collection="hybrid", dim=4)


def test_settings_reject_bad_chunk_overlap() -> None:
    with pytest.raises(ValueError):
        make_settings(chunk_overlap=800, chunk_size=800)
