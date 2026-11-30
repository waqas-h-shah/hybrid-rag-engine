"""Construct the providers selected by settings."""

from __future__ import annotations

from hybrid_rag.config import Settings
from hybrid_rag.errors import ConfigurationError
from hybrid_rag.generation.generator import OpenAIGenerator, TemplateGenerator
from hybrid_rag.generation.openai_client import OpenAICompatibleClient
from hybrid_rag.ports import Embedder, Generator, Reranker, VectorStore
from hybrid_rag.retrieval.embeddings import HashEmbedder, OpenAIEmbedder
from hybrid_rag.retrieval.qdrant_store import QdrantVectorStore
from hybrid_rag.retrieval.reranker import CrossEncoderReranker, LexicalOverlapReranker, LLMReranker
from hybrid_rag.retrieval.vector_store import InMemoryVectorStore


def build_embedder(settings: Settings) -> tuple[Embedder, str]:
    provider = settings.resolved_embedding_provider()
    if provider == "hash":
        return HashEmbedder(dim=settings.embedding_dim), "hash"
    if provider == "openai":
        api_key = settings.resolved_openai_api_key()
        if not api_key:
            raise ConfigurationError(
                "embedding provider is openai but no API key is set. "
                "Set OPENAI_API_KEY or HYBRID_RAG_OPENAI_API_KEY, or use the hash provider."
            )
        embedder = OpenAIEmbedder(
            api_key=api_key,
            model=settings.embedding_model,
            base_url=settings.openai_base_url,
            dim=settings.embedding_dim,
            timeout=settings.openai_timeout_seconds,
            send_dimensions=settings.openai_send_dimensions,
        )
        return embedder, "openai"
    raise ConfigurationError(f"unknown embedding provider {provider!r}")


def build_vector_store(settings: Settings, dim: int) -> tuple[VectorStore, str]:
    if settings.vector_store == "memory":
        return InMemoryVectorStore(), "memory"
    if settings.vector_store == "qdrant":
        store = QdrantVectorStore(
            url=settings.qdrant_url,
            collection=settings.qdrant_collection,
            dim=dim,
            api_key=settings.qdrant_api_key,
        )
        return store, "qdrant"
    raise ConfigurationError(f"unknown vector store {settings.vector_store!r}")


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker == "lexical":
        return LexicalOverlapReranker()
    if settings.reranker == "cross_encoder":
        return CrossEncoderReranker(settings.cross_encoder_model)
    if settings.reranker == "llm":
        client = _require_client(settings, purpose="the LLM reranker")
        return LLMReranker(client, model=settings.chat_model)
    raise ConfigurationError(f"unknown reranker {settings.reranker!r}")


def build_generator(settings: Settings) -> Generator:
    kind = settings.resolved_generator()
    if kind == "template":
        return TemplateGenerator()
    if kind == "openai":
        client = _require_client(settings, purpose="OpenAI generation")
        return OpenAIGenerator(
            client,
            model=settings.chat_model,
            temperature=settings.chat_temperature,
        )
    raise ConfigurationError(f"unknown generator {kind!r}")


def _require_client(settings: Settings, *, purpose: str) -> OpenAICompatibleClient:
    api_key = settings.resolved_openai_api_key()
    if not api_key:
        raise ConfigurationError(f"{purpose} requires OPENAI_API_KEY or HYBRID_RAG_OPENAI_API_KEY")
    return OpenAICompatibleClient(
        api_key=api_key,
        base_url=settings.openai_base_url,
        timeout=settings.openai_timeout_seconds,
    )
