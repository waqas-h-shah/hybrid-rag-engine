"""Runtime settings. Environment variables use the ``HYBRID_RAG_`` prefix.

``OPENAI_API_KEY`` is also read so a standard OpenAI environment works without
renaming the variable.
"""

from __future__ import annotations

import os
from typing import Literal, Self

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _blank_to_none(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        return None
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    log_level: str = "INFO"
    embedding_provider: Literal["auto", "hash", "openai"] = "auto"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 384
    openai_send_dimensions: bool = True
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_timeout_seconds: float = 60.0
    chat_model: str = "gpt-4o-mini"
    chat_temperature: float = 0.0
    generator: Literal["auto", "template", "openai"] = "auto"
    vector_store: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "hybrid_rag"
    chunk_size: int = 800
    chunk_overlap: int = 100
    min_chunk_chars: int = 40
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_delta: float = 1.0
    rrf_k: int = 60
    rrf_sparse_weight: float = 1.0
    rrf_dense_weight: float = 1.0
    candidate_k: int = 20
    top_k: int = 5
    reranker: Literal["lexical", "cross_encoder", "llm"] = "lexical"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    corpus_dir: str = "data/sample_corpus"
    eval_questions_path: str = "data/eval_questions.json"
    index_path: str = ".hybrid_rag/index.json"
    ingest_root: str = "."
    preload_corpus: bool = False
    support_threshold: float = 0.34
    log_json: bool = True

    @field_validator("openai_api_key", "qdrant_api_key", mode="before")
    @classmethod
    def _empty_secret(cls, value: object) -> object:
        return _blank_to_none(value)

    @field_validator("log_level")
    @classmethod
    def _upper_level(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def _check_ranges(self) -> Self:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be positive")
        if self.rrf_k < 0:
            raise ValueError("rrf_k cannot be negative")
        if self.candidate_k < 1 or self.top_k < 1:
            raise ValueError("candidate_k and top_k must be positive")
        if not 0 < self.support_threshold <= 1:
            raise ValueError("support_threshold must be in (0, 1]")
        if not 0 <= self.chat_temperature <= 2:
            raise ValueError("chat_temperature must be between 0 and 2")
        if self.bm25_k1 <= 0:
            raise ValueError("bm25_k1 must be positive")
        if not 0 <= self.bm25_b <= 1:
            raise ValueError("bm25_b must be between 0 and 1")
        if self.bm25_delta < 0:
            raise ValueError("bm25_delta cannot be negative")
        return self

    def resolved_openai_api_key(self) -> str | None:
        for candidate in (self.openai_api_key, os.getenv("OPENAI_API_KEY")):
            if candidate and candidate.strip():
                return candidate.strip()
        return None

    def resolved_embedding_provider(self) -> str:
        if self.embedding_provider == "auto":
            return "openai" if self.resolved_openai_api_key() else "hash"
        return self.embedding_provider

    def resolved_generator(self) -> str:
        if self.generator == "auto":
            return "openai" if self.resolved_openai_api_key() else "template"
        return self.generator
