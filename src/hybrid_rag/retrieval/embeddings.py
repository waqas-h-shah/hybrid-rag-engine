"""Embedding providers.

``HashEmbedder`` is a deterministic signed feature-hash of sublinear TF-IDF. It
lets tests, CI, and air-gapped demos run without a model download. It does not
match synonyms; swap in ``OpenAIEmbedder`` when ``OPENAI_API_KEY`` is set.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np

from hybrid_rag.errors import ConfigurationError, ProviderError
from hybrid_rag.retrieval.tokenize import tokenize


def _l2_normalize(vector: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return [0.0] * int(vector.shape[0])
    unit = vector / norm
    return [float(value) for value in unit]


class HashEmbedder:
    """Project tokens into a fixed vector with the hashing trick and corpus IDF."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ConfigurationError("embedding dim must be positive")
        self.dim = dim
        self._n_docs = 0
        self._df: Counter[str] = Counter()

    def fit(self, texts: list[str]) -> None:
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        self._df = df
        self._n_docs = len(texts)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.fit(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _idf(self, token: str) -> float:
        if self._n_docs == 0:
            return 1.0
        df = self._df.get(token, 1)
        return math.log((self._n_docs + 1.0) / (df + 1.0)) + 1.0

    def _bucket(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        hashed = int.from_bytes(digest, "little")
        index = hashed % self.dim
        sign = 1.0 if ((hashed // self.dim) % 2) == 0 else -1.0
        return index, sign

    def _vector(self, text: str) -> list[float]:
        counts = Counter(tokenize(text))
        vector = np.zeros(self.dim, dtype=np.float64)
        for token, freq in counts.items():
            weight = (1.0 + math.log(freq)) * self._idf(token)
            index, sign = self._bucket(token)
            vector[index] += sign * weight
        return _l2_normalize(vector)


class OpenAIEmbedder:
    """OpenAI-compatible ``/embeddings`` client. Vectors are requested at ``dim``."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        dim: int = 1536,
        timeout: float = 60.0,
        send_dimensions: bool = True,
        client: object | None = None,
    ) -> None:
        if not api_key:
            raise ConfigurationError("OpenAI embeddings require an API key")
        self.dim = dim
        self.model = model
        self._send_dimensions = send_dimensions
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embed([text if text.strip() else " " for text in batch]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text if text.strip() else " "])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        from hybrid_rag.generation.openai_client import OpenAICompatibleClient

        client = self._client
        if client is None:
            client = OpenAICompatibleClient(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
            )
            self._client = client
        embed = getattr(client, "embeddings", None)
        if not callable(embed):
            raise ProviderError("embedding client does not implement embeddings()")
        raw_vectors = embed(
            self.model,
            texts,
            dimensions=self.dim if self._send_dimensions else None,
        )
        if not isinstance(raw_vectors, list) or len(raw_vectors) != len(texts):
            raise ProviderError("embedding provider returned a different number of vectors")
        vectors: list[list[float]] = []
        for vector in raw_vectors:
            width = len(vector) if isinstance(vector, list) else None
            if width != self.dim:
                raise ProviderError(f"embedding dim {width} does not match expected {self.dim}")
            vectors.append([float(value) for value in vector])
        return vectors
