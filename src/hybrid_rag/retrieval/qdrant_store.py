"""Optional Qdrant adapter behind the same ``replace_all`` / ``search`` surface.

The client is imported lazily so CI does not need ``qdrant-client``. Point ids are
UUIDv5 of the chunk id because Qdrant rejects arbitrary strings. The chunk id is
stored in the payload and is what search returns.
"""

from __future__ import annotations

import uuid
from typing import Any

from hybrid_rag.errors import ConfigurationError, IngestError, ProviderError
from hybrid_rag.retrieval.filters import metadata_matches

_NAMESPACE = uuid.UUID("6f1b9a4e-2c7d-5b1a-9e4f-0a6d8c2b7e15")


def chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"hybrid-rag:{chunk_id}"))


def build_qdrant_filter(filters: dict[str, Any] | None) -> Any:
    """Build a Qdrant ``Filter`` with the same AND / contains-all semantics as memory."""
    if not filters:
        return None
    try:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
    except ImportError as exc:
        raise ConfigurationError(
            "qdrant-client is not installed. Install hybrid-rag-engine[qdrant]."
        ) from exc

    must: list[Any] = []
    for key, expected in filters.items():
        field = f"metadata.{key}"
        if isinstance(expected, list):
            if not expected:
                continue
            # MatchAny is OR. Contains-all is a must-clause per value, which matches
            # arrays that include each value.
            if any(isinstance(item, (dict, list)) for item in expected):
                raise IngestError(f"filter {key!r} contains a nested value Qdrant cannot match")
            for item in expected:
                must.append(FieldCondition(key=field, match=MatchValue(value=item)))
            continue
        if isinstance(expected, (dict, list)):
            raise IngestError(f"filter {key!r} is not a scalar or list of scalars")
        if isinstance(expected, (str, int, float, bool)):
            must.append(FieldCondition(key=field, match=MatchValue(value=expected)))
            continue
        raise IngestError(f"filter {key!r} has an unsupported type")
    if not must:
        return None
    return Filter(must=must)


class QdrantVectorStore:
    def __init__(
        self,
        *,
        url: str,
        collection: str,
        dim: int,
        api_key: str | None = None,
        client: object | None = None,
    ) -> None:
        if dim <= 0:
            raise ConfigurationError("qdrant vector size must be positive")
        self._url = url
        self._collection = collection
        self._dim = dim
        self._api_key = api_key
        self._client: Any = client if client is not None else self._connect()
        self._ensure_collection()

    def _connect(self) -> Any:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ConfigurationError(
                "qdrant-client is not installed. Install hybrid-rag-engine[qdrant]."
            ) from exc
        return QdrantClient(url=self._url, api_key=self._api_key)

    def _ensure_collection(self) -> None:
        try:
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise ConfigurationError(
                "qdrant-client is not installed. Install hybrid-rag-engine[qdrant]."
            ) from exc
        exists = False
        collection_exists = getattr(self._client, "collection_exists", None)
        if callable(collection_exists):
            exists = bool(collection_exists(self._collection))
        if not exists:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )

    def replace_all(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise IngestError("ids, vectors, and payloads must have the same length")
        try:
            from qdrant_client.models import Distance, PointStruct, VectorParams
        except ImportError as exc:
            raise ConfigurationError(
                "qdrant-client is not installed. Install hybrid-rag-engine[qdrant]."
            ) from exc

        # Recreate so removed chunks do not linger. Acceptable while the corpus
        # fits a single upsert; a diff would matter only for very large indexes.
        self._client.recreate_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
        )
        if not ids:
            return
        points = []
        for chunk_id, vector, payload in zip(ids, vectors, payloads, strict=True):
            if len(vector) != self._dim:
                raise IngestError(
                    f"vector for {chunk_id} has dim {len(vector)}; collection is {self._dim}"
                )
            body = dict(payload)
            body["chunk_id"] = chunk_id
            points.append(PointStruct(id=chunk_point_id(chunk_id), vector=vector, payload=body))
        self._client.upsert(collection_name=self._collection, points=points)

    def search(
        self,
        vector: list[float],
        top_k: int,
        *,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k < 1:
            return []
        if len(vector) != self._dim:
            raise IngestError(f"query dim {len(vector)} does not match index dim {self._dim}")
        qfilter = build_qdrant_filter(filters)
        points = self._query(vector, top_k, qfilter)
        hits: list[tuple[str, float]] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            chunk_id = payload.get("chunk_id")
            if not isinstance(chunk_id, str):
                continue
            metadata = payload.get("metadata", {})
            if isinstance(metadata, dict) and not metadata_matches(metadata, filters):
                # Server-side filter is primary; this keeps parity if a payload shape drifts.
                continue
            score = getattr(point, "score", 0.0)
            hits.append((chunk_id, float(score)))
        return hits

    def _query(self, vector: list[float], top_k: int, qfilter: Any) -> list[Any]:
        if hasattr(self._client, "query_points"):
            response = self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=top_k,
                query_filter=qfilter,
                with_payload=True,
            )
            points = getattr(response, "points", response)
            return list(points)
        if hasattr(self._client, "search"):
            return list(
                self._client.search(
                    collection_name=self._collection,
                    query_vector=vector,
                    limit=top_k,
                    query_filter=qfilter,
                )
            )
        raise ProviderError("qdrant client has neither query_points nor search")
