import numpy as np
import pytest

from hybrid_rag.retrieval.embeddings import HashEmbedder
from hybrid_rag.retrieval.filters import metadata_matches
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.vector_store import InMemoryVectorStore


def test_hash_embedder_is_deterministic_and_unit_length() -> None:
    texts = [
        "aetherdb encrypts data at rest",
        "storage compaction runs overnight",
        "aetherdb encrypts backups",
    ]
    embedder = HashEmbedder(dim=64)
    vectors = embedder.embed_documents(texts)
    assert all(len(vector) == 64 for vector in vectors)
    for vector in vectors:
        assert np.linalg.norm(vector) == pytest.approx(1.0)

    other = HashEmbedder(dim=64)
    other.fit(texts)
    assert other.embed_query("encrypts data at rest") == pytest.approx(
        embedder.embed_query("encrypts data at rest")
    )
    assert embedder.embed_query("encrypts data at rest") == pytest.approx(
        embedder.embed_query("encrypts data at rest")
    )


def test_dense_search_ranks_the_overlapping_text_and_applies_filters() -> None:
    embedder = HashEmbedder(dim=64)
    texts = [
        "aetherdb encrypts data at rest with aes gcm",
        "storage compaction runs in the utc window",
    ]
    vectors = embedder.embed_documents(texts)
    store = InMemoryVectorStore()
    store.replace_all(
        ["sec", "ops"],
        vectors,
        [
            {"metadata": {"tags": ["security"], "source": "sec"}},
            {"metadata": {"tags": ["ops"], "source": "ops"}},
        ],
    )
    hits = store.search(embedder.embed_query("encrypts data at rest"), top_k=2)
    assert hits[0][0] == "sec"
    assert hits[0][1] > hits[1][1]

    filtered = store.search(
        embedder.embed_query("encrypts data at rest"),
        top_k=2,
        filters={"tags": ["ops"]},
    )
    assert [item[0] for item in filtered] == ["ops"]
    assert store.search(embedder.embed_query(""), top_k=2) == []


def test_metadata_filter_contains_all_tags() -> None:
    assert metadata_matches({"tags": ["security", "kms"]}, {"tags": ["kms"]})
    assert not metadata_matches({"tags": ["security"]}, {"tags": ["kms"]})
    assert metadata_matches({"source": "docs/security"}, {"source": "docs/security"})
    assert not metadata_matches({"source": "docs/security"}, {"source": "docs/other"})


def test_reciprocal_rank_fusion_rewards_agreement_and_honors_weights() -> None:
    fused = reciprocal_rank_fusion([["d1", "d3"], ["d2", "d3"]], k=60, weights=[1.0, 1.0])
    scores = dict(fused)
    assert fused[0][0] == "d3"
    assert scores["d3"] == pytest.approx(2.0 / 62.0)
    assert scores["d1"] == pytest.approx(1.0 / 61.0)
    assert scores["d3"] > scores["d1"] == pytest.approx(scores["d2"])

    sparse_only = reciprocal_rank_fusion(
        [["d1", "d2"], ["d2", "d1"]],
        k=60,
        weights=[1.0, 0.0],
    )
    assert [doc_id for doc_id, _ in sparse_only] == ["d1", "d2"]

    tied = reciprocal_rank_fusion([["b", "a"], ["a", "b"]], k=60)
    assert [doc_id for doc_id, _ in tied] == ["a", "b"]
