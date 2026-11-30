import math

from hybrid_rag.retrieval.bm25 import BM25Index


def test_bm25_plus_matches_the_published_formula() -> None:
    index = BM25Index(
        ["d1", "d2"],
        ["alpha alpha beta", "beta gamma"],
        k1=1.5,
        b=0.75,
        delta=1.0,
    )
    n_docs = 2
    df = 1
    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    tf = 2
    dl = 3
    avgdl = 2.5
    k1, b, delta = 1.5, 0.75, 1.0
    norm = k1 * (1.0 - b + b * dl / avgdl)
    saturated = (tf * (k1 + 1.0)) / (tf + norm)
    expected = idf * (saturated + delta)
    assert index.score("alpha", 0) == pytest_approx(expected)
    assert index.score("alpha", 1) == 0.0


def test_length_normalization_and_rare_terms() -> None:
    short = "alpha"
    long = "alpha " + " ".join(f"filler{i}" for i in range(40))
    index = BM25Index(["short", "long"], [short, long], k1=1.5, b=0.75, delta=0.0)
    assert index.score("alpha", 0) > index.score("alpha", 1)

    ranked = BM25Index(
        ["rare", "common-a", "common-b"],
        ["unique token zebra", "shared token", "shared token extra"],
    ).search("zebra", top_k=3)
    assert ranked[0][0] == "rare"
    assert ranked[0][1] > 0


def test_stopwords_and_empty_queries_do_not_score() -> None:
    index = BM25Index(["a"], ["the catalog lists widgets"])
    assert index.search("the", top_k=5) == []
    assert index.search("   ", top_k=5) == []


def pytest_approx(expected: float) -> object:
    import pytest

    return pytest.approx(expected)
