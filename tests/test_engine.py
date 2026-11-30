from hybrid_rag.generation.prompts import ABSTENTION
from tests.conftest import CORPUS, make_document, make_engine


def test_ingest_query_round_trip_and_filters() -> None:
    engine = make_engine()
    result = engine.ingest_directory(CORPUS)
    assert result.documents == 6
    assert result.chunks_written >= 6
    assert engine.chunk_count == result.index_size

    answer = engine.query("How does AetherDB encrypt data at rest?")
    assert "AES-256-GCM" in answer.answer
    assert answer.citations
    assert answer.citations[0].chunk_id == answer.chunks[0].chunk.id or any(
        item.chunk_id == citation.chunk_id
        for citation in answer.citations
        for item in answer.chunks
    )
    assert answer.grounding.citation_precision == 1.0
    assert answer.grounding.faithfulness == 1.0
    assert answer.latency.total_ms >= 0.0
    assert answer.chunks[0].rerank_score is not None

    filtered = engine.query(
        "How does AetherDB encrypt data at rest?",
        filters={"tags": ["security"]},
    )
    assert filtered.chunks
    assert all("security" in item.chunk.metadata["tags"] for item in filtered.chunks)

    empty = engine.query(
        "How does AetherDB encrypt data at rest?",
        filters={"tags": ["does-not-exist"]},
    )
    assert empty.answer == ABSTENTION
    assert empty.chunks == ()


def test_duplicate_content_keeps_the_lexicographic_document() -> None:
    text = "# Notes\n\nShared body about plankton migration patterns in the north sea.\n"
    engine = make_engine()
    ingested = engine.ingest_documents(
        [
            make_document("b-doc", text, tags=["b"]),
            make_document("a-doc", text, tags=["a"]),
        ]
    )
    assert ingested.duplicates_skipped == 1
    assert ingested.chunks_written == 1
    assert engine.chunks()[0].document_id == "a-doc"

    again = engine.ingest_documents([make_document("a-doc", text, tags=["a"])])
    assert again.index_size == 1
    assert again.duplicates_skipped == 0


def test_reingest_replaces_a_document() -> None:
    engine = make_engine()
    engine.ingest_documents(
        [make_document("doc", "# Doc\n\nThe old fact mentions cobalt magnets.\n")]
    )
    engine.ingest_documents(
        [make_document("doc", "# Doc\n\nThe new fact mentions vanadium magnets.\n")]
    )
    blob = " ".join(chunk.text for chunk in engine.chunks())
    assert "vanadium" in blob
    assert "cobalt" not in blob


def test_off_topic_question_abstains() -> None:
    engine = make_engine()
    engine.ingest_directory(CORPUS)
    result = engine.query("What is the cafeteria menu on Mars for visiting astronauts today?")
    assert result.grounding.abstained is True
    assert result.answer == ABSTENTION
    assert result.grounding.faithfulness == 1.0


def test_index_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    engine = make_engine()
    engine.ingest_directory(CORPUS)
    path = tmp_path / "index.json"
    engine.save(path)
    restored = make_engine()
    loaded = restored.load(path)
    assert loaded.index_size == engine.chunk_count
    original = engine.query("Where does European customer data reside?")
    replay = restored.query("Where does European customer data reside?")
    assert replay.answer == original.answer
    assert [item.chunk.id for item in replay.chunks] == [item.chunk.id for item in original.chunks]
