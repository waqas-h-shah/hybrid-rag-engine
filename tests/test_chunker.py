from hybrid_rag.ingestion.chunker import ChunkConfig, RecursiveChunker, chunk_id
from hybrid_rag.types import Document
from tests.conftest import make_document


def _chunker(size: int = 80, overlap: int = 20) -> RecursiveChunker:
    return RecursiveChunker(ChunkConfig(chunk_size=size, chunk_overlap=overlap, min_chunk_chars=10))


def test_chunk_ids_are_deterministic_and_address_the_source_span() -> None:
    document = make_document(
        "manual",
        "# Manual\n\n## Encryption\n\nAetherDB encrypts data at rest with AES-256-GCM.\n",
    )
    first = _chunker(400, 40).chunk_document(document)
    second = _chunker(400, 40).chunk_document(document)
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert all(len(chunk.id) == 20 for chunk in first)
    for chunk in first:
        assert document.text[chunk.start_char : chunk.end_char] == chunk.text
        assert chunk.id == chunk_id(document.id, chunk.start_char, chunk.end_char, chunk.text)


def test_heading_path_is_preserved_on_the_chunk() -> None:
    document = make_document(
        "manual",
        "# Manual\n\n## Encryption\n\nAetherDB encrypts data at rest with AES-256-GCM.\n",
    )
    chunks = _chunker(400, 40).chunk_document(document)
    matched = [chunk for chunk in chunks if "AES-256-GCM" in chunk.text]
    assert len(matched) == 1
    chunk = matched[0]
    assert chunk.heading_path == ("Manual", "Encryption")
    assert chunk.retrieval_text.startswith("Manual > Encryption\n")
    assert chunk.metadata["section"] == "Encryption"
    assert "---" not in chunk.text


def test_overlap_windows_share_a_span_and_stay_within_the_budget() -> None:
    body = " ".join(f"token{index:04d}" for index in range(120))
    document = make_document("long", body + "\n")
    chunks = _chunker(100, 30).chunk_document(document)
    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk.text) <= 100
        assert document.text[chunk.start_char : chunk.end_char] == chunk.text
    assert any(
        chunks[index + 1].start_char < chunks[index].end_char for index in range(len(chunks) - 1)
    )


def test_frontmatter_is_not_chunked_and_duplicate_bodies_collapse() -> None:
    from hybrid_rag.ingestion.pipeline import chunk_documents

    raw = (
        "---\ntitle: Notes\nsource: docs/notes\ntags: [a, b]\n---\n\n"
        "# Notes\n\nShared body about plankton migration patterns.\n"
    )
    from hybrid_rag.ingestion.loaders import load_markdown_text

    first = load_markdown_text(raw, default_id="b-doc", default_source="b.md")
    second = load_markdown_text(raw, default_id="a-doc", default_source="a.md")
    batch = chunk_documents([first, second])
    assert batch.duplicates_skipped == 1
    assert len(batch.chunks) == 1
    assert batch.chunks[0].document_id == "a-doc"
    assert batch.chunks[0].metadata["tags"] == ["a", "b"]
    assert "title:" not in batch.chunks[0].text


def test_chunk_config_rejects_overlap_that_swallows_the_window() -> None:
    import pytest

    from hybrid_rag.errors import IngestError

    with pytest.raises(IngestError):
        ChunkConfig(chunk_size=40, chunk_overlap=40)


def test_short_document_is_kept() -> None:
    document = Document(
        id="tiny",
        text="Short note about quorum reads.\n",
        metadata={"title": "tiny", "source": "tiny", "tags": [], "timestamp": None},
        content_type="text",
    )
    chunks = RecursiveChunker(ChunkConfig(min_chunk_chars=80)).chunk_document(document)
    assert len(chunks) == 1
    assert "quorum" in chunks[0].text
