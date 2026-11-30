import json

from hybrid_rag.ingestion.chunker import RecursiveChunker
from hybrid_rag.ingestion.loaders import load_directory, load_json_text, load_markdown_text
from tests.conftest import CORPUS


def test_markdown_frontmatter_and_json_sections() -> None:
    raw = (
        "---\ntitle: Query Engine\ntags:\n  - sql\n  - vector\n"
        "timestamp: 2026-02-12\n---\n\n# Query Engine\n\nBody.\n"
    )
    document = load_markdown_text(
        raw,
        default_id="query_engine",
        default_source="query_engine.md",
    )
    assert document.metadata["title"] == "Query Engine"
    assert document.metadata["tags"] == ["sql", "vector"]
    assert document.metadata["timestamp"] == "2026-02-12"
    assert not document.text.startswith("---")

    payload = {
        "id": "release-2-4",
        "title": "AetherDB 2.4",
        "source": "releases/2.4",
        "tags": ["release"],
        "timestamp": "2026-03-01T00:00:00Z",
        "sections": [{"heading": "Deprecations", "text": "Removed on 2026-09-01."}],
    }
    loaded = load_json_text(json.dumps(payload), default_id="fallback", default_source="rel.json")
    assert loaded[0].id == "release-2-4"
    chunks = RecursiveChunker().chunk_document(loaded[0])
    matched = [chunk for chunk in chunks if "2026-09-01" in chunk.text]
    assert matched[0].heading_path[-1] == "Deprecations"
    assert loaded[0].text[matched[0].start_char : matched[0].end_char] == matched[0].text


def test_sample_corpus_loads_every_format() -> None:
    documents = load_directory(CORPUS)
    ids = {document.id for document in documents}
    assert ids == {
        "aetherdb_overview",
        "query_engine",
        "security_compliance",
        "operations",
        "capacity_planning",
        "release-2-4",
    }
    kinds = {document.content_type for document in documents}
    assert kinds == {"markdown", "text", "json"}


def test_invalid_json_raises() -> None:
    import pytest

    from hybrid_rag.errors import IngestError

    with pytest.raises(IngestError):
        load_json_text("{", default_id="broken", default_source="broken.json")
