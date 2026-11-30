import json

from hybrid_rag.cli import main
from tests.conftest import CORPUS


def test_ingest_and_query_commands(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    index_path = tmp_path / "index.json"
    monkeypatch.setenv("HYBRID_RAG_INDEX_PATH", str(index_path))
    monkeypatch.setenv("HYBRID_RAG_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("HYBRID_RAG_GENERATOR", "template")
    monkeypatch.setenv("HYBRID_RAG_EMBEDDING_DIM", "64")
    monkeypatch.setenv("HYBRID_RAG_CORPUS_DIR", str(tmp_path / "missing"))

    assert main(["ingest", str(CORPUS)]) == 0
    assert index_path.is_file()

    output = _capture(["query", "--json", "How long are audit logs retained?"])
    payload = json.loads(output)
    assert "400 days" in payload["answer"]
    assert payload["grounding"]["faithfulness"] == 1.0


def test_eval_command_writes_reports(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("HYBRID_RAG_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("HYBRID_RAG_GENERATOR", "template")
    monkeypatch.setenv("HYBRID_RAG_EMBEDDING_DIM", "64")
    output = tmp_path / "eval.json"
    assert main(["eval", "--k", "5", "--output", str(output)]) == 0
    assert output.is_file()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["macro"]["recall_at_k"] == 1.0
    assert output.with_suffix(".md").is_file()


def test_missing_index_is_an_error(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("HYBRID_RAG_INDEX_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("HYBRID_RAG_CORPUS_DIR", str(tmp_path / "missing-corpus"))
    monkeypatch.setenv("HYBRID_RAG_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("HYBRID_RAG_GENERATOR", "template")
    assert main(["query", "hello"]) == 1


def test_serve_invokes_uvicorn(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    called: dict[str, object] = {}

    def fake_run(application: object, host: str, port: int, **kwargs: object) -> None:
        del application, kwargs
        called["host"] = host
        called["port"] = port

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setenv("HYBRID_RAG_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("HYBRID_RAG_GENERATOR", "template")
    monkeypatch.setenv("HYBRID_RAG_PRELOAD_CORPUS", "0")
    assert main(["serve", "--host", "127.0.0.1", "--port", "8123"]) == 0
    assert called == {"host": "127.0.0.1", "port": 8123}


def _capture(argv: list[str]) -> str:
    import io
    from contextlib import redirect_stdout

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert main(argv) == 0
    return buffer.getvalue()
