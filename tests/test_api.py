from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.engine import HybridRAGEngine
from tests.conftest import CORPUS, QUESTIONS, make_settings


def _client() -> TestClient:
    settings = make_settings(ingest_root=".")
    engine = HybridRAGEngine(settings)
    return TestClient(create_app(settings, engine))


def test_health_ingest_query_and_eval_leave_the_live_index() -> None:
    client = _client()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["embedding_provider"] == "hash"
    assert health.headers["x-request-id"]

    ingested = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "id": "inline-note",
                    "title": "Inline",
                    "content_type": "markdown",
                    "tags": ["inline"],
                    "text": "# Inline\n\nThe inline fact mentions cobalt magnets in the lab.\n",
                }
            ]
        },
    )
    assert ingested.status_code == 200
    body = ingested.json()
    assert body["documents"] == 1
    assert body["chunks_written"] >= 1
    assert body["index_size"] >= 1

    answer = client.post(
        "/query",
        json={"question": "What inline fact mentions cobalt magnets?", "top_k": 3},
    )
    assert answer.status_code == 200
    payload = answer.json()
    assert "cobalt magnets" in payload["answer"]
    assert payload["citations"]
    assert payload["citations"][0]["chunk_id"]
    assert payload["latency_ms"]["total_ms"] >= 0
    assert "sparse_ms" in payload["latency_ms"]
    assert payload["grounding"]["citation_precision"] == 1.0

    evaluation = client.post(
        "/eval/run",
        json={"corpus_dir": str(CORPUS), "questions_path": str(QUESTIONS), "k": 5},
    )
    assert evaluation.status_code == 200
    macro = evaluation.json()["macro"]
    assert macro["recall_at_k"] == 1.0
    assert macro["faithfulness"] == 1.0

    still_there = client.post(
        "/query",
        json={"question": "What inline fact mentions cobalt magnets?"},
    )
    assert "cobalt magnets" in still_there.json()["answer"]


def test_validation_and_path_escape() -> None:
    client = _client()
    blank = client.post("/query", json={"question": "   "})
    assert blank.status_code == 422
    assert blank.json()["error"]["code"] == "validation_error"

    escaped = client.post("/ingest", json={"directory": "../outside"})
    assert escaped.status_code == 400
    assert escaped.json()["error"]["code"] == "ingest_error"

    missing = client.post("/ingest", json={})
    assert missing.status_code == 422


def test_directory_ingest_endpoint() -> None:
    client = _client()
    response = client.post("/ingest", json={"directory": str(CORPUS)})
    assert response.status_code == 200
    assert response.json()["documents"] == 6
