"""FastAPI service for ingest, query, and evaluation."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from hybrid_rag import __version__
from hybrid_rag.api.schemas import (
    ChunkModel,
    CitationModel,
    ErrorResponse,
    EvalRequest,
    EvalResponse,
    GroundingModel,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    LatencyModel,
    QueryRequest,
    QueryResponse,
)
from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.errors import HybridRAGError, IngestError
from hybrid_rag.eval.runner import run_evaluation
from hybrid_rag.ingestion.loaders import load_inline
from hybrid_rag.log_config import configure_logging, get_logger
from hybrid_rag.types import Document, IngestResult, QueryResult

logger = get_logger("api")


def create_app(
    settings: Settings | None = None,
    engine: HybridRAGEngine | None = None,
) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    engine = engine or HybridRAGEngine(settings)
    app = FastAPI(
        title="Hybrid RAG Engine",
        version=__version__,
        summary="BM25 + dense retrieval, grounded answers, and offline evals.",
        responses={
            400: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    app.state.settings = settings
    app.state.engine = engine

    if settings.preload_corpus:
        engine.ingest_directory(_resolve_existing(Path(settings.corpus_dir)))

    @app.middleware("http")
    async def request_id(request: Request, call_next: Any) -> Any:
        incoming = request.headers.get("x-request-id")
        request_id_value = incoming.strip() if incoming and incoming.strip() else uuid.uuid4().hex
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("request failed", extra={"event": {"path": request.url.path}})
            raise
        response.headers["x-request-id"] = request_id_value
        return response

    @app.exception_handler(HybridRAGError)
    async def handle_domain_error(_: Request, exc: HybridRAGError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed",
                    "details": jsonable_encoder(exc.errors()),
                }
            },
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            chunks=engine.chunk_count,
            documents=engine.document_count,
            embedding_provider=engine.embedding_provider,
            vector_store=engine.vector_store,
            generator=settings.resolved_generator(),
            reranker=settings.reranker,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(body: IngestRequest) -> IngestResponse:
        documents: list[Document] = []
        if body.directory:
            directory = _resolve_under_root(settings.ingest_root, body.directory)
            if not directory.is_dir():
                raise IngestError(f"directory not found: {body.directory}")
            from hybrid_rag.ingestion.loaders import load_directory

            documents.extend(load_directory(directory))
        for index, item in enumerate(body.documents or []):
            default_id = item.id or _inline_id(item.text, item.title, index)
            documents.append(
                load_inline(
                    text=item.text,
                    content_type=item.content_type,
                    default_id=default_id,
                    default_source=item.source or f"inline:{default_id}",
                    title=item.title,
                    source=item.source,
                    tags=item.tags,
                    timestamp=item.timestamp,
                    sections=item.sections,
                    metadata=item.metadata,
                )
            )
        if not documents:
            raise IngestError("no documents found to ingest")
        result = engine.ingest_documents(documents)
        return _ingest_response(result)

    @app.post("/query", response_model=QueryResponse)
    def query(body: QueryRequest) -> QueryResponse:
        result = engine.query(
            body.question,
            top_k=body.top_k,
            candidate_k=body.candidate_k,
            filters=body.filters,
            rerank=body.rerank,
        )
        return _query_response(result)

    @app.post("/eval/run", response_model=EvalResponse)
    def eval_run(body: EvalRequest) -> EvalResponse:
        corpus = body.corpus_dir or settings.corpus_dir
        questions = body.questions_path or settings.eval_questions_path
        if body.corpus_dir:
            corpus = str(_resolve_under_root(settings.ingest_root, body.corpus_dir))
        if body.questions_path:
            questions = str(_resolve_under_root(settings.ingest_root, body.questions_path))
        report = run_evaluation(
            settings,
            corpus_dir=corpus,
            questions_path=questions,
            k=body.k,
        )
        return EvalResponse.model_validate(report.as_dict())

    return app


def _ingest_response(result: IngestResult) -> IngestResponse:
    return IngestResponse(
        documents=result.documents,
        chunks_written=result.chunks_written,
        duplicates_skipped=result.duplicates_skipped,
        chunk_ids=list(result.chunk_ids),
        index_size=result.index_size,
    )


def _query_response(result: QueryResult) -> QueryResponse:
    return QueryResponse(
        question=result.question,
        answer=result.answer,
        citations=[
            CitationModel(
                index=item.index,
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                source=item.source,
                title=item.title,
                heading_path=list(item.heading_path),
                score=item.score,
                text=item.text,
                start_char=item.start_char,
                end_char=item.end_char,
            )
            for item in result.citations
        ],
        chunks=[
            ChunkModel(
                chunk_id=item.chunk.id,
                document_id=item.chunk.document_id,
                text=item.chunk.text,
                score=item.score,
                sparse_score=item.sparse_score,
                dense_score=item.dense_score,
                fusion_score=item.fusion_score,
                rerank_score=item.rerank_score,
                metadata=dict(item.chunk.metadata),
                heading_path=list(item.chunk.heading_path),
                start_char=item.chunk.start_char,
                end_char=item.chunk.end_char,
                content_hash=item.chunk.content_hash,
            )
            for item in result.chunks
        ],
        grounding=GroundingModel(
            citation_precision=result.grounding.citation_precision,
            faithfulness=result.grounding.faithfulness,
            cited_indices=list(result.grounding.cited_indices),
            invalid_citations=list(result.grounding.invalid_citations),
            unsupported_sentences=list(result.grounding.unsupported_sentences),
            abstained=result.grounding.abstained,
        ),
        latency_ms=LatencyModel(
            sparse_ms=result.latency.sparse_ms,
            dense_ms=result.latency.dense_ms,
            fusion_ms=result.latency.fusion_ms,
            rerank_ms=result.latency.rerank_ms,
            generate_ms=result.latency.generate_ms,
            verify_ms=result.latency.verify_ms,
            total_ms=result.latency.total_ms,
        ),
    )


def _resolve_under_root(root: str, raw: str) -> Path:
    base = Path(root)
    if not base.is_absolute():
        base = Path.cwd() / base
    base = base.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = base / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base):
        raise IngestError(f"path escapes ingest root: {raw}")
    return resolved


def _resolve_existing(path: Path) -> Path:
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _inline_id(text: str | None, title: str | None, index: int) -> str:
    seed = f"{index}|{title or ''}|{text or ''}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


app = create_app()
