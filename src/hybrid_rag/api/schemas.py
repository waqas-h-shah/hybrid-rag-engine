"""HTTP request and response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class IngestDocumentModel(BaseModel):
    id: str | None = None
    text: str | None = None
    title: str | None = None
    source: str | None = None
    tags: list[str] = Field(default_factory=list)
    timestamp: str | None = None
    content_type: Literal["markdown", "text", "json"] = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[dict[str, Any]] | None = None


class IngestRequest(BaseModel):
    documents: list[IngestDocumentModel] | None = None
    directory: str | None = None

    @model_validator(mode="after")
    def _require_source(self) -> IngestRequest:
        if not self.documents and not (self.directory and self.directory.strip()):
            raise ValueError("provide documents or a directory")
        return self


class IngestResponse(BaseModel):
    documents: int
    chunks_written: int
    duplicates_skipped: int
    chunk_ids: list[str]
    index_size: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=200)
    filters: dict[str, Any] | None = None
    rerank: bool = True

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question cannot be blank")
        return cleaned


class CitationModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    index: int
    chunk_id: str
    document_id: str
    source: str | None
    title: str | None
    heading_path: list[str]
    score: float
    text: str
    start_char: int
    end_char: int


class ChunkModel(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    sparse_score: float | None = None
    dense_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any]
    heading_path: list[str]
    start_char: int
    end_char: int
    content_hash: str


class GroundingModel(BaseModel):
    citation_precision: float
    faithfulness: float
    cited_indices: list[int]
    invalid_citations: list[int]
    unsupported_sentences: list[str]
    abstained: bool


class LatencyModel(BaseModel):
    sparse_ms: float
    dense_ms: float
    fusion_ms: float
    rerank_ms: float
    generate_ms: float
    verify_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationModel]
    chunks: list[ChunkModel]
    grounding: GroundingModel
    latency_ms: LatencyModel


class EvalRequest(BaseModel):
    corpus_dir: str | None = None
    questions_path: str | None = None
    k: int = Field(default=5, ge=1, le=50)


class QuestionScoreModel(BaseModel):
    id: str
    question: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    citation_precision: float
    faithfulness: float
    answer_phrase_recall: float
    relevant_chunks: int
    retrieved_chunk_ids: list[str]
    gold_document_ids: list[str]
    abstained: bool


class EvalResponse(BaseModel):
    k: int
    corpus_dir: str
    questions_path: str
    index_size: int
    question_count: int
    macro: dict[str, float]
    questions: list[QuestionScoreModel]


class HealthResponse(BaseModel):
    status: str
    version: str
    chunks: int
    documents: int
    embedding_provider: str
    vector_store: str
    generator: str
    reranker: str
