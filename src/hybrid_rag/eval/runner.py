"""Run the benchmark against a fresh engine so the live index is left alone."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.eval.dataset import EvalQuestion, load_questions
from hybrid_rag.eval.metrics import mean_reciprocal_rank, ndcg_at_k, phrase_recall, recall_at_k
from hybrid_rag.types import Chunk


@dataclass(frozen=True)
class QuestionScore:
    id: str
    question: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    citation_precision: float
    faithfulness: float
    answer_phrase_recall: float
    relevant_chunks: int
    retrieved_chunk_ids: tuple[str, ...]
    gold_document_ids: tuple[str, ...]
    abstained: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "recall_at_k": _round(self.recall_at_k),
            "mrr": _round(self.mrr),
            "ndcg_at_k": _round(self.ndcg_at_k),
            "citation_precision": _round(self.citation_precision),
            "faithfulness": _round(self.faithfulness),
            "answer_phrase_recall": _round(self.answer_phrase_recall),
            "relevant_chunks": self.relevant_chunks,
            "retrieved_chunk_ids": list(self.retrieved_chunk_ids),
            "gold_document_ids": list(self.gold_document_ids),
            "abstained": self.abstained,
        }


@dataclass(frozen=True)
class EvalReport:
    k: int
    corpus_dir: str
    questions_path: str
    macro: dict[str, float]
    questions: tuple[QuestionScore, ...]
    index_size: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "corpus_dir": self.corpus_dir,
            "questions_path": self.questions_path,
            "index_size": self.index_size,
            "question_count": len(self.questions),
            "macro": {key: _round(value) for key, value in self.macro.items()},
            "questions": [item.as_dict() for item in self.questions],
        }

    def to_markdown(self) -> str:
        lines = [
            "# Hybrid RAG evaluation",
            "",
            f"Corpus: `{self.corpus_dir}`",
            "",
            f"Questions: `{self.questions_path}`",
            "",
            f"Indexed chunks: {self.index_size}",
            "",
            (
                f"Cutoff: k={self.k}. Recall, MRR, and NDCG are passage-level. "
                "A chunk is relevant when it contains a gold phrase and belongs to a gold document."
            ),
            "",
            "## Macro scores",
            "",
            "| Metric | Score |",
            "| --- | ---: |",
        ]
        labels = {
            "recall_at_k": f"Recall@{self.k}",
            "mrr": "MRR",
            "ndcg_at_k": f"NDCG@{self.k}",
            "citation_precision": "Citation precision",
            "faithfulness": "Faithfulness",
            "answer_phrase_recall": "Answer phrase recall",
        }
        for key, label in labels.items():
            lines.append(f"| {label} | {self.macro[key]:.3f} |")
        lines.extend(
            [
                "",
                "## Per question",
                "",
                "| Id | Recall | MRR | NDCG | Citation precision | Faithfulness | Phrase recall |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in self.questions:
            lines.append(
                f"| {item.id} | {item.recall_at_k:.3f} | {item.mrr:.3f} | "
                f"{item.ndcg_at_k:.3f} | {item.citation_precision:.3f} | "
                f"{item.faithfulness:.3f} | {item.answer_phrase_recall:.3f} |"
            )
        lines.append("")
        return "\n".join(lines)


def run_evaluation(
    settings: Settings,
    *,
    corpus_dir: str | Path | None = None,
    questions_path: str | Path | None = None,
    k: int = 5,
) -> EvalReport:
    corpus = Path(corpus_dir or settings.corpus_dir)
    questions_file = Path(questions_path or settings.eval_questions_path)
    questions = load_questions(questions_file)
    # A private engine keeps /eval/run from rebuilding the process-wide index.
    # Qdrant evals use a separate collection so they do not delete live points.
    eval_settings = settings.model_copy(
        update={
            "preload_corpus": False,
            "qdrant_collection": f"{settings.qdrant_collection}_eval",
            "top_k": max(settings.top_k, k),
        }
    )
    engine = HybridRAGEngine(eval_settings)
    ingested = engine.ingest_directory(corpus)
    scores: list[QuestionScore] = []
    indexed = engine.chunks()
    for item in questions:
        relevant = relevant_chunk_ids(indexed, item)
        result = engine.query(item.question, top_k=k, candidate_k=max(settings.candidate_k, k))
        retrieved = [scored.chunk.id for scored in result.chunks]
        scores.append(
            QuestionScore(
                id=item.id,
                question=item.question,
                recall_at_k=recall_at_k(retrieved, relevant, k),
                mrr=mean_reciprocal_rank(retrieved, relevant),
                ndcg_at_k=ndcg_at_k(retrieved, relevant, k),
                citation_precision=result.grounding.citation_precision,
                faithfulness=result.grounding.faithfulness,
                answer_phrase_recall=phrase_recall(result.answer, item.gold_phrases),
                relevant_chunks=len(relevant),
                retrieved_chunk_ids=tuple(retrieved),
                gold_document_ids=item.gold_document_ids,
                abstained=result.grounding.abstained,
            )
        )
    macro = _macro(scores)
    del ingested
    return EvalReport(
        k=k,
        corpus_dir=str(corpus),
        questions_path=str(questions_file),
        macro=macro,
        questions=tuple(scores),
        index_size=engine.chunk_count,
    )


def relevant_chunk_ids(chunks: list[Chunk], question: EvalQuestion) -> set[str]:
    allowed = set(question.gold_document_ids)
    phrases = [phrase.casefold() for phrase in question.gold_phrases]
    found: set[str] = set()
    for chunk in chunks:
        if chunk.document_id not in allowed:
            continue
        folded = chunk.text.casefold()
        if any(phrase in folded for phrase in phrases):
            found.add(chunk.id)
    return found


def write_report(report: EvalReport, json_path: Path) -> tuple[Path, Path]:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path = json_path.with_suffix(".md")
    json_path.write_text(
        _dump(report.as_dict()),
        encoding="utf-8",
    )
    markdown_path.write_text(report.to_markdown(), encoding="utf-8")
    return json_path, markdown_path


def _dump(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


def _macro(scores: list[QuestionScore]) -> dict[str, float]:
    if not scores:
        return {
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "citation_precision": 0.0,
            "faithfulness": 0.0,
            "answer_phrase_recall": 0.0,
        }
    count = float(len(scores))
    return {
        "recall_at_k": sum(item.recall_at_k for item in scores) / count,
        "mrr": sum(item.mrr for item in scores) / count,
        "ndcg_at_k": sum(item.ndcg_at_k for item in scores) / count,
        "citation_precision": sum(item.citation_precision for item in scores) / count,
        "faithfulness": sum(item.faithfulness for item in scores) / count,
        "answer_phrase_recall": sum(item.answer_phrase_recall for item in scores) / count,
    }


def _round(value: float) -> float:
    return round(value, 4)
