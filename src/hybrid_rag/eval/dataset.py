"""Benchmark questions. A chunk is relevant when it contains a gold phrase."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_rag.errors import IngestError


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    gold_document_ids: tuple[str, ...]
    gold_phrases: tuple[str, ...]


def load_questions(path: Path) -> tuple[EvalQuestion, ...]:
    if not path.is_file():
        raise IngestError(f"eval questions file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IngestError(f"eval questions are not valid JSON: {exc.msg}") from exc
    entries = raw.get("questions") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise IngestError("eval questions file must contain a non-empty 'questions' list")
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for entry in entries:
        questions.append(_parse_question(entry, seen))
    return tuple(questions)


def _parse_question(entry: Any, seen: set[str]) -> EvalQuestion:
    if not isinstance(entry, dict):
        raise IngestError("each eval question must be an object")
    question_id = str(entry.get("id") or "").strip()
    question = str(entry.get("question") or "").strip()
    documents = entry.get("gold_document_ids")
    phrases = entry.get("gold_phrases")
    if not question_id or not question:
        raise IngestError("eval questions need an id and a question")
    if question_id in seen:
        raise IngestError(f"duplicate eval question id {question_id}")
    seen.add(question_id)
    return EvalQuestion(
        id=question_id,
        question=question,
        gold_document_ids=_strings(documents, question_id, "gold_document_ids"),
        gold_phrases=_strings(phrases, question_id, "gold_phrases"),
    )


def _strings(value: Any, question_id: str, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise IngestError(f"question {question_id} needs {field}")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise IngestError(f"question {question_id} needs {field}")
        items.append(item)
    return tuple(items)
