from hybrid_rag.eval.dataset import load_questions
from hybrid_rag.eval.runner import relevant_chunk_ids, run_evaluation
from tests.conftest import CORPUS, QUESTIONS, make_engine, make_settings


def test_each_gold_phrase_lands_in_exactly_one_chunk() -> None:
    engine = make_engine()
    engine.ingest_directory(CORPUS)
    chunks = engine.chunks()
    for question in load_questions(QUESTIONS):
        matches = relevant_chunk_ids(chunks, question)
        assert len(matches) == 1, question.id


def test_sample_benchmark_is_perfect_offline() -> None:
    report = run_evaluation(make_settings(), corpus_dir=CORPUS, questions_path=QUESTIONS, k=5)
    assert report.macro["recall_at_k"] == 1.0
    assert report.macro["mrr"] == 1.0
    assert report.macro["ndcg_at_k"] == 1.0
    assert report.macro["citation_precision"] == 1.0
    assert report.macro["faithfulness"] == 1.0
    assert report.macro["answer_phrase_recall"] == 1.0
    assert all(item.relevant_chunks == 1 for item in report.questions)
    assert "Recall@5" in report.to_markdown()
    assert report.as_dict()["question_count"] == len(report.questions)


def test_bad_question_file_is_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pytest

    from hybrid_rag.errors import IngestError

    path = tmp_path / "questions.json"
    path.write_text('{"questions": []}', encoding="utf-8")
    with pytest.raises(IngestError):
        load_questions(path)
