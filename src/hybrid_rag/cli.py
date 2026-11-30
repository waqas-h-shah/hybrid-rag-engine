"""Command line for ingest, query, eval, and the API server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.errors import HybridRAGError, IngestError
from hybrid_rag.eval.runner import run_evaluation, write_report
from hybrid_rag.log_config import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except HybridRAGError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": exc.message}}), file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="Hybrid RAG engine: ingest documents, query with citations, and run evals.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index files or directories")
    ingest.add_argument("paths", nargs="+")
    ingest.set_defaults(handler=_cmd_ingest)

    query = sub.add_parser("query", help="Ask a question against the current index")
    query.add_argument("question")
    query.add_argument("--top-k", type=int, default=None)
    query.add_argument("--json", action="store_true", dest="as_json")
    query.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Metadata filter. Repeat for several. tags=value matches a tag.",
    )
    query.add_argument("--corpus", default=None, help="Ingest this directory before querying")
    query.set_defaults(handler=_cmd_query)

    evaluation = sub.add_parser("eval", help="Run the bundled retrieval and grounding benchmark")
    evaluation.add_argument("--corpus", default=None)
    evaluation.add_argument("--questions", default=None)
    evaluation.add_argument("--k", type=int, default=5)
    evaluation.add_argument(
        "--output",
        default=None,
        help="Write JSON and a sibling Markdown file",
    )
    evaluation.set_defaults(handler=_cmd_eval)

    serve = sub.add_parser("serve", help="Start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--preload",
        action="store_true",
        help="Index HYBRID_RAG_CORPUS_DIR on startup",
    )
    serve.set_defaults(handler=_cmd_serve)
    return parser


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings()
    engine = HybridRAGEngine(settings)
    result = engine.ingest_paths([Path(path) for path in args.paths])
    engine.save(settings.index_path)
    print(
        json.dumps(
            {
                "documents": result.documents,
                "chunks_written": result.chunks_written,
                "duplicates_skipped": result.duplicates_skipped,
                "index_size": result.index_size,
                "index_path": settings.index_path,
                "chunk_ids": list(result.chunk_ids),
            },
            indent=2,
        )
    )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    settings = _settings()
    engine = HybridRAGEngine(settings)
    index_path = Path(settings.index_path)
    if args.corpus:
        engine.ingest_directory(args.corpus)
        engine.save(index_path)
    elif index_path.is_file():
        engine.load(index_path)
    elif Path(settings.corpus_dir).is_dir():
        engine.ingest_directory(settings.corpus_dir)
    else:
        raise IngestError("no index found. Run `hybrid-rag ingest <path>` first.")
    filters = _parse_filters(list(args.filter))
    result = engine.query(args.question, top_k=args.top_k, filters=filters)
    if args.as_json:
        print(
            json.dumps(
                {
                    "question": result.question,
                    "answer": result.answer,
                    "citations": [
                        {
                            "index": item.index,
                            "chunk_id": item.chunk_id,
                            "document_id": item.document_id,
                            "source": item.source,
                            "score": item.score,
                        }
                        for item in result.citations
                    ],
                    "grounding": {
                        "citation_precision": result.grounding.citation_precision,
                        "faithfulness": result.grounding.faithfulness,
                        "abstained": result.grounding.abstained,
                    },
                    "latency_ms": {
                        "total_ms": result.latency.total_ms,
                        "sparse_ms": result.latency.sparse_ms,
                        "dense_ms": result.latency.dense_ms,
                        "fusion_ms": result.latency.fusion_ms,
                        "rerank_ms": result.latency.rerank_ms,
                        "generate_ms": result.latency.generate_ms,
                        "verify_ms": result.latency.verify_ms,
                    },
                },
                indent=2,
            )
        )
        return 0
    print(result.answer)
    if result.citations:
        print()
        for item in result.citations:
            print(f"[{item.index}] {item.document_id} {item.chunk_id} {item.source or ''}")
    print()
    print(
        f"citation_precision={result.grounding.citation_precision:.3f} "
        f"faithfulness={result.grounding.faithfulness:.3f} "
        f"total_ms={result.latency.total_ms:.1f}"
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    settings = _settings()
    report = run_evaluation(
        settings,
        corpus_dir=args.corpus,
        questions_path=args.questions,
        k=args.k,
    )
    if args.output:
        json_path, markdown_path = write_report(report, Path(args.output))
        print(f"wrote {json_path}")
        print(f"wrote {markdown_path}")
    print(report.to_markdown())
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from hybrid_rag.api.app import create_app

    settings = _settings()
    if args.preload:
        settings = settings.model_copy(update={"preload_corpus": True})
    application = create_app(settings)
    uvicorn.run(application, host=args.host, port=args.port)
    return 0


def _settings() -> Settings:
    settings = Settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    return settings


def _parse_filters(pairs: list[str]) -> dict[str, Any] | None:
    if not pairs:
        return None
    filters: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise IngestError(f"filter must be key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise IngestError("filter key is empty")
        if key == "tags":
            current = filters.get("tags")
            tags = current if isinstance(current, list) else []
            tags.append(value)
            filters["tags"] = tags
        else:
            filters[key] = value
    return filters


if __name__ == "__main__":
    raise SystemExit(main())
