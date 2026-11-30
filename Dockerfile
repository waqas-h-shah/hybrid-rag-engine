FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HYBRID_RAG_EMBEDDING_PROVIDER=hash \
    HYBRID_RAG_GENERATOR=template \
    HYBRID_RAG_VECTOR_STORE=memory \
    HYBRID_RAG_PRELOAD_CORPUS=1 \
    HYBRID_RAG_LOG_JSON=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

RUN pip install --no-cache-dir . \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "hybrid_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
