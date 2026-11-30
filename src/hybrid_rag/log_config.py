"""Structured logging. Event payloads ride on ``extra={"event": {...}}``."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if isinstance(event, dict):
            payload["event"] = event
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", *, json_logs: bool = True) -> logging.Logger:
    logger = logging.getLogger("hybrid_rag")
    logger.setLevel(level.upper())
    logger.propagate = False
    if not any(getattr(handler, "_hybrid_rag", False) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler._hybrid_rag = True  # type: ignore[attr-defined]
        handler.setFormatter(_formatter(json_logs))
        logger.addHandler(handler)
    else:
        for existing in logger.handlers:
            if getattr(existing, "_hybrid_rag", False):
                existing.setFormatter(_formatter(json_logs))
    return logger


def _formatter(json_logs: bool) -> logging.Formatter:
    if json_logs:
        return JsonFormatter()
    return logging.Formatter("%(levelname)s %(message)s")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"hybrid_rag.{name}")
