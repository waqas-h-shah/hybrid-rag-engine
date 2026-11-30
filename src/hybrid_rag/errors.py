"""Typed errors raised by the engine and surfaced by the API."""


class HybridRAGError(Exception):
    """Base error. ``code`` is a stable machine-readable identifier."""

    def __init__(self, message: str, *, code: str = "hybrid_rag_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ConfigurationError(HybridRAGError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="configuration_error")


class IngestError(HybridRAGError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="ingest_error")


class QueryError(HybridRAGError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="query_error")


class ProviderError(HybridRAGError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="provider_error")
