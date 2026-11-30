"""Minimal OpenAI-compatible HTTP client used by embeddings, chat, and the LLM reranker."""

from __future__ import annotations

import time
from typing import Any

import httpx

from hybrid_rag import __version__
from hybrid_rag.errors import ProviderError


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        http: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._http = http
        self._owns_http = http is None

    def embeddings(
        self,
        model: str,
        texts: list[str],
        *,
        dimensions: int | None = None,
    ) -> list[list[float]]:
        body: dict[str, Any] = {"model": model, "input": texts}
        if dimensions is not None:
            body["dimensions"] = dimensions
        payload = self._post("/embeddings", body)
        data = payload.get("data")
        if not isinstance(data, list):
            raise ProviderError("embeddings response did not include data")
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors: list[list[float]] = []
        for item in ordered:
            embedding = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(embedding, list):
                raise ProviderError("embeddings response item is missing a vector")
            vectors.append([float(value) for value in embedding])
        return vectors

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
    ) -> str:
        payload = self._post(
            "/chat/completions",
            {"model": model, "messages": messages, "temperature": temperature},
        )
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError("chat response did not include choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("chat response content was empty")
        return content

    def close(self) -> None:
        if self._owns_http and self._http is not None:
            self._http.close()

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        client = self._client()
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"hybrid-rag-engine/{__version__}",
        }
        response: httpx.Response | None = None
        for attempt in range(2):
            try:
                response = client.post(f"{self._base_url}{path}", json=body, headers=headers)
            except httpx.HTTPError as exc:
                raise ProviderError(f"OpenAI request failed: {exc}") from exc
            if response.status_code in {429, 503} and attempt == 0:
                time.sleep(0.4)
                continue
            break
        if response is None:
            raise ProviderError("OpenAI request was not sent")
        if response.status_code >= 400:
            detail = response.text[:500]
            raise ProviderError(f"OpenAI request failed ({response.status_code}): {detail}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError("OpenAI response was not JSON") from exc
        if not isinstance(payload, dict):
            raise ProviderError("OpenAI response JSON was not an object")
        return payload

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=self._timeout)
        return self._http
