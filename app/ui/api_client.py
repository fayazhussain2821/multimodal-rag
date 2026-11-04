"""Thin HTTP client for the RAG API, kept separate from the Streamlit page so it can be tested.

The UI is a client of the running API rather than an in-process copy of the
pipeline: embedded Qdrant allows one process per storage directory, so the API
server owns the data and the page talks to it over HTTP.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

FALLBACK_BASE_URL = "http://127.0.0.1:8090"


def default_base_url() -> str:
    """Where the API lives: ``RAG_API_URL`` if set (the launcher sets it), else localhost:8090."""
    return os.environ.get("RAG_API_URL", FALLBACK_BASE_URL).rstrip("/")


DEFAULT_BASE_URL = default_base_url()
DEFAULT_TENANT_ID = "default"
SUPPORTED_EXTENSIONS = ("pdf", "csv", "tsv", "parquet", "png", "jpg", "jpeg", "webp")


class ApiError(Exception):
    """The API refused the request or could not be reached."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class StreamEvent:
    name: str
    data: dict[str, Any]


class RagApiClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, *, timeout: float = 600.0, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = client or httpx.Client(timeout=timeout)

    def _url(self, path: str) -> str:
        return f"{self.base_url}/api/v1{path}"

    def health(self) -> dict[str, Any]:
        return self._json(self._request("GET", self._url("/health")))

    def ingest(self, filename: str, payload: bytes, *, tenant_id: str = DEFAULT_TENANT_ID) -> dict[str, Any]:
        response = self._request(
            "POST",
            self._url("/ingest"),
            files={"file": (filename, payload)},
            data={"tenant_id": tenant_id},
        )
        return self._json(response)

    def documents(self, *, tenant_id: str = DEFAULT_TENANT_ID) -> list[dict[str, Any]]:
        """Everything indexed for the tenant, for scoping a question to a subset of it."""
        body = self._json(self._request("GET", self._url("/documents"), params={"tenant_id": tenant_id}))
        listed = body.get("documents")
        return [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []

    def query(
        self,
        question: str,
        *,
        tenant_id: str = DEFAULT_TENANT_ID,
        doc_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        response = self._request("POST", self._url("/query"), json=self._payload(question, tenant_id, doc_ids))
        return self._json(response)

    def stream_query(
        self,
        question: str,
        *,
        tenant_id: str = DEFAULT_TENANT_ID,
        doc_ids: Sequence[str] | None = None,
    ) -> Iterator[StreamEvent]:
        """Yield server-sent events as they arrive: route, sql, token…, citations, done."""
        request = self._client.build_request(
            "POST",
            self._url("/query"),
            json=self._payload(question, tenant_id, doc_ids, stream=True),
            timeout=self._timeout,
        )
        try:
            response = self._client.send(request, stream=True)
        except httpx.HTTPError as exc:
            raise ApiError(_unreachable(self.base_url, exc)) from exc
        try:
            if response.status_code >= 400:
                response.read()
                raise ApiError(_error_message(response), status_code=response.status_code)
            yield from _parse_sse(response.iter_lines())
        finally:
            response.close()

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def _payload(
        question: str, tenant_id: str, doc_ids: Sequence[str] | None, *, stream: bool = False
    ) -> dict[str, Any]:
        """Request body. ``doc_ids`` is omitted when empty: the API rejects an empty list,
        and sending it would otherwise read as "search everything"."""
        body: dict[str, Any] = {"query": question, "tenant_id": tenant_id}
        if stream:
            body["stream"] = True
        if doc_ids:
            body["doc_ids"] = list(doc_ids)
        return body

    # -- internals ----------------------------------------------------------

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(_unreachable(self.base_url, exc)) from exc
        if response.status_code >= 400:
            raise ApiError(_error_message(response), status_code=response.status_code)
        return response

    @staticmethod
    def _json(response: httpx.Response) -> dict[str, Any]:
        try:
            return dict(response.json())
        except ValueError as exc:
            raise ApiError(f"the API returned a non-JSON response: {response.text[:200]}") from exc


def _parse_sse(lines: Iterator[str]) -> Iterator[StreamEvent]:
    """Turn an SSE byte stream into events. The name is in ``event:``, the payload in ``data:``."""
    name = ""
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r")
        if not line:
            if name:
                yield StreamEvent(name=name, data=_decode("\n".join(data_lines)))
            name, data_lines = "", []
            continue
        if line.startswith("event:"):
            name = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())
    if name:  # a stream that ended without a trailing blank line
        yield StreamEvent(name=name, data=_decode("\n".join(data_lines)))


def _decode(payload: str) -> dict[str, Any]:
    if not payload:
        return {}
    try:
        decoded = json.loads(payload)
    except ValueError:
        return {"raw": payload}
    return decoded if isinstance(decoded, dict) else {"value": decoded}


def _error_message(response: httpx.Response) -> str:
    """Unwrap the API's ``{"error": {...}}`` envelope, falling back to raw text."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:200] or 'no response body'}"
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        detail = error.get("detail")
        message = str(error.get("message", "request failed"))
        if isinstance(detail, list) and detail:
            fields = ", ".join(str(item.get("loc", ["?"])[-1]) for item in detail if isinstance(item, dict))
            message = f"{message} ({fields})" if fields else message
        return message
    return f"HTTP {response.status_code}: {str(body)[:200]}"


def _unreachable(base_url: str, exc: Exception) -> str:
    return (
        f"cannot reach the API at {base_url} ({type(exc).__name__}). "
        "Start it with: uvicorn app.main:app --port 8090"
    )
