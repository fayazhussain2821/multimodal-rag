"""Request and response models for the HTTP API."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agent.context_builder import Citation
from app.agent.schemas import AgentResponse, ChatTurn, QueryRoute, RetrievedImage, StreamEventType

Modality = Literal["document", "tabular", "image"]
DEFAULT_TENANT_ID = "default"


class IngestResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["success"] = "success"
    doc_id: str
    filename: str
    modality: Modality
    chunks_created: int = Field(ge=0)
    tables_created: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(default="", max_length=8_000)
    tenant_id: str = DEFAULT_TENANT_ID
    query_image_base64: str | None = None
    stream: bool = False
    chat_history: list[ChatTurn] | None = None
    doc_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)


class QueryResponse(BaseModel):
    """Mirrors :class:`~app.agent.schemas.AgentResponse` on the wire."""

    model_config = ConfigDict(frozen=True)

    answer: str
    route_taken: QueryRoute
    sql_executed: str | None = None
    sql_results: dict[str, Any] | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved_images: list[RetrievedImage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    execution_time_ms: float = 0.0

    @classmethod
    def from_agent_response(cls, response: AgentResponse) -> QueryResponse:
        return cls.model_validate(response.model_dump())


class StreamChunk(BaseModel):
    """One server-sent event.

    ``route`` carries the routing decision, ``sql`` the executed query and row
    count, ``token`` one piece of the generated answer, ``citations`` the final
    citation and image payload, and ``done`` the complete :class:`QueryResponse`.
    """

    model_config = ConfigDict(frozen=True)

    event: StreamEventType
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        """Serialise as a Server-Sent Event frame: the name in ``event:``, the payload in ``data:``."""
        return f"event: {self.event}\ndata: {json.dumps(self.data, default=str)}\n\n"


class DocumentSummary(BaseModel):
    """One indexed document, offered so a caller can scope a query with ``doc_ids``."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    modality: str
    chunks: int
    pages: int | None = None


class DocumentsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    documents: list[DocumentSummary]


class HealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "degraded"]
    project: str
    environment: Literal["embedded", "server"]
    vector_store: dict[str, Any]
    analytics_database: dict[str, Any]
    lexical_index: dict[str, Any]
    models: dict[str, Any]
    llm: dict[str, Any]


class ErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    message: str
    detail: Any | None = None


class ErrorResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    error: ErrorBody
