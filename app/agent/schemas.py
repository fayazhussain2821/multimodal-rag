"""Routing, planning and response schemas for the agent layer."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agent.context_builder import Citation

MAX_SUB_QUERIES = 6


class QueryRoute(StrEnum):
    """Which engine (or combination) can answer a question."""

    DOC_SEARCH = "doc_search"
    """Qualitative questions answered from document passages: policies, procedures, explanations."""

    SQL_ANALYTICS = "sql_analytics"
    """Metrics that must be computed over tabular data: counts, sums, averages, rankings, trends."""

    VISUAL_SEARCH = "visual_search"
    """Questions about charts, diagrams, figures or screenshots, or searches by an uploaded image."""

    MULTI_HOP_HYBRID = "multi_hop_hybrid"
    """Cross-source questions needing both computed metrics and document context."""


TargetEngine = Literal["sql", "hybrid_search"]
RouteClassifier = Literal["llm", "rules"]


class SubQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str = Field(min_length=1)
    engine: TargetEngine
    rationale: str | None = None


class SubQueryPlan(BaseModel):
    """Decomposition of a multi-hop question into per-engine sub-queries."""

    model_config = ConfigDict(frozen=True)

    sub_queries: list[SubQuery] = Field(min_length=1, max_length=MAX_SUB_QUERIES)

    @model_validator(mode="after")
    def _no_duplicates(self) -> Self:
        seen = {(sub.engine, sub.question.strip().lower()) for sub in self.sub_queries}
        if len(seen) != len(self.sub_queries):
            raise ValueError("sub_queries must be unique per engine")
        return self

    def for_engine(self, engine: TargetEngine) -> list[SubQuery]:
        return [sub for sub in self.sub_queries if sub.engine == engine]


class RoutingDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    route: QueryRoute
    rationale: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    classifier: RouteClassifier = "rules"
    plan: SubQueryPlan | None = None

    @model_validator(mode="after")
    def _plan_only_for_multi_hop(self) -> Self:
        if self.plan is not None and self.route is not QueryRoute.MULTI_HOP_HYBRID:
            raise ValueError("only MULTI_HOP_HYBRID carries a sub-query plan")
        return self


class RouteClassification(BaseModel):
    """Structured output requested from the LLM classifier."""

    route: QueryRoute
    rationale: str = Field(default="", max_length=600)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    sub_queries: list[SubQuery] = Field(default_factory=list, max_length=MAX_SUB_QUERIES)


class GeneratedSQL(BaseModel):
    """Structured output requested from the text-to-SQL model."""

    sql: str = Field(min_length=1)
    explanation: str = Field(default="", max_length=600)


class ChatTurn(BaseModel):
    """One earlier turn, replayed to the generator for follow-up questions."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


StreamEventType = Literal["route", "sql", "token", "citations", "done"]


class StreamEvent(BaseModel):
    """One server-sent event from the streaming pipeline."""

    model_config = ConfigDict(frozen=True)

    type: StreamEventType
    data: dict[str, Any] = Field(default_factory=dict)


class RetrievedImage(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    rel_path: str
    media_type: str
    data: str
    caption: str


class AgentResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str
    route_taken: QueryRoute
    sql_executed: str | None = None
    sql_results: dict[str, Any] | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved_images: list[RetrievedImage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    execution_time_ms: float = 0.0
