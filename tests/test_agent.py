from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import duckdb
import httpx2
import pytest
from PIL import Image
from pydantic import BaseModel

from app.agent.llm import (
    AnthropicLLMClient,
    LLMClient,
    LLMError,
    LLMRefusalError,
    LLMUnavailableError,
    OpenAILLMClient,
    build_llm_client,
)
from app.agent.orchestrator import GENERATION_SYSTEM_PROMPT, RAGOrchestrator
from app.agent.router import QueryRouter
from app.agent.schemas import (
    AgentResponse,
    GeneratedSQL,
    QueryRoute,
    RouteClassification,
    RoutingDecision,
    SubQuery,
    SubQueryPlan,
)
from app.agent.sql_agent import SQLAgent, SQLAgentError, render_schema_prompt, select_relevant_tables
from app.core.config import Settings
from app.ingestion.schema_indexer import SchemaIndexer
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_search import HybridSearchCoordinator
from app.retrieval.vector_store import VectorStore
from tests.test_retrieval import ColorClipEmbedder, HashingTextEmbedder, corpus

TENANT = "acme"


# =============================================================================
# Test doubles
# =============================================================================


class ScriptedLLM:
    """LLM stand-in returning queued structured objects and generations in order."""

    model = "test-model"

    def __init__(
        self,
        *,
        parses: Sequence[BaseModel | Exception] = (),
        generations: Sequence[str | Exception] = (),
        provider: str = "anthropic",
    ) -> None:
        self.provider = provider
        self._parses = list(parses)
        self._generations = list(generations)
        self.parse_calls: list[dict[str, Any]] = []
        self.generate_calls: list[dict[str, Any]] = []

    async def parse(self, *, system: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        self.parse_calls.append({"system": system, "prompt": prompt, "schema": schema})
        if not self._parses:
            raise AssertionError(f"unexpected parse call for {schema.__name__}")
        nxt = self._parses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        assert isinstance(nxt, schema), f"scripted {type(nxt).__name__} does not match requested {schema.__name__}"
        return nxt

    async def generate(self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None) -> str:
        self.generate_calls.append({"system": system, "blocks": list(blocks), "max_tokens": max_tokens})
        return self._next_generation()

    async def stream(
        self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None
    ) -> AsyncIterator[str]:
        self.generate_calls.append({"system": system, "blocks": list(blocks), "max_tokens": max_tokens, "stream": True})
        answer = self._next_generation()
        words = answer.split(" ")
        for index, word in enumerate(words):
            yield word if index == len(words) - 1 else f"{word} "

    def _next_generation(self) -> str:
        if not self._generations:
            raise AssertionError("unexpected generate call")
        nxt = self._generations.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_scripted_llm_satisfies_protocol() -> None:
    assert isinstance(ScriptedLLM(), LLMClient)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        DATA_DIR=tmp_path / "data",
        LLM_PROVIDER="none",
        RERANKER_ENABLED=False,
        EMBEDDING_BATCH_SIZE=4,
    )


# =============================================================================
# Router
# =============================================================================


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is our parental leave policy?", QueryRoute.DOC_SEARCH),
        ("Explain the escalation procedure for SEV1 incidents", QueryRoute.DOC_SEARCH),
        ("What does the master services agreement say about termination?", QueryRoute.DOC_SEARCH),
        ("Summarise the onboarding handbook", QueryRoute.DOC_SEARCH),
        ("How many orders did EMEA close last quarter?", QueryRoute.SQL_ANALYTICS),
        ("Total revenue by region for 2024", QueryRoute.SQL_ANALYTICS),
        ("What is the average order value per customer?", QueryRoute.SQL_ANALYTICS),
        ("Show the top 10 customers by revenue", QueryRoute.SQL_ANALYTICS),
        ("Show me the network topology diagram", QueryRoute.VISUAL_SEARCH),
        ("Which slide has the architecture diagram?", QueryRoute.VISUAL_SEARCH),
        ("Find the chart of quarterly growth", QueryRoute.VISUAL_SEARCH),
        ("What does the figure on page 7 show?", QueryRoute.VISUAL_SEARCH),
        ("How many discounts exceeded 20% and what does the discount policy allow?", QueryRoute.MULTI_HOP_HYBRID),
        ("Compare total EMEA revenue with the revenue recognition policy", QueryRoute.MULTI_HOP_HYBRID),
        ("What is our churn rate and does it comply with the SLA guarantees?", QueryRoute.MULTI_HOP_HYBRID),
    ],
)
async def test_rule_based_routing(settings: Settings, query: str, expected: QueryRoute) -> None:
    decision = await QueryRouter(settings).route(query)

    assert decision.route is expected
    assert decision.classifier == "rules"
    assert 0.0 <= decision.confidence <= 1.0


async def test_query_image_routes_to_visual_search(settings: Settings) -> None:
    decision = await QueryRouter(settings).route("Where is this rack installed?", has_query_image=True)

    assert decision.route is QueryRoute.VISUAL_SEARCH


async def test_image_only_query(settings: Settings) -> None:
    decision = await QueryRouter(settings).route(None, has_query_image=True)

    assert (decision.route, decision.confidence) == (QueryRoute.VISUAL_SEARCH, 1.0)


async def test_empty_query_without_image_is_rejected(settings: Settings) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        await QueryRouter(settings).route("   ")


async def test_rule_based_multi_hop_plan_splits_engines(settings: Settings) -> None:
    query = "How many refunds were issued last quarter and what does the refund policy require?"

    decision = await QueryRouter(settings).route(query)

    assert decision.route is QueryRoute.MULTI_HOP_HYBRID
    assert decision.plan is not None
    sql_parts = decision.plan.for_engine("sql")
    doc_parts = decision.plan.for_engine("hybrid_search")
    assert len(sql_parts) == 1 and "refunds" in sql_parts[0].question.lower()
    assert len(doc_parts) == 1 and "policy" in doc_parts[0].question.lower()
    assert all(part.question.endswith("?") for part in decision.plan.sub_queries)


async def test_llm_routing_is_used_when_available(settings: Settings) -> None:
    llm = ScriptedLLM(
        parses=[RouteClassification(route=QueryRoute.SQL_ANALYTICS, rationale="aggregation", confidence=0.91)]
    )

    decision = await QueryRouter(settings, llm=llm).route("Tally invoices by month")

    assert decision.route is QueryRoute.SQL_ANALYTICS
    assert (decision.classifier, decision.confidence, decision.rationale) == ("llm", 0.91, "aggregation")
    assert decision.plan is None
    call = llm.parse_calls[0]
    assert call["schema"] is RouteClassification
    assert "Tally invoices by month" in call["prompt"]
    assert "multi_hop_hybrid" in call["system"]


async def test_llm_multi_hop_plan_is_preserved(settings: Settings) -> None:
    classification = RouteClassification(
        route=QueryRoute.MULTI_HOP_HYBRID,
        confidence=0.8,
        sub_queries=[
            SubQuery(question="What was Q3 EMEA revenue?", engine="sql"),
            SubQuery(question="What does the revenue recognition policy require?", engine="hybrid_search"),
        ],
    )

    decision = await QueryRouter(settings, llm=ScriptedLLM(parses=[classification])).route("Q3 revenue vs policy")

    assert decision.plan is not None
    assert [sub.question for sub in decision.plan.for_engine("sql")] == ["What was Q3 EMEA revenue?"]
    assert decision.plan.for_engine("hybrid_search")[0].question.startswith("What does the revenue recognition")


async def test_multi_hop_without_usable_sub_queries_falls_back_to_rules(settings: Settings) -> None:
    single_engine = RouteClassification(
        route=QueryRoute.MULTI_HOP_HYBRID,
        sub_queries=[SubQuery(question="only sql", engine="sql")],
    )

    decision = await QueryRouter(settings, llm=ScriptedLLM(parses=[single_engine])).route(
        "How many seats are licensed and what does the licence allow?"
    )

    assert decision.classifier == "llm"
    assert decision.plan is not None
    assert {sub.engine for sub in decision.plan.sub_queries} == {"sql", "hybrid_search"}


async def test_router_falls_back_when_llm_fails(settings: Settings) -> None:
    llm = ScriptedLLM(parses=[LLMError("503 upstream unavailable")])

    decision = await QueryRouter(settings, llm=llm).route("Total revenue by region")

    assert decision.route is QueryRoute.SQL_ANALYTICS
    assert decision.classifier == "rules"
    assert "503 upstream unavailable" in decision.rationale


def test_routing_decision_rejects_plan_for_single_engine_routes() -> None:
    plan = SubQueryPlan(sub_queries=[SubQuery(question="q", engine="sql")])

    with pytest.raises(ValueError, match="only MULTI_HOP_HYBRID"):
        RoutingDecision(route=QueryRoute.DOC_SEARCH, plan=plan)


def test_sub_query_plan_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="unique per engine"):
        SubQueryPlan(
            sub_queries=[SubQuery(question="Same", engine="sql"), SubQuery(question="same", engine="sql")]
        )


# =============================================================================
# SQL agent
# =============================================================================


@pytest.fixture
def warehouse(settings: Settings) -> Settings:
    with duckdb.connect(str(settings.DUCKDB_PATH)) as connection:
        connection.execute(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name VARCHAR, region VARCHAR);
            INSERT INTO customers VALUES (1, 'Acme', 'EMEA'), (2, 'Globex', 'APAC'), (3, 'Initech', 'EMEA');
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                                 amount DECIMAL(10, 2), ordered_on DATE);
            INSERT INTO orders VALUES (10, 1, 120.50, DATE '2024-01-05'), (11, 1, 80.00, DATE '2024-02-10'),
                                      (12, 2, 45.25, DATE '2024-02-11'), (13, 3, 300.00, DATE '2024-03-01');
            """
        )
    return settings


async def test_sql_agent_happy_path(warehouse: Settings) -> None:
    llm = ScriptedLLM(
        parses=[
            GeneratedSQL(
                sql="SELECT c.region, sum(o.amount) AS revenue FROM orders o "
                "JOIN customers c ON c.id = o.customer_id GROUP BY c.region ORDER BY revenue DESC",
                explanation="revenue per region",
            )
        ]
    )

    result = await SQLAgent(warehouse, llm=llm).answer("What is total revenue per region?")

    assert result.result.rows[0]["region"] == "EMEA"
    assert result.sql.endswith("LIMIT 100")
    assert result.corrected is False
    assert [attempt.error for attempt in result.attempts] == [None]
    assert set(result.tables) == {"customers", "orders"}
    prompt = llm.parse_calls[0]["prompt"]
    assert "CREATE TABLE orders" in prompt and "What is total revenue per region?" in prompt
    assert "Return exactly one SELECT statement" in llm.parse_calls[0]["system"]


async def test_sql_agent_self_corrects_after_execution_error(warehouse: Settings) -> None:
    llm = ScriptedLLM(
        parses=[
            GeneratedSQL(sql="SELECT total_amount FROM orders"),  # no such column
            GeneratedSQL(sql="SELECT sum(amount) AS total FROM orders"),
        ]
    )

    result = await SQLAgent(warehouse, llm=llm).answer("What is the total order amount?")

    assert result.corrected is True
    assert result.result.rows == [{"total": pytest.approx(545.75)}]
    assert len(result.attempts) == 2
    assert "total_amount" in (result.attempts[0].error or "")
    correction_prompt = llm.parse_calls[1]["prompt"]
    assert "SELECT total_amount FROM orders" in correction_prompt
    assert "BinderException" in correction_prompt
    assert "corrected single SELECT" in correction_prompt


async def test_sql_agent_self_corrects_after_validation_rejection(warehouse: Settings) -> None:
    llm = ScriptedLLM(
        parses=[
            GeneratedSQL(sql="DROP TABLE orders"),
            GeneratedSQL(sql="SELECT count(*) AS n FROM orders"),
        ]
    )

    result = await SQLAgent(warehouse, llm=llm).answer("How many orders are there?")

    assert result.corrected is True
    assert result.result.rows == [{"n": 4}]
    assert "UnsafeSQLError" in (result.attempts[0].error or "")
    assert duckdb.connect(str(warehouse.DUCKDB_PATH), read_only=True).execute(
        "SELECT count(*) FROM orders"
    ).fetchone() == (4,)


async def test_sql_agent_gives_up_after_one_correction(warehouse: Settings) -> None:
    llm = ScriptedLLM(
        parses=[GeneratedSQL(sql="SELECT nope FROM orders"), GeneratedSQL(sql="SELECT still_nope FROM orders")]
    )
    agent = SQLAgent(warehouse, llm=llm)

    with pytest.raises(SQLAgentError, match="after a correction attempt") as error:
        await agent.answer("Broken question")

    assert "still_nope" in str(error.value) or "still_nope" in str(error.value.__cause__)
    assert len(llm.parse_calls) == 2


async def test_sql_agent_requires_an_llm(warehouse: Settings) -> None:
    with pytest.raises(SQLAgentError, match="no LLM is configured"):
        await SQLAgent(warehouse).answer("How many orders?")


async def test_sql_agent_without_tables(settings: Settings) -> None:
    agent = SQLAgent(settings, llm=ScriptedLLM(parses=[GeneratedSQL(sql="SELECT 1")]))

    with pytest.raises(SQLAgentError, match="no tables"):
        await agent.answer("How many orders?")


async def test_sql_agent_reports_generation_failure(warehouse: Settings) -> None:
    agent = SQLAgent(warehouse, llm=ScriptedLLM(parses=[LLMError("rate limited")]))

    with pytest.raises(SQLAgentError, match="SQL generation failed: rate limited"):
        await agent.answer("How many orders?")


async def test_schema_selection_and_prompt(warehouse: Settings) -> None:
    documents = await SchemaIndexer(warehouse).index()

    assert [doc.table_name for doc in select_relevant_tables(documents, "anything", 10)] == ["customers", "orders"]
    narrowed = select_relevant_tables(documents, "how many orders", 1)
    assert [doc.table_name for doc in narrowed] == ["orders"]

    prompt = render_schema_prompt(documents)
    assert "### Table `main.orders`" in prompt
    assert "CREATE TABLE orders" in prompt
    assert "orders(customer_id) → customers(id)" in prompt
    assert render_schema_prompt([]) == "No tables are available."


# =============================================================================
# Orchestrator
# =============================================================================


@pytest.fixture
async def search(settings: Settings) -> AsyncIterator[HybridSearchCoordinator]:
    store = VectorStore(settings, text_embedder=HashingTextEmbedder(), visual_embedder=ColorClipEmbedder())
    try:
        chunks = corpus(settings)
        await store.upsert_chunks(chunks, tenant_id=TENANT)
        bm25 = BM25Index(settings)
        await bm25.build_index(chunks, tenant_id=TENANT)
        yield HybridSearchCoordinator(store, bm25, settings)
    finally:
        await store.close()


def orchestrator(
    search: HybridSearchCoordinator,
    settings: Settings,
    llm: ScriptedLLM | None,
    *,
    route_with_llm: bool = False,
    **kwargs: Any,
) -> RAGOrchestrator:
    """Rule-based routing by default so scripted LLM responses cover only the step under test."""
    router = QueryRouter(settings, llm=llm if route_with_llm else None)
    return RAGOrchestrator(search, settings, llm=llm, router=router, **kwargs)


async def test_doc_search_end_to_end(search: HybridSearchCoordinator, settings: Settings) -> None:
    llm = ScriptedLLM(generations=["Employees get 25 vacation days [Doc: c-hr]."])

    response = await orchestrator(search, settings, llm).answer(
        "What is our vacation policy?", tenant_id=TENANT
    )

    assert isinstance(response, AgentResponse)
    assert response.route_taken is QueryRoute.DOC_SEARCH
    assert response.answer == "Employees get 25 vacation days [Doc: c-hr]."
    assert response.sql_executed is None and response.sql_results is None
    # A document search may also surface a figure; the policy passage must lead.
    assert response.citations[0].chunk_id == "c-hr"
    assert {citation.kind for citation in response.citations} <= {"document", "image"}
    assert response.execution_time_ms > 0
    assert response.warnings == []

    call = llm.generate_calls[0]
    assert call["system"] is GENERATION_SYSTEM_PROMPT
    assert "Never rely on outside knowledge" in call["system"]
    context_text = call["blocks"][0]["text"]
    assert "=== DOCUMENT PASSAGES ===" in context_text
    assert "vacation" in context_text.lower()
    assert call["blocks"][-1]["text"] == "Question: What is our vacation policy?"


async def test_sql_analytics_end_to_end(search: HybridSearchCoordinator, warehouse: Settings) -> None:
    llm = ScriptedLLM(
        parses=[GeneratedSQL(sql="SELECT count(*) AS orders FROM orders")],
        generations=["There are 4 orders [SQL: result 1]."],
    )

    response = await orchestrator(search, warehouse, llm).answer("How many orders are there?", tenant_id=TENANT)

    assert response.route_taken is QueryRoute.SQL_ANALYTICS
    assert response.sql_executed == "SELECT COUNT(*) AS orders FROM orders LIMIT 100"
    assert response.sql_results is not None
    assert response.sql_results["rows"] == [{"orders": 4}]
    assert [citation.key for citation in response.citations] == ["S1"]
    assert "| orders |" in llm.generate_calls[0]["blocks"][0]["text"]
    assert response.answer == "There are 4 orders [SQL: result 1]."


async def test_sql_route_that_falls_back_reports_the_route_that_answered(
    search: HybridSearchCoordinator, settings: Settings
) -> None:
    """A fallback must not be reported as a SQL answer: the evidence came from the documents.

    ``settings`` has no warehouse tables, so the SQL route cannot produce anything and
    _dispatch answers from the documents instead.
    """
    llm = ScriptedLLM(generations=["The handbook gives 25 days [Doc: c-hr]."])

    response = await orchestrator(search, settings, llm).answer(
        "How many orders did EMEA close last quarter?", tenant_id=TENANT
    )

    assert response.route_taken is QueryRoute.DOC_SEARCH, "the documents answered, not SQL"
    assert response.sql_executed is None and response.sql_results is None
    assert any("fell back to document search" in warning for warning in response.warnings)
    assert any("has no tables" in warning for warning in response.warnings)


async def test_multi_hop_runs_both_engines(search: HybridSearchCoordinator, warehouse: Settings) -> None:
    classification = RouteClassification(
        route=QueryRoute.MULTI_HOP_HYBRID,
        confidence=0.9,
        sub_queries=[
            SubQuery(question="What is the total order amount?", engine="sql"),
            SubQuery(question="What does the vacation policy say?", engine="hybrid_search"),
        ],
    )
    llm = ScriptedLLM(
        parses=[classification, GeneratedSQL(sql="SELECT sum(amount) AS total FROM orders")],
        generations=["Total is 545.75 [SQL: result 1]; policy says 25 days [Doc: c-hr]."],
    )

    response = await orchestrator(search, warehouse, llm, route_with_llm=True).answer(
        "What is the total order amount and what does the vacation policy say?", tenant_id=TENANT
    )

    assert response.route_taken is QueryRoute.MULTI_HOP_HYBRID
    # model_dump(mode="json") renders DuckDB DECIMAL as a string to preserve exactness.
    assert response.sql_results["rows"] == [{"total": "545.75"}]  # type: ignore[index]
    kinds = {citation.kind for citation in response.citations}
    assert {"sql", "document"} <= kinds, "both engines must contribute evidence"
    # The SQL engine receives its own sub-query, not the whole question.
    assert llm.parse_calls[1]["prompt"].endswith("Question: What is the total order amount?")
    context_text = llm.generate_calls[0]["blocks"][0]["text"]
    assert context_text.index("=== STRUCTURED SQL RESULTS ===") < context_text.index("=== DOCUMENT PASSAGES ===")


async def test_visual_search_attaches_images(search: HybridSearchCoordinator, settings: Settings) -> None:
    llm = ScriptedLLM(generations=["The red chart shows revenue [Image: red.png]."])

    response = await orchestrator(search, settings, llm).answer(
        "Show me the red revenue chart figure", tenant_id=TENANT
    )

    assert response.route_taken is QueryRoute.VISUAL_SEARCH
    assert response.retrieved_images
    image = response.retrieved_images[0]
    assert image.media_type == "image/png"
    assert image.rel_path.startswith("extracted/")
    assert len(image.data) > 100
    blocks = llm.generate_calls[0]["blocks"]
    assert any(block.get("type") == "image" and block["source"]["type"] == "base64" for block in blocks)


async def test_query_image_search(search: HybridSearchCoordinator, settings: Settings) -> None:
    llm = ScriptedLLM(generations=["That looks like the network topology diagram [Image: blue.png]."])

    response = await orchestrator(search, settings, llm).answer(
        None, tenant_id=TENANT, query_image=Image.new("RGB", (32, 32), "blue")
    )

    assert response.route_taken is QueryRoute.VISUAL_SEARCH
    assert response.retrieved_images[0].rel_path == "extracted/doc-img/blue.png"
    assert llm.generate_calls[0]["blocks"][-1]["text"] == "Question: Describe the attached image."


async def test_openai_provider_uses_image_url_blocks(search: HybridSearchCoordinator, settings: Settings) -> None:
    llm = ScriptedLLM(generations=["ok"], provider="openai")

    await orchestrator(search, settings, llm).answer("Show me the red chart figure", tenant_id=TENANT)

    blocks = llm.generate_calls[0]["blocks"]
    assert any(block.get("type") == "image_url" for block in blocks)
    assert all(block.get("type") != "image" for block in blocks)
    url = next(block["image_url"]["url"] for block in blocks if block.get("type") == "image_url")
    assert url.startswith("data:image/png;base64,")


async def test_retrieval_failure_is_reported_not_fatal(settings: Settings) -> None:
    class BrokenSearch:
        async def search(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("qdrant unreachable")

    llm = ScriptedLLM(generations=["unused"])
    pipeline = RAGOrchestrator(BrokenSearch(), settings, llm=llm, router=QueryRouter(settings))  # type: ignore[arg-type]
    response = await pipeline.answer("What is our vacation policy?", tenant_id=TENANT)

    assert response.warnings == ["retrieval failed: RuntimeError: qdrant unreachable"]
    assert response.answer.startswith("I could not find anything")
    assert llm.generate_calls == []


async def test_sql_failure_in_multi_hop_still_answers_from_documents(
    search: HybridSearchCoordinator, settings: Settings
) -> None:
    llm = ScriptedLLM(generations=["Policy says 25 days [Doc: c-hr]."])

    response = await orchestrator(search, settings, llm).answer(
        "How many refunds were issued and what does the vacation policy say?", tenant_id=TENANT
    )

    assert response.route_taken is QueryRoute.MULTI_HOP_HYBRID
    assert response.sql_executed is None
    assert any("sql agent failed" in warning for warning in response.warnings)
    assert response.citations
    assert response.answer == "Policy says 25 days [Doc: c-hr]."


async def test_generation_failure_falls_back_to_evidence(search: HybridSearchCoordinator, settings: Settings) -> None:
    llm = ScriptedLLM(generations=[LLMError("500 from provider")])

    response = await orchestrator(search, settings, llm).answer("What is our vacation policy?", tenant_id=TENANT)

    assert any("generation failed: 500 from provider" in warning for warning in response.warnings)
    assert response.answer.startswith("**No answer was generated.**")
    assert "[Doc:" in response.answer or "[Table:" in response.answer
    assert len(response.answer) < 2000, "the fallback must summarise the evidence, not dump the whole context"
    assert response.citations


async def test_without_llm_returns_labelled_evidence(search: HybridSearchCoordinator, settings: Settings) -> None:
    response = await RAGOrchestrator(search, settings).answer("What is our vacation policy?", tenant_id=TENANT)

    assert response.route_taken is QueryRoute.DOC_SEARCH
    assert any("no LLM is configured" in warning for warning in response.warnings)
    assert response.answer.startswith("**No answer was generated.**")
    assert response.citations


async def test_empty_workspace(search: HybridSearchCoordinator, settings: Settings) -> None:
    response = await RAGOrchestrator(search, settings, llm=ScriptedLLM(), router=QueryRouter(settings)).answer(
        "What is our vacation policy?", tenant_id="othertenant"
    )

    assert response.answer == "I could not find anything in this workspace that answers that question."
    assert response.citations == []


# =============================================================================
# LLM clients (real SDKs driven through a mock transport)
# =============================================================================


def anthropic_client(settings: Settings, handler: Any) -> AnthropicLLMClient:
    from anthropic import AsyncAnthropic

    transport = httpx2.MockTransport(handler)
    sdk = AsyncAnthropic(api_key="test-key", http_client=httpx2.AsyncClient(transport=transport))
    return AnthropicLLMClient(settings, client=sdk)


def anthropic_message(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


async def test_anthropic_generate_request_shape(settings: Settings) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx2.Response(200, json=anthropic_message("Grounded answer [Doc: a.pdf]"))

    client = anthropic_client(settings, handler)
    answer = await client.generate(
        system="system rules",
        blocks=[{"type": "text", "text": "context"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}}],
    )

    assert answer == "Grounded answer [Doc: a.pdf]"
    assert httpx2.URL(captured["url"]).path == "/v1/messages"
    assert captured["headers"]["x-api-key"] == "test-key"
    assert "server-side-fallback-2026-07-01" in captured["headers"]["anthropic-beta"]
    body = captured["body"]
    assert body["model"] == "claude-opus-5"
    assert body["system"] == "system rules"
    assert body["fallbacks"] == "default"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["max_tokens"] == settings.LLM_MAX_TOKENS
    assert [block["type"] for block in body["messages"][0]["content"]] == ["text", "image"]


async def test_anthropic_refusal_is_raised(settings: Settings) -> None:
    client = anthropic_client(
        settings, lambda request: httpx2.Response(200, json=anthropic_message("", stop_reason="refusal"))
    )

    with pytest.raises(LLMRefusalError, match="declined"):
        await client.generate(system="s", blocks=[{"type": "text", "text": "c"}])


async def test_anthropic_api_error_is_wrapped(settings: Settings) -> None:
    client = anthropic_client(
        settings, lambda request: httpx2.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}})
    )

    with pytest.raises(LLMError, match="anthropic generation failed"):
        await client.generate(system="s", blocks=[{"type": "text", "text": "c"}])


async def test_anthropic_structured_parse(settings: Settings) -> None:
    captured: dict[str, Any] = {}
    payload = {"route": "sql_analytics", "rationale": "counts", "confidence": 0.8, "sub_queries": []}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["body"] = json.loads(request.content)
        return httpx2.Response(200, json=anthropic_message(json.dumps(payload)))

    classification = await anthropic_client(settings, handler).parse(
        system="router rules", prompt="Count invoices", schema=RouteClassification
    )

    assert classification.route is QueryRoute.SQL_ANALYTICS
    assert classification.confidence == 0.8
    assert captured["body"]["output_config"]["format"]["type"] == "json_schema"
    assert captured["body"]["max_tokens"] == settings.LLM_STRUCTURED_MAX_TOKENS


async def test_openai_generate_request_shape(tmp_path: Path) -> None:
    from openai import AsyncOpenAI

    settings = Settings(DATA_DIR=tmp_path / "data", LLM_PROVIDER="openai", LLM_MODEL="test-gpt")
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "test-gpt",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "answer"}}
                ],
            },
        )

    sdk = AsyncOpenAI(api_key="test-key", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    client = OpenAILLMClient(settings, client=sdk)

    answer = await client.generate(system="system rules", blocks=[{"type": "text", "text": "context"}])

    assert answer == "answer"
    assert httpx2.URL(captured["url"]).path.endswith("/chat/completions")
    assert captured["body"]["model"] == "test-gpt"
    assert captured["body"]["messages"][0] == {"role": "system", "content": "system rules"}
    assert captured["body"]["max_completion_tokens"] == settings.LLM_MAX_TOKENS


# --- local, OpenAI-compatible servers (Ollama, LM Studio) --------------------


def local_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        DATA_DIR=tmp_path / "data",
        LLM_PROVIDER="openai",
        LLM_MODEL="qwen2.5:7b",
        OPENAI_BASE_URL="http://localhost:11434/v1",
        **overrides,
    )


def openai_client(settings: Settings, handler: Any) -> OpenAILLMClient:
    from openai import AsyncOpenAI

    sdk = AsyncOpenAI(api_key="unused", base_url=settings.OPENAI_BASE_URL,
                      http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    return OpenAILLMClient(settings, client=sdk)


def chat_completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "qwen2.5:7b",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
    }


async def test_local_model_gets_plain_text_and_no_images(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx2.Response(200, json=chat_completion("Revenue grew 12% [Doc: report.pdf]."))

    settings = local_settings(tmp_path)
    client = openai_client(settings, handler)

    answer = await client.generate(
        system="rules",
        blocks=[
            {"type": "text", "text": "=== DOCUMENT PASSAGES ==="},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            {"type": "text", "text": "Question: how did revenue change?"},
        ],
    )

    assert client.is_local is True
    assert answer.startswith("Revenue grew 12%")
    assert captured["url"].startswith("http://localhost:11434/v1")
    content = captured["body"]["messages"][1]["content"]
    assert isinstance(content, str), "local models take a plain string, not a block list"
    assert "=== DOCUMENT PASSAGES ===" in content and "Question: how did revenue change?" in content
    assert "[1 image(s) not shown" in content


async def test_local_model_falls_back_to_json_when_schemas_are_unsupported(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        calls.append(body)
        if "response_format" in body:  # the schema-constrained attempt
            return httpx2.Response(400, json={"error": {"message": "response_format json_schema not supported"}})
        return httpx2.Response(
            200,
            json=chat_completion('Sure!\n```json\n{"sql": "SELECT count(*) AS n FROM orders", "explanation": "counts"}\n```'),
        )

    generated = await openai_client(local_settings(tmp_path), handler).parse(
        system="write duckdb sql", prompt="how many orders?", schema=GeneratedSQL
    )

    assert generated.sql == "SELECT count(*) AS n FROM orders"
    assert len(calls) == 2, "it should retry once without the schema"
    assert "response_format" not in calls[1]
    assert "JSON only" in calls[1]["messages"][0]["content"]


async def test_local_model_reports_unusable_json(tmp_path: Path) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if "response_format" in json.loads(request.content):
            return httpx2.Response(400, json={"error": {"message": "unsupported"}})
        return httpx2.Response(200, json=chat_completion("I think the answer is 42."))

    with pytest.raises(LLMError, match="did not return valid GeneratedSQL JSON"):
        await openai_client(local_settings(tmp_path), handler).parse(
            system="s", prompt="p", schema=GeneratedSQL
        )


async def test_hosted_openai_keeps_block_content_and_strict_schemas(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["body"] = json.loads(request.content)
        return httpx2.Response(200, json=chat_completion("ok"))

    settings = Settings(DATA_DIR=tmp_path / "data", LLM_PROVIDER="openai", LLM_MODEL="gpt-4o-mini")
    from openai import AsyncOpenAI

    sdk = AsyncOpenAI(api_key="k", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    client = OpenAILLMClient(settings, client=sdk)

    await client.generate(system="rules", blocks=[{"type": "text", "text": "hello"}])

    assert client.is_local is False
    assert isinstance(captured["body"]["messages"][1]["content"], list)


def test_openai_requires_an_explicit_model(tmp_path: Path) -> None:
    settings = Settings(DATA_DIR=tmp_path / "data", LLM_PROVIDER="openai")

    with pytest.raises(LLMUnavailableError, match="set LLM_MODEL"):
        OpenAILLMClient(settings)


def test_llm_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = {"DATA_DIR": tmp_path / "data"}
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert build_llm_client(Settings(**base, LLM_PROVIDER="none")) is None
    assert build_llm_client(Settings(**base, LLM_PROVIDER="auto")) is None

    anthropic_configured = build_llm_client(Settings(**base, LLM_PROVIDER="auto", ANTHROPIC_API_KEY="sk-test"))
    assert anthropic_configured is not None
    assert (anthropic_configured.provider, anthropic_configured.model) == ("anthropic", "claude-opus-5")

    openai_configured = build_llm_client(
        Settings(**base, LLM_PROVIDER="auto", OPENAI_API_KEY="sk-test", LLM_MODEL="test-gpt")
    )
    assert openai_configured is not None
    assert (openai_configured.provider, openai_configured.model) == ("openai", "test-gpt")

    pinned = build_llm_client(Settings(**base, LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="k", LLM_MODEL="claude-sonnet-5"))
    assert pinned is not None and pinned.model == "claude-sonnet-5"


async def test_orchestrator_uses_configured_client_when_none_injected(
    search: HybridSearchCoordinator, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = Settings(DATA_DIR=tmp_path / "data2", LLM_PROVIDER="auto", RERANKER_ENABLED=False)

    pipeline = RAGOrchestrator(search, settings)

    assert pipeline._llm is None  # no credentials -> generation disabled, rules routing
    assert isinstance(await asyncio.wait_for(pipeline._router.route("Total revenue"), 5), RoutingDecision)
