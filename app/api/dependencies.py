"""Process-wide singletons and the FastAPI dependencies that expose them.

Embedded Qdrant allows a single client per storage directory, and the embedding,
reranking and Docling models are expensive to load, so every component is built
once in the application lifespan and shared by all requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from app.agent.context_builder import MultimodalContextBuilder
from app.agent.llm import LLMClient, build_llm_client
from app.agent.orchestrator import RAGOrchestrator
from app.agent.router import QueryRouter
from app.agent.sql_agent import SQLAgent
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.ingestion.doc_loader import PDFLoader
from app.ingestion.image_loader import ImageLoader
from app.ingestion.schema_indexer import SchemaIndexer
from app.ingestion.tabular_loader import TabularLoader
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_search import HybridSearchCoordinator
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import VectorStore
from app.sql_engine.executor import AsyncSQLExecutor

logger = get_logger(__name__)


@dataclass(slots=True)
class AppComponents:
    """Everything the API needs, constructed once per process."""

    settings: Settings
    vector_store: VectorStore
    bm25_index: BM25Index
    sql_executor: AsyncSQLExecutor
    schema_indexer: SchemaIndexer
    pdf_loader: PDFLoader
    image_loader: ImageLoader
    tabular_loader: TabularLoader
    search: HybridSearchCoordinator
    orchestrator: RAGOrchestrator
    llm: LLMClient | None

    async def aclose(self) -> None:
        await self.vector_store.close()


def build_components(settings: Settings | None = None) -> AppComponents:
    settings = settings or get_settings()
    vector_store = VectorStore(settings)
    bm25_index = BM25Index(settings)
    sql_executor = AsyncSQLExecutor(settings)
    schema_indexer = SchemaIndexer(settings)
    llm = build_llm_client(settings)
    search = HybridSearchCoordinator(
        vector_store, bm25_index, settings, reranker=CrossEncoderReranker(settings)
    )
    orchestrator = RAGOrchestrator(
        search,
        settings,
        sql_agent=SQLAgent(settings, llm=llm, executor=sql_executor, schema_indexer=schema_indexer),
        router=QueryRouter(settings, llm=llm),
        context_builder=MultimodalContextBuilder(settings),
        llm=llm,
    )
    logger.info(
        "components built",
        extra={"embedded_qdrant": settings.QDRANT_USE_EMBEDDED, "llm": getattr(llm, "provider", None)},
    )
    return AppComponents(
        settings=settings,
        vector_store=vector_store,
        bm25_index=bm25_index,
        sql_executor=sql_executor,
        schema_indexer=schema_indexer,
        pdf_loader=PDFLoader(settings),
        image_loader=ImageLoader(settings),
        tabular_loader=TabularLoader(settings),
        search=search,
        orchestrator=orchestrator,
        llm=llm,
    )


def get_components(request: Request) -> AppComponents:
    components: AppComponents | None = getattr(request.app.state, "components", None)
    if components is None:  # pragma: no cover - only reachable if the lifespan did not run
        raise RuntimeError("application components are not initialised")
    return components


def get_settings_dependency(request: Request) -> Settings:
    return get_components(request).settings


def get_orchestrator(request: Request) -> RAGOrchestrator:
    return get_components(request).orchestrator


def get_vector_store(request: Request) -> VectorStore:
    return get_components(request).vector_store


def get_bm25_index(request: Request) -> BM25Index:
    return get_components(request).bm25_index


def get_sql_executor(request: Request) -> AsyncSQLExecutor:
    return get_components(request).sql_executor


ComponentsDep = Annotated[AppComponents, Depends(get_components)]
SettingsDep = Annotated[Settings, Depends(get_settings_dependency)]
OrchestratorDep = Annotated[RAGOrchestrator, Depends(get_orchestrator)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
BM25IndexDep = Annotated[BM25Index, Depends(get_bm25_index)]
SQLExecutorDep = Annotated[AsyncSQLExecutor, Depends(get_sql_executor)]
