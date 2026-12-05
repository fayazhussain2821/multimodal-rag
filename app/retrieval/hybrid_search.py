"""Hybrid multimodal search coordinator.

For a text query it runs, concurrently:

* ``dense``        – semantic search over the text collection;
* ``sparse``       – BM25 over the same chunks;
* ``visual``       – CLIP text-to-image search over the visual collection, keeping
  only hits at or above ``VISUAL_TEXT_MIN_SCORE`` so images do not get a fusion
  vote on queries with no visual match.

A query image adds ``visual_image`` (CLIP image-to-image). The rankings are
merged with Reciprocal Rank Fusion into ``hits`` (up to ``FUSION_TOP_K``, 25),
which the cross-encoder then rescores down to ``reranked`` (``RERANK_TOP_K``, 5)
— the list downstream prompt building should use.

If a retriever fails, the others still answer and the failure is reported in
``failed_sources``; only when every retriever fails is an error raised. If the
reranker fails, the fused order passes through and ``rerank_error`` explains why.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Sequence

from PIL import Image
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.bm25_index import BM25Index
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import FusedHit, RetrievalError, SearchHit, validate_tenant_id
from app.retrieval.reranker import CrossEncoderReranker, RerankedHit, passthrough
from app.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


class HybridSearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str | None
    tenant_id: str
    hits: list[FusedHit]
    reranked: list[RerankedHit]
    source_counts: dict[str, int]
    failed_sources: dict[str, str]
    rerank_error: str | None = None


class HybridSearchCoordinator:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        settings: Settings | None = None,
        *,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._bm25 = bm25_index
        self._settings = settings or get_settings()
        self._reranker = reranker or CrossEncoderReranker(self._settings)

    async def search(
        self,
        query: str | None = None,
        *,
        tenant_id: str,
        query_image: Image.Image | None = None,
        doc_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        candidates: int | None = None,
        rerank_top_k: int | None = None,
        include_visual: bool = True,
    ) -> HybridSearchResult:
        validate_tenant_id(tenant_id)
        text = query.strip() if query else ""
        if not text and query_image is None:
            raise ValueError("provide a text query, a query image, or both")
        if doc_ids is not None and not doc_ids:
            raise ValueError("doc_ids must not be empty when provided")
        final_k = top_k if top_k is not None else self._settings.FUSION_TOP_K
        pool = candidates if candidates is not None else max(self._settings.RETRIEVAL_CANDIDATES, final_k)
        if final_k < 1 or pool < 1:
            raise ValueError("top_k and candidates must be at least 1")

        tasks: dict[str, Awaitable[list[SearchHit]]] = {}
        sources = self._settings.RETRIEVAL_SOURCES
        if text:
            if "dense" in sources:
                tasks["dense"] = self._vector_store.search_text(
                    text, tenant_id=tenant_id, limit=pool, doc_ids=doc_ids
                )
            if "sparse" in sources:
                tasks["sparse"] = self._bm25.search(text, pool, tenant_id, doc_ids=doc_ids)
            if include_visual and "visual" in sources:
                tasks["visual"] = self._vector_store.search_visual_by_text(
                    text,
                    tenant_id=tenant_id,
                    limit=pool,
                    doc_ids=doc_ids,
                    score_threshold=self._settings.VISUAL_TEXT_MIN_SCORE,
                )
        if query_image is not None:
            tasks["visual_image"] = self._vector_store.search_visual_by_image(
                query_image, tenant_id=tenant_id, limit=pool, doc_ids=doc_ids
            )

        if not tasks:
            raise ValueError(f"no retriever enabled for this query (RETRIEVAL_SOURCES={sorted(sources)})")

        outcomes = await asyncio.gather(*tasks.values(), return_exceptions=True)
        rankings: dict[str, list[SearchHit]] = {}
        failed: dict[str, str] = {}
        for name, outcome in zip(tasks, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome
                failed[name] = f"{type(outcome).__name__}: {outcome}"
                logger.warning(
                    "retriever failed", extra={"source": name, "tenant_id": tenant_id, "error": failed[name]}
                )
            else:
                rankings[name] = outcome

        if not rankings:
            raise RetrievalError(f"all retrievers failed: {failed}")

        hits = reciprocal_rank_fusion(rankings, k=self._settings.RRF_K, top_k=final_k)
        reranked, rerank_error = await self._rerank(text, hits, rerank_top_k)
        logger.info(
            "hybrid search",
            extra={
                "tenant_id": tenant_id,
                "sources": {name: len(results) for name, results in rankings.items()},
                "failed": sorted(failed),
                "hits": len(hits),
                "reranked": len(reranked),
            },
        )
        return HybridSearchResult(
            query=text or None,
            tenant_id=tenant_id,
            hits=hits,
            reranked=reranked,
            source_counts={name: len(results) for name, results in rankings.items()},
            failed_sources=failed,
            rerank_error=rerank_error,
        )

    async def _rerank(
        self, text: str, hits: list[FusedHit], rerank_top_k: int | None
    ) -> tuple[list[RerankedHit], str | None]:
        limit = rerank_top_k if rerank_top_k is not None else self._settings.RERANK_TOP_K
        try:
            return await self._reranker.rerank(text, hits, top_k=limit), None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            logger.warning("reranker failed; keeping fused order", extra={"error": error})
            return passthrough(hits, limit), error
