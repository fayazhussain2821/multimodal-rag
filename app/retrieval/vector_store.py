"""Qdrant-backed dense and visual vector storage.

Two collections are maintained:

* ``QDRANT_TEXT_COLLECTION`` – every chunk (text, table, and image captions /
  descriptions) embedded with the dense text model;
* ``QDRANT_VISUAL_COLLECTION`` – image chunks embedded with CLIP from their
  pixels, searchable by CLIP text or image queries.

Vector sizes are taken from the embedding models, and an existing collection
whose size or distance disagrees is reported instead of being silently reused.
Points are keyed by ``(tenant_id, chunk_id)`` and every search is pre-filtered
on ``tenant_id``, so tenants can hold identical documents without colliding or
seeing each other's data.

Embedded mode stores data under ``DATA_DIR/qdrant_storage``. Qdrant allows one
client per storage folder, so share a single ``VectorStore`` per process.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from PIL import Image, UnidentifiedImageError
from qdrant_client import AsyncQdrantClient, models

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.ingestion.models import Chunk, ChunkType
from app.retrieval.embeddings import (
    TextEmbedder,
    VisualEmbedder,
    text_embedder_from_settings,
    visual_embedder_from_settings,
)
from app.retrieval.models import RetrievalError, SearchHit, build_payload, point_id, validate_tenant_id

logger = get_logger(__name__)

_INDEXED_KEYWORD_FIELDS = ("doc_id", "type")


class VectorStoreError(RetrievalError):
    """Qdrant or embedding failure, or an incompatible existing collection."""


class VectorStore:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        text_embedder: TextEmbedder | None = None,
        visual_embedder: VisualEmbedder | None = None,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._text_embedder = text_embedder or text_embedder_from_settings(self._settings)
        self._visual_embedder = visual_embedder or visual_embedder_from_settings(self._settings)
        self._client = client or _client_from_settings(self._settings)
        self._initialized = False
        self._init_lock = asyncio.Lock()

    @property
    def text_collection(self) -> str:
        return self._settings.QDRANT_TEXT_COLLECTION

    @property
    def visual_collection(self) -> str:
        return self._settings.QDRANT_VISUAL_COLLECTION

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    async def initialize(self) -> None:
        """Create or validate both collections. Safe to call repeatedly."""
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            text_size, visual_size = await asyncio.gather(
                asyncio.to_thread(self._text_embedder.dimension),
                asyncio.to_thread(self._visual_embedder.dimension),
            )
            await self._ensure_collection(self.text_collection, text_size)
            await self._ensure_collection(self.visual_collection, visual_size)
            self._initialized = True
            logger.info(
                "vector collections ready",
                extra={
                    "text_collection": self.text_collection,
                    "text_dim": text_size,
                    "visual_collection": self.visual_collection,
                    "visual_dim": visual_size,
                    "embedded": self._settings.QDRANT_USE_EMBEDDED,
                },
            )

    async def close(self) -> None:
        await self._client.close()

    async def upsert_chunks(self, chunks: Sequence[Chunk], *, tenant_id: str) -> dict[str, int]:
        """Embed and upsert ``chunks`` for ``tenant_id``.

        Returns the number of points written to each collection. Re-upserting a
        chunk replaces its previous point.
        """
        validate_tenant_id(tenant_id)
        await self.initialize()
        if not chunks:
            return {"text": 0, "visual": 0}

        batch_size = self._settings.EMBEDDING_BATCH_SIZE
        data_dir = self._settings.DATA_DIR
        text_points = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = await asyncio.to_thread(self._text_embedder.embed_documents, [chunk.content for chunk in batch])
            await self._upsert(
                self.text_collection,
                [
                    models.PointStruct(
                        id=point_id(tenant_id, chunk.id), vector=vector, payload=build_payload(chunk, tenant_id, data_dir)
                    )
                    for chunk, vector in zip(batch, vectors, strict=True)
                ],
            )
            text_points += len(batch)

        images = [chunk for chunk in chunks if chunk.type == "image"]
        visual_points = 0
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            vectors = await asyncio.to_thread(self._embed_image_chunks, batch)
            await self._upsert(
                self.visual_collection,
                [
                    models.PointStruct(
                        id=point_id(tenant_id, chunk.id), vector=vector, payload=build_payload(chunk, tenant_id, data_dir)
                    )
                    for chunk, vector in zip(batch, vectors, strict=True)
                ],
            )
            visual_points += len(batch)

        logger.info(
            "chunks upserted",
            extra={"tenant_id": tenant_id, "text_points": text_points, "visual_points": visual_points},
        )
        return {"text": text_points, "visual": visual_points}

    async def search_text(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int,
        doc_ids: Sequence[str] | None = None,
        types: Sequence[ChunkType] | None = None,
    ) -> list[SearchHit]:
        """Dense semantic search over text, table and image-description chunks."""
        query_filter = _search_filter(tenant_id, doc_ids, types)
        _require_query(query)
        await self.initialize()
        vector = await asyncio.to_thread(self._text_embedder.embed_query, query)
        return await self._query(self.text_collection, vector, query_filter, limit, source="dense")

    async def search_visual_by_text(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int,
        doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchHit]:
        """CLIP text-to-image search, optionally dropping hits below ``score_threshold`` cosine similarity."""
        query_filter = _search_filter(tenant_id, doc_ids, None)
        _require_query(query)
        await self.initialize()
        [vector] = await asyncio.to_thread(self._visual_embedder.embed_texts, [query])
        return await self._query(
            self.visual_collection, vector, query_filter, limit, source="visual", score_threshold=score_threshold
        )

    async def search_visual_by_image(
        self, image: Image.Image, *, tenant_id: str, limit: int, doc_ids: Sequence[str] | None = None
    ) -> list[SearchHit]:
        """CLIP image-to-image search."""
        query_filter = _search_filter(tenant_id, doc_ids, None)
        await self.initialize()
        [vector] = await asyncio.to_thread(self._visual_embedder.embed_images, [image])
        return await self._query(self.visual_collection, vector, query_filter, limit, source="visual_image")

    async def delete_document(self, *, tenant_id: str, doc_id: str) -> None:
        """Remove every point of one document for one tenant from both collections."""
        query_filter = _search_filter(tenant_id, [doc_id], None)
        await self.initialize()
        for collection in (self.text_collection, self.visual_collection):
            try:
                await self._client.delete(
                    collection, points_selector=models.FilterSelector(filter=query_filter), wait=True
                )
            except Exception as exc:
                raise VectorStoreError(f"failed to delete doc {doc_id} from {collection}: {exc}") from exc

    async def count(self, collection: str, *, tenant_id: str | None = None) -> int:
        await self.initialize()
        count_filter = _search_filter(tenant_id, None, None) if tenant_id is not None else None
        result = await self._client.count(collection, count_filter=count_filter, exact=True)
        return result.count

    # -- internals ----------------------------------------------------------

    async def _ensure_collection(self, name: str, size: int) -> None:
        try:
            if await self._client.collection_exists(name):
                info = await self._client.get_collection(name)
                params = info.config.params.vectors
                if not isinstance(params, models.VectorParams):
                    raise VectorStoreError(f"collection {name} uses named vectors; expected a single unnamed vector")
                if params.size != size or params.distance != models.Distance.COSINE:
                    raise VectorStoreError(
                        f"collection {name} has size={params.size} distance={params.distance.value}, but the "
                        f"embedding model produces size={size} cosine vectors; re-index into a new collection"
                    )
            else:
                await self._client.create_collection(
                    name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE)
                )
            if not self._settings.QDRANT_USE_EMBEDDED:
                await self._client.create_payload_index(
                    name,
                    "tenant_id",
                    field_schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
                )
                for field_name in _INDEXED_KEYWORD_FIELDS:
                    await self._client.create_payload_index(
                        name, field_name, field_schema=models.PayloadSchemaType.KEYWORD
                    )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"failed to prepare collection {name}: {exc}") from exc

    def _embed_image_chunks(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        images: list[Image.Image] = []
        try:
            for chunk in chunks:
                if chunk.image_path is None:
                    raise VectorStoreError(f"image chunk {chunk.id} has no image_path")
                try:
                    path = self._settings.resolve_data_path(chunk.image_path)
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                except (OSError, ValueError, UnidentifiedImageError) as exc:
                    raise VectorStoreError(f"cannot read image {chunk.image_path} for chunk {chunk.id}: {exc}") from exc
            return self._visual_embedder.embed_images(images)
        finally:
            for image in images:
                image.close()

    async def _upsert(self, collection: str, points: list[models.PointStruct]) -> None:
        try:
            await self._client.upsert(collection, points=points, wait=True)
        except Exception as exc:
            raise VectorStoreError(f"failed to upsert {len(points)} points into {collection}: {exc}") from exc

    async def _query(
        self,
        collection: str,
        vector: list[float],
        query_filter: models.Filter,
        limit: int,
        *,
        source: str,
        score_threshold: float | None = None,
    ) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        try:
            response = await self._client.query_points(
                collection,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            raise VectorStoreError(f"search in {collection} failed: {exc}") from exc
        return [
            SearchHit.from_payload(point.payload or {}, score=float(point.score), source=source)
            for point in response.points
        ]


def _client_from_settings(settings: Settings) -> AsyncQdrantClient:
    if settings.QDRANT_USE_EMBEDDED:
        settings.QDRANT_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
        return AsyncQdrantClient(path=str(settings.QDRANT_STORAGE_PATH))
    api_key = settings.QDRANT_API_KEY.get_secret_value() if settings.QDRANT_API_KEY else None
    return AsyncQdrantClient(
        host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, grpc_port=settings.QDRANT_GRPC_PORT, api_key=api_key
    )


def _search_filter(
    tenant_id: str | None, doc_ids: Sequence[str] | None, types: Sequence[ChunkType] | None
) -> models.Filter:
    conditions: list[Any] = []
    if tenant_id is not None:
        conditions.append(models.FieldCondition(key="tenant_id", match=models.MatchValue(value=validate_tenant_id(tenant_id))))
    if doc_ids is not None:
        if not doc_ids:
            raise ValueError("doc_ids must not be empty when provided")
        conditions.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids))))
    if types is not None:
        if not types:
            raise ValueError("types must not be empty when provided")
        conditions.append(models.FieldCondition(key="type", match=models.MatchAny(any=list(types))))
    return models.Filter(must=conditions)


def _require_query(query: str) -> None:
    if not query or not query.strip():
        raise ValueError("query must not be empty")
