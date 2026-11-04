"""API v1: ingestion, querying (JSON or SSE) and health."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import os
import re
import tempfile
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

import duckdb
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError

from app.agent.schemas import ChatTurn
from app.api.dependencies import ComponentsDep, OrchestratorDep, SettingsDep
from app.api.schemas import (
    DEFAULT_TENANT_ID,
    DocumentSummary,
    DocumentsResponse,
    HealthResponse,
    IngestResponse,
    Modality,
    QueryRequest,
    QueryResponse,
    StreamChunk,
)
from app.core.config import Settings
from app.core.database import connect_read_only, database_lock
from app.core.logging import get_logger
from app.ingestion.doc_loader import PDF_EXTENSIONS
from app.ingestion.image_loader import IMAGE_EXTENSIONS
from app.ingestion.models import Chunk, IngestionError, UnsupportedFileTypeError
from app.ingestion.tabular_loader import TABULAR_EXTENSIONS
from app.retrieval.models import validate_tenant_id

logger = get_logger(__name__)

router = APIRouter()

MODALITIES: dict[str, Modality] = {
    **{extension: "document" for extension in PDF_EXTENSIONS},
    **{extension: "tabular" for extension in TABULAR_EXTENSIONS},
    **{extension: "image" for extension in IMAGE_EXTENSIONS},
}
SUPPORTED_EXTENSIONS = tuple(sorted(MODALITIES))
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_FILENAME_CHARS = 120


# =============================================================================
# Ingestion
# =============================================================================


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest(
    components: ComponentsDep,
    file: Annotated[UploadFile, File(description=f"One of: {', '.join(SUPPORTED_EXTENSIONS)}")],
    tenant_id: Annotated[str, Form()] = DEFAULT_TENANT_ID,
) -> IngestResponse:
    """Store an upload, parse it with the matching loader and index the chunks."""
    tenant = _validated_tenant(tenant_id)
    filename = safe_filename(file.filename or "")
    modality = MODALITIES.get(Path(filename).suffix.lower())
    if modality is None:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"unsupported file type {Path(filename).suffix or filename!r}; "
            f"expected one of {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    settings = components.settings
    stored = await _store_upload(file, settings.UPLOADS_DIR / tenant / filename, settings.UPLOAD_MAX_BYTES)
    warnings_out: list[str] = []
    tables_created = 0

    try:
        if modality == "document":
            chunks = await components.pdf_loader.load(stored)
        elif modality == "image":
            chunks = [await components.image_loader.load(stored)]
        else:
            result = await components.tabular_loader.load(stored)
            chunks = [result.chunk]
            tables_created = 1
            schema_chunks = [document.to_chunk() for document in await components.schema_indexer.index()]
            chunks.extend(schema_chunks)
    except UnsupportedFileTypeError as exc:
        stored.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from exc
    except IngestionError as exc:
        stored.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    if not chunks:
        warnings_out.append(f"{filename} produced no indexable content")
        return IngestResponse(
            doc_id="", filename=filename, modality=modality, chunks_created=0, tables_created=tables_created,
            warnings=warnings_out,
        )

    doc_id = str(chunks[0].metadata.get("doc_id") or "")
    await _index_chunks(components, chunks, tenant_id=tenant, doc_id=doc_id)
    logger.info(
        "ingested",
        extra={"tenant_id": tenant, "file": filename, "modality": modality, "chunks": len(chunks)},
    )
    return IngestResponse(
        doc_id=doc_id,
        filename=filename,
        modality=modality,
        chunks_created=len(chunks),
        tables_created=tables_created,
        warnings=warnings_out,
    )


async def _index_chunks(components: ComponentsDep, chunks: list[Chunk], *, tenant_id: str, doc_id: str) -> None:
    """Replace any previous version of the document in both indexes, then insert."""
    if doc_id:
        await components.vector_store.delete_document(tenant_id=tenant_id, doc_id=doc_id)
        await components.bm25_index.delete_document(tenant_id=tenant_id, doc_id=doc_id)
    await components.vector_store.upsert_chunks(chunks, tenant_id=tenant_id)
    await components.bm25_index.add_documents(chunks, tenant_id=tenant_id)


async def _store_upload(file: UploadFile, destination: Path, max_bytes: int) -> Path:
    """Stream the upload to a temporary file, then move it into place atomically.

    The size cap is enforced while streaming, so an oversized upload never lands
    on disk in full, and readers never observe a partially written file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temporary_name = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.", suffix=".part")
    temporary = Path(temporary_name)
    total = 0
    try:
        with os.fdopen(handle_fd, "wb") as handle:
            while payload := await file.read(_UPLOAD_CHUNK_BYTES):
                total += len(payload)
                if total > max_bytes:
                    raise HTTPException(
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"file exceeds the {max_bytes} byte upload limit",
                    )
                await asyncio.to_thread(handle.write, payload)
            handle.flush()
            os.fsync(handle.fileno())
        if not total:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail="uploaded file is empty")
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def safe_filename(raw: str) -> str:
    """Strip directories and unsafe characters so an upload cannot escape the uploads folder."""
    name = _SAFE_FILENAME.sub("_", Path(raw).name.strip()).lstrip(".")
    if not name or name in {"_", "."}:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail="a filename is required")
    if len(name) > _MAX_FILENAME_CHARS:
        suffix = Path(name).suffix[:16]
        name = name[: _MAX_FILENAME_CHARS - len(suffix)] + suffix
    return name


# =============================================================================
# Query
# =============================================================================


@router.post("/query", response_model=QueryResponse, responses={200: {"content": {"text/event-stream": {}}}})
async def query(request: QueryRequest, orchestrator: OrchestratorDep) -> Any:
    """Answer a question. With ``stream=true`` the answer arrives as server-sent events."""
    tenant = _validated_tenant(request.tenant_id)
    question = request.query.strip()
    image = _decode_query_image(request.query_image_base64)
    if not question and image is None:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, detail="provide a query, a query_image_base64, or both"
        )
    history: list[ChatTurn] | None = request.chat_history or None

    if not request.stream:
        response = await orchestrator.answer(
            question or None,
            tenant_id=tenant,
            query_image=image,
            doc_ids=request.doc_ids,
            top_k=request.top_k,
            chat_history=history,
        )
        return QueryResponse.from_agent_response(response)

    async def events() -> AsyncIterator[str]:
        async for event in orchestrator.answer_stream(
            question or None,
            tenant_id=tenant,
            query_image=image,
            doc_ids=request.doc_ids,
            top_k=request.top_k,
            chat_history=history,
        ):
            yield StreamChunk(event=event.type, data=event.data).to_sse()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _decode_query_image(encoded: str | None) -> Image.Image | None:
    if not encoded:
        return None
    payload = encoded.split(",", 1)[1] if encoded.startswith("data:") else encoded
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=f"query_image_base64 is not valid base64: {exc}") from exc
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                return image.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, detail=f"query image is too large: {exc}") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=f"query image could not be decoded: {exc}") from exc


# =============================================================================
# Health
# =============================================================================


# Index metadata -> the UI's modality labels. Unknown kinds pass through unchanged.
_MODALITY_BY_SOURCE_TYPE = {"pdf": "document", "image": "image", "tabular": "tabular", "sql_schema": "tabular"}


@router.get("/documents", response_model=DocumentsResponse)
async def documents(components: ComponentsDep, tenant_id: str = DEFAULT_TENANT_ID) -> DocumentsResponse:
    """List what is indexed, so a caller can scope a query to a subset of it."""
    tenant = _validated_tenant(tenant_id)
    indexed = await asyncio.to_thread(components.bm25_index.list_documents, tenant)
    return DocumentsResponse(
        documents=[
            DocumentSummary(
                doc_id=document.doc_id,
                filename=document.filename,
                modality=_MODALITY_BY_SOURCE_TYPE.get(document.source_type, document.source_type),
                chunks=document.chunks,
                pages=document.pages,
            )
            for document in indexed
        ]
    )


@router.get("/health", response_model=HealthResponse)
async def health(components: ComponentsDep, settings: SettingsDep) -> HealthResponse:
    """Liveness plus dependency status. Never loads models — it only reports their configuration."""
    vector_store, degraded = await _vector_store_health(components)
    analytics, analytics_degraded = _analytics_health(settings)
    lexical = _lexical_health(components)
    llm = (
        {"configured": True, "provider": components.llm.provider, "model": components.llm.model}
        if components.llm
        else {"configured": False, "provider": None, "model": None}
    )
    return HealthResponse(
        status="degraded" if degraded or analytics_degraded else "ok",
        project=settings.PROJECT_NAME,
        environment="embedded" if settings.QDRANT_USE_EMBEDDED else "server",
        vector_store=vector_store,
        analytics_database=analytics,
        lexical_index=lexical,
        models={
            "text_embedding": settings.TEXT_EMBEDDING_MODEL,
            "image_embedding": settings.IMAGE_EMBEDDING_MODEL,
            "reranker": settings.RERANKER_MODEL if settings.RERANKER_ENABLED else None,
            "loaded": False,
        },
        llm=llm,
    )


async def _vector_store_health(components: ComponentsDep) -> tuple[dict[str, Any], bool]:
    try:
        collections = await components.vector_store.client.get_collections()
        names = sorted(collection.name for collection in collections.collections)
        expected = {components.vector_store.text_collection, components.vector_store.visual_collection}
        return (
            {"connected": True, "collections": names, "initialised": expected.issubset(names)},
            False,
        )
    except Exception as exc:
        logger.warning("vector store health check failed", extra={"error": str(exc)})
        return {"connected": False, "error": f"{type(exc).__name__}: {exc}"}, True


def _analytics_health(settings: Settings) -> tuple[dict[str, Any], bool]:
    database = settings.DUCKDB_PATH
    if not database.is_file():
        return {"connected": False, "tables": 0, "detail": "no analytics database yet"}, False
    try:
        with (
            database_lock(database).read(timeout=5),
            connect_read_only(
                database, memory_limit=settings.SQL_MEMORY_LIMIT, threads=settings.SQL_THREADS
            ) as connection,
        ):
            (tables,) = connection.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchone() or (0,)
        return {"connected": True, "tables": int(tables)}, False
    except (duckdb.Error, TimeoutError, OSError) as exc:
        logger.warning("analytics health check failed", extra={"error": str(exc)})
        return {"connected": False, "error": f"{type(exc).__name__}: {exc}"}, True


def _lexical_health(components: ComponentsDep) -> dict[str, Any]:
    try:
        return {"available": True, "documents": components.bm25_index.count()}
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _validated_tenant(tenant_id: str) -> str:
    try:
        return validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
