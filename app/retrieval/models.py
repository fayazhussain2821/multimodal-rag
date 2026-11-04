"""Shared retrieval types: tenant validation, point identity, payloads and hits."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.core.files import relative_to_root
from app.ingestion.models import Chunk, ChunkType

_TENANT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}$")
_POINT_NAMESPACE = uuid.UUID("2d8a6f0e-93b1-5c47-8e2a-5f4b7c9d1e03")


class RetrievalError(Exception):
    """A retrieval backend failed or was misconfigured."""


def validate_tenant_id(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not _TENANT_ID.fullmatch(tenant_id):
        raise ValueError(
            f"invalid tenant_id {tenant_id!r}: 1-128 characters of letters, digits and _ . : @ -, "
            "starting with a letter or digit"
        )
    return tenant_id


def point_id(tenant_id: str, chunk_id: str) -> str:
    """Qdrant point id scoped to a tenant, so identical documents in two tenants never collide."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{tenant_id}\x1f{chunk_id}"))


def chunk_rel_path(chunk: Chunk, data_dir: Path) -> str | None:
    """The chunk's artefact path relative to ``DATA_DIR``.

    Image chunks point at their stored image. Other chunks point at their source
    file when it was stored under ``DATA_DIR`` (e.g. an upload); sources that live
    elsewhere have no data-relative path.
    """
    if chunk.image_path:
        return chunk.image_path
    source = chunk.metadata.get("source")
    if not isinstance(source, str) or not source:
        return None
    try:
        return relative_to_root(Path(source), data_dir)
    except ValueError:
        return None


def build_payload(chunk: Chunk, tenant_id: str, data_dir: Path) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "tenant_id": tenant_id,
        "doc_id": chunk.metadata.get("doc_id"),
        "type": chunk.type,
        "parent_section": chunk.metadata.get("parent_section"),
        "rel_path": chunk_rel_path(chunk, data_dir),
        "content": chunk.content,
        "metadata": chunk.metadata,
    }


class IndexedDocument(BaseModel):
    """One ingested file, summarised from the index so a UI can offer it for selection."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    source_type: str
    chunks: int
    pages: int | None = None


class SearchHit(BaseModel):
    """One result from a single retriever; ``score`` is on that retriever's own scale."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    tenant_id: str
    doc_id: str | None
    type: ChunkType
    content: str
    parent_section: str | None
    rel_path: str | None
    metadata: dict[str, Any]
    score: float
    source: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any], *, score: float, source: str) -> SearchHit:
        return cls(
            chunk_id=payload["chunk_id"],
            tenant_id=payload["tenant_id"],
            doc_id=payload.get("doc_id"),
            type=payload["type"],
            content=payload["content"],
            parent_section=payload.get("parent_section"),
            rel_path=payload.get("rel_path"),
            metadata=payload.get("metadata") or {},
            score=score,
            source=source,
        )


class FusedHit(BaseModel):
    """A chunk after Reciprocal Rank Fusion, with the 1-based rank and raw score it had in each ranking."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    tenant_id: str
    doc_id: str | None
    type: ChunkType
    content: str
    parent_section: str | None
    rel_path: str | None
    metadata: dict[str, Any]
    score: float
    ranks: dict[str, int]
    source_scores: dict[str, float]
