"""Shared ingestion schema.

Every loader emits :class:`Chunk` objects. ``chunk.model_dump()`` yields the
wire format ``{"id", "type", "content", "image_path", "metadata"}``.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ChunkType = Literal["text", "table", "image"]

# Fixed namespace so chunk ids are stable across processes and re-ingestion.
_CHUNK_NAMESPACE = uuid.UUID("6b1f7c2e-4a57-5d0e-9f3b-2c8d1e0a7b44")


class IngestionError(Exception):
    """A source could not be ingested."""


class UnsupportedFileTypeError(IngestionError):
    """The file extension or detected format is not handled by the loader."""


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    type: ChunkType
    content: str = Field(min_length=1)
    image_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _image_path_matches_type(self) -> Self:
        if self.type == "image" and not self.image_path:
            raise ValueError("image chunks require image_path")
        if self.type != "image" and self.image_path is not None:
            raise ValueError(f"{self.type} chunks must not set image_path")
        return self


def stable_chunk_id(*parts: str) -> str:
    """Deterministic UUID (valid as a Qdrant point id) derived from ``parts``."""
    return str(uuid.uuid5(_CHUNK_NAMESPACE, "\x1f".join(parts)))
