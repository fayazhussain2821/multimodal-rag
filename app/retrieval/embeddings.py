"""Embedding backends.

The vector store depends only on the :class:`TextEmbedder` and
:class:`VisualEmbedder` protocols. The production implementations wrap
sentence-transformers: a dense text model (e.g. ``BAAI/bge-m3``) and a CLIP
model (e.g. ``clip-ViT-B-32``) that places text and images in one latent space.
Models load lazily on first use and all vectors are L2-normalised for cosine
similarity. Methods are synchronous and CPU/GPU bound; callers run them in a
worker thread.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from PIL import Image

from app.core.config import Settings
from app.core.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

Vector = list[float]


@runtime_checkable
class TextEmbedder(Protocol):
    model_name: str

    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


@runtime_checkable
class VisualEmbedder(Protocol):
    model_name: str

    def dimension(self) -> int: ...

    def embed_images(self, images: Sequence[Image.Image]) -> list[Vector]: ...

    def embed_texts(self, texts: Sequence[str]) -> list[Vector]: ...


class _LazySentenceTransformer:
    def __init__(self, model_name: str, *, device: str | None, batch_size: int) -> None:
        self.model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model: SentenceTransformer | None = None
        self._dimension: int | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("loading embedding model", extra={"model": self.model_name, "device": self._device})
                    self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    def dimension(self) -> int:
        if self._dimension is None:
            model = self._get_model()
            reported = model.get_embedding_dimension()
            self._dimension = int(reported) if reported else len(self._encode(["dimension probe"])[0])
        return self._dimension

    def _encode(self, inputs: Sequence[object]) -> list[Vector]:
        if not inputs:
            return []
        vectors = self._get_model().encode(
            list(inputs),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [row.astype(float).tolist() for row in vectors]


class SentenceTransformerTextEmbedder(_LazySentenceTransformer):
    """Dense text embeddings. Uses the model's query/document prompts when it defines them."""

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        vectors = self._get_model().encode_document(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [row.astype(float).tolist() for row in vectors]

    def embed_query(self, text: str) -> Vector:
        vectors = self._get_model().encode_query(
            [text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return vectors[0].astype(float).tolist()


class ClipEmbedder(_LazySentenceTransformer):
    """CLIP image and text embeddings in a shared latent space."""

    def embed_images(self, images: Sequence[Image.Image]) -> list[Vector]:
        return self._encode([image if image.mode == "RGB" else image.convert("RGB") for image in images])

    def embed_texts(self, texts: Sequence[str]) -> list[Vector]:
        return self._encode(texts)


def text_embedder_from_settings(settings: Settings) -> SentenceTransformerTextEmbedder:
    return SentenceTransformerTextEmbedder(
        settings.TEXT_EMBEDDING_MODEL, device=settings.EMBEDDING_DEVICE, batch_size=settings.EMBEDDING_BATCH_SIZE
    )


def visual_embedder_from_settings(settings: Settings) -> ClipEmbedder:
    return ClipEmbedder(
        settings.IMAGE_EMBEDDING_MODEL, device=settings.EMBEDDING_DEVICE, batch_size=settings.EMBEDDING_BATCH_SIZE
    )
