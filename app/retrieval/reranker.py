"""Cross-encoder reranking of fused hybrid-search candidates.

RRF orders candidates by agreement between retrievers, not by how well a chunk
answers the question. A cross-encoder reads ``(query, candidate text)`` jointly
and scores relevance directly, which removes false positives that merely share
vocabulary or embedding neighbourhood with the query.

Scoring:

* text and table chunks – ``sigmoid(cross_encoder(query, content))`` in [0, 1];
* image chunks – a cross-encoder cannot read pixels, so their caption or
  description is scored the same way and, when CLIP evidence exists, blended::

      score = (1 - RERANKER_VISUAL_WEIGHT) * cross_encoder + RERANKER_VISUAL_WEIGHT * clip

  Raw CLIP cosine similarities are not on a [0, 1] scale (text-to-image scores
  cluster around 0.2-0.35, image-to-image far higher), so each is mapped linearly
  from its calibrated range (``VISUAL_TEXT_SCORE_RANGE`` /
  ``VISUAL_IMAGE_SCORE_RANGE``) onto [0, 1] and the strongest is used.

Candidates are sorted by score (ties: RRF score, then chunk id), optionally
filtered by ``RERANKER_MIN_SCORE`` and trimmed to ``RERANK_TOP_K``. With
``RERANKER_ENABLED=False``, or with no text query to score against (an
image-only search), the RRF order passes through unchanged.
"""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.models import FusedHit, RetrievalError

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = get_logger(__name__)

RerankMethod = Literal["cross_encoder", "cross_encoder+visual", "passthrough"]

_TEXT_TO_IMAGE_SOURCE = "visual"
_IMAGE_TO_IMAGE_SOURCE = "visual_image"
# Tokenizers truncate at max_length anyway; capping characters first avoids tokenising huge strings.
_CHARS_PER_TOKEN_CAP = 8


class RerankerError(RetrievalError):
    """The cross-encoder failed or returned unusable scores."""


@runtime_checkable
class PairScorer(Protocol):
    model_name: str

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Relevance of each ``(query, passage)`` pair in [0, 1]."""
        ...


class SentenceTransformerCrossEncoderScorer:
    """``sentence_transformers.CrossEncoder`` with a sigmoid head, loaded lazily on first use."""

    def __init__(self, model_name: str, *, device: str | None, batch_size: int, max_length: int) -> None:
        self.model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._max_length = max_length
        self._model: CrossEncoder | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("loading reranker model", extra={"model": self.model_name, "device": self._device})
                    self._model = CrossEncoder(self.model_name, device=self._device, max_length=self._max_length)
        return self._model

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        import torch

        scores = self._get_model().predict(
            [list(pair) for pair in pairs],
            batch_size=self._batch_size,
            activation_fn=torch.nn.Sigmoid(),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [float(value) for value in scores.reshape(-1)]


class RerankedHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    hit: FusedHit
    rank: int
    score: float
    method: RerankMethod
    cross_encoder_score: float | None
    visual_score: float | None


class CrossEncoderReranker:
    def __init__(self, settings: Settings | None = None, *, scorer: PairScorer | None = None) -> None:
        self._settings = settings or get_settings()
        self._scorer = scorer or SentenceTransformerCrossEncoderScorer(
            self._settings.RERANKER_MODEL,
            device=self._settings.EMBEDDING_DEVICE,
            batch_size=self._settings.RERANKER_BATCH_SIZE,
            max_length=self._settings.RERANKER_MAX_LENGTH,
        )

    @property
    def enabled(self) -> bool:
        return self._settings.RERANKER_ENABLED

    async def rerank(self, query: str | None, hits: Sequence[FusedHit], *, top_k: int | None = None) -> list[RerankedHit]:
        limit = top_k if top_k is not None else self._settings.RERANK_TOP_K
        if limit < 1:
            raise ValueError("top_k must be at least 1")
        text = (query or "").strip()
        if not hits:
            return []
        if not self.enabled or not text:
            return passthrough(hits, limit)

        max_chars = self._settings.RERANKER_MAX_LENGTH * _CHARS_PER_TOKEN_CAP
        pairs = [(text, _candidate_text(hit)[:max_chars]) for hit in hits]
        try:
            raw_scores = await asyncio.to_thread(self._scorer.score, pairs)
        except Exception as exc:
            raise RerankerError(f"cross-encoder {self._scorer.model_name} failed: {exc}") from exc
        if len(raw_scores) != len(hits):
            raise RerankerError(f"cross-encoder returned {len(raw_scores)} scores for {len(hits)} candidates")

        scored = [self._score_hit(hit, raw) for hit, raw in zip(hits, raw_scores, strict=True)]
        minimum = self._settings.RERANKER_MIN_SCORE
        kept = [item for item in scored if minimum is None or item[1] >= minimum]
        kept.sort(key=lambda item: (-item[1], -item[0].score, item[0].chunk_id))

        results = [
            RerankedHit(
                hit=hit,
                rank=position,
                score=score,
                method=method,
                cross_encoder_score=cross_encoder_score,
                visual_score=visual_score,
            )
            for position, (hit, score, method, cross_encoder_score, visual_score) in enumerate(kept[:limit], start=1)
        ]
        logger.info(
            "reranked",
            extra={
                "model": self._scorer.model_name,
                "candidates": len(hits),
                "below_min_score": len(scored) - len(kept),
                "returned": len(results),
            },
        )
        return results

    def _score_hit(self, hit: FusedHit, raw: float) -> tuple[FusedHit, float, RerankMethod, float, float | None]:
        cross_encoder_score = _unit_interval(raw)
        if hit.type != "image":
            return hit, cross_encoder_score, "cross_encoder", cross_encoder_score, None
        visual_score = self._visual_evidence(hit)
        weight = self._settings.RERANKER_VISUAL_WEIGHT
        if visual_score is None or weight == 0:
            return hit, cross_encoder_score, "cross_encoder", cross_encoder_score, visual_score
        blended = (1.0 - weight) * cross_encoder_score + weight * visual_score
        return hit, blended, "cross_encoder+visual", cross_encoder_score, visual_score

    def _visual_evidence(self, hit: FusedHit) -> float | None:
        evidence = []
        if _TEXT_TO_IMAGE_SOURCE in hit.source_scores:
            evidence.append(
                normalise_score(hit.source_scores[_TEXT_TO_IMAGE_SOURCE], self._settings.VISUAL_TEXT_SCORE_RANGE)
            )
        if _IMAGE_TO_IMAGE_SOURCE in hit.source_scores:
            evidence.append(
                normalise_score(hit.source_scores[_IMAGE_TO_IMAGE_SOURCE], self._settings.VISUAL_IMAGE_SCORE_RANGE)
            )
        return max(evidence) if evidence else None


def passthrough(hits: Sequence[FusedHit], top_k: int) -> list[RerankedHit]:
    """Keep the fused (RRF) order; ``score`` is the RRF score."""
    return [
        RerankedHit(hit=hit, rank=position, score=hit.score, method="passthrough", cross_encoder_score=None,
                    visual_score=None)
        for position, hit in enumerate(hits[:top_k], start=1)
    ]


def normalise_score(value: float, score_range: tuple[float, float]) -> float:
    """Map ``value`` linearly from ``[low, high]`` onto ``[0, 1]``, clamped."""
    low, high = score_range
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, (value - low) / (high - low)))


def _candidate_text(hit: FusedHit) -> str:
    if hit.type == "image":
        caption = hit.metadata.get("caption")
        if isinstance(caption, str) and caption.strip():
            return caption
    return hit.content


def _unit_interval(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))
