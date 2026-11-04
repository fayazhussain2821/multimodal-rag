"""Reciprocal Rank Fusion.

``RRF(d) = Σ_r 1 / (k + rank_r(d))`` over every ranking ``r`` that contains
``d``, with 1-based ranks (Cormack, Clarke & Büttcher, 2009). Only ranks are
used, so retrievers with incomparable score scales (cosine similarity, BM25)
combine without normalisation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from app.retrieval.models import FusedHit, SearchHit

DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 25


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[SearchHit] | None],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
) -> list[FusedHit]:
    """Fuse named rankings (each ordered best-first) into one deduplicated list.

    A chunk listed more than once in the same ranking counts once, at its best
    rank. Ties on fused score are broken by the best individual rank, then by the
    number of rankings that found the chunk, then by chunk id, so output order is
    deterministic.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    source_scores: dict[str, dict[str, float]] = {}
    representative: dict[str, SearchHit] = {}

    for name, ranking in rankings.items():
        if not ranking:
            continue
        seen: set[str] = set()
        for position, hit in enumerate(ranking, start=1):
            key = hit.chunk_id
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position)
            ranks.setdefault(key, {})[name] = position
            source_scores.setdefault(key, {})[name] = hit.score
            representative.setdefault(key, hit)

    ordered = sorted(
        scores,
        key=lambda key: (-scores[key], min(ranks[key].values()), -len(ranks[key]), key),
    )
    fused: list[FusedHit] = []
    for key in ordered[:top_k]:
        hit = representative[key]
        fused.append(
            FusedHit(
                chunk_id=hit.chunk_id,
                tenant_id=hit.tenant_id,
                doc_id=hit.doc_id,
                type=hit.type,
                content=hit.content,
                parent_section=hit.parent_section,
                rel_path=hit.rel_path,
                metadata=hit.metadata,
                score=scores[key],
                ranks=ranks[key],
                source_scores=source_scores[key],
            )
        )
    return fused


def fuse_rankings(
    dense_results: Sequence[SearchHit],
    sparse_results: Sequence[SearchHit],
    visual_results: Sequence[SearchHit] | None = None,
    top_k: int = DEFAULT_TOP_K,
    *,
    k: int = DEFAULT_RRF_K,
) -> list[FusedHit]:
    """RRF over the dense, sparse and (optional) visual rankings."""
    return reciprocal_rank_fusion(
        {"dense": dense_results, "sparse": sparse_results, "visual": visual_results}, k=k, top_k=top_k
    )
