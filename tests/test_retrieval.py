from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageStat
from qdrant_client import models as qmodels

from app.core.config import Settings
from app.ingestion.models import Chunk
from app.retrieval.bm25_index import BM25Index, BM25IndexError, tokenize
from app.retrieval.embeddings import ClipEmbedder, SentenceTransformerTextEmbedder, TextEmbedder, VisualEmbedder
from app.retrieval.fusion import fuse_rankings, reciprocal_rank_fusion
from app.retrieval.hybrid_search import HybridSearchCoordinator
from app.retrieval.models import RetrievalError, SearchHit, point_id, validate_tenant_id
from app.retrieval.vector_store import VectorStore, VectorStoreError

TENANT = "acme"
OTHER_TENANT = "globex"


# =============================================================================
# Deterministic test embedders
# =============================================================================


class HashingTextEmbedder:
    """Feature-hashed bag of words: texts sharing words have high cosine similarity."""

    model_name = "test/hashing-text"

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim
        self.document_batches: list[int] = []

    def dimension(self) -> int:
        return self._dim

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dim
        for token in tokenize(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_batches.append(len(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


_COLORS = {"red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0), "yellow": (1.0, 1.0, 0.0)}


class ColorClipEmbedder:
    """Shared image/text space: images map to their mean colour, texts to the colours they name."""

    model_name = "test/color-clip"

    def dimension(self) -> int:
        return 4

    @staticmethod
    def _normalise(values: Sequence[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values] if norm else [0.0, 0.0, 0.0, 1.0]

    def embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]:
        vectors = []
        for image in images:
            r, g, b = (channel / 255 for channel in ImageStat.Stat(image.convert("RGB")).mean)
            vectors.append(self._normalise([r, g, b, 0.05]))
        return vectors

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            rgb = [0.0, 0.0, 0.0]
            for token in tokenize(text):
                for i, value in enumerate(_COLORS.get(token, (0.0, 0.0, 0.0))):
                    rgb[i] += value
            vectors.append(self._normalise([*rgb, 0.05]))
        return vectors


def test_test_embedders_satisfy_protocols() -> None:
    assert isinstance(HashingTextEmbedder(), TextEmbedder)
    assert isinstance(ColorClipEmbedder(), VisualEmbedder)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Reranking is covered in tests/test_reranker_and_context.py; these tests assert the fused RRF order.
    return Settings(DATA_DIR=tmp_path / "data", EMBEDDING_BATCH_SIZE=2, RERANKER_ENABLED=False)


@pytest.fixture
async def store(settings: Settings) -> AsyncIterator[VectorStore]:
    vector_store = VectorStore(settings, text_embedder=HashingTextEmbedder(), visual_embedder=ColorClipEmbedder())
    yield vector_store
    await vector_store.close()


def _image(settings: Settings, name: str, color: str) -> str:
    path = settings.EXTRACTED_DIR / "doc-img" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return settings.to_data_relative(path)


def _text(chunk_id: str, content: str, doc_id: str, section: str | None = None, **metadata: object) -> Chunk:
    return Chunk(
        id=chunk_id,
        type="text",
        content=content,
        metadata={"doc_id": doc_id, "parent_section": section, **metadata},
    )


def corpus(settings: Settings) -> list[Chunk]:
    return [
        _text(
            "c-rev",
            "Revenue grew 12 percent in EMEA driven by enterprise renewals",
            "doc-report",
            "1. Revenue",
            source=str(settings.DATA_DIR / "uploads" / "report.pdf"),
        ),
        _text("c-cost", "Cloud spend and headcount costs increased in APAC", "doc-report", "2. Costs"),
        Chunk(
            id="c-table",
            type="table",
            content="| Region | Revenue |\n| --- | --- |\n| EMEA | 4200 |\n| APAC | 3100 |",
            metadata={"doc_id": "doc-report", "parent_section": "1. Revenue"},
        ),
        Chunk(
            id="c-red",
            type="image",
            content="Figure 1: red revenue bar chart",
            image_path=_image(settings, "red", "red"),
            metadata={"doc_id": "doc-report", "parent_section": "3. Charts"},
        ),
        Chunk(
            id="c-blue",
            type="image",
            content="Network topology diagram of the data centre",
            image_path=_image(settings, "blue", "blue"),
            metadata={"doc_id": "doc-slides", "parent_section": None, "source": "/outside/data/dir/slides.pdf"},
        ),
        _text("c-hr", "Employee onboarding policy and vacation days", "doc-hr", "Policies"),
    ]


def other_tenant_corpus() -> list[Chunk]:
    return [_text("c-secret", "Revenue forecast for the confidential merger in EMEA", "doc-merger", "Secret")]


async def _payloads(store: VectorStore, collection: str) -> dict[str, dict[str, object]]:
    points, _ = await store.client.scroll(collection, limit=100, with_payload=True)
    return {f"{p.payload['tenant_id']}/{p.payload['chunk_id']}": p.payload for p in points if p.payload}


# =============================================================================
# models
# =============================================================================


@pytest.mark.parametrize("tenant_id", ["acme", "org-42", "team.eu:prod", "a@b", "A" * 128])
def test_valid_tenant_ids(tenant_id: str) -> None:
    assert validate_tenant_id(tenant_id) == tenant_id


@pytest.mark.parametrize("tenant_id", ["", " acme", "-acme", "a/b", "a b", "A" * 129, "acme\n"])
def test_invalid_tenant_ids(tenant_id: str) -> None:
    with pytest.raises(ValueError, match="invalid tenant_id"):
        validate_tenant_id(tenant_id)


def test_point_ids_are_tenant_scoped_uuids() -> None:
    assert point_id("acme", "c1") == point_id("acme", "c1")
    assert point_id("acme", "c1") != point_id("globex", "c1")
    assert len(point_id("acme", "c1")) == 36


# =============================================================================
# vector_store
# =============================================================================


async def test_collections_created_with_model_dimensions(store: VectorStore, settings: Settings) -> None:
    await store.initialize()
    await store.initialize()

    text = await store.client.get_collection("text_collection")
    visual = await store.client.get_collection("visual_collection")
    assert (text.config.params.vectors.size, text.config.params.vectors.distance) == (256, qmodels.Distance.COSINE)
    assert (visual.config.params.vectors.size, visual.config.params.vectors.distance) == (4, qmodels.Distance.COSINE)
    assert settings.QDRANT_STORAGE_PATH == settings.DATA_DIR / "qdrant_storage"
    assert settings.QDRANT_STORAGE_PATH.is_dir()


async def test_existing_collection_with_wrong_dimension_is_rejected(store: VectorStore) -> None:
    await store.client.create_collection(
        "text_collection", vectors_config=qmodels.VectorParams(size=3, distance=qmodels.Distance.COSINE)
    )

    with pytest.raises(VectorStoreError, match="size=3"):
        await store.initialize()


async def test_upsert_writes_all_chunks_to_text_and_images_to_visual(store: VectorStore, settings: Settings) -> None:
    report = await store.upsert_chunks(corpus(settings), tenant_id=TENANT)

    assert report == {"text": 6, "visual": 2}
    assert await store.count("text_collection") == 6
    assert await store.count("visual_collection") == 2
    assert store._text_embedder.document_batches == [2, 2, 2]  # type: ignore[attr-defined]


async def test_payload_metadata_and_relative_paths(store: VectorStore, settings: Settings) -> None:
    await store.upsert_chunks(corpus(settings), tenant_id=TENANT)

    text = await _payloads(store, "text_collection")
    visual = await _payloads(store, "visual_collection")

    rev = text["acme/c-rev"]
    assert {key: rev[key] for key in ("doc_id", "type", "parent_section", "tenant_id", "rel_path")} == {
        "doc_id": "doc-report",
        "type": "text",
        "parent_section": "1. Revenue",
        "tenant_id": "acme",
        "rel_path": "uploads/report.pdf",
    }
    assert rev["content"].startswith("Revenue grew")
    assert visual["acme/c-red"]["rel_path"] == "extracted/doc-img/red.png"
    assert text["acme/c-red"]["rel_path"] == "extracted/doc-img/red.png"
    assert text["acme/c-cost"]["rel_path"] is None
    assert all(not str(p["rel_path"] or "").startswith("/") for p in [*text.values(), *visual.values()])


async def test_search_is_prefiltered_by_tenant(store: VectorStore, settings: Settings) -> None:
    await store.upsert_chunks(corpus(settings), tenant_id=TENANT)
    await store.upsert_chunks(other_tenant_corpus(), tenant_id=OTHER_TENANT)

    acme = await store.search_text("revenue EMEA merger", tenant_id=TENANT, limit=10)
    globex = await store.search_text("revenue EMEA merger", tenant_id=OTHER_TENANT, limit=10)

    assert acme and all(hit.tenant_id == TENANT for hit in acme)
    assert "c-secret" not in {hit.chunk_id for hit in acme}
    assert [hit.chunk_id for hit in globex] == ["c-secret"]
    assert await store.search_text("revenue", tenant_id="nobody", limit=10) == []


async def test_identical_chunks_in_two_tenants_do_not_collide(store: VectorStore, settings: Settings) -> None:
    chunks = corpus(settings)
    await store.upsert_chunks(chunks, tenant_id=TENANT)
    await store.upsert_chunks(chunks, tenant_id=OTHER_TENANT)

    assert await store.count("text_collection") == 12
    assert await store.count("text_collection", tenant_id=TENANT) == 6
    assert await store.count("visual_collection", tenant_id=OTHER_TENANT) == 2


async def test_doc_id_and_type_prefilters(store: VectorStore, settings: Settings) -> None:
    await store.upsert_chunks(corpus(settings), tenant_id=TENANT)

    report_only = await store.search_text("revenue policy diagram", tenant_id=TENANT, limit=10, doc_ids=["doc-report"])
    tables = await store.search_text("revenue", tenant_id=TENANT, limit=10, types=["table"])
    two_docs = await store.search_text("policy diagram", tenant_id=TENANT, limit=10, doc_ids=["doc-hr", "doc-slides"])

    assert report_only and {hit.doc_id for hit in report_only} == {"doc-report"}
    assert [hit.chunk_id for hit in tables] == ["c-table"]
    assert {hit.doc_id for hit in two_docs} == {"doc-hr", "doc-slides"}


async def test_dense_search_ranks_semantic_match_first(store: VectorStore, settings: Settings) -> None:
    await store.upsert_chunks(corpus(settings), tenant_id=TENANT)

    hits = await store.search_text("vacation days onboarding", tenant_id=TENANT, limit=3)

    assert hits[0].chunk_id == "c-hr"
    assert hits[0].source == "dense"
    assert hits[0].score > hits[1].score


async def test_visual_search_by_text_and_by_image(store: VectorStore, settings: Settings) -> None:
    await store.upsert_chunks(corpus(settings), tenant_id=TENANT)

    by_text = await store.search_visual_by_text("a red chart", tenant_id=TENANT, limit=2)
    by_image = await store.search_visual_by_image(Image.new("RGB", (32, 32), "blue"), tenant_id=TENANT, limit=2)

    assert [hit.chunk_id for hit in by_text] == ["c-red", "c-blue"]
    assert by_text[0].source == "visual"
    assert by_image[0].chunk_id == "c-blue"
    assert by_image[0].source == "visual_image"
    assert by_image[0].rel_path == "extracted/doc-img/blue.png"


async def test_missing_image_file_fails_upsert(store: VectorStore, settings: Settings) -> None:
    ghost = Chunk(id="c-ghost", type="image", content="missing", image_path="extracted/nowhere.png",
                  metadata={"doc_id": "d"})

    with pytest.raises(VectorStoreError, match="cannot read image extracted/nowhere.png"):
        await store.upsert_chunks([ghost], tenant_id=TENANT)


async def test_image_path_escaping_data_dir_is_refused(store: VectorStore) -> None:
    escape = Chunk(id="c-escape", type="image", content="x", image_path="../../etc/passwd", metadata={"doc_id": "d"})

    with pytest.raises(VectorStoreError, match="escapes"):
        await store.upsert_chunks([escape], tenant_id=TENANT)


async def test_delete_document_removes_points_from_both_collections(store: VectorStore, settings: Settings) -> None:
    await store.upsert_chunks(corpus(settings), tenant_id=TENANT)
    await store.upsert_chunks(corpus(settings), tenant_id=OTHER_TENANT)

    await store.delete_document(tenant_id=TENANT, doc_id="doc-report")

    assert await store.count("text_collection", tenant_id=TENANT) == 2
    assert await store.count("visual_collection", tenant_id=TENANT) == 1
    assert await store.count("text_collection", tenant_id=OTHER_TENANT) == 6


async def test_invalid_tenant_and_empty_query_are_rejected(store: VectorStore, settings: Settings) -> None:
    with pytest.raises(ValueError, match="invalid tenant_id"):
        await store.upsert_chunks(corpus(settings), tenant_id="bad tenant")
    with pytest.raises(ValueError, match="invalid tenant_id"):
        await store.search_text("revenue", tenant_id="", limit=5)
    with pytest.raises(ValueError, match="must not be empty"):
        await store.search_text("   ", tenant_id=TENANT, limit=5)
    with pytest.raises(ValueError, match="doc_ids"):
        await store.search_text("revenue", tenant_id=TENANT, limit=5, doc_ids=[])


async def test_embedded_storage_persists_across_clients(settings: Settings) -> None:
    first = VectorStore(settings, text_embedder=HashingTextEmbedder(), visual_embedder=ColorClipEmbedder())
    await first.upsert_chunks(corpus(settings), tenant_id=TENANT)
    await first.close()

    second = VectorStore(settings, text_embedder=HashingTextEmbedder(), visual_embedder=ColorClipEmbedder())
    try:
        assert await second.count("text_collection", tenant_id=TENANT) == 6
        hits = await second.search_text("vacation", tenant_id=TENANT, limit=1)
        assert hits[0].chunk_id == "c-hr"
    finally:
        await second.close()


# =============================================================================
# bm25_index
# =============================================================================


def test_tokenizer() -> None:
    assert tokenize("The EMEA_region grew 12% in Q3; naïve Café-Ops!") == [
        "emea", "region", "grew", "12", "q3", "naïve", "café", "ops"
    ]
    assert tokenize("the of and") == []


async def test_bm25_ranks_by_term_relevance(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)

    hits = await index.search("EMEA revenue renewals", 10, TENANT)

    assert hits[0].chunk_id == "c-rev"
    assert {hit.chunk_id for hit in hits} == {"c-rev", "c-table", "c-red"}
    assert all(hit.score > 0 and hit.source == "sparse" for hit in hits)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


async def test_bm25_lists_indexed_documents_for_scoping(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)
    await index.add_documents(
        [_text("c-inv", "Invoice totals", "doc-inv", None, filename="invoice.pdf", source_type="pdf", page_count=2)],
        tenant_id=TENANT,
    )
    await index.add_documents(other_tenant_corpus(), tenant_id="other")

    documents = index.list_documents(TENANT)
    by_id = {document.doc_id: document for document in documents}

    assert set(by_id) == {"doc-report", "doc-slides", "doc-hr", "doc-inv"}, "another tenant's documents must not leak"
    assert by_id["doc-report"].chunks == 4  # text, table and figure chunks of one PDF
    assert (by_id["doc-inv"].filename, by_id["doc-inv"].source_type, by_id["doc-inv"].pages) == ("invoice.pdf", "pdf", 2)
    # Chunks indexed without a filename still need a label a person can choose from.
    assert by_id["doc-hr"].filename == "document doc-hr"
    assert [document.filename for document in documents] == sorted(d.filename.lower() for d in documents)


async def test_bm25_indexes_image_descriptions(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)

    [hit] = await index.search("network topology", 5, TENANT)

    assert (hit.chunk_id, hit.type, hit.rel_path) == ("c-blue", "image", "extracted/doc-img/blue.png")


async def test_bm25_tiny_corpus_scores_matches_positively(settings: Settings) -> None:
    # Stock BM25Okapi scores 'banana' 0.0 and 'apple' negative on this corpus.
    index = BM25Index(settings)
    await index.build_index(
        [_text("a", "apple banana", "d"), _text("b", "apple cherry", "d")], tenant_id=TENANT
    )

    banana = await index.search("banana", 5, TENANT)
    apple = await index.search("apple", 5, TENANT)

    assert [(hit.chunk_id, hit.score > 0) for hit in banana] == [("a", True)]
    assert {hit.chunk_id for hit in apple} == {"a", "b"} and all(hit.score > 0 for hit in apple)


async def test_bm25_single_document_corpus(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.add_documents([_text("only", "quarterly revenue", "d")], tenant_id=TENANT)

    assert [hit.chunk_id for hit in await index.search("revenue", 3, TENANT)] == ["only"]


async def test_bm25_tenant_isolation(settings: Settings) -> None:
    index = BM25Index(settings)
    await asyncio.gather(
        index.build_index(corpus(settings), tenant_id=TENANT),
        index.build_index(other_tenant_corpus(), tenant_id=OTHER_TENANT),
    )

    acme = await index.search("merger revenue", 10, TENANT)
    globex = await index.search("merger revenue", 10, OTHER_TENANT)

    assert "c-secret" not in {hit.chunk_id for hit in acme}
    assert [hit.chunk_id for hit in globex] == ["c-secret"]
    assert await index.search("merger", 10, "nobody") == []


async def test_bm25_persists_to_json_and_reloads(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)
    expected = await index.search("costs APAC cloud", 5, TENANT)

    reloaded = BM25Index(settings)
    actual = await reloaded.search("costs APAC cloud", 5, TENANT)

    assert index.path == settings.DATA_DIR / "bm25_index.json"
    assert [(h.chunk_id, h.score) for h in actual] == [(h.chunk_id, h.score) for h in expected]
    document = json.loads(index.path.read_text(encoding="utf-8"))
    assert document["format_version"] == 1
    entry = next(e for e in document["entries"] if e["chunk_id"] == "c-cost")
    assert entry["tokens"] == ["cloud", "spend", "headcount", "costs", "increased", "apac"]
    assert entry["tenant_id"] == TENANT
    assert [p.name for p in index.path.parent.iterdir() if p.name.startswith(".")] == []


async def test_add_documents_upserts_by_chunk_id(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)

    await index.add_documents([_text("c-hr", "Updated remote work policy", "doc-hr")], tenant_id=TENANT)
    await index.add_documents([_text("c-new", "Vacation carry-over rules", "doc-hr")], tenant_id=TENANT)

    assert index.count(TENANT) == 7
    assert [hit.chunk_id for hit in await index.search("vacation", 5, TENANT)] == ["c-new"]
    assert [hit.chunk_id for hit in await BM25Index(settings).search("remote", 5, TENANT)] == ["c-hr"]


async def test_build_index_replaces_only_that_tenant(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)
    await index.build_index(other_tenant_corpus(), tenant_id=OTHER_TENANT)

    await index.build_index([_text("c-fresh", "Fresh start", "doc-new")], tenant_id=TENANT)

    assert index.count(TENANT) == 1
    assert index.count(OTHER_TENANT) == 1
    assert await index.search("revenue", 5, TENANT) == []


async def test_bm25_delete_document(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)

    removed = await index.delete_document(tenant_id=TENANT, doc_id="doc-report")

    assert removed == 4
    assert index.count(TENANT) == 2
    assert await BM25Index(settings).search("revenue", 5, TENANT) == []


async def test_bm25_filters(settings: Settings) -> None:
    index = BM25Index(settings)
    await index.build_index(corpus(settings), tenant_id=TENANT)

    tables = await index.search("revenue", 5, TENANT, types=["table"])
    slides = await index.search("revenue diagram", 5, TENANT, doc_ids=["doc-slides"])

    assert [hit.chunk_id for hit in tables] == ["c-table"]
    assert [hit.chunk_id for hit in slides] == ["c-blue"]


async def test_bm25_edge_cases(settings: Settings) -> None:
    index = BM25Index(settings)

    assert await index.search("anything", 5, TENANT) == []
    await index.build_index([_text("c1", "alpha", "d")], tenant_id=TENANT)
    assert await index.search("the of", 5, TENANT) == []
    assert await index.search("zzz", 5, TENANT) == []
    with pytest.raises(ValueError, match="top_k"):
        await index.search("alpha", 0, TENANT)
    with pytest.raises(ValueError, match="invalid tenant_id"):
        await index.search("alpha", 5, "bad tenant")


async def test_bm25_corrupt_or_incompatible_file_is_reported(settings: Settings) -> None:
    settings.BM25_INDEX_PATH.write_text("{not json", encoding="utf-8")
    with pytest.raises(BM25IndexError, match="cannot read"):
        await BM25Index(settings).search("x", 5, TENANT)

    settings.BM25_INDEX_PATH.write_text(json.dumps({"format_version": 99, "entries": []}), encoding="utf-8")
    with pytest.raises(BM25IndexError, match="format 99"):
        await BM25Index(settings).search("x", 5, TENANT)


# =============================================================================
# fusion
# =============================================================================


def _hits(*chunk_ids: str, source: str = "test") -> list[SearchHit]:
    return [
        SearchHit(chunk_id=cid, tenant_id=TENANT, doc_id="d", type="text", content=cid, parent_section=None,
                  rel_path=None, metadata={}, score=1.0 / position, source=source)
        for position, cid in enumerate(chunk_ids, start=1)
    ]


def test_rrf_scores_match_formula() -> None:
    fused = fuse_rankings(_hits("a", "b", "c"), _hits("c", "a"), _hits("d"), top_k=10)
    by_id = {hit.chunk_id: hit for hit in fused}

    assert by_id["a"].score == pytest.approx(1 / 61 + 1 / 62)
    assert by_id["b"].score == pytest.approx(1 / 62)
    assert by_id["c"].score == pytest.approx(1 / 63 + 1 / 61)
    assert by_id["d"].score == pytest.approx(1 / 61)
    assert [hit.chunk_id for hit in fused] == ["a", "c", "d", "b"]
    assert by_id["a"].ranks == {"dense": 1, "sparse": 2}
    assert by_id["c"].ranks == {"dense": 3, "sparse": 1}
    assert by_id["d"].ranks == {"visual": 1}
    assert by_id["c"].source_scores == {"dense": pytest.approx(1 / 3), "sparse": pytest.approx(1.0)}


def test_rrf_k_controls_top_rank_weight_versus_agreement() -> None:
    # "solo"/"y1" are first in one list; "both" is fourth in both lists.
    dense, sparse = _hits("solo", "x1", "x2", "both"), _hits("y1", "y2", "y3", "both")

    # k=1: 1/(1+1) = 0.5 beats 2/(1+4) = 0.4, so single first places win.
    small_k = fuse_rankings(dense, sparse, top_k=3, k=1)
    # k=1000: 1/1001 ≈ 0.000999 loses to 2/1004 ≈ 0.001992, so agreement wins.
    large_k = fuse_rankings(dense, sparse, top_k=1, k=1000)

    assert [hit.chunk_id for hit in small_k[:2]] == ["solo", "y1"]
    assert small_k[2].chunk_id == "both" and small_k[2].score == pytest.approx(0.4)
    assert [hit.chunk_id for hit in large_k] == ["both"]


def test_rrf_deduplicates_within_a_ranking_using_best_rank() -> None:
    [hit] = fuse_rankings(_hits("a", "a", "a"), [], top_k=5)

    assert hit.ranks == {"dense": 1}
    assert hit.score == pytest.approx(1 / 61)


def test_rrf_top_k_and_empty_inputs() -> None:
    assert fuse_rankings([], [], None) == []
    assert len(fuse_rankings(_hits(*"abcdefghij"), _hits(*"jihgfedcba"), top_k=3)) == 3
    assert reciprocal_rank_fusion({"only": _hits("x", "y")}, top_k=1)[0].chunk_id == "x"


def test_rrf_ties_are_broken_deterministically() -> None:
    fused = fuse_rankings(_hits("b"), _hits("a"), top_k=5)

    assert [hit.chunk_id for hit in fused] == ["a", "b"]
    assert fused[0].score == fused[1].score


@pytest.mark.parametrize(("k", "top_k"), [(0, 5), (60, 0)])
def test_rrf_rejects_invalid_parameters(k: int, top_k: int) -> None:
    with pytest.raises(ValueError):
        fuse_rankings(_hits("a"), [], top_k=top_k, k=k)


# =============================================================================
# hybrid_search
# =============================================================================


@pytest.fixture
async def coordinator(store: VectorStore, settings: Settings) -> HybridSearchCoordinator:
    bm25 = BM25Index(settings)
    chunks = corpus(settings)
    await store.upsert_chunks(chunks, tenant_id=TENANT)
    await bm25.build_index(chunks, tenant_id=TENANT)
    await store.upsert_chunks(other_tenant_corpus(), tenant_id=OTHER_TENANT)
    await bm25.build_index(other_tenant_corpus(), tenant_id=OTHER_TENANT)
    return HybridSearchCoordinator(store, bm25, settings)


async def test_hybrid_text_query_fuses_dense_sparse_and_visual(coordinator: HybridSearchCoordinator) -> None:
    result = await coordinator.search("EMEA revenue renewals", tenant_id=TENANT, top_k=5)

    assert result.hits[0].chunk_id == "c-rev"
    top = result.hits[0]
    assert set(top.ranks) == {"dense", "sparse"}
    assert top.score == pytest.approx(sum(1 / (60 + rank) for rank in top.ranks.values()))
    assert set(result.source_counts) == {"dense", "sparse", "visual"}
    assert result.failed_sources == {}
    assert len(result.hits) == 5
    assert len({hit.chunk_id for hit in result.hits}) == 5


async def test_hybrid_image_chunk_boosted_by_all_modalities(coordinator: HybridSearchCoordinator) -> None:
    result = await coordinator.search("red revenue chart", tenant_id=TENANT, top_k=3)

    red = next(hit for hit in result.hits if hit.chunk_id == "c-red")
    assert red is result.hits[0]
    assert red.ranks["visual"] == 1
    assert {"dense", "sparse", "visual"} <= set(red.ranks)
    assert red.rel_path == "extracted/doc-img/red.png"


async def test_hybrid_query_image_only(coordinator: HybridSearchCoordinator) -> None:
    result = await coordinator.search(tenant_id=TENANT, query_image=Image.new("RGB", (16, 16), (10, 10, 240)))

    assert result.query is None
    assert set(result.source_counts) == {"visual_image"}
    assert result.hits[0].chunk_id == "c-blue"
    assert result.hits[0].ranks == {"visual_image": 1}


async def test_hybrid_text_and_image_query(coordinator: HybridSearchCoordinator) -> None:
    result = await coordinator.search(
        "network topology", tenant_id=TENANT, query_image=Image.new("RGB", (16, 16), "blue"), top_k=3
    )

    assert result.hits[0].chunk_id == "c-blue"
    # "network topology" names no colour, so CLIP text-to-image similarity is below the floor.
    assert set(result.hits[0].ranks) == {"dense", "sparse", "visual_image"}
    assert result.source_counts["visual"] == 0


async def test_hybrid_respects_tenant_and_doc_filters(coordinator: HybridSearchCoordinator) -> None:
    acme = await coordinator.search("revenue merger EMEA", tenant_id=TENANT)
    globex = await coordinator.search("revenue merger EMEA", tenant_id=OTHER_TENANT)
    scoped = await coordinator.search("revenue policy diagram", tenant_id=TENANT, doc_ids=["doc-hr"])

    assert "c-secret" not in {hit.chunk_id for hit in acme.hits}
    assert {hit.chunk_id for hit in globex.hits} == {"c-secret"}
    assert {hit.doc_id for hit in scoped.hits} == {"doc-hr"}


async def test_irrelevant_images_get_no_visual_vote(coordinator: HybridSearchCoordinator) -> None:
    result = await coordinator.search("vacation onboarding policy", tenant_id=TENANT)

    assert result.source_counts["visual"] == 0
    assert all("visual" not in hit.ranks for hit in result.hits)
    assert result.hits[0].chunk_id == "c-hr"


async def test_visual_floor_can_be_disabled(store: VectorStore, tmp_path: Path) -> None:
    settings = Settings(DATA_DIR=tmp_path / "data", VISUAL_TEXT_MIN_SCORE=None)
    chunks = corpus(settings)
    await store.upsert_chunks(chunks, tenant_id=TENANT)
    bm25 = BM25Index(settings)
    await bm25.build_index(chunks, tenant_id=TENANT)

    result = await HybridSearchCoordinator(store, bm25, settings).search("vacation onboarding policy", tenant_id=TENANT)

    assert result.source_counts["visual"] == 2


async def test_store_visual_score_threshold(store: VectorStore, settings: Settings) -> None:
    await store.upsert_chunks(corpus(settings), tenant_id=TENANT)

    unfiltered = await store.search_visual_by_text("blue", tenant_id=TENANT, limit=5)
    filtered = await store.search_visual_by_text("blue", tenant_id=TENANT, limit=5, score_threshold=0.5)

    assert [hit.chunk_id for hit in unfiltered] == ["c-blue", "c-red"]
    assert [hit.chunk_id for hit in filtered] == ["c-blue"]


async def test_hybrid_without_visual(coordinator: HybridSearchCoordinator) -> None:
    result = await coordinator.search("revenue", tenant_id=TENANT, include_visual=False)

    assert set(result.source_counts) == {"dense", "sparse"}


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ({"dense"}, {"dense"}),
        ({"sparse"}, {"sparse"}),
        ({"dense", "sparse"}, {"dense", "sparse"}),
    ],
)
async def test_hybrid_respects_retrieval_sources(
    store: VectorStore, tmp_path: Path, sources: set[str], expected: set[str]
) -> None:
    settings = Settings(DATA_DIR=tmp_path / "data", RERANKER_ENABLED=False, RETRIEVAL_SOURCES=sources)
    bm25 = BM25Index(settings)
    chunks = corpus(settings)
    await store.upsert_chunks(chunks, tenant_id=TENANT)
    await bm25.build_index(chunks, tenant_id=TENANT)

    result = await HybridSearchCoordinator(store, bm25, settings).search("EMEA revenue renewals", tenant_id=TENANT)

    assert set(result.source_counts) == expected
    assert all(set(hit.ranks) <= expected for hit in result.hits)


def test_retrieval_sources_must_not_be_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Settings(DATA_DIR=tmp_path / "data", RETRIEVAL_SOURCES=set())


class _FailingBM25(BM25Index):
    async def search(self, *args: object, **kwargs: object) -> list[SearchHit]:
        raise OSError("index volume unavailable")


class _FailingVectorStore(VectorStore):
    async def search_text(self, *args: object, **kwargs: object) -> list[SearchHit]:
        raise VectorStoreError("qdrant down")

    async def search_visual_by_text(self, *args: object, **kwargs: object) -> list[SearchHit]:
        raise VectorStoreError("qdrant down")


async def test_hybrid_degrades_when_one_retriever_fails(store: VectorStore, settings: Settings) -> None:
    chunks = corpus(settings)
    await store.upsert_chunks(chunks, tenant_id=TENANT)
    coordinator = HybridSearchCoordinator(store, _FailingBM25(settings), settings)

    result = await coordinator.search("vacation onboarding", tenant_id=TENANT)

    assert result.failed_sources == {"sparse": "OSError: index volume unavailable"}
    assert result.hits[0].chunk_id == "c-hr"


async def test_hybrid_raises_when_every_retriever_fails(settings: Settings) -> None:
    broken = _FailingVectorStore(settings, text_embedder=HashingTextEmbedder(), visual_embedder=ColorClipEmbedder())
    try:
        coordinator = HybridSearchCoordinator(broken, _FailingBM25(settings), settings)
        with pytest.raises(RetrievalError, match="all retrievers failed"):
            await coordinator.search("revenue", tenant_id=TENANT)
    finally:
        await broken.close()


async def test_hybrid_input_validation(coordinator: HybridSearchCoordinator) -> None:
    with pytest.raises(ValueError, match="text query, a query image"):
        await coordinator.search("   ", tenant_id=TENANT)
    with pytest.raises(ValueError, match="invalid tenant_id"):
        await coordinator.search("revenue", tenant_id="../etc")
    with pytest.raises(ValueError, match="doc_ids"):
        await coordinator.search("revenue", tenant_id=TENANT, doc_ids=[])


# =============================================================================
# Real embedding models (downloaded on first run; deselect with -m "not models")
# =============================================================================


@pytest.mark.models
def test_sentence_transformer_text_embedder() -> None:
    embedder = SentenceTransformerTextEmbedder("sentence-transformers/all-MiniLM-L6-v2", device="cpu", batch_size=8)

    docs = embedder.embed_documents(["Revenue grew 12% in EMEA.", "Employees get 25 vacation days."])
    query = embedder.embed_query("How much did sales increase in Europe?")

    assert embedder.dimension() == 384
    assert all(len(vector) == 384 and math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-4) for vector in docs)
    similarities = [sum(q * d for q, d in zip(query, doc, strict=True)) for doc in docs]
    assert similarities[0] > similarities[1]


@pytest.mark.models
def test_clip_embedder_shares_text_and_image_space() -> None:
    embedder = ClipEmbedder("clip-ViT-B-32", device="cpu", batch_size=4)

    images = embedder.embed_images([Image.new("RGB", (224, 224), "red"), Image.new("RGBA", (64, 64), "blue")])
    texts = embedder.embed_texts(["a red square", "a blue square"])

    assert embedder.dimension() == 512
    red_image, blue_image = images
    red_scores = [sum(a * b for a, b in zip(red_image, text, strict=True)) for text in texts]
    blue_scores = [sum(a * b for a, b in zip(blue_image, text, strict=True)) for text in texts]
    assert red_scores[0] > red_scores[1]
    assert blue_scores[1] > blue_scores[0]
