"""Persistent BM25 lexical index.

Covers every chunk type: text, Markdown tables, and image captions/descriptions.
Scoring uses ``rank_bm25.BM25Okapi`` with one change: stock ``BM25Okapi`` floors
negative IDF at ``epsilon * average_idf``, which is itself negative whenever most
terms appear in over half the documents — so on the small corpora a single tenant
often has, genuine matches score zero or below. The IDF here is the Lucene form
``ln(1 + (N - n + 0.5) / (n + 0.5))``, which is always positive.

Each tenant gets its own BM25 model, so term statistics (and therefore scores)
never depend on another tenant's documents. The corpus — tokens plus the payload
needed to answer queries — is persisted as JSON (not pickle, so loading the file
cannot execute code) with atomic replace-on-write.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from app.core.config import Settings, get_settings
from app.core.files import atomic_write_bytes
from app.core.logging import get_logger
from app.ingestion.models import Chunk, ChunkType
from app.retrieval.models import IndexedDocument, RetrievalError, SearchHit, build_payload, validate_tenant_id

logger = get_logger(__name__)

FORMAT_VERSION = 1

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have in into is it its of on or that the their there these
    this to was were which will with""".split()
)


class BM25IndexError(RetrievalError):
    """The persisted index is unreadable or incompatible."""


def tokenize(text: str) -> list[str]:
    """Lower-cased Unicode word tokens; underscores split words and common English stopwords are dropped."""
    return [token for token in (match.lower() for match in _TOKEN.findall(text)) if token not in STOPWORDS]


class _PositiveIdfBM25(BM25Okapi):
    def _calc_idf(self, nd: dict[str, int]) -> None:
        idf_sum = 0.0
        for word, frequency in nd.items():
            idf = math.log(1.0 + (self.corpus_size - frequency + 0.5) / (frequency + 0.5))
            self.idf[word] = idf
            idf_sum += idf
        self.average_idf = idf_sum / len(self.idf) if self.idf else 0.0


class BM25Index:
    def __init__(self, settings: Settings | None = None, *, k1: float = 1.5, b: float = 0.75) -> None:
        self._settings = settings or get_settings()
        self._path = self._settings.BM25_INDEX_PATH
        self._k1 = k1
        self._b = b
        self._entries: dict[str, dict[str, dict[str, Any]]] | None = None
        self._models: dict[str, tuple[_PositiveIdfBM25, list[dict[str, Any]]]] = {}
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path

    async def build_index(self, chunks: Sequence[Chunk], *, tenant_id: str) -> int:
        """Replace ``tenant_id``'s entire corpus with ``chunks``. Other tenants are untouched."""
        validate_tenant_id(tenant_id)
        return await asyncio.to_thread(self._replace_tenant, chunks, tenant_id)

    async def add_documents(self, chunks: Sequence[Chunk], *, tenant_id: str) -> int:
        """Insert ``chunks`` for ``tenant_id``, replacing entries with the same chunk id."""
        validate_tenant_id(tenant_id)
        return await asyncio.to_thread(self._upsert, chunks, tenant_id)

    async def delete_document(self, *, tenant_id: str, doc_id: str) -> int:
        validate_tenant_id(tenant_id)
        return await asyncio.to_thread(self._delete_document, tenant_id, doc_id)

    async def search(
        self,
        query: str,
        top_k: int,
        tenant_id: str,
        *,
        doc_ids: Sequence[str] | None = None,
        types: Sequence[ChunkType] | None = None,
    ) -> list[SearchHit]:
        validate_tenant_id(tenant_id)
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        return await asyncio.to_thread(self._search, query, top_k, tenant_id, doc_ids, types)

    def list_documents(self, tenant_id: str) -> list[IndexedDocument]:
        """Every document indexed for ``tenant_id``, so a caller can scope a search to a subset.

        Derived from the index itself rather than a separate catalogue, so it cannot
        drift from what is actually searchable. Every chunk of every modality is
        indexed here, so image-only and tabular documents appear too.
        """
        validate_tenant_id(tenant_id)
        with self._lock:
            entries = list(self._load().get(tenant_id, {}).values())

        grouped: dict[str, dict[str, Any]] = {}
        for entry in entries:
            doc_id = entry.get("doc_id")
            if not doc_id:
                continue
            metadata = entry.get("metadata") or {}
            record = grouped.setdefault(doc_id, {"chunks": 0, "filename": "", "source_type": "", "pages": None})
            record["chunks"] += 1
            record["filename"] = record["filename"] or str(metadata.get("filename") or metadata.get("table") or "")
            record["source_type"] = record["source_type"] or str(metadata.get("source_type") or "")
            pages = metadata.get("page_count")
            if record["pages"] is None and isinstance(pages, int):
                record["pages"] = pages

        documents = [
            IndexedDocument(
                doc_id=doc_id,
                filename=record["filename"] or f"document {doc_id[:8]}",
                source_type=record["source_type"] or "unknown",
                chunks=record["chunks"],
                pages=record["pages"],
            )
            for doc_id, record in grouped.items()
        ]
        return sorted(documents, key=lambda document: document.filename.lower())

    def count(self, tenant_id: str | None = None) -> int:
        with self._lock:
            entries = self._load()
            if tenant_id is None:
                return sum(len(tenant) for tenant in entries.values())
            return len(entries.get(tenant_id, {}))

    # -- mutation -----------------------------------------------------------

    def _replace_tenant(self, chunks: Sequence[Chunk], tenant_id: str) -> int:
        with self._lock:
            entries = self._load()
            entries[tenant_id] = {chunk.id: self._entry(chunk, tenant_id) for chunk in chunks}
            if not entries[tenant_id]:
                del entries[tenant_id]
            self._commit(tenant_id)
            return len(chunks)

    def _upsert(self, chunks: Sequence[Chunk], tenant_id: str) -> int:
        if not chunks:
            return 0
        with self._lock:
            tenant = self._load().setdefault(tenant_id, {})
            for chunk in chunks:
                tenant[chunk.id] = self._entry(chunk, tenant_id)
            self._commit(tenant_id)
            return len(chunks)

    def _delete_document(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            entries = self._load()
            tenant = entries.get(tenant_id, {})
            doomed = [chunk_id for chunk_id, entry in tenant.items() if entry["doc_id"] == doc_id]
            for chunk_id in doomed:
                del tenant[chunk_id]
            if doomed:
                if not tenant:
                    del entries[tenant_id]
                self._commit(tenant_id)
            return len(doomed)

    def _entry(self, chunk: Chunk, tenant_id: str) -> dict[str, Any]:
        entry = build_payload(chunk, tenant_id, self._settings.DATA_DIR)
        entry["tokens"] = tokenize(chunk.content)
        return entry

    def _commit(self, tenant_id: str) -> None:
        self._models.pop(tenant_id, None)
        self._persist()

    # -- search -------------------------------------------------------------

    def _search(
        self,
        query: str,
        top_k: int,
        tenant_id: str,
        doc_ids: Sequence[str] | None,
        types: Sequence[ChunkType] | None,
    ) -> list[SearchHit]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        with self._lock:
            model_and_entries = self._model_for(tenant_id)
        if model_and_entries is None:
            return []
        model, entries = model_and_entries

        scores = model.get_scores(query_tokens)
        allowed_docs = set(doc_ids) if doc_ids is not None else None
        allowed_types = set(types) if types is not None else None
        ranked = sorted(
            (
                (float(score), entry)
                for score, entry in zip(scores, entries, strict=True)
                if score > 0
                and (allowed_docs is None or entry["doc_id"] in allowed_docs)
                and (allowed_types is None or entry["type"] in allowed_types)
            ),
            key=lambda pair: (-pair[0], pair[1]["chunk_id"]),
        )
        return [SearchHit.from_payload(entry, score=score, source="sparse") for score, entry in ranked[:top_k]]

    def _model_for(self, tenant_id: str) -> tuple[_PositiveIdfBM25, list[dict[str, Any]]] | None:
        cached = self._models.get(tenant_id)
        if cached is not None:
            return cached
        tenant = self._load().get(tenant_id)
        if not tenant:
            return None
        entries = list(tenant.values())
        # rank_bm25 divides by the average document length; a corpus of only empty documents cannot be scored.
        if not any(entry["tokens"] for entry in entries):
            return None
        model = _PositiveIdfBM25([entry["tokens"] for entry in entries], k1=self._k1, b=self._b)
        self._models[tenant_id] = (model, entries)
        return model, entries

    # -- persistence --------------------------------------------------------

    def _load(self) -> dict[str, dict[str, dict[str, Any]]]:
        if self._entries is not None:
            return self._entries
        if not self._path.exists():
            self._entries = {}
            return self._entries
        try:
            document = json.loads(self._path.read_bytes())
        except (OSError, ValueError) as exc:
            raise BM25IndexError(f"cannot read BM25 index {self._path}: {exc}") from exc
        if not isinstance(document, dict) or document.get("format_version") != FORMAT_VERSION:
            raise BM25IndexError(
                f"BM25 index {self._path} has format {document.get('format_version') if isinstance(document, dict) else None!r}, "
                f"expected {FORMAT_VERSION}; rebuild the index"
            )
        entries: dict[str, dict[str, dict[str, Any]]] = {}
        try:
            for entry in document["entries"]:
                entries.setdefault(entry["tenant_id"], {})[entry["chunk_id"]] = entry
        except (KeyError, TypeError) as exc:
            raise BM25IndexError(f"BM25 index {self._path} is malformed: {exc}") from exc
        self._entries = entries
        logger.info("bm25 index loaded", extra={"path": str(self._path), "entries": self.count()})
        return entries

    def _persist(self) -> None:
        entries = self._load()
        document = {
            "format_version": FORMAT_VERSION,
            "entries": [entry for tenant in entries.values() for entry in tenant.values()],
        }
        atomic_write_bytes(self._path, json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
