"""Assemble retrieved SQL results, passages and images into one prompt payload.

The output has three clearly separated sections — structured SQL results,
document passages, then visual elements — where every block carries a citation
key and a human-readable anchor such as
``[Doc: annual_report.pdf, Page 4, Section 2.1]`` that the model can quote back.

Images are read through ``Settings.resolve_data_path`` (so a stored relative path
can never escape ``DATA_DIR``), validated, downscaled when oversized and returned
base64-encoded with their real media type, ready for vision APIs;
:meth:`MultimodalContext.to_anthropic_blocks` and
:meth:`MultimodalContext.to_openai_blocks` emit the two common wire formats.

Everything is fitted into a token budget: SQL results first (exact answers),
then passages in rerank order, then images. Oversized tables lose trailing rows,
oversized passages are cut at a word boundary, and anything that no longer fits
is dropped and listed in ``dropped``.
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.models import FusedHit
from app.retrieval.reranker import RerankedHit
from app.sql_engine.executor import SQLQueryResult

logger = get_logger(__name__)

CHARS_PER_TOKEN = 4.0
MAX_IMAGE_TOKENS = 1600
MIN_PASSAGE_CHARS = 200
CAPTION_MAX_CHARS = 300

SQL_SECTION = "=== STRUCTURED SQL RESULTS ==="
DOCUMENT_SECTION = "=== DOCUMENT PASSAGES ==="
VISUAL_SECTION = "=== VISUAL ELEMENTS ==="

_MEDIA_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif"}
_RE_ENCODE_FORMAT = {"PNG": "PNG", "JPEG": "JPEG", "WEBP": "PNG", "GIF": "PNG"}
# Passage text must not be able to forge a section or block header.
_SEPARATOR_LINE = re.compile(r"^(===|---\s*\[)", re.MULTILINE)

CitationKind = Literal["sql", "document", "image"]


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    kind: CitationKind
    anchor: str
    chunk_id: str | None = None
    doc_id: str | None = None
    rel_path: str | None = None
    page: int | None = None
    section: str | None = None
    score: float | None = None


class ContextImage(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    media_type: str
    data: str
    caption: str
    rel_path: str
    width: int
    height: int
    byte_size: int
    estimated_tokens: int

    @property
    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.data}"


class MultimodalContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str | None
    text: str
    images: list[ContextImage]
    citations: list[Citation]
    char_count: int
    estimated_tokens: int
    token_budget: int
    truncated: bool
    dropped: list[str]
    warnings: list[str]

    def content_blocks(self) -> list[dict[str, Any]]:
        """Provider-neutral blocks: one text block followed by the attached images."""
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        blocks.extend(
            {"type": "image", "media_type": image.media_type, "data": image.data, "caption": image.caption,
             "key": image.key}
            for image in self.images
        )
        return blocks

    def to_anthropic_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        for image in self.images:
            blocks.append({"type": "text", "text": f"Image {image.key}: {image.caption}"})
            blocks.append(
                {"type": "image", "source": {"type": "base64", "media_type": image.media_type, "data": image.data}}
            )
        return blocks

    def to_openai_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        for image in self.images:
            blocks.append({"type": "text", "text": f"Image {image.key}: {image.caption}"})
            blocks.append({"type": "image_url", "image_url": {"url": image.data_url}})
        return blocks


class MultimodalContextBuilder:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def build(
        self,
        query: str | None = None,
        *,
        passages: Sequence[RerankedHit | FusedHit] = (),
        sql_results: Sequence[SQLQueryResult] = (),
        token_budget: int | None = None,
        max_images: int | None = None,
    ) -> MultimodalContext:
        budget = token_budget if token_budget is not None else self._settings.CONTEXT_TOKEN_BUDGET
        image_slots = max_images if max_images is not None else self._settings.CONTEXT_MAX_IMAGES
        if budget < 1:
            raise ValueError("token_budget must be at least 1")
        if image_slots < 0:
            raise ValueError("max_images must not be negative")

        state = _BuildState(budget=budget)
        ranked = [_normalise(item) for item in passages]
        documents = [item for item in ranked if item[0].type != "image"]
        visuals = [item for item in ranked if item[0].type == "image"]

        self._add_sql(state, sql_results)
        self._add_documents(state, documents)
        await self._add_images(state, visuals, image_slots)

        text = "\n\n".join(state.blocks)
        estimated = state.used_tokens
        logger.info(
            "context built",
            extra={
                "chars": len(text),
                "estimated_tokens": estimated,
                "images": len(state.images),
                "citations": len(state.citations),
                "dropped": len(state.dropped),
            },
        )
        return MultimodalContext(
            query=(query or "").strip() or None,
            text=text,
            images=state.images,
            citations=state.citations,
            char_count=len(text),
            estimated_tokens=estimated,
            token_budget=budget,
            truncated=state.truncated,
            dropped=state.dropped,
            warnings=state.warnings,
        )

    # -- sections -----------------------------------------------------------

    def _add_sql(self, state: _BuildState, results: Sequence[SQLQueryResult]) -> None:
        for index, result in enumerate(results, start=1):
            key = f"S{index}"
            anchor = f"[SQL: result {index}]"
            head = (
                f"--- {key} {anchor} ---\n"
                f"Rows: {result.row_count}{' (truncated)' if result.truncated else ''} · "
                f"Execution time: {result.execution_time_ms:g} ms\n"
                f"Query:\n```sql\n{result.sql}\n```\n"
            )
            table = state.fit_table(head, result.markdown_table, SQL_SECTION)
            if table is None:
                state.drop(f"{key} {anchor}")
                continue
            state.add(SQL_SECTION, head + table)
            state.cite(Citation(key=key, kind="sql", anchor=anchor))

    def _add_documents(self, state: _BuildState, documents: Sequence[tuple[FusedHit, float | None]]) -> None:
        for index, (hit, score) in enumerate(documents, start=1):
            key = f"D{index}"
            anchor = _anchor(hit)
            head = f"--- {key} {anchor} ---{_relevance(score)}\n"
            body = state.fit_text(head, _sanitize(hit.content), DOCUMENT_SECTION)
            if body is None:
                state.drop(f"{key} {anchor}")
                continue
            state.add(DOCUMENT_SECTION, head + body)
            state.cite(_citation(key, "document", anchor, hit, score))

    async def _add_images(
        self, state: _BuildState, visuals: Sequence[tuple[FusedHit, float | None]], max_images: int
    ) -> None:
        index = 0
        for hit, score in visuals:
            if index >= max_images:
                state.drop(f"[Image: {hit.rel_path or hit.chunk_id}] (max_images reached)")
                continue
            loaded = await asyncio.to_thread(self._load_image, hit)
            if isinstance(loaded, str):
                state.warn(loaded)
                continue
            data, media_type, width, height = loaded
            index += 1
            key = f"I{index}"
            anchor = _anchor(hit)
            caption = _caption(hit)
            block = (
                f"--- {key} {anchor} ---{_relevance(score)}\n"
                f"Caption: {caption}\n"
                f"(attached as image {key}: {media_type}, {width}x{height})"
            )
            image_tokens = _image_tokens(width, height)
            if not state.fits(VISUAL_SECTION, block, image_tokens):
                index -= 1
                state.drop(f"{key} {anchor} (token budget)")
                continue
            state.add(VISUAL_SECTION, block, extra_tokens=image_tokens)
            state.images.append(
                ContextImage(
                    key=key,
                    media_type=media_type,
                    data=base64.b64encode(data).decode("ascii"),
                    caption=caption,
                    rel_path=hit.rel_path or "",
                    width=width,
                    height=height,
                    byte_size=len(data),
                    estimated_tokens=image_tokens,
                )
            )
            state.cite(_citation(key, "image", anchor, hit, score))

    def _load_image(self, hit: FusedHit) -> tuple[bytes, str, int, int] | str:
        """Return ``(bytes, media_type, width, height)`` or a warning message."""
        if not hit.rel_path:
            return f"image chunk {hit.chunk_id} has no stored path"
        try:
            path: Path = self._settings.resolve_data_path(hit.rel_path)
        except ValueError as exc:
            return f"refused image path {hit.rel_path!r}: {exc}"
        if not path.is_file():
            return f"image file is missing: {hit.rel_path}"

        data = path.read_bytes()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    image_format = image.format or ""
                    if image_format not in _MEDIA_TYPES:
                        return f"unsupported image format {image_format or 'unknown'}: {hit.rel_path}"
                    width, height = image.size
                    max_side = self._settings.CONTEXT_IMAGE_MAX_SIDE
                    oversized = max(width, height) > max_side or len(data) > self._settings.CONTEXT_MAX_IMAGE_BYTES
                    if oversized:
                        data, image_format, width, height = _downscale(image, image_format, max_side)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            return f"image exceeds the pixel limit ({hit.rel_path}): {exc}"
        except (OSError, ValueError, SyntaxError, UnidentifiedImageError) as exc:
            return f"unreadable image {hit.rel_path}: {exc}"

        if len(data) > self._settings.CONTEXT_MAX_IMAGE_BYTES:
            return f"image is too large even after downscaling ({len(data)} bytes): {hit.rel_path}"
        return data, _MEDIA_TYPES[image_format], width, height


class _BuildState:
    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.used_tokens = 0
        self.blocks: list[str] = []
        self.images: list[ContextImage] = []
        self.citations: list[Citation] = []
        self.dropped: list[str] = []
        self.warnings: list[str] = []
        self.truncated = False
        self._sections: set[str] = set()

    def _section_cost(self, section: str) -> int:
        return 0 if section in self._sections else estimate_tokens(section)

    def remaining(self, section: str) -> int:
        return self.budget - self.used_tokens - self._section_cost(section)

    def fits(self, section: str, block: str, extra_tokens: int = 0) -> bool:
        return estimate_tokens(block) + extra_tokens <= self.remaining(section)

    def add(self, section: str, block: str, extra_tokens: int = 0) -> None:
        if section not in self._sections:
            self._sections.add(section)
            self.used_tokens += estimate_tokens(section)
            self.blocks.append(section)
        self.used_tokens += estimate_tokens(block) + extra_tokens
        self.blocks.append(block)

    def fit_text(self, head: str, body: str, section: str) -> str | None:
        """Trim ``body`` so ``head + body`` fits, or return ``None`` if too little would remain."""
        available = self.remaining(section) - estimate_tokens(head)
        if available <= 0:
            return None
        max_chars = int(available * CHARS_PER_TOKEN)
        if len(body) <= max_chars:
            return body
        if max_chars < MIN_PASSAGE_CHARS:
            return None
        marker = "\n… [truncated to fit the context budget]"
        cut = body[: max_chars - len(marker)]
        cut = cut[: cut.rfind(" ")] if " " in cut else cut
        self.truncated = True
        return cut.rstrip() + marker

    def fit_table(self, head: str, table: str, section: str) -> str | None:
        """Drop trailing table rows until the block fits, keeping the header intact."""
        available = self.remaining(section) - estimate_tokens(head)
        if available <= 0:
            return None
        lines = table.splitlines()
        if estimate_tokens(table) <= available:
            return table
        header, rows = lines[:2], lines[2:]
        kept: list[str] = []
        note_template = "… {n} more row(s) omitted to fit the context budget"
        for row in rows:
            candidate = "\n".join([*header, *kept, row, note_template.format(n=len(rows))])
            if estimate_tokens(candidate) > available:
                break
            kept.append(row)
        if not kept:
            return None
        self.truncated = True
        return "\n".join([*header, *kept, note_template.format(n=len(rows) - len(kept))])

    def cite(self, citation: Citation) -> None:
        self.citations.append(citation)

    def drop(self, label: str) -> None:
        self.truncated = True
        self.dropped.append(label)

    def warn(self, message: str) -> None:
        logger.warning("context source skipped", extra={"reason": message})
        self.warnings.append(message)


def estimate_tokens(text: str) -> int:
    """Model-agnostic estimate: roughly four characters per token."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _image_tokens(width: int, height: int) -> int:
    return min(MAX_IMAGE_TOKENS, math.ceil(width * height / 750))


def _downscale(image: Image.Image, image_format: str, max_side: int) -> tuple[bytes, str, int, int]:
    target_format = _RE_ENCODE_FORMAT[image_format]
    resized = image.copy()
    resized.thumbnail((max_side, max_side))
    if target_format == "JPEG" and resized.mode not in ("RGB", "L"):
        resized = resized.convert("RGB")
    buffer = io.BytesIO()
    resized.save(buffer, format=target_format, optimize=True)
    return buffer.getvalue(), target_format, resized.width, resized.height


def _normalise(item: RerankedHit | FusedHit) -> tuple[FusedHit, float | None]:
    return (item.hit, item.score) if isinstance(item, RerankedHit) else (item, None)


def _anchor(hit: FusedHit) -> str:
    source_type = hit.metadata.get("source_type")
    if source_type == "sql_schema":
        schema = hit.metadata.get("schema_name") or "main"
        return f"[Schema: {schema}.{hit.metadata.get('table_name', 'unknown')}]"
    if source_type == "tabular":
        table = hit.metadata.get("table_name", "unknown")
        return f"[Table: {table} ({hit.metadata.get('filename', 'unknown source')})]"

    label = "Image" if hit.type == "image" else "Doc"
    parts = [f"{label}: {_source_name(hit)}"]
    page = hit.metadata.get("page_number")
    if isinstance(page, int):
        parts.append(f"Page {page}")
    if hit.parent_section:
        parts.append(f"Section {hit.parent_section}")
    return f"[{', '.join(parts)}]"


def _source_name(hit: FusedHit) -> str:
    filename = hit.metadata.get("filename")
    if isinstance(filename, str) and filename:
        return filename
    if hit.rel_path:
        return Path(hit.rel_path).name
    return str(hit.doc_id or hit.chunk_id)


def _citation(key: str, kind: CitationKind, anchor: str, hit: FusedHit, score: float | None) -> Citation:
    page = hit.metadata.get("page_number")
    return Citation(
        key=key,
        kind=kind,
        anchor=anchor,
        chunk_id=hit.chunk_id,
        doc_id=hit.doc_id,
        rel_path=hit.rel_path,
        page=page if isinstance(page, int) else None,
        section=hit.parent_section,
        score=score,
    )


def _caption(hit: FusedHit) -> str:
    caption = hit.metadata.get("caption")
    text = caption if isinstance(caption, str) and caption.strip() else hit.content
    cleaned = " ".join(_sanitize(text).split())
    return cleaned[: CAPTION_MAX_CHARS - 1] + "…" if len(cleaned) > CAPTION_MAX_CHARS else cleaned


def _sanitize(text: str) -> str:
    """Indent any line that would otherwise look like a section or block header."""
    return _SEPARATOR_LINE.sub(lambda match: f" {match.group(0)}", text)


def _relevance(score: float | None) -> str:
    return f" (relevance {score:.3f})" if score is not None else ""
