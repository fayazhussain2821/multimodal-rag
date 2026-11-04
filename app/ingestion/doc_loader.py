"""PDF ingestion with Docling.

Docling performs layout analysis, table structure recognition and (optionally)
OCR. The resulting ``DoclingDocument`` is walked in reading order and turned
into three kinds of chunks:

* ``text``  – section-scoped Markdown, headed by its nearest section title and
  packed up to ``CHUNK_MAX_CHARS``;
* ``table`` – a clean GitHub-flavoured Markdown table (caption kept in metadata);
* ``image`` – a figure written as PNG under ``EXTRACTED_DIR/<doc>/`` and
  referenced by a path relative to ``DATA_DIR``.

Every chunk carries lineage metadata: ``section_path``, ``parent_section``,
``page_number``/``page_numbers``, the source file and a stable ``doc_id``.
"""

from __future__ import annotations

import asyncio
import re
import statistics
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from docling_core.types.doc import (
    CodeItem,
    DocItem,
    DoclingDocument,
    ListItem,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
    TitleItem,
)

from app.core.config import Settings, get_settings
from app.core.files import atomic_save_image, relative_to_root, sha256_file
from app.core.logging import get_logger
from app.ingestion.models import Chunk, IngestionError, UnsupportedFileTypeError, stable_chunk_id

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

logger = get_logger(__name__)

PDF_EXTENSIONS = frozenset({".pdf"})
MIN_FIGURE_SIDE_PX = 32

_PDF_MAGIC = b"%PDF-"
_NUMBERED_HEADING = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2})*)\.?\s+[^\d\s]")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_DOC_ID_DIR_CHARS = 16
# A printed line is never a large fraction of the page, whatever the text boxes claim.
_MAX_LINE_FRACTION = 0.04


@dataclass(slots=True)
class _Block:
    text: str
    pages: set[int] = field(default_factory=set)
    line: _Line | None = None


@dataclass(frozen=True, slots=True)
class _Line:
    """Where a piece of text sits on the page, used to rejoin one printed line."""

    page: int
    top: float
    bottom: float
    left: float
    right: float

    @property
    def centre(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return abs(self.top - self.bottom)


@dataclass(slots=True)
class _SectionTracker:
    stack: list[tuple[int, str]] = field(default_factory=list)

    def enter(self, depth: int, title: str) -> None:
        while self.stack and self.stack[-1][0] >= depth:
            self.stack.pop()
        self.stack.append((depth, title))

    @property
    def path(self) -> list[str]:
        return [title for _, title in self.stack]

    @property
    def depth(self) -> int:
        return len(self.stack)


class PDFLoader:
    """Parse PDFs into text, table and image chunks.

    The Docling converter loads layout and table models on first use, so it is
    built lazily and reused. Conversions are serialised because the underlying
    models are not guaranteed to be thread-safe.
    """

    def __init__(self, settings: Settings | None = None, converter: DocumentConverter | None = None) -> None:
        self._settings = settings or get_settings()
        self._converter = converter
        self._lock = threading.Lock()

    async def load(self, path: Path | str) -> list[Chunk]:
        source = _validate_pdf(Path(path))
        return await asyncio.to_thread(self._load_sync, source)

    def _load_sync(self, source: Path) -> list[Chunk]:
        from docling.datamodel.base_models import ConversionStatus

        doc_id = sha256_file(source)
        with self._lock:
            converter = self._get_converter()
            try:
                result = converter.convert(source, raises_on_error=False)
            except Exception as exc:
                raise IngestionError(f"Docling failed to convert {source.name}: {exc}") from exc

        if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
            messages = "; ".join(error.error_message for error in result.errors) or result.status.value
            raise IngestionError(f"Docling could not convert {source.name}: {messages}")
        if result.status is ConversionStatus.PARTIAL_SUCCESS:
            logger.warning(
                "pdf partially converted",
                extra={"source": str(source), "errors": [error.error_message for error in result.errors]},
            )

        chunks = chunk_docling_document(
            result.document,
            source=source,
            doc_id=doc_id,
            data_dir=self._settings.DATA_DIR,
            extracted_dir=self._settings.EXTRACTED_DIR,
            max_chars=self._settings.CHUNK_MAX_CHARS,
        )
        logger.info(
            "pdf ingested",
            extra={
                "source": str(source),
                "doc_id": doc_id,
                "chunks": len(chunks),
                "tables": sum(chunk.type == "table" for chunk in chunks),
                "images": sum(chunk.type == "image" for chunk in chunks),
            },
        )
        return chunks

    def _get_converter(self) -> DocumentConverter:
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions(
                do_ocr=self._settings.PDF_DO_OCR,
                do_table_structure=True,
                generate_picture_images=True,
                images_scale=self._settings.PDF_IMAGES_SCALE,
            )
            options.table_structure_options.do_cell_matching = True
            self._converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF],
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
            )
        return self._converter


def chunk_docling_document(
    doc: DoclingDocument,
    *,
    source: Path,
    doc_id: str,
    data_dir: Path,
    extracted_dir: Path,
    max_chars: int,
) -> list[Chunk]:
    """Walk a converted document in reading order and emit lineage-annotated chunks.

    ``extracted_dir`` must lie inside ``data_dir``; figure paths are stored relative to ``data_dir``.
    """
    builder = _ChunkBuilder(
        doc, source=source, doc_id=doc_id, data_dir=data_dir, extracted_dir=extracted_dir, max_chars=max_chars
    )
    return builder.build()


class _ChunkBuilder:
    def __init__(
        self, doc: DoclingDocument, *, source: Path, doc_id: str, data_dir: Path, extracted_dir: Path, max_chars: int
    ) -> None:
        self.doc = doc
        self.source = source.resolve()
        self.doc_id = doc_id
        self.data_dir = data_dir
        self.figure_dir = extracted_dir / doc_id[:_DOC_ID_DIR_CHARS]
        self.max_chars = max_chars
        self.sections = _SectionTracker()
        self.blocks: list[_Block] = []
        self.chunks: list[Chunk] = []
        self.figure_count = 0
        self.line_height = _line_height(doc)
        self.caption_refs = {
            ref.cref for item in (*doc.tables, *doc.pictures) for ref in item.captions
        }

    def build(self) -> list[Chunk]:
        for item, _level in self.doc.iterate_items(with_groups=False):
            if isinstance(item, (TitleItem, SectionHeaderItem)):
                self._flush_text()
                title = _clean(item.text)
                if title:
                    self.sections.enter(_heading_depth(item), title)
            elif isinstance(item, TableItem):
                self._flush_text()
                self._add_table(item)
            elif isinstance(item, PictureItem):
                self._flush_text()
                self._add_picture(item)
            elif isinstance(item, TextItem):
                if item.self_ref in self.caption_refs:
                    continue
                rendered = _render_text_item(item)
                if rendered:
                    # Only plain text carries geometry: a list item or code block rendered with
                    # markers must never be spliced into someone else's line.
                    line = _line_of(item) if rendered == _clean(item.text) else None
                    self.blocks.append(_Block(rendered, _pages(item), line))
        self._flush_text()
        return self.chunks

    # -- text ---------------------------------------------------------------

    def _flush_text(self) -> None:
        if not self.blocks:
            return
        path = self.sections.path
        heading = f"{'#' * min(max(self.sections.depth, 1), 6)} {path[-1]}\n\n" if path else ""
        budget = max(self.max_chars - len(heading), self.max_chars // 2)

        blocks = _merge_visual_lines(self.blocks, self.line_height)
        pieces: list[_Block] = []
        for block in blocks:
            pieces.extend(_Block(part, set(block.pages)) for part in _split_oversized(block.text, budget))

        current: list[_Block] = []
        size = 0
        for piece in pieces:
            added = len(piece.text) + (2 if current else 0)
            if current and size + added > budget:
                self._emit_text(heading, current)
                current, size = [], 0
                added = len(piece.text)
            current.append(piece)
            size += added
        if current:
            self._emit_text(heading, current)
        self.blocks = []

    def _emit_text(self, heading: str, blocks: list[_Block]) -> None:
        body = "\n\n".join(block.text for block in blocks)
        pages = set().union(*(block.pages for block in blocks))
        self._append("text", heading + body, pages=pages)

    # -- tables -------------------------------------------------------------

    def _add_table(self, item: TableItem) -> None:
        markdown = _table_to_markdown(item)
        if markdown is None:
            logger.debug("empty table skipped", extra={"source": str(self.source), "ref": item.self_ref})
            return
        caption = _clean(item.caption_text(self.doc)) or None
        self._append(
            "table",
            markdown,
            pages=_pages(item),
            extra={
                "caption": caption,
                "num_rows": item.data.num_rows,
                "num_cols": item.data.num_cols,
                "bbox": _bbox(item),
                "element_ref": item.self_ref,
            },
        )

    # -- figures ------------------------------------------------------------

    def _add_picture(self, item: PictureItem) -> None:
        image = item.get_image(self.doc)
        if image is None:
            logger.warning("figure without image data skipped", extra={"source": str(self.source), "ref": item.self_ref})
            return
        if min(image.size) < MIN_FIGURE_SIDE_PX:
            logger.debug("tiny figure skipped", extra={"source": str(self.source), "size": image.size})
            return

        self.figure_count += 1
        image_path = self.figure_dir / f"figure-{self.figure_count:04d}.png"
        atomic_save_image(image, image_path)

        pages = _pages(item)
        caption = _clean(item.caption_text(self.doc)) or None
        self._append(
            "image",
            caption or self._figure_description(),
            pages=pages,
            image_path=relative_to_root(image_path, self.data_dir),
            extra={
                "caption": caption,
                "width": image.width,
                "height": image.height,
                "bbox": _bbox(item),
                "element_ref": item.self_ref,
            },
        )

    def _figure_description(self) -> str:
        """Stand-in text for a figure the document gives no caption for.

        Deliberately free of the document's name, page and section. Those words are
        shared by every figure in the file, so a question naming the document matched
        all of them lexically and densely at once, and they crowded the real text out
        of retrieval entirely: a ticket's 19 barcodes took the whole top 15, and the
        page holding the answer was never retrieved. Where a figure sits is metadata,
        and the citation anchor is built from that; it is not searchable content.
        """
        return f"Figure {self.figure_count}"

    # -- common -------------------------------------------------------------

    def _append(
        self,
        chunk_type: str,
        content: str,
        *,
        pages: set[int],
        image_path: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        index = len(self.chunks)
        path = self.sections.path
        metadata: dict[str, Any] = {
            "source": str(self.source),
            "filename": self.source.name,
            "source_type": "pdf",
            "doc_id": self.doc_id,
            "chunk_index": index,
            "page_number": min(pages) if pages else None,
            "page_numbers": sorted(pages),
            "page_count": self.doc.num_pages(),
            "parent_section": path[-1] if path else None,
            "section_path": path,
        }
        if extra:
            metadata.update(extra)
        self.chunks.append(
            Chunk(
                id=stable_chunk_id(self.doc_id, chunk_type, str(index)),
                type=chunk_type,  # type: ignore[arg-type]
                content=content,
                image_path=image_path,
                metadata=metadata,
            )
        )


def _validate_pdf(path: Path) -> Path:
    if path.suffix.lower() not in PDF_EXTENSIONS:
        raise UnsupportedFileTypeError(f"not a PDF file: {path.name}")
    if not path.is_file():
        raise IngestionError(f"file not found: {path}")
    with path.open("rb") as handle:
        header = handle.read(1024)
    if _PDF_MAGIC not in header:
        raise UnsupportedFileTypeError(f"{path.name} does not contain a PDF header")
    return path


def _heading_depth(item: TitleItem | SectionHeaderItem) -> int:
    if isinstance(item, TitleItem):
        return 0
    numbered = _NUMBERED_HEADING.match(item.text)
    if numbered:
        return len(numbered.group(1).split("."))
    return item.level


def _render_text_item(item: TextItem) -> str:
    text = _clean(item.text)
    if not text:
        return ""
    if isinstance(item, ListItem):
        marker = item.marker.strip() if item.marker and item.marker.strip() else "-"
        return f"{marker} {text}"
    if isinstance(item, CodeItem):
        language = item.code_language.value.lower() if item.code_language else ""
        language = "" if language == "unknown" else language
        return f"```{language}\n{item.text.strip()}\n```"
    return text


def _table_to_markdown(item: TableItem) -> str | None:
    grid = [row for row in item.data.grid if any(_clean(cell.text) for cell in row)]
    if not grid:
        return None

    width = max(len(row) for row in grid)
    rows = [[_markdown_cell(cell.text) for cell in row] + [""] * (width - len(row)) for row in grid]

    # Docling repeats a spanning header cell across its columns; merge stacked header rows per column.
    header_count = 0
    for row in grid:
        if all(cell.column_header for cell in row):
            header_count += 1
        else:
            break
    if header_count > 1:
        header = [" / ".join(dict.fromkeys(part for part in column if part)) for column in zip(*rows[:header_count])]
        body = rows[header_count:]
    else:
        header, body = rows[0], rows[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *("| " + " | ".join(row) + " |" for row in body),
    ]
    return "\n".join(lines)


def _markdown_cell(text: str) -> str:
    return _clean(text).replace("|", "\\|")


def _split_oversized(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    for sentence in _SENTENCE_BOUNDARY.split(text):
        if len(sentence) <= limit:
            parts.append(sentence)
        else:
            parts.extend(_hard_wrap(sentence, limit))
    return _pack(parts, limit, " ")


def _hard_wrap(text: str, limit: int) -> list[str]:
    words: list[str] = []
    for word in text.split():
        words.extend(word[i : i + limit] for i in range(0, len(word), limit))
    return _pack(words, limit, " ")


def _pack(parts: list[str], limit: int, separator: str) -> list[str]:
    packed: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{separator}{part}" if current else part
        if current and len(candidate) > limit:
            packed.append(current)
            current = part
        else:
            current = candidate
    if current:
        packed.append(current)
    return packed


def _line_of(item: DocItem) -> _Line | None:
    """The item's position on the page, as the box covering every region it occupies.

    Docling reports more than one region for text split across fragments; the union is
    where the item sits. An item covering two printed lines ends up taller than a line
    and so is never spliced into one.
    """
    if not item.prov or len({prov.page_no for prov in item.prov}) != 1:
        return None
    boxes = [prov.bbox for prov in item.prov]
    return _Line(
        page=item.prov[0].page_no,
        top=max(max(box.t, box.b) for box in boxes),
        bottom=min(min(box.t, box.b) for box in boxes),
        left=min(min(box.l, box.r) for box in boxes),
        right=max(max(box.l, box.r) for box in boxes),
    )


def _merge_visual_lines(blocks: list[_Block], line_height: float) -> list[_Block]:
    """Rejoin text that shares one printed line but was emitted out of order.

    Two-column key/value layouts - invoices, tickets, spec sheets - are read down one
    column and then the other, so a label can be followed by a value from a different
    row: a ticket whose total is 26467 came out as ``Total Amount: INR 1256P2``, which
    is a tax line from 60pt higher up the page. Items whose vertical centres coincide
    are on the same printed line, so they are merged left to right; everything else
    keeps the order Docling gave it.

    Only single-line items take part. A multi-line paragraph's box spans many lines, so
    in a genuine two-column article the two columns' paragraphs are never merged.
    """
    if line_height <= 0:
        return blocks
    tolerance = line_height * 0.4
    ceiling = line_height * 1.5

    def joinable(line: _Line | None) -> bool:
        return line is not None and line.height <= ceiling

    groups: list[list[_Block]] = []
    for block in blocks:
        line = block.line
        target: list[_Block] | None = None
        if joinable(line):
            assert line is not None
            for group in groups:
                head = group[0].line
                if head is None or head.page != line.page or not joinable(head):
                    continue
                if abs(head.centre - line.centre) > tolerance:
                    continue
                # Side by side, never overlapping: two fragments of one line.
                if any(
                    member.line is not None and line.left < member.line.right and member.line.left < line.right
                    for member in group
                ):
                    continue
                target = group
                break
        if target is None:
            groups.append([block])
        else:
            target.append(block)

    merged: list[_Block] = []
    for group in groups:
        if len(group) == 1:
            merged.append(group[0])
            continue
        ordered = sorted(group, key=lambda block: block.line.left if block.line else 0.0)
        merged.append(
            _Block(
                " ".join(block.text for block in ordered),
                set().union(*(block.pages for block in group)),
                ordered[0].line,
            )
        )
    return merged


def _line_height(doc: DoclingDocument) -> float:
    """How tall one printed line is, so "same line" can be judged in the document's own scale.

    A low percentile rather than the median: in a document of long paragraphs the median
    box spans many lines, and taking it would make two columns of prose look like one
    line each. Capped against the page as well, so a document with no short text at all
    cannot end up with an absurd idea of a line.
    """
    heights = sorted(
        abs(item.prov[0].bbox.t - item.prov[0].bbox.b)
        for item in doc.texts
        if item.prov and _clean(item.text)
    )
    if not heights:
        return 0.0
    shortest = heights[len(heights) // 4]  # 25th percentile
    pages = [page.size.height for page in doc.pages.values() if page.size]
    ceiling = statistics.median(pages) * _MAX_LINE_FRACTION if pages else shortest
    return min(shortest, ceiling)


def _pages(item: DocItem) -> set[int]:
    return {prov.page_no for prov in item.prov}


def _bbox(item: DocItem) -> dict[str, Any] | None:
    if not item.prov:
        return None
    box = item.prov[0].bbox
    return {"l": box.l, "t": box.t, "r": box.r, "b": box.b, "coord_origin": box.coord_origin.value}


def _clean(text: str) -> str:
    return " ".join(text.split())
