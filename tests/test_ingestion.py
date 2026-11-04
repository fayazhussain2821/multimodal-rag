from __future__ import annotations

import asyncio
import io
import os
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest
from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    ProvenanceItem,
    TableCell,
    TableData,
)
from PIL import ExifTags, Image, ImageDraw
from pydantic import ValidationError

from app.core.config import Settings
from app.core.files import atomic_save_image, atomic_write_bytes, sha256_file
from app.ingestion.doc_loader import PDFLoader, chunk_docling_document
from app.ingestion.image_loader import ImageLoader
from app.ingestion.models import Chunk, IngestionError, UnsupportedFileTypeError, stable_chunk_id
from app.ingestion.schema_indexer import SchemaIndexer
from app.ingestion.tabular_loader import TabularLoader, derive_table_name, validate_table_name

WIRE_KEYS = {"id", "type", "content", "image_path", "metadata"}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(DATA_DIR=tmp_path / "data", PDF_DO_OCR=False, CHUNK_MAX_CHARS=1500)


# =============================================================================
# Shared models and file helpers
# =============================================================================


def test_chunk_wire_format() -> None:
    chunk = Chunk(id="x", type="text", content="hello", metadata={"page_number": 1})

    assert set(chunk.model_dump()) == WIRE_KEYS
    assert chunk.model_dump()["image_path"] is None


def test_image_chunk_requires_image_path() -> None:
    with pytest.raises(ValidationError, match="require image_path"):
        Chunk(id="x", type="image", content="figure")


def test_text_chunk_rejects_image_path() -> None:
    with pytest.raises(ValidationError, match="must not set image_path"):
        Chunk(id="x", type="table", content="| a |", image_path="/tmp/a.png")


def test_stable_chunk_id_is_deterministic_uuid() -> None:
    first = stable_chunk_id("doc", "text", "0")

    assert first == stable_chunk_id("doc", "text", "0")
    assert first != stable_chunk_id("doc", "text", "1")
    assert stable_chunk_id("a", "bc") != stable_chunk_id("ab", "c")
    assert len(first) == 36


def test_atomic_write_replaces_content_and_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.bin"

    atomic_write_bytes(target, b"one")
    atomic_write_bytes(target, b"two")

    assert target.read_bytes() == b"two"
    assert sorted(p.name for p in target.parent.iterdir()) == ["file.bin"]


def test_atomic_image_save_failure_keeps_previous_file(tmp_path: Path) -> None:
    target = tmp_path / "figure.png"
    target.write_bytes(b"previous")

    with pytest.raises((KeyError, ValueError, OSError)):
        atomic_save_image(Image.new("RGB", (4, 4)), target, image_format="NOT-A-FORMAT")

    assert target.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["figure.png"]


# =============================================================================
# doc_loader: chunking a DoclingDocument
# =============================================================================


def _prov(page: int = 1) -> ProvenanceItem:
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(l=50, t=700, r=550, b=650, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 0),
    )


def _prov_at(left: float, right: float, top: float, height: float = 12.0, page: int = 1) -> ProvenanceItem:
    """A provenance box at a precise spot, for testing how a printed page is read."""
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(l=left, t=top, r=right, b=top - height, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 0),
    )


def test_two_column_key_values_are_paired_by_their_printed_line(tmp_path: Path) -> None:
    """Labels on the left, amounts on the right, emitted in the order Docling reads them.

    Reading down one column and then the other leaves a label next to a value from a
    different row: a real ticket came out saying ``Total Amount: INR 1256P2`` when the
    total was 26467 and 1256P2 was a tax line 60pt higher up the page.
    """
    doc = _new_doc(pages=1)
    # (text, left, right, top) - the order here is Docling's, not the page's.
    for text, left, right, top in [
        ("Base Fare:", 300, 346, 173),
        ("INR 13125", 495, 540, 173),
        ("Taxes:", 300, 327, 146),
        ("INR 1770IN", 495, 544, 146),
        ("Carrier Imposed Fees:", 300, 395, 107),
        ("INR 1117K3", 495, 545, 134),
        ("INR 8869YQ", 495, 547, 107),
        ("Total Amount:", 300, 363, 61),
        ("INR 1256P2", 495, 546, 121),
        ("INR 26467", 495, 540, 61),
    ]:
        doc.add_text(label=DocItemLabel.TEXT, text=text, prov=_prov_at(left, right, top))

    [chunk] = _chunk(doc, tmp_path)

    assert "Total Amount: INR 26467" in chunk.content
    assert "Base Fare: INR 13125" in chunk.content
    assert "Taxes: INR 1770IN" in chunk.content
    assert "Carrier Imposed Fees: INR 8869YQ" in chunk.content
    # The failure that made the document state a wrong total.
    assert "Total Amount: INR 1256P2" not in chunk.content
    # Continuation amounts keep their own lines rather than attaching to a label.
    assert "INR 1117K3" in chunk.content and "INR 1256P2" in chunk.content


def test_a_value_is_never_paired_with_a_label_from_another_row(tmp_path: Path) -> None:
    """The guarantee this gives: a label only ever takes the value printed beside it.

    Columns of unrelated text that share a row are still run together - separating
    side-by-side columns is a layout problem this does not attempt - but no amount is
    ever attached to a label it does not belong to.
    """
    doc = _new_doc(pages=1)
    for text, left, right, top in [
        ("Amount due:", 300, 370, 146),
        ("INR 500", 495, 544, 120),  # printed a row lower: belongs to the line below
        ("Amount paid:", 300, 372, 120),
        ("INR 900", 495, 544, 146),
    ]:
        doc.add_text(label=DocItemLabel.TEXT, text=text, prov=_prov_at(left, right, top))

    [chunk] = _chunk(doc, tmp_path)

    assert "Amount due: INR 900" in chunk.content
    assert "Amount paid: INR 500" in chunk.content
    assert "Amount due: INR 500" not in chunk.content


def test_multi_line_paragraphs_side_by_side_are_never_merged(tmp_path: Path) -> None:
    """A two-column article: each paragraph box spans several lines, so nothing is joined."""
    doc = _new_doc(pages=1)
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="The first column carries a long paragraph of flowing prose.",
        prov=_prov_at(50, 290, 700, height=60),
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="The second column carries its own separate paragraph.",
        prov=_prov_at(320, 560, 700, height=60),
    )

    [chunk] = _chunk(doc, tmp_path)

    assert "flowing prose. The second column" not in chunk.content
    assert "flowing prose." in chunk.content and "separate paragraph." in chunk.content


def test_inspect_renders_filters_and_counts(tmp_path: Path) -> None:
    from app.ingestion.inspect import render

    chunks = [
        Chunk(id="a", type="text", content="Total Amount: INR 26467",
              metadata={"doc_id": "d", "page_numbers": [1], "parent_section": "FARE DETAILS"}),
        Chunk(id="b", type="text", content="Baggage allowance",
              metadata={"doc_id": "d", "page_numbers": [2], "parent_section": None}),
    ]

    everything = render(chunks, page=None, grep=None, width=0)
    assert "2 chunk(s) extracted; 2 shown" in everything and "text: 2" in everything
    assert "section: FARE DETAILS" in everything and "INR 26467" in everything

    assert "1 shown" in render(chunks, page=2, grep=None, width=0)
    assert "Baggage" in render(chunks, page=2, grep=None, width=0)
    assert "INR 26467" in render(chunks, page=None, grep="total amount", width=0)
    assert "Baggage" not in render(chunks, page=None, grep="total amount", width=0)
    assert render(chunks, page=None, grep=None, width=5).count("\u2026") == 2  # truncation marker


async def test_inspect_rejects_a_file_it_cannot_read(settings: Settings, tmp_path: Path) -> None:
    from app.ingestion.inspect import extract

    target = tmp_path / "notes.docx"
    target.write_bytes(b"not a document we handle")

    with pytest.raises(UnsupportedFileTypeError):
        await extract(target, settings)


def test_inspect_reports_a_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from app.ingestion.inspect import main

    assert main([str(tmp_path / "nope.pdf")]) == 2
    assert "no such file" in capsys.readouterr().err


def _table_data(rows: list[list[str]], header_rows: int = 1) -> TableData:
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
            column_header=r < header_rows,
        )
        for r, row in enumerate(rows)
        for c, text in enumerate(row)
    ]
    return TableData(num_rows=len(rows), num_cols=max((len(row) for row in rows), default=0), table_cells=cells)


def _new_doc(pages: int = 2) -> DoclingDocument:
    doc = DoclingDocument(name="report")
    for page in range(1, pages + 1):
        doc.add_page(page_no=page, size={"width": 612, "height": 792})
    return doc


def _chunk(doc: DoclingDocument, tmp_path: Path, max_chars: int = 1500) -> list[Chunk]:
    return chunk_docling_document(
        doc,
        source=tmp_path / "report.pdf",
        doc_id="ab" * 32,
        data_dir=tmp_path,
        extracted_dir=tmp_path / "extracted",
        max_chars=max_chars,
    )


def _report_doc() -> DoclingDocument:
    doc = _new_doc()
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="CONFIDENTIAL", prov=_prov(), content_layer=ContentLayer.FURNITURE)
    doc.add_title("Quarterly Report", prov=_prov())
    doc.add_heading("1. Revenue", level=1, prov=_prov())
    doc.add_text(label=DocItemLabel.TEXT, text="Revenue grew 12% year over year.", prov=_prov())
    doc.add_heading("1.1 EMEA", level=1, prov=_prov(2))
    doc.add_text(label=DocItemLabel.TEXT, text="EMEA led growth with enterprise renewals.", prov=_prov(2))
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Table 1: Revenue by region", prov=_prov(2))
    doc.add_table(
        data=_table_data([["Region", "Revenue"], ["EMEA", "4200"], ["APAC", "3100"]]),
        caption=caption,
        prov=_prov(2),
    )
    doc.add_heading("2. Costs", level=1, prov=_prov(2))
    group = doc.add_list_group()
    doc.add_list_item("Headcount", parent=group, prov=_prov(2))
    doc.add_list_item("Cloud spend", parent=group, prov=_prov(2))
    figure_caption = doc.add_text(label=DocItemLabel.CAPTION, text="Figure 1: Cost trend", prov=_prov(2))
    doc.add_picture(
        image=ImageRef.from_pil(Image.new("RGB", (120, 80), (200, 30, 30)), dpi=72),
        caption=figure_caption,
        prov=_prov(2),
    )
    return doc


def test_text_chunks_carry_hierarchical_lineage(tmp_path: Path) -> None:
    chunks = _chunk(_report_doc(), tmp_path)
    texts = [chunk for chunk in chunks if chunk.type == "text"]

    assert [chunk.metadata["section_path"] for chunk in texts] == [
        ["Quarterly Report", "1. Revenue"],
        ["Quarterly Report", "1. Revenue", "1.1 EMEA"],
        ["Quarterly Report", "2. Costs"],
    ]
    assert [chunk.metadata["parent_section"] for chunk in texts] == ["1. Revenue", "1.1 EMEA", "2. Costs"]
    assert texts[0].content == "## 1. Revenue\n\nRevenue grew 12% year over year."
    assert texts[1].content.startswith("### 1.1 EMEA\n\n")
    assert texts[0].metadata["page_number"] == 1
    assert texts[1].metadata["page_numbers"] == [2]


def test_list_items_render_as_markdown_bullets(tmp_path: Path) -> None:
    costs = next(c for c in _chunk(_report_doc(), tmp_path) if c.metadata["parent_section"] == "2. Costs" and c.type == "text")

    assert costs.content == "## 2. Costs\n\n- Headcount\n\n- Cloud spend"


def test_page_furniture_and_captions_are_not_text_chunks(tmp_path: Path) -> None:
    text = "\n".join(chunk.content for chunk in _chunk(_report_doc(), tmp_path) if chunk.type == "text")

    assert "CONFIDENTIAL" not in text
    assert "Table 1" not in text
    assert "Figure 1" not in text


def test_table_chunk_is_clean_markdown_with_caption_metadata(tmp_path: Path) -> None:
    [table] = [chunk for chunk in _chunk(_report_doc(), tmp_path) if chunk.type == "table"]

    assert table.content == "| Region | Revenue |\n| --- | --- |\n| EMEA | 4200 |\n| APAC | 3100 |"
    assert table.image_path is None
    assert table.metadata["caption"] == "Table 1: Revenue by region"
    assert (table.metadata["num_rows"], table.metadata["num_cols"]) == (3, 2)
    assert table.metadata["parent_section"] == "1.1 EMEA"
    assert table.metadata["page_number"] == 2
    assert table.metadata["bbox"]["coord_origin"] == "BOTTOMLEFT"


def test_stacked_headers_are_merged_and_pipes_escaped(tmp_path: Path) -> None:
    doc = _new_doc(1)
    cells = [
        TableCell(text="Revenue", start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=0,
                  end_col_offset_idx=2, col_span=2, column_header=True),
        TableCell(text="2023", start_row_offset_idx=1, end_row_offset_idx=2, start_col_offset_idx=0,
                  end_col_offset_idx=1, column_header=True),
        TableCell(text="2024", start_row_offset_idx=1, end_row_offset_idx=2, start_col_offset_idx=1,
                  end_col_offset_idx=2, column_header=True),
        TableCell(text="a|b", start_row_offset_idx=2, end_row_offset_idx=3, start_col_offset_idx=0,
                  end_col_offset_idx=1),
        TableCell(text="12", start_row_offset_idx=2, end_row_offset_idx=3, start_col_offset_idx=1,
                  end_col_offset_idx=2),
    ]
    doc.add_table(data=TableData(num_rows=3, num_cols=2, table_cells=cells), prov=_prov())

    [table] = _chunk(doc, tmp_path)

    assert table.content == "| Revenue / 2023 | Revenue / 2024 |\n| --- | --- |\n| a\\|b | 12 |"


def test_empty_table_is_skipped(tmp_path: Path) -> None:
    doc = _new_doc(1)
    doc.add_table(data=TableData(num_rows=0, num_cols=0, table_cells=[]), prov=_prov())

    assert _chunk(doc, tmp_path) == []


def test_figure_is_extracted_to_png(tmp_path: Path) -> None:
    [figure] = [chunk for chunk in _chunk(_report_doc(), tmp_path) if chunk.type == "image"]

    assert figure.image_path == f"extracted/{'ab' * 8}/figure-0001.png"
    stored = tmp_path / figure.image_path
    with Image.open(stored) as image:
        assert image.format == "PNG"
        assert image.size == (120, 80)
    assert figure.content == "Figure 1: Cost trend"
    assert figure.metadata["caption"] == "Figure 1: Cost trend"
    assert (figure.metadata["width"], figure.metadata["height"]) == (120, 80)
    assert figure.metadata["parent_section"] == "2. Costs"
    assert figure.metadata["page_number"] == 2


def test_uncaptioned_figure_is_not_indexed_under_the_documents_own_name(tmp_path: Path) -> None:
    """An uncaptioned figure must carry no searchable words from its document.

    Indexing "Figure 1 from report.pdf, page 3, section 'Architecture'" gave every
    figure in a file the file's own words, so any question naming the document matched
    all of them at once. On a ticket with 19 barcode figures they took the entire top
    15 of retrieval and the page holding the answer was never returned.
    """
    doc = _new_doc(3)
    doc.add_heading("Architecture", level=1, prov=_prov(3))
    doc.add_picture(image=ImageRef.from_pil(Image.new("RGB", (64, 64)), dpi=72), prov=_prov(3))

    [figure] = _chunk(doc, tmp_path)

    assert figure.content == "Figure 1"
    assert "report.pdf" not in figure.content
    assert "Architecture" not in figure.content
    assert figure.metadata["caption"] is None
    # Where it sits is still known - the citation anchor is built from this.
    assert figure.metadata["page_numbers"] == [3]
    assert figure.metadata["parent_section"] == "Architecture"


def test_a_real_caption_is_still_indexed(tmp_path: Path) -> None:
    """A caption the document actually provides is the figure's text and must survive."""
    doc = _new_doc(2)
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Figure 2: quarterly revenue by region", prov=_prov(2))
    doc.add_picture(
        image=ImageRef.from_pil(Image.new("RGB", (64, 64)), dpi=72), prov=_prov(2), caption=caption
    )

    [figure] = _chunk(doc, tmp_path)

    assert figure.content == "Figure 2: quarterly revenue by region"
    assert figure.metadata["caption"] == "Figure 2: quarterly revenue by region"


def test_tiny_and_imageless_figures_are_skipped(tmp_path: Path) -> None:
    doc = _new_doc(1)
    doc.add_picture(image=ImageRef.from_pil(Image.new("RGB", (16, 200)), dpi=72), prov=_prov())
    doc.add_picture(prov=_prov())

    assert _chunk(doc, tmp_path) == []
    assert not (tmp_path / "extracted").exists()


def test_long_sections_split_within_limit_without_losing_words(tmp_path: Path) -> None:
    sentences = [f"Sentence number {i} explains a detail about regional revenue performance." for i in range(60)]
    doc = _new_doc(1)
    doc.add_heading("Details", level=1, prov=_prov())
    doc.add_text(label=DocItemLabel.TEXT, text=" ".join(sentences), prov=_prov())
    doc.add_text(label=DocItemLabel.TEXT, text="x" * 1200, prov=_prov())

    chunks = _chunk(doc, tmp_path, max_chars=500)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 500 for chunk in chunks)
    assert all(chunk.content.startswith("# Details\n\n") for chunk in chunks)
    # Word boundaries inside the unbreakable 1200-char token move, so compare with whitespace removed.
    bodies = "".join(chunk.content.removeprefix("# Details\n\n") for chunk in chunks)
    assert "".join(bodies.split()) == "".join(sentences).replace(" ", "") + "x" * 1200


def test_chunk_ids_are_stable_and_unique(tmp_path: Path) -> None:
    first = _chunk(_report_doc(), tmp_path)
    second = _chunk(_report_doc(), tmp_path)

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert len({chunk.id for chunk in first}) == len(first)
    assert [chunk.metadata["chunk_index"] for chunk in first] == list(range(len(first)))
    assert all(set(chunk.model_dump()) == WIRE_KEYS for chunk in first)


def test_numbered_headings_override_flat_docling_levels(tmp_path: Path) -> None:
    doc = _new_doc(1)
    for heading in ("3 Results", "3.2 Latency", "3.2.1 p99", "4. Discussion"):
        doc.add_heading(heading, level=1, prov=_prov())
        doc.add_text(label=DocItemLabel.TEXT, text=f"Body of {heading}.", prov=_prov())
    doc.add_heading("2024 Annual Targets", level=1, prov=_prov())
    doc.add_text(label=DocItemLabel.TEXT, text="Year-numbered headings are not section numbers.", prov=_prov())

    paths = [chunk.metadata["section_path"] for chunk in _chunk(doc, tmp_path)]

    assert paths == [
        ["3 Results"],
        ["3 Results", "3.2 Latency"],
        ["3 Results", "3.2 Latency", "3.2.1 p99"],
        ["4. Discussion"],
        ["2024 Annual Targets"],
    ]


# =============================================================================
# doc_loader: PDFLoader
# =============================================================================


async def test_pdf_loader_rejects_wrong_extension(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")
    loader = PDFLoader(settings)

    with pytest.raises(UnsupportedFileTypeError):
        await loader.load(path)
    assert loader._converter is None


async def test_pdf_loader_rejects_missing_file(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="not found"):
        await PDFLoader(settings).load(tmp_path / "missing.pdf")


async def test_pdf_loader_rejects_non_pdf_bytes(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"PK\x03\x04 this is a zip file")

    with pytest.raises(UnsupportedFileTypeError, match="PDF header"):
        await PDFLoader(settings).load(path)


def _write_minimal_pdf(path: Path) -> None:
    """A one-page, born-digital PDF with headings, a paragraph, a ruled table and an embedded JPEG chart."""
    chart = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(chart)
    for index, height in enumerate([120, 200, 90, 250]):
        draw.rectangle([40 + index * 85, 280 - height, 100 + index * 85, 280], fill=(30, 90 + index * 40, 200))
    draw.line([30, 280, 380, 280], fill="black", width=3)
    draw.line([30, 20, 30, 280], fill="black", width=3)
    buffer = io.BytesIO()
    chart.save(buffer, "JPEG", quality=90)
    jpeg = buffer.getvalue()

    ops: list[str] = []

    def text(x: int, y: int, size: int, value: str, font: str = "F1") -> None:
        escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"BT /{font} {size} Tf {x} {y} Td ({escaped}) Tj ET")

    text(72, 740, 22, "Quarterly Operations Report", "F2")
    text(72, 700, 15, "1. Revenue Overview", "F2")
    for offset, line in enumerate(
        [
            "Revenue grew strongly across all regions during the third quarter of the fiscal year.",
            "The EMEA region contributed the largest share, driven by enterprise renewals and new",
            "logos in the manufacturing vertical. APAC growth accelerated after the pricing change.",
        ]
    ):
        text(72, 675 - 14 * offset, 10, line)
    text(72, 610, 15, "2. Regional Breakdown", "F2")
    rows = [["Region", "Revenue", "Growth"], ["EMEA", "4200", "12%"], ["APAC", "3100", "18%"], ["Americas", "5100", "7%"]]
    top, row_height, xs = 590, 22, [72, 212, 352, 492]
    ops.append("0.5 w")
    for r in range(len(rows) + 1):
        ops.append(f"{xs[0]} {top - r * row_height} m {xs[-1]} {top - r * row_height} l S")
    for x in xs:
        ops.append(f"{x} {top} m {x} {top - len(rows) * row_height} l S")
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            text(xs[c] + 6, top - (r + 1) * row_height + 7, 10, cell, "F2" if r == 0 else "F1")
    text(72, 480, 15, "3. Growth Chart", "F2")
    ops.append("q 300 0 0 225 72 230 cm /Im1 Do Q")
    text(72, 212, 9, "Figure 1: Revenue by quarter.")
    content = "\n".join(ops).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> "
        b"/XObject << /Im1 6 0 R >> >> /Contents 7 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Type /XObject /Subtype /Image /Width 400 /Height 300 /ColorSpace /DeviceRGB /BitsPerComponent 8 "
        b"/Filter /DCTDecode /Length " + str(len(jpeg)).encode() + b" >>\nstream\n" + jpeg + b"\nendstream",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    out.write("".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(out.getvalue())


@pytest.fixture(scope="module")
def converted_pdf(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Settings, list[Chunk]]:
    root = tmp_path_factory.mktemp("docling")
    pdf = root / "quarterly.pdf"
    _write_minimal_pdf(pdf)
    pdf_settings = Settings(DATA_DIR=root / "data", PDF_DO_OCR=False)
    chunks = asyncio.run(PDFLoader(pdf_settings).load(pdf))
    return pdf, pdf_settings, chunks


@pytest.mark.docling
def test_real_pdf_yields_text_table_and_figure(converted_pdf: tuple[Path, Settings, list[Chunk]]) -> None:
    pdf, pdf_settings, chunks = converted_pdf
    by_type = {kind: [c for c in chunks if c.type == kind] for kind in ("text", "table", "image")}

    assert any("Revenue grew strongly" in chunk.content for chunk in by_type["text"])
    revenue = next(chunk for chunk in by_type["text"] if "Revenue grew strongly" in chunk.content)
    assert revenue.metadata["parent_section"] == "1. Revenue Overview"
    assert revenue.content.startswith("#")

    [table] = by_type["table"]
    assert table.content.splitlines()[0] == "| Region | Revenue | Growth |"
    assert "| Americas | 5100 | 7% |" in table.content
    assert table.metadata["parent_section"] == "2. Regional Breakdown"
    assert table.metadata["page_number"] == 1

    [figure] = by_type["image"]
    assert figure.content == "Figure 1: Revenue by quarter."
    assert figure.image_path is not None
    assert not Path(figure.image_path).is_absolute()
    assert figure.image_path.startswith("extracted/")
    assert pdf_settings.resolve_data_path(figure.image_path).is_file()

    doc_id = sha256_file(pdf)
    assert all(chunk.metadata["doc_id"] == doc_id for chunk in chunks)
    assert all(chunk.metadata["source_type"] == "pdf" and chunk.metadata["page_count"] == 1 for chunk in chunks)


# =============================================================================
# image_loader
# =============================================================================


def _save(image: Image.Image, path: Path, image_format: str, **params: object) -> Path:
    image.save(path, image_format, **params)
    return path


async def test_png_with_alpha_is_profiled(settings: Settings, tmp_path: Path) -> None:
    path = _save(Image.new("RGBA", (320, 200), (0, 128, 255, 128)), tmp_path / "network_topologyDiagram.png", "PNG",
                 dpi=(144, 144))

    chunk = await ImageLoader(settings).load(path)

    assert chunk.type == "image"
    assert set(chunk.model_dump()) == WIRE_KEYS
    meta = chunk.metadata
    assert (meta["width"], meta["height"]) == (320, 200)
    assert (meta["format"], meta["mode"], meta["mime_type"]) == ("PNG", "RGBA", "image/png")
    assert meta["has_alpha"] is True
    assert meta["dpi"] == [144.0, 144.0]
    assert meta["aspect_ratio"] == 1.6
    assert meta["file_size_bytes"] == path.stat().st_size
    assert meta["doc_id"] == sha256_file(path)
    assert chunk.content == (
        "Image network_topologyDiagram.png (network topology Diagram): 320x200 pixels, PNG format, "
        "RGBA color mode, with transparency."
    )


async def test_image_is_copied_atomically_into_extracted_dir(settings: Settings, tmp_path: Path) -> None:
    path = _save(Image.new("RGB", (50, 40), "green"), tmp_path / "photo.jpeg", "JPEG")

    chunk = await ImageLoader(settings).load(path)

    assert chunk.image_path == f"extracted/{sha256_file(path)[:16]}/image.jpg"
    stored = settings.resolve_data_path(chunk.image_path)
    assert stored.read_bytes() == path.read_bytes()
    assert [p.name for p in stored.parent.iterdir()] == ["image.jpg"]


async def test_jpeg_exif_orientation_and_camera_tags(settings: Settings, tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    exif[ExifTags.Base.Make] = "Canon"
    exif[ExifTags.Base.Model] = "EOS R5"
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "2024:05:01 10:00:00"
    path = _save(Image.new("RGB", (400, 300), "white"), tmp_path / "site.jpg", "JPEG", exif=exif)

    chunk = await ImageLoader(settings).load(path)

    meta = chunk.metadata
    assert meta["orientation"] == 6
    assert (meta["width"], meta["height"]) == (300, 400)
    assert (meta["stored_width"], meta["stored_height"]) == (400, 300)
    assert meta["exif"] == {"make": "Canon", "model": "EOS R5", "datetime_original": "2024:05:01 10:00:00"}
    assert chunk.content.endswith("captured with Canon EOS R5.")


async def test_webp_is_supported(settings: Settings, tmp_path: Path) -> None:
    path = _save(Image.new("RGB", (64, 48), "blue"), tmp_path / "thumb.webp", "WEBP")

    chunk = await ImageLoader(settings).load(path)

    assert chunk.metadata["format"] == "WEBP"
    assert Path(chunk.image_path or "").suffix == ".webp"


async def test_stable_id_for_identical_bytes(settings: Settings, tmp_path: Path) -> None:
    first = _save(Image.new("L", (30, 30), 128), tmp_path / "a.png", "PNG")
    second = tmp_path / "copy_of_a.png"
    second.write_bytes(first.read_bytes())
    loader = ImageLoader(settings)

    one, two = await asyncio.gather(loader.load(first), loader.load(second))

    assert one.id == two.id
    assert one.metadata["mode"] == "L"


@pytest.mark.parametrize("name", ["anim.gif", "scan.tiff", "noext"])
async def test_unsupported_image_extensions(settings: Settings, tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"irrelevant")

    with pytest.raises(UnsupportedFileTypeError):
        await ImageLoader(settings).load(path)


async def test_mislabelled_format_is_rejected(settings: Settings, tmp_path: Path) -> None:
    path = _save(Image.new("P", (10, 10)), tmp_path / "really_a_gif.png", "GIF")

    with pytest.raises(UnsupportedFileTypeError, match="GIF"):
        await ImageLoader(settings).load(path)


async def test_garbage_bytes_are_rejected(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "broken.png"
    path.write_bytes(os.urandom(256))

    with pytest.raises(UnsupportedFileTypeError, match="not a recognised image"):
        await ImageLoader(settings).load(path)


async def test_truncated_image_is_rejected(settings: Settings, tmp_path: Path) -> None:
    full = io.BytesIO()
    noise = Image.frombytes("RGB", (128, 128), os.urandom(128 * 128 * 3))
    noise.save(full, "PNG")
    path = tmp_path / "truncated.png"
    path.write_bytes(full.getvalue()[: len(full.getvalue()) // 2])

    with pytest.raises(IngestionError, match="corrupt or truncated"):
        await ImageLoader(settings).load(path)
    assert list(settings.EXTRACTED_DIR.glob("*/*")) == []


@pytest.mark.parametrize("side", [40, 100])
async def test_decompression_bombs_are_rejected(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: int
) -> None:
    path = _save(Image.new("RGB", (side, side)), tmp_path / "bomb.png", "PNG")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)

    with pytest.raises(IngestionError, match="decompression-bomb"):
        await ImageLoader(settings).load(path)


async def test_missing_image_file(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="not found"):
        await ImageLoader(settings).load(tmp_path / "missing.png")


# =============================================================================
# tabular_loader
# =============================================================================

ORDERS_CSV = """order_id,region,amount,order_date,is_priority,notes
1,EMEA,120.5,2024-01-05,true,"first, with comma"
2,APAC,,2024-01-06,false,
3,EMEA,80.0,2024-02-10,true,rush | handle
4,EMEA,45.25,2024-02-11,false,
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _query(settings: Settings, sql: str) -> list[tuple[object, ...]]:
    with duckdb.connect(str(settings.DUCKDB_PATH)) as connection:
        return connection.execute(sql).fetchall()


async def test_csv_is_loaded_into_duckdb(settings: Settings, tmp_path: Path) -> None:
    result = await TabularLoader(settings).load(_write(tmp_path / "orders.csv", ORDERS_CSV))

    assert result.profile.table_name == "orders"
    assert result.profile.row_count == 4
    assert _query(settings, "SELECT count(*), sum(amount) FROM orders") == [(4, 245.75)]


async def test_csv_column_profile(settings: Settings, tmp_path: Path) -> None:
    result = await TabularLoader(settings).load(_write(tmp_path / "orders.csv", ORDERS_CSV))
    columns = {column.name: column for column in result.profile.columns}

    assert [column.name for column in result.profile.columns] == [
        "order_id", "region", "amount", "order_date", "is_priority", "notes"
    ]
    assert {name: column.data_type for name, column in columns.items()} == {
        "order_id": "BIGINT",
        "region": "VARCHAR",
        "amount": "DOUBLE",
        "order_date": "DATE",
        "is_priority": "BOOLEAN",
        "notes": "VARCHAR",
    }
    assert {name: column.semantic_role for name, column in columns.items()} == {
        "order_id": "identifier",
        "region": "categorical",
        "amount": "numeric",
        "order_date": "temporal",
        "is_priority": "boolean",
        "notes": "text",
    }
    assert (columns["amount"].null_count, columns["amount"].null_rate) == (1, 0.25)
    assert (columns["amount"].min_value, columns["amount"].max_value) == ("45.25", "120.5")
    assert (columns["order_date"].min_value, columns["order_date"].max_value) == ("2024-01-05", "2024-02-11")
    assert columns["region"].distinct_count == 2
    assert columns["region"].sample_values == ["EMEA", "APAC"]
    assert columns["region"].min_value is None
    assert columns["notes"].null_rate == 0.5
    assert result.profile.distinct_is_approximate is False


async def test_catalog_entry_markdown(settings: Settings, tmp_path: Path) -> None:
    result = await TabularLoader(settings).load(_write(tmp_path / "orders.csv", ORDERS_CSV))
    lines = result.chunk.content.splitlines()

    assert lines[0] == "### Table `orders`"
    assert "Loaded from `orders.csv` (CSV) into DuckDB. 4 rows, 6 columns." in lines
    assert "| Column | Type | Role | Null rate | Distinct | Range | Sample values |" in lines
    assert "| `amount` | DOUBLE | numeric | 25.0% | 3 | 45.25 – 120.5 | 120.5, 45.25, 80.0 |" in lines
    assert any("rush \\| handle" in line for line in lines)
    assert "- **Identifiers:** `order_id`" in lines
    assert "- **Dimensions:** `region`" in lines


async def test_catalog_chunk_schema(settings: Settings, tmp_path: Path) -> None:
    source = _write(tmp_path / "orders.csv", ORDERS_CSV)
    chunk = (await TabularLoader(settings).load(source)).chunk

    assert chunk.type == "table"
    assert set(chunk.model_dump()) == WIRE_KEYS
    assert chunk.image_path is None
    assert chunk.metadata["source_type"] == "tabular"
    assert chunk.metadata["table_name"] == "orders"
    assert chunk.metadata["duckdb_path"] == "analytics.duckdb"
    assert chunk.metadata["column_types"]["order_date"] == "DATE"
    assert chunk.metadata["doc_id"] == sha256_file(source)


async def test_parquet_and_tsv_sources(settings: Settings, tmp_path: Path) -> None:
    parquet = tmp_path / "metrics.parquet"
    with duckdb.connect() as connection:
        connection.execute(
            f"COPY (SELECT range AS metric_id, range::DOUBLE * 1.5 AS value FROM range(10)) TO '{parquet}' (FORMAT parquet)"
        )
    tsv = _write(tmp_path / "teams.tsv", "team\tsize\nplatform\t8\ndata\t5\n")
    loader = TabularLoader(settings)

    parquet_result, tsv_result = await asyncio.gather(loader.load(parquet), loader.load(tsv))

    assert (parquet_result.profile.source_format, parquet_result.profile.row_count) == ("parquet", 10)
    assert [c.data_type for c in parquet_result.profile.columns] == ["BIGINT", "DOUBLE"]
    assert (tsv_result.profile.table_name, tsv_result.profile.row_count) == ("teams", 2)
    assert [c.name for c in tsv_result.profile.columns] == ["team", "size"]
    assert sorted(row[0] for row in _query(settings, "SELECT table_name FROM information_schema.tables")) == [
        "metrics", "teams"
    ]


async def test_reload_replaces_table_with_stable_chunk_id(settings: Settings, tmp_path: Path) -> None:
    loader = TabularLoader(settings)
    first = await loader.load(_write(tmp_path / "orders.csv", ORDERS_CSV))
    second = await loader.load(_write(tmp_path / "orders.csv", "order_id,region\n9,LATAM\n"))

    assert first.chunk.id == second.chunk.id
    assert second.profile.row_count == 1
    assert _query(settings, "SELECT * FROM orders") == [(9, "LATAM")]


async def test_failed_reload_keeps_previous_table(settings: Settings, tmp_path: Path) -> None:
    loader = TabularLoader(settings)
    await loader.load(_write(tmp_path / "orders.csv", ORDERS_CSV))
    corrupt = tmp_path / "orders.parquet"
    corrupt.write_bytes(b"this is not parquet")

    with pytest.raises(IngestionError, match="could not load orders.parquet"):
        await loader.load(corrupt, table_name="orders")

    assert _query(settings, "SELECT count(*) FROM orders") == [(4,)]


async def test_header_only_csv_profiles_zero_rows(settings: Settings, tmp_path: Path) -> None:
    result = await TabularLoader(settings).load(_write(tmp_path / "empty.csv", "a,b\n"))

    assert result.profile.row_count == 0
    assert all(column.null_rate == 0.0 and column.sample_values == [] for column in result.profile.columns)


async def test_awkward_column_names_are_quoted(settings: Settings, tmp_path: Path) -> None:
    csv = 'Unit Price ($),"say ""hi""",select\n1.5,x,y\n'
    result = await TabularLoader(settings).load(_write(tmp_path / "Weird Names!.csv", csv))

    assert result.profile.table_name == "weird_names"
    assert [c.name for c in result.profile.columns] == ["Unit Price ($)", 'say "hi"', "select"]
    assert result.profile.columns[0].min_value == "1.5"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [("orders.csv", "orders"), ("2024 Sales-Report.csv", "t_2024_sales_report"), ("---.csv", "table")],
)
def test_derive_table_name(filename: str, expected: str) -> None:
    assert derive_table_name(Path(filename)) == expected


@pytest.mark.parametrize("name", ["", "1abc", "drop table;", "a-b", "x" * 64])
def test_invalid_explicit_table_names(name: str) -> None:
    with pytest.raises(IngestionError, match="invalid table name"):
        validate_table_name(name)


async def test_unsupported_tabular_extension(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        await TabularLoader(settings).load(_write(tmp_path / "data.xlsx", "x"))


# =============================================================================
# schema_indexer
# =============================================================================


@pytest.fixture
def warehouse(settings: Settings) -> Iterator[Settings]:
    settings.DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(settings.DUCKDB_PATH)) as connection:
        connection.execute(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name VARCHAR NOT NULL, tier VARCHAR DEFAULT 'standard');
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER REFERENCES customers(id),
                total DECIMAL(10, 2)
            );
            CREATE TABLE warehouses (region VARCHAR, code VARCHAR, PRIMARY KEY (region, code));
            CREATE TABLE shipments (
                shipment_id INTEGER PRIMARY KEY,
                wh_region VARCHAR,
                wh_code VARCHAR,
                FOREIGN KEY (wh_region, wh_code) REFERENCES warehouses(region, code)
            );
            CREATE VIEW big_orders AS SELECT * FROM orders WHERE total > 100;
            INSERT INTO customers VALUES (1, 'Acme', 'gold'), (2, 'Globex', DEFAULT);
            CREATE SCHEMA staging;
            CREATE TABLE staging.raw_events (payload VARCHAR);
            """
        )
    yield settings


async def test_schema_documents_for_tables_and_views(warehouse: Settings) -> None:
    documents = {doc.table_name: doc for doc in await SchemaIndexer(warehouse).index()}

    assert sorted(documents) == ["big_orders", "customers", "orders", "shipments", "warehouses"]
    assert documents["big_orders"].table_type == "VIEW"
    assert documents["big_orders"].ddl.startswith("CREATE VIEW big_orders")
    assert documents["customers"].table_type == "BASE TABLE"
    assert documents["customers"].estimated_row_count == 2


async def test_schema_columns_and_primary_keys(warehouse: Settings) -> None:
    documents = {doc.table_name: doc for doc in await SchemaIndexer(warehouse).index()}
    customers = documents["customers"]

    assert [(c.name, c.data_type, c.is_nullable, c.is_primary_key) for c in customers.columns] == [
        ("id", "INTEGER", False, True),
        ("name", "VARCHAR", False, False),
        ("tier", "VARCHAR", True, False),
    ]
    assert customers.columns[2].default == "'standard'"
    assert customers.primary_key == ["id"]
    assert documents["warehouses"].primary_key == ["region", "code"]
    assert "PRIMARY KEY" in customers.ddl


async def test_declared_foreign_keys_on_both_ends(warehouse: Settings) -> None:
    documents = {doc.table_name: doc for doc in await SchemaIndexer(warehouse).index()}

    [outgoing] = documents["orders"].relationships
    assert (outgoing.from_table, outgoing.from_columns, outgoing.to_table, outgoing.to_columns) == (
        "orders", ["customer_id"], "customers", ["id"]
    )
    assert outgoing.inferred is False
    assert documents["customers"].relationships == [outgoing]
    assert documents["customers"].related_tables == ["orders"]

    [composite] = documents["shipments"].relationships
    assert composite.from_columns == ["wh_region", "wh_code"]
    assert composite.to_columns == ["region", "code"]


async def test_schema_filter(warehouse: Settings) -> None:
    staging = await SchemaIndexer(warehouse).index("staging")

    assert [doc.qualified_name for doc in staging] == ["staging.raw_events"]
    assert await SchemaIndexer(warehouse).index("does_not_exist") == []


async def test_schema_markdown_and_chunk(warehouse: Settings) -> None:
    orders = next(doc for doc in await SchemaIndexer(warehouse).index() if doc.table_name == "orders")
    chunk = orders.to_chunk()
    lines = chunk.content.splitlines()

    assert lines[0] == "### Table `main.orders`"
    assert "| `order_id` | INTEGER | no |  | PK |" in lines
    assert "| `customer_id` | INTEGER | yes |  | FK |" in lines
    assert "- orders(customer_id) → customers(id) (foreign key)" in lines
    assert "```sql" in lines
    assert chunk.type == "table"
    assert set(chunk.model_dump()) == WIRE_KEYS
    assert chunk.metadata["source_type"] == "sql_schema"
    assert chunk.metadata["duckdb_path"] == orders.database_path == "analytics.duckdb"
    assert chunk.metadata["related_tables"] == ["customers"]
    assert chunk.id == orders.to_chunk().id


async def test_relationships_inferred_between_loaded_csvs(settings: Settings, tmp_path: Path) -> None:
    loader = TabularLoader(settings)
    await loader.load(_write(tmp_path / "customers.csv", "customer_id,name\n1,Acme\n2,Globex\n"))
    await loader.load(_write(tmp_path / "orders.csv", "order_id,customer_id,amount\n10,1,99.5\n11,2,15.0\n"))
    await loader.load(_write(tmp_path / "categories.csv", "category_id,label\nA,Hardware\n"))
    await loader.load(_write(tmp_path / "products.csv", "product_id,category_id\n1,7\n"))

    documents = {doc.table_name: doc for doc in await SchemaIndexer(settings).index()}

    [link] = documents["orders"].relationships
    assert (link.from_table, link.from_columns, link.to_table, link.to_columns, link.inferred) == (
        "orders", ["customer_id"], "customers", ["customer_id"], True
    )
    assert "inferred from column names" in documents["orders"].to_markdown()
    assert documents["products"].relationships == [], "VARCHAR category_id must not join BIGINT category_id"
    assert documents["customers"].relationships == [link]


async def test_declared_keys_are_not_duplicated_by_inference(warehouse: Settings) -> None:
    documents = {doc.table_name: doc for doc in await SchemaIndexer(warehouse).index()}

    assert all(not rel.inferred for doc in documents.values() for rel in doc.relationships)


async def test_missing_database_is_not_created(settings: Settings) -> None:
    assert await SchemaIndexer(settings).index() == []
    assert not settings.DUCKDB_PATH.exists()
