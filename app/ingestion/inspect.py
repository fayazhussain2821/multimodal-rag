"""Show what the system extracted from a file, before trusting any answer about it.

Retrieval can only find what ingestion produced, and a wrong answer often starts as a
mangled page rather than a bad model. Run this on a file and read the text the way the
model will see it::

    python -m app.ingestion.inspect report.pdf
    python -m app.ingestion.inspect report.pdf --page 3
    python -m app.ingestion.inspect report.pdf --grep total
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from app.core.config import Settings, get_settings
from app.ingestion.doc_loader import PDFLoader
from app.ingestion.image_loader import ImageLoader
from app.ingestion.models import Chunk, IngestionError, UnsupportedFileTypeError
from app.ingestion.tabular_loader import TabularLoader

_TABULAR = {".csv", ".tsv", ".parquet"}
_IMAGE = {".png", ".jpg", ".jpeg", ".webp"}


async def extract(source: Path, settings: Settings) -> list[Chunk]:
    """Run the loader this file would go through on ingest, without indexing anything."""
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        return await PDFLoader(settings).load(source)
    if suffix in _IMAGE:
        return [await ImageLoader(settings).load(source)]
    if suffix in _TABULAR:
        return [(await TabularLoader(settings).load(source)).chunk]
    raise UnsupportedFileTypeError(f"cannot inspect {suffix or source.name!r}")


def render(chunks: list[Chunk], *, page: int | None, grep: str | None, width: int) -> str:
    lines: list[str] = []
    shown = 0
    for index, chunk in enumerate(chunks):
        pages = chunk.metadata.get("page_numbers") or []
        if page is not None and page not in pages:
            continue
        if grep and grep.lower() not in chunk.content.lower():
            continue
        shown += 1
        where = f"page {', '.join(str(p) for p in pages)}" if pages else "no page"
        section = chunk.metadata.get("parent_section") or "-"
        lines.append(f"\n--- chunk {index}  [{chunk.type}]  {where}  section: {section} ---")
        body = chunk.content if width <= 0 else chunk.content[:width]
        lines.append(body + ("…" if width > 0 and len(chunk.content) > width else ""))
    header = f"{len(chunks)} chunk(s) extracted; {shown} shown"
    counts = {kind: sum(1 for c in chunks if c.type == kind) for kind in ("text", "table", "image")}
    header += "  (" + ", ".join(f"{kind}: {n}" for kind, n in counts.items() if n) + ")"
    return header + "\n" + "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ingestion.inspect", description=__doc__)
    parser.add_argument("file", type=Path, help="the PDF, image, CSV or Parquet file to inspect")
    parser.add_argument("--page", type=int, default=None, help="only chunks from this page")
    parser.add_argument("--grep", default=None, help="only chunks containing this text")
    parser.add_argument("--width", type=int, default=1200, help="characters per chunk; 0 for all")
    args = parser.parse_args(argv)

    if not args.file.exists():
        print(f"no such file: {args.file}", file=sys.stderr)
        return 2
    try:
        chunks = asyncio.run(extract(args.file, get_settings()))
    except (IngestionError, UnsupportedFileTypeError) as error:
        print(f"could not read {args.file.name}: {error}", file=sys.stderr)
        return 1
    print(render(chunks, page=args.page, grep=args.grep, width=args.width))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
