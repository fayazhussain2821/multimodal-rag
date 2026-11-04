"""Standalone image ingestion with Pillow.

Each image is fully decoded to reject corrupt, truncated or decompression-bomb
files, profiled (dimensions after EXIF orientation, format, mode, alpha, DPI,
animation, selected EXIF tags) and copied atomically into
``EXTRACTED_DIR/<doc>/`` so the stored asset outlives the upload; the chunk
references it by a path relative to ``DATA_DIR``. The result is
a single ``type="image"`` chunk whose ``content`` is a searchable description.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import re
import warnings
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, UnidentifiedImageError

from app.core.config import Settings, get_settings
from app.core.files import atomic_write_bytes
from app.core.logging import get_logger
from app.ingestion.models import Chunk, IngestionError, UnsupportedFileTypeError, stable_chunk_id

logger = get_logger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

# Pillow format name -> canonical stored extension. MPO is multi-picture JPEG written by many cameras.
_ACCEPTED_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "MPO": ".jpg", "WEBP": ".webp"}
_ROTATED_ORIENTATIONS = frozenset({5, 6, 7, 8})
_EXIF_TEXT_TAGS = {
    ExifTags.Base.Make: "make",
    ExifTags.Base.Model: "model",
    ExifTags.Base.Software: "software",
    ExifTags.Base.DateTime: "datetime",
}
_EXIF_IFD_TEXT_TAGS = {
    ExifTags.Base.DateTimeOriginal: "datetime_original",
}
_MAX_EXIF_VALUE_CHARS = 200
_DOC_ID_DIR_CHARS = 16
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NAME_SEPARATORS = re.compile(r"[_\-.\s]+")


class ImageLoader:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def load(self, path: Path | str) -> Chunk:
        source = _validate_image_path(Path(path))
        return await asyncio.to_thread(self._load_sync, source)

    def _load_sync(self, source: Path) -> Chunk:
        data = source.read_bytes()
        doc_id = hashlib.sha256(data).hexdigest()
        properties = _inspect_image(data, source.name)

        stored_path = (
            self._settings.EXTRACTED_DIR / doc_id[:_DOC_ID_DIR_CHARS] / f"image{_ACCEPTED_FORMATS[properties['format']]}"
        )
        atomic_write_bytes(stored_path, data)

        resolved_source = source.resolve()
        metadata: dict[str, Any] = {
            "source": str(resolved_source),
            "filename": source.name,
            "source_type": "image",
            "doc_id": doc_id,
            "chunk_index": 0,
            "file_size_bytes": len(data),
            **properties,
        }
        chunk = Chunk(
            id=stable_chunk_id(doc_id, "image", "0"),
            type="image",
            content=_describe(source, properties),
            image_path=self._settings.to_data_relative(stored_path),
            metadata=metadata,
        )
        logger.info(
            "image ingested",
            extra={"source": str(resolved_source), "doc_id": doc_id, "width": properties["width"], "height": properties["height"]},
        )
        return chunk


def _validate_image_path(path: Path) -> Path:
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"unsupported image extension {path.suffix!r}; expected one of {sorted(IMAGE_EXTENSIONS)}"
        )
    if not path.is_file():
        raise IngestionError(f"file not found: {path}")
    return path


def _inspect_image(data: bytes, name: str) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return _describe_properties(image, name)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise IngestionError(f"{name} exceeds the decompression-bomb pixel limit: {exc}") from exc
        except UnidentifiedImageError as exc:
            raise UnsupportedFileTypeError(f"{name} is not a recognised image") from exc
        except (OSError, SyntaxError, ValueError) as exc:
            raise IngestionError(f"{name} is corrupt or truncated: {exc}") from exc


def _describe_properties(image: Image.Image, name: str) -> dict[str, Any]:
    image_format = image.format or ""
    if image_format not in _ACCEPTED_FORMATS:
        raise UnsupportedFileTypeError(f"{name} contains {image_format or 'unknown'} data, not PNG/JPEG/WEBP")

    exif = image.getexif()
    orientation = int(exif.get(ExifTags.Base.Orientation, 1) or 1)
    width, height = image.size
    if orientation in _ROTATED_ORIENTATIONS:
        width, height = height, width

    bands = image.getbands()
    has_alpha = "A" in bands or (image.mode == "P" and "transparency" in image.info)
    dpi = image.info.get("dpi")

    return {
        "width": width,
        "height": height,
        "stored_width": image.width,
        "stored_height": image.height,
        "orientation": orientation,
        "format": image_format,
        "mime_type": Image.MIME.get(image_format, "application/octet-stream"),
        "mode": image.mode,
        "bands": list(bands),
        "has_alpha": has_alpha,
        "is_animated": bool(getattr(image, "is_animated", False)),
        "n_frames": int(getattr(image, "n_frames", 1)),
        "megapixels": round(width * height / 1_000_000, 3),
        "aspect_ratio": round(width / height, 4) if height else None,
        "dpi": [round(float(value), 1) for value in dpi] if dpi else None,
        "has_icc_profile": bool(image.info.get("icc_profile")),
        "exif": _exif_text(exif),
    }


def _exif_text(exif: Image.Exif) -> dict[str, str]:
    values: dict[str, str] = {}
    sources = [(exif, _EXIF_TEXT_TAGS)]
    try:
        sources.append((exif.get_ifd(ExifTags.IFD.Exif), _EXIF_IFD_TEXT_TAGS))
    except (KeyError, ValueError, OSError):
        pass
    for table, tags in sources:
        for tag, key in tags.items():
            raw = table.get(tag)
            if raw is None:
                continue
            text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
            text = text.replace("\x00", "").strip()[:_MAX_EXIF_VALUE_CHARS]
            if text:
                values[key] = text
    return values


def _describe(source: Path, properties: dict[str, Any]) -> str:
    words = _NAME_SEPARATORS.sub(" ", _CAMEL_BOUNDARY.sub(" ", source.stem)).strip()
    description = (
        f"Image {source.name}"
        + (f" ({words})" if words and words != source.stem else "")
        + f": {properties['width']}x{properties['height']} pixels, {properties['format']} format, "
        + f"{properties['mode']} color mode"
    )
    if properties["has_alpha"]:
        description += ", with transparency"
    if properties["is_animated"]:
        description += f", animated with {properties['n_frames']} frames"
    exif = properties["exif"]
    if exif.get("make") or exif.get("model"):
        description += f", captured with {' '.join(filter(None, [exif.get('make'), exif.get('model')]))}"
    return description + "."
