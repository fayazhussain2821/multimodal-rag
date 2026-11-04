from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from app.core.logging import JSONFormatter, configure_logging, get_logger


@pytest.fixture
def stream() -> Iterator[io.StringIO]:
    root = logging.getLogger()
    saved_handlers, saved_level = list(root.handlers), root.level
    buffer = io.StringIO()
    configure_logging(logging.DEBUG, stream=buffer)
    yield buffer
    for handler in list(root.handlers):
        if handler not in saved_handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(saved_level)


def _records(buffer: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in buffer.getvalue().splitlines()]


def test_record_is_single_line_json_with_core_fields(stream: io.StringIO) -> None:
    get_logger("app.ingestion.pdf").info("parsed %d pages", 12)

    [record] = _records(stream)
    assert record["level"] == "INFO"
    assert record["logger"] == "app.ingestion.pdf"
    assert record["module"] == "test_logging"
    assert record["function"] == "test_record_is_single_line_json_with_core_fields"
    assert isinstance(record["line"], int)
    assert record["message"] == "parsed 12 pages"
    timestamp = datetime.fromisoformat(str(record["timestamp"]))
    assert timestamp.utcoffset() is not None
    assert timestamp.utcoffset().total_seconds() == 0  # type: ignore[union-attr]


def test_extra_fields_are_top_level_keys(stream: io.StringIO) -> None:
    get_logger("app.api").warning("slow query", extra={"doc_id": "abc", "latency_ms": 812.5, "tags": ["sql"]})

    [record] = _records(stream)
    assert record["doc_id"] == "abc"
    assert record["latency_ms"] == 812.5
    assert record["tags"] == ["sql"]


def test_extra_fields_cannot_overwrite_core_fields() -> None:
    record = logging.LogRecord("app.x", logging.INFO, __file__, 1, "real message", None, None)
    record.__dict__["level"] = "FORGED"

    payload = json.loads(JSONFormatter().format(record))

    assert payload["level"] == "INFO"
    assert payload["message"] == "real message"


def test_non_serialisable_extras_are_stringified(stream: io.StringIO) -> None:
    get_logger("app.core").info("stored", extra={"path": Path("data/extracted/a.png")})

    [record] = _records(stream)
    assert record["path"] == "data/extracted/a.png"


def test_exception_traceback_is_included(stream: io.StringIO) -> None:
    try:
        raise ValueError("bad table")
    except ValueError:
        get_logger("app.sql_engine").exception("query failed")

    [record] = _records(stream)
    assert record["level"] == "ERROR"
    assert "ValueError: bad table" in str(record["exception"])


def test_level_filtering(stream: io.StringIO) -> None:
    configure_logging("warning", stream=stream)

    logger = get_logger("app.retrieval")
    logger.info("hidden")
    logger.error("shown")

    assert [r["message"] for r in _records(stream)] == ["shown"]


def test_configure_logging_is_idempotent(stream: io.StringIO) -> None:
    configure_logging(logging.INFO, stream=stream)
    configure_logging(logging.INFO, stream=stream)

    get_logger("app.agent").info("once")

    assert len(_records(stream)) == 1
