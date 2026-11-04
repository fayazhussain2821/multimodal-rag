"""Structured JSON logging on top of the standard library.

Every record is emitted as one JSON object per line with a UTC ISO-8601
timestamp, level, logger name, module, function, line, message, and any
fields passed through ``extra=``::

    logger = get_logger(__name__)
    logger.info("document ingested", extra={"doc_id": doc_id, "pages": 12})
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, TextIO

_RESERVED_RECORD_ATTRS: frozenset[str] = frozenset(
    logging.LogRecord("", logging.INFO, "", 0, "", None, None).__dict__
) | {"message", "asctime", "taskName"}


class JSONFormatter(logging.Formatter):
    """Render a ``LogRecord`` as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "message": record.getMessage(),
        }

        extras = {key: value for key, value in record.__dict__.items() if key not in _RESERVED_RECORD_ATTRS}
        for key, value in extras.items():
            payload.setdefault(key, value)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, default=str, ensure_ascii=False)


class _JSONStreamHandler(logging.StreamHandler[TextIO]):
    """Marker subclass so ``configure_logging`` can replace its own handler idempotently."""


def configure_logging(level: int | str = logging.INFO, stream: TextIO | None = None) -> None:
    """Install the JSON handler on the root logger, replacing any previously installed one."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, _JSONStreamHandler):
            root.removeHandler(handler)
            handler.close()

    handler = _JSONStreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JSONFormatter())
    root.addHandler(handler)
    root.setLevel(level.upper() if isinstance(level, str) else level)


class _ReservedKeySafeLogger(logging.Logger):
    """Renames ``extra`` keys that clash with LogRecord attributes instead of raising.

    ``logging`` raises ``KeyError`` for ``extra={"filename": ...}`` (and ``module``,
    ``process``, ``args``...), which would turn an otherwise fine request into a 500.
    Such keys are emitted with a trailing underscore instead.
    """

    def makeRecord(  # noqa: PLR0913 - signature fixed by logging.Logger
        self,
        name: str,
        level: int,
        fn: str,
        lno: int,
        msg: object,
        args: Any,
        exc_info: Any,
        func: str | None = None,
        extra: Mapping[str, Any] | None = None,
        sinfo: str | None = None,
    ) -> logging.LogRecord:
        if extra:
            safe = {
                (f"{key}_" if key in _RESERVED_RECORD_ATTRS else key): value for key, value in extra.items()
            }
            extra = safe
        return super().makeRecord(name, level, fn, lno, msg, args, exc_info, func, extra, sinfo)


logging.setLoggerClass(_ReservedKeySafeLogger)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
