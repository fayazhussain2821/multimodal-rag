"""Sandboxed, time-bounded execution of validated SQL against the analytics DuckDB.

Defence layers, outermost first:

1. :class:`~app.sql_engine.validator.SQLValidator` – AST checks, ``LIMIT`` cap,
   regenerated SQL;
2. DuckDB's own parser (``extract_statements``) must see exactly one ``SELECT``;
3. the connection is ``read_only=True`` with external access, extensions and
   configuration changes disabled (:func:`app.core.database.connect_read_only`);
4. at most ``SQL_ROW_LIMIT`` rows are fetched even if a larger result slipped
   through;
5. ``asyncio.wait_for`` bounds the whole operation — waiting for the database
   lock included — by ``SQL_EXECUTION_TIMEOUT_SECONDS``. On timeout (or caller
   cancellation) the running statement is interrupted inside DuckDB, so the
   worker thread, the connection and the lock are released instead of leaking.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time
from decimal import Decimal
from typing import Any

import duckdb
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.core.database import LockTimeoutError, connect_read_only, database_lock
from app.core.logging import get_logger
from app.sql_engine.validator import SQLValidator

logger = get_logger(__name__)

MARKDOWN_CELL_MAX_CHARS = 200
_INTERRUPT_GRACE_SECONDS = 2.0
_INTERRUPT_POLL_SECONDS = 0.02


class SQLExecutionError(Exception):
    """The validated query failed inside DuckDB or the database is unavailable."""


class SQLTimeoutError(SQLExecutionError):
    """The query exceeded ``SQL_EXECUTION_TIMEOUT_SECONDS`` and was interrupted."""


class SQLQueryResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    markdown_table: str
    execution_time_ms: float
    truncated: bool


@dataclass(slots=True)
class _RunState:
    cancelled: threading.Event = field(default_factory=threading.Event)
    connection: duckdb.DuckDBPyConnection | None = None
    guard: threading.Lock = field(default_factory=threading.Lock)

    def interrupt(self) -> None:
        with self.guard:
            if self.connection is not None:
                with contextlib.suppress(duckdb.Error, RuntimeError):
                    self.connection.interrupt()


class AsyncSQLExecutor:
    def __init__(self, settings: Settings | None = None, *, validator: SQLValidator | None = None) -> None:
        self._settings = settings or get_settings()
        self._validator = validator or SQLValidator(self._settings)

    async def execute(self, sql: str) -> SQLQueryResult:
        """Validate and run ``sql``.

        Raises ``UnsafeSQLError`` before touching the database, ``SQLTimeoutError``
        when the time budget is exceeded and ``SQLExecutionError`` for any other failure.
        """
        safe_sql = self._validator.validate(sql)
        database = self._settings.DUCKDB_PATH
        if not database.is_file():
            raise SQLExecutionError("the analytics database does not exist yet; ingest a CSV or Parquet file first")

        timeout = self._settings.SQL_EXECUTION_TIMEOUT_SECONDS
        state = _RunState()
        started = time.perf_counter()
        task = asyncio.ensure_future(asyncio.to_thread(self._run_sync, safe_sql, state, timeout))
        try:
            columns, records, truncated = await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except TimeoutError:
            await self._abort(state, task)
            logger.warning("sql timeout", extra={"sql": safe_sql, "timeout_s": timeout})
            raise SQLTimeoutError(f"query exceeded the {timeout:g}s execution limit and was cancelled") from None
        except asyncio.CancelledError:
            await self._abort(state, task)
            raise
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)

        unique_columns = _unique_column_names(columns)
        rows = [dict(zip(unique_columns, record, strict=True)) for record in records]
        logger.info(
            "sql executed",
            extra={"rows": len(rows), "execution_time_ms": elapsed_ms, "truncated": truncated},
        )
        return SQLQueryResult(
            sql=safe_sql,
            columns=unique_columns,
            rows=rows,
            row_count=len(rows),
            markdown_table=render_markdown_table(unique_columns, records),
            execution_time_ms=elapsed_ms,
            truncated=truncated,
        )

    def _run_sync(self, sql: str, state: _RunState, lock_timeout: float) -> tuple[list[str], list[tuple[Any, ...]], bool]:
        database = self._settings.DUCKDB_PATH
        row_limit = self._settings.SQL_ROW_LIMIT
        try:
            with database_lock(database).read(timeout=lock_timeout):
                if state.cancelled.is_set():
                    raise SQLTimeoutError("cancelled before execution")
                with connect_read_only(
                    database, memory_limit=self._settings.SQL_MEMORY_LIMIT, threads=self._settings.SQL_THREADS
                ) as connection:
                    with state.guard:
                        state.connection = connection
                    try:
                        if state.cancelled.is_set():
                            raise SQLTimeoutError("cancelled before execution")
                        _require_single_select(connection, sql)
                        cursor = connection.execute(sql)
                        columns = [str(column[0]) for column in cursor.description or []]
                        records = cursor.fetchmany(row_limit + 1)
                    finally:
                        with state.guard:
                            state.connection = None
        except LockTimeoutError as exc:
            raise SQLTimeoutError(f"database busy: {exc}") from exc
        except FileNotFoundError as exc:
            raise SQLExecutionError(str(exc)) from exc
        except duckdb.InterruptException as exc:
            raise SQLTimeoutError("query interrupted") from exc
        except duckdb.Error as exc:
            raise SQLExecutionError(f"{type(exc).__name__}: {_first_line(exc)}") from exc
        return columns, records[:row_limit], len(records) > row_limit

    async def _abort(self, state: _RunState, task: asyncio.Future[Any]) -> None:
        """Interrupt the running statement and wait briefly for the worker thread to unwind."""
        state.cancelled.set()
        deadline = time.monotonic() + _INTERRUPT_GRACE_SECONDS
        # interrupt() is a no-op if DuckDB has not started the statement yet, so keep signalling until the thread exits.
        while not task.done() and time.monotonic() < deadline:
            state.interrupt()
            await asyncio.wait({task}, timeout=_INTERRUPT_POLL_SECONDS)
        if task.done():
            if not task.cancelled():
                task.exception()
        else:
            logger.error("sql worker did not stop after interrupt", extra={"grace_s": _INTERRUPT_GRACE_SECONDS})
            task.add_done_callback(lambda finished: finished.cancelled() or finished.exception())


def _require_single_select(connection: duckdb.DuckDBPyConnection, sql: str) -> None:
    statements = connection.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        kinds = ", ".join(statement.type.name for statement in statements) or "none"
        raise SQLExecutionError(f"DuckDB parsed the query as [{kinds}], expected a single SELECT")


def _unique_column_names(columns: Sequence[str]) -> list[str]:
    seen: dict[str, int] = {}
    unique: list[str] = []
    taken = set(columns)
    for name in columns:
        if name not in seen:
            seen[name] = 1
            unique.append(name)
            continue
        while True:
            seen[name] += 1
            candidate = f"{name}_{seen[name]}"
            if candidate not in taken:
                break
        taken.add(candidate)
        unique.append(candidate)
    return unique


def render_markdown_table(columns: Sequence[str], records: Sequence[Sequence[Any]]) -> str:
    """GitHub-flavoured Markdown table; NULL is explicit and long cells are truncated."""
    header = "| " + " | ".join(_markdown_cell(column) for column in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(_markdown_cell(_format_value(value)) for value in record) + " |" for record in records]
    return "\n".join([header, separator, *body])


def _format_value(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, (datetime, date, dt_time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    return str(value)


def _markdown_cell(text: str) -> str:
    cleaned = " ".join(text.split()).replace("|", "\\|")
    if len(cleaned) > MARKDOWN_CELL_MAX_CHARS:
        cleaned = cleaned[: MARKDOWN_CELL_MAX_CHARS - 1] + "…"
    return cleaned


def _first_line(exc: Exception) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__
