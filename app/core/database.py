"""DuckDB connection helpers shared by ingestion and the SQL engine.

Two connection modes exist:

* :func:`connect` – read-write, used only by ingestion to create tables;
* :func:`connect_read_only` – ``read_only=True`` plus a locked configuration
  that disables all file-system, network and extension access
  (``enable_external_access=false``, ``lock_configuration=true``). A read-only
  DuckDB connection can otherwise still read arbitrary files through
  ``read_csv``, ``glob`` or ``SELECT * FROM 'file.csv'``.

Within one process DuckDB refuses to open a file with a configuration that
differs from an already-open connection, so read-write and read-only access to
the same file must never overlap. :func:`database_lock` returns a per-file
reader-writer lock: any number of read-only users share it, a writer holds it
exclusively. Every connection is short-lived.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb

_locks: dict[Path, ReadWriteLock] = {}
_locks_guard = threading.Lock()


class LockTimeoutError(TimeoutError):
    """A database lock could not be acquired in time."""


class ReadWriteLock:
    """Writer-preferring reader-writer lock that is not bound to the acquiring thread."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    def acquire_read(self, timeout: float | None = None) -> bool:
        with self._condition:
            if not self._condition.wait_for(lambda: not self._writer and self._waiting_writers == 0, timeout):
                return False
            self._readers += 1
            return True

    def release_read(self) -> None:
        with self._condition:
            if self._readers <= 0:
                raise RuntimeError("release_read without a matching acquire_read")
            self._readers -= 1
            if self._readers == 0:
                self._condition.notify_all()

    def acquire_write(self, timeout: float | None = None) -> bool:
        with self._condition:
            self._waiting_writers += 1
            try:
                acquired = self._condition.wait_for(lambda: not self._writer and self._readers == 0, timeout)
            finally:
                self._waiting_writers -= 1
            if acquired:
                self._writer = True
            else:
                self._condition.notify_all()
            return acquired

    def release_write(self) -> None:
        with self._condition:
            if not self._writer:
                raise RuntimeError("release_write without a matching acquire_write")
            self._writer = False
            self._condition.notify_all()

    @contextmanager
    def read(self, timeout: float | None = None) -> Iterator[None]:
        if not self.acquire_read(timeout):
            raise LockTimeoutError(f"timed out after {timeout}s waiting for database read access")
        try:
            yield
        finally:
            self.release_read()

    @contextmanager
    def write(self, timeout: float | None = None) -> Iterator[None]:
        if not self.acquire_write(timeout):
            raise LockTimeoutError(f"timed out after {timeout}s waiting for database write access")
        try:
            yield
        finally:
            self.release_write()


def database_lock(path: Path) -> ReadWriteLock:
    key = path.expanduser().resolve()
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = ReadWriteLock()
        return lock


def quote_identifier(name: str) -> str:
    """Quote an SQL identifier for DuckDB, escaping embedded double quotes."""
    if not name:
        raise ValueError("identifier must not be empty")
    if "\x00" in name:
        raise ValueError("identifier must not contain NUL bytes")
    return '"' + name.replace('"', '""') + '"'


@contextmanager
def connect(path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Read-write connection. Hold ``database_lock(path).write()`` while it is open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(path))
    try:
        yield connection
    finally:
        connection.close()


def read_only_config(*, memory_limit: str, threads: int) -> dict[str, Any]:
    return {
        "enable_external_access": False,
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
        "allow_community_extensions": False,
        "allow_unsigned_extensions": False,
        "memory_limit": memory_limit,
        "threads": threads,
        # Applied after start-up: SQL (e.g. SET enable_external_access = true) can no longer change any option.
        "lock_configuration": True,
    }


@contextmanager
def connect_read_only(path: Path, *, memory_limit: str, threads: int) -> Iterator[duckdb.DuckDBPyConnection]:
    """Immutable, sandboxed connection. Hold ``database_lock(path).read()`` while it is open.

    Every caller in a process must pass the same ``memory_limit`` and ``threads``,
    otherwise DuckDB rejects the differing configuration.
    """
    if not path.is_file():
        raise FileNotFoundError(f"database does not exist: {path}")
    connection = duckdb.connect(
        str(path), read_only=True, config=read_only_config(memory_limit=memory_limit, threads=threads)
    )
    try:
        yield connection
    finally:
        connection.close()
