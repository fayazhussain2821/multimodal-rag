"""CSV/TSV/Parquet ingestion into DuckDB with column profiling.

A file is materialised as a table in ``DUCKDB_PATH`` inside a single
transaction (``CREATE OR REPLACE``), so a failed load leaves any previous
version of the table untouched. The table is then profiled — DuckDB type,
semantic role, null rate, distinct count, value range and the most frequent
values — and described as a Markdown catalog entry for retrieval and SQL
generation.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from pathlib import Path
from typing import Any, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.core.database import connect, database_lock, quote_identifier
from app.core.files import sha256_file
from app.core.logging import get_logger
from app.ingestion.models import Chunk, IngestionError, UnsupportedFileTypeError, stable_chunk_id

logger = get_logger(__name__)

SourceFormat = Literal["csv", "parquet"]
SemanticRole = Literal["identifier", "temporal", "boolean", "numeric", "categorical", "text", "other"]

TABULAR_EXTENSIONS: dict[str, SourceFormat] = {".csv": "csv", ".tsv": "csv", ".parquet": "parquet"}

SAMPLE_VALUE_COUNT = 5
EXACT_DISTINCT_MAX_ROWS = 5_000_000
CATEGORICAL_MAX_DISTINCT = 50
CATEGORICAL_MAX_DISTINCT_RATIO = 0.5
_SAMPLE_VALUE_MAX_CHARS = 60

_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_NUMERIC_TYPES = frozenset(
    {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT",
     "UHUGEINT", "FLOAT", "DOUBLE", "DECIMAL"}
)
_NESTED_TYPE_PREFIXES = ("STRUCT", "MAP", "UNION")
_IDENTIFIER_NAME = re.compile(r"(?:^|[_\s])(?:id|uuid|guid)$|^id[_\s]", re.IGNORECASE)
_CAMEL_IDENTIFIER = re.compile(r"[a-z](?:ID|Id)$")


class ColumnProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    data_type: str
    semantic_role: SemanticRole
    null_count: int
    null_rate: float
    distinct_count: int
    min_value: str | None
    max_value: str | None
    sample_values: list[str]


class TableProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    table_name: str
    source: str
    source_format: SourceFormat
    row_count: int
    distinct_is_approximate: bool
    columns: list[ColumnProfile]


class TabularIngestResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile: TableProfile
    chunk: Chunk


class TabularLoader:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def load(self, path: Path | str, table_name: str | None = None) -> TabularIngestResult:
        source = Path(path)
        source_format = _validate_tabular_path(source)
        name = validate_table_name(table_name) if table_name is not None else derive_table_name(source)
        return await asyncio.to_thread(self._load_sync, source, source_format, name)

    def _load_sync(self, source: Path, source_format: SourceFormat, table_name: str) -> TabularIngestResult:
        database = self._settings.DUCKDB_PATH
        reader = (
            "read_csv(?, auto_detect = true, header = true, sample_size = -1)"
            if source_format == "csv"
            else "read_parquet(?)"
        )
        resolved = source.resolve()

        with database_lock(database).write(), connect(database) as connection:
            try:
                connection.execute("BEGIN TRANSACTION")
                connection.execute(
                    f"CREATE OR REPLACE TABLE main.{quote_identifier(table_name)} AS SELECT * FROM {reader}",
                    [str(resolved)],
                )
                connection.execute("COMMIT")
            except duckdb.Error as exc:
                with contextlib.suppress(duckdb.Error):
                    connection.execute("ROLLBACK")
                raise IngestionError(f"DuckDB could not load {source.name}: {exc}") from exc
            profile = _profile_table(connection, table_name, str(resolved), source_format)

        chunk = Chunk(
            id=stable_chunk_id("duckdb-table", self._settings.to_data_relative(database), table_name),
            type="table",
            content=render_catalog_entry(profile, source.name),
            metadata={
                "source": str(resolved),
                "filename": source.name,
                "source_type": "tabular",
                "source_format": source_format,
                "doc_id": sha256_file(resolved),
                "chunk_index": 0,
                "duckdb_path": self._settings.to_data_relative(database),
                "table_name": table_name,
                "row_count": profile.row_count,
                "column_count": len(profile.columns),
                "column_names": [column.name for column in profile.columns],
                "column_types": {column.name: column.data_type for column in profile.columns},
            },
        )
        logger.info(
            "table ingested",
            extra={"source": str(resolved), "table": table_name, "rows": profile.row_count, "columns": len(profile.columns)},
        )
        return TabularIngestResult(profile=profile, chunk=chunk)


def derive_table_name(path: Path) -> str:
    name = re.sub(r"[^0-9A-Za-z]+", "_", path.stem).strip("_").lower() or "table"
    if name[0].isdigit():
        name = f"t_{name}"
    return name[:63]


def validate_table_name(name: str) -> str:
    if not _TABLE_NAME.fullmatch(name):
        raise IngestionError(
            f"invalid table name {name!r}: use letters, digits and underscores, starting with a letter or underscore"
        )
    return name


def _validate_tabular_path(path: Path) -> SourceFormat:
    source_format = TABULAR_EXTENSIONS.get(path.suffix.lower())
    if source_format is None:
        raise UnsupportedFileTypeError(
            f"unsupported tabular extension {path.suffix!r}; expected one of {sorted(TABULAR_EXTENSIONS)}"
        )
    if not path.is_file():
        raise IngestionError(f"file not found: {path}")
    return source_format


def _profile_table(
    connection: duckdb.DuckDBPyConnection, table_name: str, source: str, source_format: SourceFormat
) -> TableProfile:
    table = f"main.{quote_identifier(table_name)}"
    described = connection.execute(f"DESCRIBE {table}").fetchall()
    columns = [(str(row[0]), str(row[1])) for row in described]

    (row_count,) = connection.execute(f"SELECT count(*) FROM {table}").fetchone() or (0,)
    approximate = row_count > EXACT_DISTINCT_MAX_ROWS

    expressions: list[str] = []
    for name, data_type in columns:
        column = quote_identifier(name)
        comparable = column if not _is_nested(data_type) else f"CAST({column} AS VARCHAR)"
        distinct = f"approx_count_distinct({comparable})" if approximate else f"count(DISTINCT {comparable})"
        ranged = _type_family(data_type) in {"numeric", "temporal", "boolean"}
        expressions.extend(
            [
                f"count({column})",
                distinct,
                f"CAST(min({column}) AS VARCHAR)" if ranged else "NULL",
                f"CAST(max({column}) AS VARCHAR)" if ranged else "NULL",
            ]
        )

    stats: tuple[Any, ...] = ()
    if expressions:
        stats = connection.execute(f"SELECT {', '.join(expressions)} FROM {table}").fetchone() or ()

    profiles: list[ColumnProfile] = []
    for index, (name, data_type) in enumerate(columns):
        non_null, distinct, min_value, max_value = stats[index * 4 : index * 4 + 4]
        column = quote_identifier(name)
        samples = connection.execute(
            f"SELECT CAST({column} AS VARCHAR) AS value, count(*) AS frequency FROM {table} "
            f"WHERE {column} IS NOT NULL GROUP BY 1 ORDER BY frequency DESC, value LIMIT {SAMPLE_VALUE_COUNT}"
        ).fetchall()
        null_count = row_count - int(non_null)
        profiles.append(
            ColumnProfile(
                name=name,
                data_type=data_type,
                semantic_role=_semantic_role(name, data_type, int(non_null), int(distinct)),
                null_count=null_count,
                null_rate=round(null_count / row_count, 4) if row_count else 0.0,
                distinct_count=int(distinct),
                min_value=min_value,
                max_value=max_value,
                sample_values=[_truncate(str(value)) for value, _ in samples],
            )
        )

    return TableProfile(
        table_name=table_name,
        source=source,
        source_format=source_format,
        row_count=int(row_count),
        distinct_is_approximate=approximate,
        columns=profiles,
    )


def _type_family(data_type: str) -> str:
    upper = data_type.upper()
    base = upper.split("(", 1)[0].strip()
    if _is_nested(data_type):
        return "nested"
    if base in _NUMERIC_TYPES:
        return "numeric"
    if base == "BOOLEAN":
        return "boolean"
    if base in {"DATE", "INTERVAL"} or base.startswith(("TIMESTAMP", "TIME")):
        return "temporal"
    if base == "VARCHAR":
        return "text"
    return "other"


def _is_nested(data_type: str) -> bool:
    upper = data_type.upper()
    return upper.endswith("]") or upper.startswith(_NESTED_TYPE_PREFIXES)


def _semantic_role(name: str, data_type: str, non_null: int, distinct: int) -> SemanticRole:
    family = _type_family(data_type)
    if family in {"numeric", "text"} and (_IDENTIFIER_NAME.search(name) or _CAMEL_IDENTIFIER.search(name)):
        return "identifier"
    if family == "temporal":
        return "temporal"
    if family == "boolean":
        return "boolean"
    if family == "numeric":
        return "numeric"
    if family == "text":
        if non_null and distinct <= CATEGORICAL_MAX_DISTINCT and distinct <= non_null * CATEGORICAL_MAX_DISTINCT_RATIO:
            return "categorical"
        return "text"
    return "other"


def render_catalog_entry(profile: TableProfile, filename: str) -> str:
    """Markdown description of a profiled table for the schema catalog."""
    distinct_header = "Distinct (approx.)" if profile.distinct_is_approximate else "Distinct"
    lines = [
        f"### Table `{profile.table_name}`",
        "",
        f"Loaded from `{filename}` ({profile.source_format.upper()}) into DuckDB. "
        f"{profile.row_count:,} rows, {len(profile.columns)} columns.",
        "",
        f"| Column | Type | Role | Null rate | {distinct_header} | Range | Sample values |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for column in profile.columns:
        value_range = (
            f"{column.min_value} – {column.max_value}"
            if column.min_value is not None and column.max_value is not None
            else ""
        )
        lines.append(
            "| "
            + " | ".join(
                _cell(value)
                for value in (
                    f"`{column.name}`",
                    column.data_type,
                    column.semantic_role,
                    f"{column.null_rate:.1%}",
                    f"{column.distinct_count:,}",
                    value_range,
                    ", ".join(column.sample_values),
                )
            )
            + " |"
        )

    by_role: dict[str, list[str]] = {}
    for column in profile.columns:
        by_role.setdefault(column.semantic_role, []).append(f"`{column.name}`")
    summary = [
        f"- **{label}:** {', '.join(by_role[role])}"
        for role, label in (
            ("identifier", "Identifiers"),
            ("temporal", "Time columns"),
            ("numeric", "Measures"),
            ("categorical", "Dimensions"),
        )
        if role in by_role
    ]
    if summary:
        lines.extend(["", *summary])
    return "\n".join(lines)


def _cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def _truncate(value: str) -> str:
    return value if len(value) <= _SAMPLE_VALUE_MAX_CHARS else value[: _SAMPLE_VALUE_MAX_CHARS - 1] + "…"
