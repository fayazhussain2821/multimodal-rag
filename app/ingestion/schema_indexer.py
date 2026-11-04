"""Live schema reflection from DuckDB.

Tables, views and columns come from ``information_schema.tables`` and
``information_schema.columns``; primary and foreign keys from
``information_schema.table_constraints``, ``key_column_usage`` and
``referential_constraints``; the verbatim ``CREATE`` statements and row
estimates from ``duckdb_tables()`` / ``duckdb_views()``.

Files loaded from CSV/Parquet carry no declared keys, so join candidates
between base tables are also inferred from naming conventions (``orders.customer_id`` →
``customers.customer_id`` / ``customers.id``) and flagged ``inferred=True``.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

import duckdb
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.core.database import connect_read_only, database_lock, quote_identifier
from app.core.logging import get_logger
from app.ingestion.models import Chunk, stable_chunk_id

logger = get_logger(__name__)

_INTEGER_TYPES = frozenset(
    {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT"}
)


class SchemaColumn(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    ordinal_position: int
    data_type: str
    is_nullable: bool
    default: str | None
    is_primary_key: bool


class Relationship(BaseModel):
    model_config = ConfigDict(frozen=True)

    from_table: str
    from_columns: list[str]
    to_table: str
    to_columns: list[str]
    inferred: bool
    constraint_name: str | None = None

    def describe(self) -> str:
        source = f"{self.from_table}({', '.join(self.from_columns)})"
        target = f"{self.to_table}({', '.join(self.to_columns)})"
        kind = "inferred from column names" if self.inferred else "foreign key"
        return f"{source} → {target} ({kind})"


class SchemaDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    database_path: str  # relative to DATA_DIR
    catalog: str
    schema_name: str
    table_name: str
    table_type: str
    columns: list[SchemaColumn]
    primary_key: list[str]
    relationships: list[Relationship]
    ddl: str
    estimated_row_count: int | None

    @property
    def qualified_name(self) -> str:
        return f"{self.schema_name}.{self.table_name}"

    @property
    def related_tables(self) -> list[str]:
        names = {rel.to_table for rel in self.relationships} | {rel.from_table for rel in self.relationships}
        names.discard(self.table_name)
        return sorted(names)

    def to_markdown(self) -> str:
        kind = "View" if self.table_type == "VIEW" else "Table"
        lines = [f"### {kind} `{self.qualified_name}`", ""]
        if self.estimated_row_count is not None:
            lines.extend([f"Estimated rows: {self.estimated_row_count:,}", ""])
        lines.extend(["| Column | Type | Nullable | Default | Key |", "| --- | --- | --- | --- | --- |"])
        foreign_columns = {
            column for rel in self.relationships if rel.from_table == self.table_name for column in rel.from_columns
        }
        for column in self.columns:
            keys = [label for label, flag in (("PK", column.is_primary_key), ("FK", column.name in foreign_columns)) if flag]
            lines.append(
                f"| `{column.name}` | {column.data_type} | {'yes' if column.is_nullable else 'no'} | "
                f"{_cell(column.default or '')} | {', '.join(keys)} |"
            )
        if self.primary_key:
            lines.extend(["", f"**Primary key:** {', '.join(f'`{name}`' for name in self.primary_key)}"])
        if self.relationships:
            lines.extend(["", "**Relationships:**", *(f"- {rel.describe()}" for rel in self.relationships)])
        lines.extend(["", "**DDL:**", "```sql", self.ddl, "```"])
        return "\n".join(lines)

    def to_chunk(self) -> Chunk:
        return Chunk(
            id=stable_chunk_id("duckdb-schema", self.database_path, self.schema_name, self.table_name),
            type="table",
            content=self.to_markdown(),
            metadata={
                "source": self.database_path,
                "source_type": "sql_schema",
                "duckdb_path": self.database_path,
                "catalog": self.catalog,
                "schema_name": self.schema_name,
                "table_name": self.table_name,
                "table_type": self.table_type,
                "column_names": [column.name for column in self.columns],
                "column_types": {column.name: column.data_type for column in self.columns},
                "primary_key": self.primary_key,
                "related_tables": self.related_tables,
                "estimated_row_count": self.estimated_row_count,
                "chunk_index": 0,
            },
        )


class SchemaIndexer:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def index(self, schema: str = "main", *, infer_relationships: bool = True) -> list[SchemaDocument]:
        return await asyncio.to_thread(self._index_sync, schema, infer_relationships)

    def _index_sync(self, schema: str, infer_relationships: bool) -> list[SchemaDocument]:
        database = self._settings.DUCKDB_PATH
        if not database.is_file():
            logger.info("schema index skipped: database does not exist", extra={"duckdb_path": str(database)})
            return []
        with (
            database_lock(database).read(),
            connect_read_only(
                database, memory_limit=self._settings.SQL_MEMORY_LIMIT, threads=self._settings.SQL_THREADS
            ) as connection,
        ):
            documents = _reflect(connection, self._settings.to_data_relative(database), schema, infer_relationships)
        logger.info("schema indexed", extra={"duckdb_path": str(database), "schema": schema, "tables": len(documents)})
        return documents


def _reflect(
    connection: duckdb.DuckDBPyConnection, database_path: str, schema: str, infer_relationships: bool
) -> list[SchemaDocument]:
    tables = connection.execute(
        """
        SELECT table_catalog, table_name, table_type
        FROM information_schema.tables
        WHERE table_schema = ? AND table_catalog = current_database()
        ORDER BY table_name
        """,
        [schema],
    ).fetchall()
    if not tables:
        return []

    columns_by_table: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for row in connection.execute(
        """
        SELECT table_name, column_name, ordinal_position, data_type, is_nullable, column_default
        FROM information_schema.columns
        WHERE table_schema = ? AND table_catalog = current_database()
        ORDER BY table_name, ordinal_position
        """,
        [schema],
    ).fetchall():
        columns_by_table[row[0]].append(row)

    primary_keys: dict[str, list[str]] = defaultdict(list)
    for table_name, column_name in connection.execute(
        """
        SELECT kcu.table_name, kcu.column_name
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
          ON kcu.constraint_catalog = tc.constraint_catalog
         AND kcu.constraint_schema = tc.constraint_schema
         AND kcu.constraint_name = tc.constraint_name
        WHERE tc.constraint_type = 'PRIMARY KEY'
          AND tc.table_schema = ? AND tc.table_catalog = current_database()
        ORDER BY kcu.table_name, kcu.ordinal_position
        """,
        [schema],
    ).fetchall():
        primary_keys[table_name].append(column_name)

    declared: dict[tuple[str, str], Relationship] = {}
    fk_rows = connection.execute(
        """
        SELECT fk.constraint_name, fk.table_name, fk.column_name, ref.table_name, ref.column_name
        FROM information_schema.referential_constraints AS rc
        JOIN information_schema.key_column_usage AS fk
          ON fk.constraint_catalog = rc.constraint_catalog
         AND fk.constraint_schema = rc.constraint_schema
         AND fk.constraint_name = rc.constraint_name
        JOIN information_schema.key_column_usage AS ref
          ON ref.constraint_catalog = rc.unique_constraint_catalog
         AND ref.constraint_schema = rc.unique_constraint_schema
         AND ref.constraint_name = rc.unique_constraint_name
         AND ref.ordinal_position = fk.position_in_unique_constraint
        WHERE fk.table_schema = ? AND fk.table_catalog = current_database()
        ORDER BY fk.constraint_name, fk.ordinal_position
        """,
        [schema],
    ).fetchall()
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for constraint_name, table_name, column_name, ref_table, ref_column in fk_rows:
        entry = grouped.setdefault(
            (table_name, constraint_name), {"to_table": ref_table, "from_columns": [], "to_columns": []}
        )
        entry["from_columns"].append(column_name)
        entry["to_columns"].append(ref_column)
    for (table_name, constraint_name), entry in grouped.items():
        declared[(table_name, constraint_name)] = Relationship(
            from_table=table_name,
            from_columns=entry["from_columns"],
            to_table=entry["to_table"],
            to_columns=entry["to_columns"],
            inferred=False,
            constraint_name=constraint_name,
        )

    ddl: dict[str, str] = {}
    estimates: dict[str, int] = {}
    for table_name, sql, estimated_size in connection.execute(
        "SELECT table_name, sql, estimated_size FROM duckdb_tables() "
        "WHERE database_name = current_database() AND schema_name = ?",
        [schema],
    ).fetchall():
        ddl[table_name] = sql
        estimates[table_name] = int(estimated_size)
    for view_name, sql in connection.execute(
        "SELECT view_name, sql FROM duckdb_views() "
        "WHERE database_name = current_database() AND schema_name = ? AND NOT internal",
        [schema],
    ).fetchall():
        ddl[view_name] = sql

    relationships = list(declared.values())
    if infer_relationships:
        # Views repeat their base tables' columns; inferring keys on them would only echo those tables.
        base_tables = {table_name for _, table_name, table_type in tables if table_type == "BASE TABLE"}
        column_types = {
            table_name: {row[1]: str(row[3]) for row in rows}
            for table_name, rows in columns_by_table.items()
            if table_name in base_tables
        }
        relationships.extend(_infer_relationships(column_types, primary_keys, relationships))

    documents: list[SchemaDocument] = []
    for catalog, table_name, table_type in tables:
        pk = primary_keys.get(table_name, [])
        columns = [
            SchemaColumn(
                name=column_name,
                ordinal_position=int(position),
                data_type=str(data_type),
                is_nullable=str(is_nullable).upper() == "YES",
                default=None if default is None else str(default),
                is_primary_key=column_name in pk,
            )
            for _, column_name, position, data_type, is_nullable, default in columns_by_table.get(table_name, [])
        ]
        documents.append(
            SchemaDocument(
                database_path=database_path,
                catalog=catalog,
                schema_name=schema,
                table_name=table_name,
                table_type=table_type,
                columns=columns,
                primary_key=pk,
                relationships=[
                    rel for rel in relationships if table_name in (rel.from_table, rel.to_table)
                ],
                ddl=ddl.get(table_name) or _reconstruct_ddl(schema, table_name, columns, pk),
                estimated_row_count=estimates.get(table_name),
            )
        )
    return documents


def _infer_relationships(
    column_types: dict[str, dict[str, str]],
    primary_keys: dict[str, list[str]],
    declared: list[Relationship],
) -> list[Relationship]:
    covered = {(rel.from_table, tuple(rel.from_columns)) for rel in declared}
    tables_by_lower = {name.lower(): name for name in column_types}
    inferred: list[Relationship] = []

    for table_name, columns in column_types.items():
        for column_name, data_type in columns.items():
            lowered = column_name.lower()
            if not lowered.endswith("_id") or len(lowered) <= 3:
                continue
            if (table_name, (column_name,)) in covered:
                continue
            stem = lowered[: -len("_id")]
            for candidate in _table_name_candidates(stem):
                target = tables_by_lower.get(candidate)
                if target is None or target == table_name:
                    continue
                target_column = _target_column(column_name, column_types[target], primary_keys.get(target, []))
                if target_column is None:
                    continue
                if not _types_compatible(data_type, column_types[target][target_column]):
                    continue
                inferred.append(
                    Relationship(
                        from_table=table_name,
                        from_columns=[column_name],
                        to_table=target,
                        to_columns=[target_column],
                        inferred=True,
                    )
                )
                break
    return inferred


def _table_name_candidates(stem: str) -> list[str]:
    candidates = [stem, f"{stem}s", f"{stem}es"]
    if stem.endswith("y"):
        candidates.append(f"{stem[:-1]}ies")
    return candidates


def _target_column(column_name: str, target_columns: dict[str, str], target_pk: list[str]) -> str | None:
    if len(target_pk) == 1:
        return target_pk[0]
    by_lower = {name.lower(): name for name in target_columns}
    return by_lower.get(column_name.lower()) or by_lower.get("id")


def _types_compatible(left: str, right: str) -> bool:
    left_base, right_base = left.upper().split("(", 1)[0], right.upper().split("(", 1)[0]
    if left_base in _INTEGER_TYPES and right_base in _INTEGER_TYPES:
        return True
    return left.upper() == right.upper()


def _reconstruct_ddl(schema: str, table_name: str, columns: list[SchemaColumn], primary_key: list[str]) -> str:
    definitions = [
        f"{quote_identifier(column.name)} {column.data_type}"
        + ("" if column.is_nullable else " NOT NULL")
        + (f" DEFAULT {column.default}" if column.default is not None else "")
        for column in columns
    ]
    if primary_key:
        definitions.append(f"PRIMARY KEY ({', '.join(quote_identifier(name) for name in primary_key)})")
    return f"CREATE TABLE {quote_identifier(schema)}.{quote_identifier(table_name)}({', '.join(definitions)});"


def _cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")
