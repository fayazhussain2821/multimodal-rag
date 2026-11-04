"""AST-based validation of untrusted (LLM-generated) SQL.

Validation never pattern-matches SQL text. The statement is parsed with sqlglot
(DuckDB dialect) and the tree is checked:

1. exactly one statement, whose root node is ``exp.Select`` (a ``UNION`` must be
   wrapped: ``SELECT * FROM (SELECT ... UNION ALL SELECT ...)``);
2. no node anywhere in the tree — CTEs, subqueries and set operations included —
   is a write, DDL, session, transaction or unparsed ``Command`` statement, or a
   ``SELECT ... INTO`` / ``FOR UPDATE`` clause;
3. no function that reads files, the network, the environment or executes a
   nested SQL string (``read_csv``, ``glob``, ``query``, ``getenv`` ...);
4. ``FROM`` sources are plain tables, CTEs, subqueries or the pure generators
   ``range`` / ``generate_series`` / ``unnest`` — never a file path or a
   cross-catalog reference.

The top-level ``LIMIT`` is then enforced (added, or lowered to the cap; any
non-literal, percentage or ``FETCH`` limit is replaced). The SQL returned is
regenerated from the checked tree without comments — the original text is never
executed — and is re-parsed and re-checked to catch parser round-trip drift.

This is one layer: the executor also runs on a read-only DuckDB connection with
external access disabled and re-checks the statement type with DuckDB's parser.
"""

from __future__ import annotations

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError

from app.core.config import Settings, get_settings

MAX_SQL_CHARS = 20_000
DIALECT = "duckdb"

_FORBIDDEN_NODE_NAMES = (
    "Insert", "Update", "Delete", "Merge", "TruncateTable",
    "Create", "Drop", "Alter", "Copy", "Export", "LoadData", "Refresh", "Cache", "Uncache", "Analyze",
    "Pragma", "Install", "Attach", "Detach", "Set", "Use", "Command", "Execute", "Kill",
    "Transaction", "Commit", "Rollback", "Grant", "Revoke",
    "Describe", "Show", "Summarize",
    "Into", "Lock",
)
FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name)
)

FORBIDDEN_FUNCTIONS = frozenset(
    {
        "query", "query_table", "glob", "getenv", "sniff_csv", "load_extension", "install_extension",
        "json_execute_serialized_sql", "which_secret", "st_read", "st_read_meta", "excel",
        "current_setting", "set_config",
    }
)
FORBIDDEN_FUNCTION_PREFIXES = (
    "read_", "parquet_", "duckdb_", "pragma_", "sqlite_", "postgres_", "mysql_", "iceberg_", "delta_", "json_execute",
)
TABLE_GENERATOR_FUNCTIONS = frozenset({"range", "generate_series", "unnest"})
_TABLE_GENERATOR_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in ("GenerateSeries", "Explode", "Unnest") if hasattr(exp, name)
)
_PATH_CHARACTERS = frozenset("/\\:.~")


class UnsafeSQLError(ValueError):
    """The SQL is unparseable, not a single read-only SELECT, or uses a forbidden construct."""


class SQLValidator:
    def __init__(self, settings: Settings | None = None, *, row_limit: int | None = None) -> None:
        cap = row_limit if row_limit is not None else (settings or get_settings()).SQL_ROW_LIMIT
        if cap < 1:
            raise ValueError("row_limit must be at least 1")
        self._row_limit = cap

    @property
    def row_limit(self) -> int:
        return self._row_limit

    def validate(self, sql: str) -> str:
        """Return normalised, limit-enforced SQL or raise :class:`UnsafeSQLError`."""
        tree = _parse_single_select(sql)
        _check_tree(tree)
        _enforce_limit(tree, self._row_limit)
        normalized = tree.sql(dialect=DIALECT, comments=False)

        # Round-trip check: what will actually execute must independently pass the same rules.
        reparsed = _parse_single_select(normalized)
        _check_tree(reparsed)
        limit_value = _literal_limit(reparsed)
        if limit_value is None or limit_value > self._row_limit:
            raise UnsafeSQLError("normalised SQL did not preserve the enforced LIMIT")
        return normalized


def validate_sql(sql: str, *, row_limit: int) -> str:
    return SQLValidator(row_limit=row_limit).validate(sql)


def _parse_single_select(sql: str) -> exp.Select:
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeSQLError("SQL must be a non-empty string")
    if len(sql) > MAX_SQL_CHARS:
        raise UnsafeSQLError(f"SQL exceeds {MAX_SQL_CHARS} characters")
    try:
        statements = [statement for statement in parse(sql, dialect=DIALECT) if statement is not None]
    except SqlglotError as exc:
        raise UnsafeSQLError(f"SQL could not be parsed: {_first_line(exc)}") from exc
    if not statements:
        raise UnsafeSQLError("SQL contains no statement")
    if len(statements) > 1:
        raise UnsafeSQLError(f"exactly one statement is allowed, found {len(statements)}")
    [tree] = statements
    if isinstance(tree, exp.SetOperation):
        raise UnsafeSQLError(
            f"top-level {tree.key.upper()} is not allowed; wrap it as SELECT * FROM (<query>)"
        )
    if not isinstance(tree, exp.Select):
        raise UnsafeSQLError(f"only SELECT statements are allowed, got {_describe(tree)}")
    return tree


def _check_tree(tree: exp.Select) -> None:
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            raise UnsafeSQLError(f"forbidden construct {_describe(node)} in query")
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_FUNCTION_PREFIXES):
                raise UnsafeSQLError(f"function {name}() is not allowed")
        if isinstance(node, exp.Table):
            _check_table_source(node)


def _check_table_source(table: exp.Table) -> None:
    source = table.this
    if isinstance(source, exp.Identifier):
        if table.catalog:
            raise UnsafeSQLError(f"cross-database reference {table.catalog}.{table.db}.{source.name} is not allowed")
        if _PATH_CHARACTERS.intersection(source.name):
            raise UnsafeSQLError(f"table name {source.name!r} looks like a file path and is not allowed")
        return
    if isinstance(source, exp.Func):
        name = _function_name(source)
        if isinstance(source, _TABLE_GENERATOR_TYPES) or name in TABLE_GENERATOR_FUNCTIONS:
            return
        raise UnsafeSQLError(f"table function {name}() is not allowed in FROM")
    raise UnsafeSQLError(f"unsupported FROM source {_describe(source)}")


def _enforce_limit(select: exp.Select, cap: int) -> None:
    current = select.args.get("limit")
    requested: int | None = None
    if isinstance(current, exp.Limit):
        options = current.args.get("limit_options")
        if not (options and options.args.get("percent")):
            requested = _non_negative_int(current.expression)
    elif isinstance(current, exp.Fetch):
        options = current.args.get("limit_options")
        if not (options and (options.args.get("percent") or options.args.get("with_ties"))):
            requested = _non_negative_int(current.args.get("count"))
    effective = cap if requested is None else min(requested, cap)
    select.set("limit", exp.Limit(expression=exp.Literal.number(effective)))


def _literal_limit(select: exp.Select) -> int | None:
    limit = select.args.get("limit")
    return _non_negative_int(limit.expression) if isinstance(limit, exp.Limit) else None


def _non_negative_int(node: exp.Expression | None) -> int | None:
    if not isinstance(node, exp.Literal) or node.is_string:
        return None
    try:
        value = int(node.this)
    except ValueError:
        return None
    return value if value >= 0 else None


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


def _describe(node: exp.Expression) -> str:
    return type(node).__name__.upper()


def _first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
