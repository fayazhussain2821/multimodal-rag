from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from app.core.config import Settings
from app.core.database import ReadWriteLock, connect_read_only, database_lock
from app.ingestion.schema_indexer import SchemaIndexer
from app.ingestion.tabular_loader import TabularLoader
from app.sql_engine.executor import AsyncSQLExecutor, SQLExecutionError, SQLTimeoutError, render_markdown_table
from app.sql_engine.validator import MAX_SQL_CHARS, SQLValidator, UnsafeSQLError, validate_sql

LONG_RUNNING_SQL = "SELECT sum(a.range * b.range) AS total FROM range(300000) AS a, range(300000) AS b"


@pytest.fixture
def validator() -> SQLValidator:
    return SQLValidator(row_limit=100)


# =============================================================================
# Validator: accepted queries
# =============================================================================


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders",
        "SELECT o.id, c.name FROM orders AS o JOIN customers AS c ON o.customer_id = c.id",
        "SELECT c.region, count(*) AS n, sum(o.amount) FROM orders o LEFT JOIN customers c USING (customer_id) "
        "GROUP BY c.region HAVING sum(o.amount) > 10 ORDER BY 2 DESC",
        "WITH big AS (SELECT * FROM orders WHERE amount > 100), per AS (SELECT customer_id, count(*) n FROM big "
        "GROUP BY 1) SELECT * FROM per",
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) SELECT * FROM r",
        "SELECT * FROM (SELECT id FROM orders UNION ALL SELECT id FROM refunds) AS combined",
        "SELECT id, rank() OVER (PARTITION BY customer_id ORDER BY amount DESC) FROM orders",
        "SELECT * FROM orders WHERE customer_id IN (SELECT id FROM customers WHERE region = 'EMEA')",
        "SELECT table_name FROM information_schema.tables",
        "SELECT * FROM range(10)",
        "SELECT unnest([1, 2, 3])",
        "SELECT region, count(*) FROM orders GROUP BY ALL QUALIFY row_number() OVER (ORDER BY count(*) DESC) = 1",
        "FROM orders",
        "SELECT 'DROP TABLE users; --' AS harmless_text",
    ],
)
def test_safe_queries_are_accepted(validator: SQLValidator, sql: str) -> None:
    normalized = validator.validate(sql)

    assert normalized.startswith(("SELECT", "WITH"))
    assert normalized.endswith("LIMIT 100")


def test_normalized_output_is_clean_sql(validator: SQLValidator) -> None:
    assert validator.validate("select  id ,amount from orders where amount>5") == (
        "SELECT id, amount FROM orders WHERE amount > 5 LIMIT 100"
    )
    assert validator.validate("FROM orders;") == "SELECT * FROM orders LIMIT 100"


def test_comment_injection_is_stripped(validator: SQLValidator) -> None:
    normalized = validator.validate("SELECT id FROM orders -- ; DROP TABLE orders\n/* DELETE FROM orders */")

    assert normalized == "SELECT id FROM orders LIMIT 100"


def test_string_literals_are_not_mistaken_for_statements(validator: SQLValidator) -> None:
    normalized = validator.validate("SELECT 'x; DROP TABLE users' AS note")

    assert normalized == "SELECT 'x; DROP TABLE users' AS note LIMIT 100"


def test_validation_is_idempotent(validator: SQLValidator) -> None:
    once = validator.validate("WITH t AS (SELECT * FROM orders LIMIT 5000) SELECT * FROM t LIMIT 250")

    assert validator.validate(once) == once


# =============================================================================
# Validator: rejected queries
# =============================================================================


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("DROP TABLE users", "only SELECT"),
        ("DELETE FROM users WHERE 1=1", "only SELECT"),
        ("UPDATE users SET role = 'admin'", "only SELECT"),
        ("INSERT INTO users VALUES (1, 'eve')", "only SELECT"),
        ("CREATE TABLE stolen AS SELECT * FROM users", "only SELECT"),
        ("ALTER TABLE users ADD COLUMN pwned INT", "only SELECT"),
        ("ATTACH '/tmp/evil.duckdb' AS evil", "only SELECT"),
        ("DETACH analytics", "only SELECT"),
        ("INSTALL httpfs", "only SELECT"),
        ("LOAD httpfs", "only SELECT"),
        ("PRAGMA database_list", "only SELECT"),
        ("COPY users TO '/tmp/users.csv'", "only SELECT"),
        ("SET enable_external_access = true", "only SELECT"),
        ("CALL pragma_version()", "only SELECT"),
        ("VACUUM", "only SELECT"),
        ("CHECKPOINT", "only SELECT"),
        ("BEGIN TRANSACTION", "only SELECT"),
        ("DESCRIBE users", "only SELECT"),
        ("SUMMARIZE users", "only SELECT"),
        ("EXPORT DATABASE '/tmp/dump'", "could not be parsed"),
        ("SELECT 1; DROP TABLE users;", "exactly one statement"),
        ("SELECT 1; SELECT 2", "exactly one statement"),
        ("SELECT * FROM users;\nDELETE FROM users", "exactly one statement"),
        ("SELECT 1 UNION ALL SELECT 2", "top-level UNION"),
        ("WITH gone AS (DELETE FROM users RETURNING *) SELECT * FROM gone", "forbidden construct DELETE"),
        ("WITH a AS (SELECT 1), b AS (UPDATE users SET x = 1 RETURNING *) SELECT * FROM a", "forbidden construct UPDATE"),
        (
            "WITH x AS (SELECT * FROM (SELECT 1 UNION ALL SELECT * FROM (INSERT INTO t VALUES (1) RETURNING *))) SELECT 1",
            "could not be parsed",
        ),
        ("SELECT * INTO backup FROM users", "forbidden construct INTO"),
        ("SELECT * FROM users FOR UPDATE", "forbidden construct LOCK"),
        ("SELECT * FROM read_csv('/etc/passwd')", "read_csv"),
        ("SELECT * FROM read_parquet('s3://bucket/data.parquet')", "read_parquet"),
        ("SELECT * FROM read_json_auto('/tmp/x.json')", "read_json"),
        ("SELECT content FROM read_text('/etc/passwd')", "read_text"),
        ("SELECT * FROM '/etc/passwd'", "looks like a file path"),
        ('SELECT * FROM "secrets.csv"', "looks like a file path"),
        ("SELECT * FROM glob('/home/*')", "glob"),
        ("SELECT * FROM query('DROP TABLE users')", "query"),
        ("SELECT * FROM query_table('users')", "query_table"),
        ("SELECT getenv('AWS_SECRET_ACCESS_KEY')", "getenv"),
        ("SELECT current_setting('home_directory')", "current_setting"),
        ("SELECT * FROM duckdb_settings()", "duckdb_settings"),
        ("SELECT * FROM duckdb_secrets()", "duckdb_secrets"),
        ("SELECT * FROM pragma_database_list()", "pragma_database_list"),
        ("SELECT * FROM sqlite_scan('/tmp/x.db', 'users')", "sqlite_scan"),
        ("SELECT * FROM users WHERE id IN (SELECT * FROM read_csv('/etc/passwd'))", "read_csv"),
        ("SELECT * FROM (SELECT * FROM glob('*')) AS files", "glob"),
        ("SELECT * FROM other_db.main.users", "cross-database reference"),
        ("SELECT * FROM temp.main.scratch", "cross-database reference"),
        ("SELECT * FROM (SELECT 1 UNION ALL SELECT content FROM read_text('/etc/shadow')) AS u", "read_text"),
        ("", "non-empty"),
        ("   ;  ", "no statement"),
        ("-- just a comment", "no statement"),
        ("SELECT FROM WHERE", "could not be parsed"),
    ],
)
def test_unsafe_queries_are_rejected(validator: SQLValidator, sql: str, message: str) -> None:
    with pytest.raises(UnsafeSQLError, match=message):
        validator.validate(sql)


def test_oversized_sql_is_rejected(validator: SQLValidator) -> None:
    with pytest.raises(UnsafeSQLError, match=str(MAX_SQL_CHARS)):
        validator.validate("SELECT " + " + ".join(["1"] * (MAX_SQL_CHARS // 4 + 1)))


def test_non_string_input_is_rejected(validator: SQLValidator) -> None:
    with pytest.raises(UnsafeSQLError):
        validator.validate(None)  # type: ignore[arg-type]


# =============================================================================
# Validator: LIMIT enforcement
# =============================================================================


@pytest.mark.parametrize(
    ("sql", "expected_limit"),
    [
        ("SELECT * FROM orders", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT 50", "LIMIT 50"),
        ("SELECT * FROM orders LIMIT 0", "LIMIT 0"),
        ("SELECT * FROM orders LIMIT 100", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT 5000", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT ALL", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT -1", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT 1.5", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT '1000'", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT (SELECT 1000)", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT 10 * 100", "LIMIT 100"),
        ("SELECT * FROM orders LIMIT 50%", "LIMIT 100"),
        ("SELECT * FROM orders FETCH FIRST 500 ROWS ONLY", "LIMIT 100"),
        ("SELECT * FROM orders FETCH FIRST 20 ROWS ONLY", "LIMIT 20"),
        ("SELECT * FROM orders ORDER BY amount FETCH FIRST 5 ROWS WITH TIES", "LIMIT 100"),
    ],
)
def test_top_level_limit_is_injected_or_capped(validator: SQLValidator, sql: str, expected_limit: str) -> None:
    normalized = validator.validate(sql)

    assert normalized.endswith(expected_limit)
    assert normalized.count("LIMIT") == 1
    assert "FETCH" not in normalized and "PERCENT" not in normalized


def test_offset_is_preserved_when_capping(validator: SQLValidator) -> None:
    assert validator.validate("SELECT * FROM orders ORDER BY id LIMIT 1000 OFFSET 20") == (
        "SELECT * FROM orders ORDER BY id LIMIT 100 OFFSET 20"
    )


def test_only_the_top_level_limit_is_rewritten(validator: SQLValidator) -> None:
    normalized = validator.validate("SELECT * FROM (SELECT * FROM orders ORDER BY amount LIMIT 1000) AS top_orders")

    assert normalized == "SELECT * FROM (SELECT * FROM orders ORDER BY amount LIMIT 1000) AS top_orders LIMIT 100"


def test_row_limit_comes_from_settings(tmp_path: Path) -> None:
    validator = SQLValidator(Settings(DATA_DIR=tmp_path / "data", SQL_ROW_LIMIT=10))

    assert validator.row_limit == 10
    assert validator.validate("SELECT * FROM orders LIMIT 50").endswith("LIMIT 10")
    assert validate_sql("SELECT 1", row_limit=7) == "SELECT 1 LIMIT 7"


# =============================================================================
# Executor fixtures
# =============================================================================


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(DATA_DIR=tmp_path / "data")


@pytest.fixture
def analytics_db(settings: Settings) -> Iterator[Settings]:
    with duckdb.connect(str(settings.DUCKDB_PATH)) as connection:
        connection.execute(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name VARCHAR, region VARCHAR);
            INSERT INTO customers VALUES (1, 'Acme', 'EMEA'), (2, 'Globex', 'APAC'), (3, 'Initech', 'EMEA');
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY, customer_id INTEGER, amount DECIMAL(10, 2), ordered_on DATE, note VARCHAR
            );
            INSERT INTO orders VALUES
                (10, 1, 120.50, DATE '2024-01-05', 'first | rush'),
                (11, 1, 80.00, DATE '2024-02-10', NULL),
                (12, 2, 45.25, DATE '2024-02-11', 'multi
line'),
                (13, 3, 300.00, DATE '2024-03-01', NULL);
            CREATE TABLE events AS SELECT range AS id, range % 5 AS kind FROM range(250);
            """
        )
    yield settings


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# =============================================================================
# Executor: results
# =============================================================================


async def test_query_result_schema(analytics_db: Settings) -> None:
    result = await AsyncSQLExecutor(analytics_db).execute("SELECT id, name FROM customers ORDER BY id")

    assert result.sql == "SELECT id, name FROM customers ORDER BY id LIMIT 100"
    assert result.columns == ["id", "name"]
    assert result.rows == [{"id": 1, "name": "Acme"}, {"id": 2, "name": "Globex"}, {"id": 3, "name": "Initech"}]
    assert result.row_count == 3
    assert result.truncated is False
    assert result.execution_time_ms > 0
    assert result.markdown_table == (
        "| id | name |\n| --- | --- |\n| 1 | Acme |\n| 2 | Globex |\n| 3 | Initech |"
    )


async def test_join_aggregation_and_types(analytics_db: Settings) -> None:
    result = await AsyncSQLExecutor(analytics_db).execute(
        """
        WITH totals AS (
            SELECT c.region, sum(o.amount) AS revenue, min(o.ordered_on) AS first_order, count(*) AS orders
            FROM orders o JOIN customers c ON c.id = o.customer_id
            GROUP BY c.region
        )
        SELECT * FROM totals ORDER BY revenue DESC
        """
    )

    assert result.rows == [
        {"region": "EMEA", "revenue": Decimal("500.50"), "first_order": date(2024, 1, 5), "orders": 3},
        {"region": "APAC", "revenue": Decimal("45.25"), "first_order": date(2024, 2, 11), "orders": 1},
    ]
    assert result.markdown_table.splitlines()[2] == "| EMEA | 500.50 | 2024-01-05 | 3 |"
    assert result.model_dump(mode="json")["rows"][0]["revenue"] == "500.50"


async def test_markdown_escapes_pipes_newlines_and_nulls(analytics_db: Settings) -> None:
    result = await AsyncSQLExecutor(analytics_db).execute("SELECT id, note FROM orders ORDER BY id")

    assert result.markdown_table.splitlines()[2:] == [
        "| 10 | first \\| rush |",
        "| 11 | NULL |",
        "| 12 | multi line |",
        "| 13 | NULL |",
    ]


async def test_rows_capped_at_row_limit(analytics_db: Settings) -> None:
    result = await AsyncSQLExecutor(analytics_db).execute("SELECT * FROM events ORDER BY id LIMIT 1000")

    assert result.row_count == 100
    assert result.rows[-1] == {"id": 99, "kind": 4}
    assert result.sql.endswith("LIMIT 100")


async def test_duplicate_column_names_are_disambiguated(analytics_db: Settings) -> None:
    result = await AsyncSQLExecutor(analytics_db).execute(
        "SELECT o.id, c.id, o.id FROM orders o JOIN customers c ON c.id = o.customer_id ORDER BY o.id LIMIT 1"
    )

    assert result.columns == ["id", "id_2", "id_3"]
    assert result.rows == [{"id": 10, "id_2": 1, "id_3": 10}]


async def test_empty_result(analytics_db: Settings) -> None:
    result = await AsyncSQLExecutor(analytics_db).execute("SELECT id FROM orders WHERE amount < 0")

    assert (result.row_count, result.rows) == (0, [])
    assert result.markdown_table == "| id |\n| --- |"


def test_render_markdown_table_truncates_long_cells() -> None:
    table = render_markdown_table(["blob", "text"], [(b"\x00\x01", "x" * 500)])
    cells = table.splitlines()[2].split(" | ")

    assert cells[0] == "| <2 bytes>"
    assert len(cells[1].rstrip(" |")) == 200 and cells[1].rstrip(" |").endswith("…")


# =============================================================================
# Executor: security
# =============================================================================


async def test_unsafe_sql_is_rejected_before_touching_the_database(analytics_db: Settings) -> None:
    before = _digest(analytics_db.DUCKDB_PATH)

    for sql in ("DROP TABLE orders", "SELECT 1; DROP TABLE orders;", "WITH x AS (DELETE FROM orders RETURNING *) SELECT 1"):
        with pytest.raises(UnsafeSQLError):
            await AsyncSQLExecutor(analytics_db).execute(sql)

    assert _digest(analytics_db.DUCKDB_PATH) == before
    result = await AsyncSQLExecutor(analytics_db).execute("SELECT count(*) AS n FROM orders")
    assert result.rows == [{"n": 4}]


class _PermissiveValidator(SQLValidator):
    """Simulates a validator bypass so the database-level defences can be tested on their own."""

    def validate(self, sql: str) -> str:
        return sql


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "INSERT INTO orders VALUES (99, 1, 1.00, DATE '2024-01-01', NULL)",
        "SELECT 1; DELETE FROM orders",
    ],
)
async def test_duckdb_statement_type_guard_catches_validator_bypass(analytics_db: Settings, sql: str) -> None:
    executor = AsyncSQLExecutor(analytics_db, validator=_PermissiveValidator(row_limit=100))

    with pytest.raises(SQLExecutionError, match="expected a single SELECT"):
        await executor.execute(sql)


def test_read_only_connection_rejects_writes(analytics_db: Settings) -> None:
    path = analytics_db.DUCKDB_PATH
    before = _digest(path)

    with connect_read_only(path, memory_limit="256MB", threads=1) as connection:
        for statement in (
            "DELETE FROM orders",
            "UPDATE customers SET region = 'X'",
            "DROP TABLE customers",
            "CREATE TABLE pwned (x INT)",
            "ALTER TABLE orders ADD COLUMN y INT",
        ):
            with pytest.raises(duckdb.Error, match="read-only"):
                connection.execute(statement)
        assert connection.execute("SELECT count(*) FROM orders").fetchone() == (4,)

    assert _digest(path) == before


def test_read_only_connection_blocks_file_access_and_config_changes(analytics_db: Settings, tmp_path: Path) -> None:
    secret = tmp_path / "secret.csv"
    secret.write_text("password\nhunter2\n", encoding="utf-8")

    with connect_read_only(analytics_db.DUCKDB_PATH, memory_limit="256MB", threads=1) as connection:
        for statement in (
            f"SELECT * FROM read_csv('{secret}')",
            f"SELECT * FROM '{secret}'",
            f"ATTACH '{tmp_path / 'evil.duckdb'}' AS evil",
            f"COPY orders TO '{tmp_path / 'leak.csv'}'",
        ):
            with pytest.raises(duckdb.PermissionException):
                connection.execute(statement)
        with pytest.raises(duckdb.Error, match="Cannot change configuration"):
            connection.execute("SET enable_external_access = true")

    assert not (tmp_path / "leak.csv").exists()
    assert not (tmp_path / "evil.duckdb").exists()


async def test_file_read_blocked_even_if_validator_is_bypassed(analytics_db: Settings, tmp_path: Path) -> None:
    secret = tmp_path / "secret.csv"
    secret.write_text("password\nhunter2\n", encoding="utf-8")
    executor = AsyncSQLExecutor(analytics_db, validator=_PermissiveValidator(row_limit=100))

    with pytest.raises(SQLExecutionError, match="PermissionException"):
        await executor.execute(f"SELECT * FROM read_csv('{secret}')")


async def test_database_file_unchanged_by_queries(analytics_db: Settings) -> None:
    before = _digest(analytics_db.DUCKDB_PATH)
    executor = AsyncSQLExecutor(analytics_db)

    await asyncio.gather(*(executor.execute("SELECT * FROM orders JOIN customers ON customers.id = orders.customer_id")
                           for _ in range(5)))

    assert _digest(analytics_db.DUCKDB_PATH) == before


# =============================================================================
# Executor: errors, timeouts, concurrency
# =============================================================================


async def test_missing_database_is_reported_without_creating_it(settings: Settings) -> None:
    with pytest.raises(SQLExecutionError, match="does not exist"):
        await AsyncSQLExecutor(settings).execute("SELECT 1")

    assert not settings.DUCKDB_PATH.exists()


async def test_duckdb_errors_are_wrapped(analytics_db: Settings) -> None:
    with pytest.raises(SQLExecutionError, match="BinderException"):
        await AsyncSQLExecutor(analytics_db).execute("SELECT no_such_column FROM orders")
    with pytest.raises(SQLExecutionError, match="CatalogException"):
        await AsyncSQLExecutor(analytics_db).execute("SELECT * FROM no_such_table")


async def test_long_running_query_is_interrupted(tmp_path: Path) -> None:
    fast = Settings(DATA_DIR=tmp_path / "data", SQL_EXECUTION_TIMEOUT_SECONDS=0.3)
    with duckdb.connect(str(fast.DUCKDB_PATH)) as connection:
        connection.execute("CREATE TABLE t AS SELECT 1 AS x")
    executor = AsyncSQLExecutor(fast)

    started = time.perf_counter()
    with pytest.raises(SQLTimeoutError, match="0.3s execution limit"):
        await executor.execute(LONG_RUNNING_SQL)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.5, f"query was not interrupted promptly ({elapsed:.2f}s)"
    follow_up = await executor.execute("SELECT x FROM t")
    assert follow_up.rows == [{"x": 1}]


async def test_timeout_releases_lock_for_writers(tmp_path: Path) -> None:
    fast = Settings(DATA_DIR=tmp_path / "data", SQL_EXECUTION_TIMEOUT_SECONDS=0.2)
    with duckdb.connect(str(fast.DUCKDB_PATH)) as connection:
        connection.execute("CREATE TABLE t AS SELECT 1 AS x")

    with pytest.raises(SQLTimeoutError):
        await AsyncSQLExecutor(fast).execute(LONG_RUNNING_SQL)

    csv = tmp_path / "fresh.csv"
    csv.write_text("a\n1\n2\n", encoding="utf-8")
    loaded = await asyncio.wait_for(TabularLoader(fast).load(csv), timeout=5)
    assert loaded.profile.row_count == 2


async def test_caller_cancellation_interrupts_query(tmp_path: Path) -> None:
    settings = Settings(DATA_DIR=tmp_path / "data", SQL_EXECUTION_TIMEOUT_SECONDS=3)
    with duckdb.connect(str(settings.DUCKDB_PATH)) as connection:
        connection.execute("CREATE TABLE t AS SELECT 1 AS x")
    executor = AsyncSQLExecutor(settings)

    task = asyncio.create_task(executor.execute(LONG_RUNNING_SQL))
    await asyncio.sleep(0.3)
    started = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert time.perf_counter() - started < 1.5
    assert database_lock(settings.DUCKDB_PATH).acquire_write(timeout=1)
    database_lock(settings.DUCKDB_PATH).release_write()


async def test_query_waiting_on_writer_times_out(analytics_db: Settings, tmp_path: Path) -> None:
    fast = Settings(DATA_DIR=analytics_db.DATA_DIR, SQL_EXECUTION_TIMEOUT_SECONDS=0.2)
    lock = database_lock(fast.DUCKDB_PATH)
    assert lock.acquire_write(timeout=1)
    try:
        with pytest.raises(SQLTimeoutError):
            await AsyncSQLExecutor(fast).execute("SELECT 1")
    finally:
        lock.release_write()

    assert (await AsyncSQLExecutor(fast).execute("SELECT 1 AS one")).rows == [{"one": 1}]


async def test_queries_and_ingestion_can_run_concurrently(analytics_db: Settings, tmp_path: Path) -> None:
    # Read-only and read-write DuckDB connections to one file cannot coexist in a process; the lock serialises them.
    executor = AsyncSQLExecutor(analytics_db)
    loader = TabularLoader(analytics_db)
    csvs = []
    for index in range(3):
        csv = tmp_path / f"batch_{index}.csv"
        csv.write_text("k,v\n" + "".join(f"{i},{i * index}\n" for i in range(50)), encoding="utf-8")
        csvs.append(csv)

    outcomes = await asyncio.gather(
        *(executor.execute("SELECT count(*) AS n FROM orders") for _ in range(6)),
        *(loader.load(csv) for csv in csvs),
        SchemaIndexer(analytics_db).index(),
    )

    assert all(outcome.rows == [{"n": 4}] for outcome in outcomes[:6])
    assert [outcome.profile.row_count for outcome in outcomes[6:9]] == [50, 50, 50]
    assert (await executor.execute("SELECT count(*) AS n FROM batch_2")).rows == [{"n": 50}]


# =============================================================================
# ReadWriteLock
# =============================================================================


def test_rw_lock_allows_shared_readers_and_exclusive_writer() -> None:
    lock = ReadWriteLock()

    assert lock.acquire_read(timeout=0.1)
    assert lock.acquire_read(timeout=0.1)
    assert not lock.acquire_write(timeout=0.05)
    lock.release_read()
    lock.release_read()
    assert lock.acquire_write(timeout=0.1)
    assert not lock.acquire_read(timeout=0.05)
    lock.release_write()


def test_rw_lock_prefers_waiting_writers() -> None:
    lock = ReadWriteLock()
    assert lock.acquire_read()
    writer_acquired = threading.Event()

    def writer() -> None:
        if lock.acquire_write(timeout=2):
            writer_acquired.set()
            lock.release_write()

    thread = threading.Thread(target=writer)
    thread.start()
    time.sleep(0.05)
    assert not lock.acquire_read(timeout=0.05), "new readers must queue behind a waiting writer"
    lock.release_read()
    thread.join(2)

    assert writer_acquired.is_set()


def test_rw_lock_rejects_unbalanced_release() -> None:
    lock = ReadWriteLock()

    with pytest.raises(RuntimeError):
        lock.release_read()
    with pytest.raises(RuntimeError):
        lock.release_write()
