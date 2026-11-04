from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import (
    SQL_ROW_LIMIT_CEILING,
    SQL_TIMEOUT_CEILING_SECONDS,
    Settings,
    get_settings,
)


# --- defaults -----------------------------------------------------------------


def test_default_app_metadata() -> None:
    settings = Settings()

    assert settings.PROJECT_NAME == "Enterprise Multimodal RAG"
    assert settings.DEBUG is False
    assert settings.API_V1_PREFIX == "/api/v1"


def test_default_storage_paths() -> None:
    settings = Settings()

    assert settings.DATA_DIR == Path("data")
    assert settings.EXTRACTED_DIR == Path("data/extracted")
    assert settings.DUCKDB_PATH == Path("data/analytics.duckdb")
    assert settings.QDRANT_STORAGE_PATH == Path("data/qdrant_storage")
    assert settings.BM25_INDEX_PATH == Path("data/bm25_index.json")


def test_default_qdrant_settings() -> None:
    settings = Settings()

    assert settings.QDRANT_HOST == "localhost"
    assert settings.QDRANT_PORT == 6333
    assert settings.QDRANT_GRPC_PORT == 6334
    assert settings.QDRANT_USE_EMBEDDED is True


def test_default_models() -> None:
    settings = Settings()

    assert settings.TEXT_EMBEDDING_MODEL == "BAAI/bge-m3"
    assert settings.IMAGE_EMBEDDING_MODEL == "clip-ViT-B-32"
    assert settings.RERANKER_MODEL == "BAAI/bge-reranker-large"


def test_default_ingestion_settings() -> None:
    settings = Settings()

    assert settings.PDF_DO_OCR is True
    assert settings.PDF_IMAGES_SCALE == 2.0
    assert settings.CHUNK_MAX_CHARS == 1500


@pytest.mark.parametrize(
    ("name", "value"),
    [("PDF_IMAGES_SCALE", "0"), ("PDF_IMAGES_SCALE", "9"), ("CHUNK_MAX_CHARS", "199"), ("CHUNK_MAX_CHARS", "20001")],
)
def test_ingestion_settings_are_bounded(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name):
        Settings()


def test_default_sql_constraints() -> None:
    settings = Settings()

    assert settings.SQL_EXECUTION_TIMEOUT_SECONDS == 3
    assert settings.SQL_ROW_LIMIT == 100
    assert settings.SQL_MEMORY_LIMIT == "1GB"
    assert settings.SQL_THREADS == 2


@pytest.mark.parametrize(("name", "value"), [("SQL_MEMORY_LIMIT", "lots"), ("SQL_MEMORY_LIMIT", "1GB; SET x"), ("SQL_THREADS", "0")])
def test_sql_resource_limits_are_validated(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name):
        Settings()


# --- directories --------------------------------------------------------------


def test_directories_are_created_on_load(tmp_path: Path) -> None:
    assert not (tmp_path / "data").exists()

    Settings()

    assert (tmp_path / "data").is_dir()
    assert (tmp_path / "data" / "extracted").is_dir()
    assert not (tmp_path / "data" / "analytics.duckdb").exists()


def test_directory_creation_is_idempotent(tmp_path: Path) -> None:
    (tmp_path / "data" / "extracted").mkdir(parents=True)
    marker = tmp_path / "data" / "extracted" / "keep.txt"
    marker.write_text("existing", encoding="utf-8")

    Settings()
    Settings()

    assert marker.read_text(encoding="utf-8") == "existing"


def test_overridden_data_dir_moves_derived_paths(tmp_path: Path) -> None:
    root = tmp_path / "custom" / "store"

    settings = Settings(DATA_DIR=root)

    assert settings.EXTRACTED_DIR == root / "extracted"
    assert settings.DUCKDB_PATH == root / "analytics.duckdb"
    assert settings.QDRANT_STORAGE_PATH == root / "qdrant_storage"
    assert root.is_dir()
    assert (root / "extracted").is_dir()


def test_explicit_paths_are_not_rederived(tmp_path: Path) -> None:
    extracted = tmp_path / "root" / "artefacts" / "figures"
    duckdb_path = tmp_path / "root" / "warehouse" / "sales.duckdb"

    settings = Settings(DATA_DIR=tmp_path / "root", EXTRACTED_DIR=extracted, DUCKDB_PATH=duckdb_path)

    assert settings.EXTRACTED_DIR == extracted
    assert settings.DUCKDB_PATH == duckdb_path
    assert extracted.is_dir()
    assert duckdb_path.parent.is_dir()


@pytest.mark.parametrize("field", ["EXTRACTED_DIR", "DUCKDB_PATH"])
def test_artefact_paths_must_live_inside_data_dir(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValidationError, match=f"{field} must be inside DATA_DIR"):
        Settings(DATA_DIR=tmp_path / "root", **{field: tmp_path / "elsewhere" / "artefact"})


def test_data_relative_paths_round_trip(tmp_path: Path) -> None:
    settings = Settings(DATA_DIR=tmp_path / "root")
    stored = tmp_path / "root" / "extracted" / "abc" / "figure-0001.png"

    relative = settings.to_data_relative(stored)

    assert relative == "extracted/abc/figure-0001.png"
    assert settings.resolve_data_path(relative) == stored.resolve()


@pytest.mark.parametrize("relative", ["../secrets.txt", "extracted/../../x", "/etc/passwd", ""])
def test_resolve_data_path_rejects_escapes(tmp_path: Path, relative: str) -> None:
    with pytest.raises(ValueError):
        Settings(DATA_DIR=tmp_path / "root").resolve_data_path(relative)


def test_to_data_relative_rejects_outside_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        Settings(DATA_DIR=tmp_path / "root").to_data_relative(tmp_path / "other.png")


def test_retrieval_defaults() -> None:
    settings = Settings()

    assert (settings.QDRANT_TEXT_COLLECTION, settings.QDRANT_VISUAL_COLLECTION) == ("text_collection", "visual_collection")
    assert (settings.RRF_K, settings.FUSION_TOP_K, settings.RETRIEVAL_CANDIDATES) == (60, 25, 50)
    assert settings.EMBEDDING_DEVICE is None
    assert settings.VISUAL_TEXT_MIN_SCORE == 0.28
    assert settings.QDRANT_API_KEY is None


@pytest.mark.parametrize("name", ["VISUAL_TEXT_MIN_SCORE", "EMBEDDING_DEVICE", "QDRANT_API_KEY"])
def test_blank_optional_values_mean_unset(tmp_path: Path, name: str) -> None:
    (tmp_path / ".env").write_text(f"{name}=\n", encoding="utf-8")

    assert getattr(Settings(), name) is None


def test_reranking_and_context_defaults() -> None:
    settings = Settings()

    assert settings.RERANKER_ENABLED is True
    assert (settings.RERANK_TOP_K, settings.RERANKER_BATCH_SIZE, settings.RERANKER_MAX_LENGTH) == (5, 16, 512)
    assert settings.RERANKER_MIN_SCORE is None
    assert settings.RERANKER_VISUAL_WEIGHT == 0.5
    assert settings.VISUAL_TEXT_SCORE_RANGE == (0.28, 0.36)
    assert settings.VISUAL_IMAGE_SCORE_RANGE == (0.75, 0.95)
    assert settings.CONTEXT_TOKEN_BUDGET == 8000
    assert (settings.CONTEXT_MAX_IMAGES, settings.CONTEXT_IMAGE_MAX_SIDE) == (4, 1568)
    assert settings.CONTEXT_MAX_IMAGE_BYTES == 5 * 1024 * 1024


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RERANKER_VISUAL_WEIGHT", "1.5"),
        ("RERANK_TOP_K", "0"),
        ("VISUAL_TEXT_SCORE_RANGE", "[0.5, 0.2]"),
        ("VISUAL_IMAGE_SCORE_RANGE", "[0.5, 0.5]"),
        ("CONTEXT_TOKEN_BUDGET", "10"),
        ("CONTEXT_MAX_IMAGES", "-1"),
    ],
)
def test_reranking_and_context_settings_are_validated(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name):
        Settings()


def test_api_defaults() -> None:
    settings = Settings()

    assert settings.CORS_ORIGINS == []
    assert settings.UPLOAD_MAX_BYTES == 200 * 1024 * 1024
    assert settings.API_WARMUP_MODELS is False
    assert settings.UPLOADS_DIR == Path("data/uploads")


def test_llm_defaults() -> None:
    settings = Settings()

    assert settings.LLM_PROVIDER == "auto"
    assert settings.LLM_MODEL is None
    assert (settings.ANTHROPIC_API_KEY, settings.OPENAI_API_KEY) == (None, None)
    assert (settings.LLM_MAX_TOKENS, settings.LLM_STRUCTURED_MAX_TOKENS) == (16_000, 2_000)
    assert settings.LLM_THINKING is True
    assert settings.LLM_TIMEOUT_SECONDS == 120.0
    assert settings.SQL_AGENT_MAX_SCHEMA_TABLES == 12


def test_llm_api_keys_are_masked() -> None:
    settings = Settings(ANTHROPIC_API_KEY="sk-secret-anthropic", OPENAI_API_KEY="sk-secret-openai")

    assert "sk-secret" not in repr(settings)
    assert "sk-secret" not in settings.model_dump_json()
    assert settings.ANTHROPIC_API_KEY.get_secret_value() == "sk-secret-anthropic"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("name", "value"),
    [("LLM_PROVIDER", "gemini"), ("LLM_MAX_TOKENS", "10"), ("LLM_TIMEOUT_SECONDS", "0"), ("SQL_AGENT_MAX_SCHEMA_TABLES", "0")],
)
def test_llm_settings_are_validated(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name):
        Settings()


def test_collections_must_differ() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        Settings(QDRANT_TEXT_COLLECTION="shared", QDRANT_VISUAL_COLLECTION="shared")


def test_duckdb_path_must_not_be_a_directory(tmp_path: Path) -> None:
    (tmp_path / "data" / "analytics.duckdb").mkdir(parents=True)

    with pytest.raises(ValidationError, match="points to a directory"):
        Settings()


# --- environment overrides ----------------------------------------------------


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PROJECT_NAME", "RAG Staging")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("API_V1_PREFIX", "api/v2/")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "env-data"))
    monkeypatch.setenv("QDRANT_HOST", "qdrant.internal")
    monkeypatch.setenv("QDRANT_PORT", "7333")
    monkeypatch.setenv("QDRANT_GRPC_PORT", "7334")
    monkeypatch.setenv("QDRANT_USE_EMBEDDED", "false")
    monkeypatch.setenv("TEXT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("IMAGE_EMBEDDING_MODEL", "clip-ViT-L-14")
    monkeypatch.setenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    monkeypatch.setenv("SQL_EXECUTION_TIMEOUT_SECONDS", "1.5")
    monkeypatch.setenv("SQL_ROW_LIMIT", "25")

    settings = Settings()

    assert settings.PROJECT_NAME == "RAG Staging"
    assert settings.DEBUG is True
    assert settings.API_V1_PREFIX == "/api/v2"
    assert settings.DATA_DIR == tmp_path / "env-data"
    assert settings.EXTRACTED_DIR == tmp_path / "env-data" / "extracted"
    assert (tmp_path / "env-data" / "extracted").is_dir()
    assert settings.QDRANT_HOST == "qdrant.internal"
    assert (settings.QDRANT_PORT, settings.QDRANT_GRPC_PORT) == (7333, 7334)
    assert settings.QDRANT_USE_EMBEDDED is False
    assert settings.TEXT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert settings.IMAGE_EMBEDDING_MODEL == "clip-ViT-L-14"
    assert settings.RERANKER_MODEL == "BAAI/bge-reranker-base"
    assert settings.SQL_EXECUTION_TIMEOUT_SECONDS == 1.5
    assert settings.SQL_ROW_LIMIT == 25


def test_environment_variable_names_are_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("qdrant_host", "lowercase-host")

    assert Settings().QDRANT_HOST == "lowercase-host"


def test_dotenv_file_is_loaded(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("PROJECT_NAME=From Dotenv\nSQL_ROW_LIMIT=50\n", encoding="utf-8")

    settings = Settings()

    assert settings.PROJECT_NAME == "From Dotenv"
    assert settings.SQL_ROW_LIMIT == 50


def test_environment_beats_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("PROJECT_NAME=From Dotenv\n", encoding="utf-8")
    monkeypatch.setenv("PROJECT_NAME", "From Env")

    assert Settings().PROJECT_NAME == "From Env"


# --- validation ---------------------------------------------------------------


@pytest.mark.parametrize("rows", ["0", str(SQL_ROW_LIMIT_CEILING + 1), "10000"])
def test_sql_row_limit_cannot_exceed_sandbox(monkeypatch: pytest.MonkeyPatch, rows: str) -> None:
    monkeypatch.setenv("SQL_ROW_LIMIT", rows)

    with pytest.raises(ValidationError, match="SQL_ROW_LIMIT"):
        Settings()


@pytest.mark.parametrize("timeout", ["0", "-1", str(SQL_TIMEOUT_CEILING_SECONDS + 0.01), "30"])
def test_sql_timeout_cannot_exceed_sandbox(monkeypatch: pytest.MonkeyPatch, timeout: str) -> None:
    monkeypatch.setenv("SQL_EXECUTION_TIMEOUT_SECONDS", timeout)

    with pytest.raises(ValidationError, match="SQL_EXECUTION_TIMEOUT_SECONDS"):
        Settings()


@pytest.mark.parametrize("port", ["0", "65536", "not-a-port"])
def test_qdrant_port_is_validated(monkeypatch: pytest.MonkeyPatch, port: str) -> None:
    monkeypatch.setenv("QDRANT_PORT", port)

    with pytest.raises(ValidationError, match="QDRANT_PORT"):
        Settings()


def test_server_qdrant_ports_must_differ() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        Settings(QDRANT_USE_EMBEDDED=False, QDRANT_PORT=6333, QDRANT_GRPC_PORT=6333)


@pytest.mark.parametrize(("raw", "expected"), [("api/v1/", "/api/v1"), ("/v2", "/v2"), (" //x// ", "/x")])
def test_api_prefix_is_normalised(raw: str, expected: str) -> None:
    assert Settings(API_V1_PREFIX=raw).API_V1_PREFIX == expected


def test_api_prefix_must_not_be_empty() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        Settings(API_V1_PREFIX="/")


def test_settings_are_immutable() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.DEBUG = True  # type: ignore[misc]


def test_get_settings_is_cached_and_reloadable(monkeypatch: pytest.MonkeyPatch) -> None:
    first = get_settings()
    assert get_settings() is first

    monkeypatch.setenv("PROJECT_NAME", "Reloaded")
    assert get_settings().PROJECT_NAME == first.PROJECT_NAME

    get_settings.cache_clear()
    assert get_settings().PROJECT_NAME == "Reloaded"
