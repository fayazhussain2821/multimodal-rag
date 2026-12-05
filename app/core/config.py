"""Application settings.

Values come from, in order of precedence: explicit constructor arguments,
environment variables (named exactly like the fields, case-insensitive), a
``.env`` file in the working directory, and finally the defaults below.

Relative paths resolve against the process working directory. When only
``DATA_DIR`` is overridden, ``EXTRACTED_DIR`` and ``DUCKDB_PATH`` follow it.
Every stored artefact lives under ``DATA_DIR`` and is referenced by a path
relative to it (see :meth:`Settings.to_data_relative`), so the data directory
can be moved or mounted elsewhere without rewriting indexes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.files import relative_to_root, resolve_under_root

SQL_ROW_LIMIT_CEILING = 100
SQL_TIMEOUT_CEILING_SECONDS = 3.0

_EXTRACTED_SUBDIR = "extracted"
_DUCKDB_FILENAME = "analytics.duckdb"
_QDRANT_SUBDIR = "qdrant_storage"
_UPLOADS_SUBDIR = "uploads"
_BM25_FILENAME = "bm25_index.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    # App metadata
    PROJECT_NAME: str = Field(default="Enterprise Multimodal RAG", min_length=1)
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: list[str] = Field(default_factory=list)
    UPLOAD_MAX_BYTES: int = Field(default=200 * 1024 * 1024, ge=1024)
    # Load the embedding models and create the Qdrant collections during startup instead of
    # on the first request, which otherwise pays the model download and load cost.
    API_WARMUP_MODELS: bool = False

    # Storage paths
    DATA_DIR: Path = Path("data")
    EXTRACTED_DIR: Path = Path("data") / _EXTRACTED_SUBDIR
    DUCKDB_PATH: Path = Path("data") / _DUCKDB_FILENAME

    # Qdrant
    QDRANT_HOST: str = Field(default="localhost", min_length=1)
    QDRANT_PORT: int = Field(default=6333, ge=1, le=65535)
    QDRANT_GRPC_PORT: int = Field(default=6334, ge=1, le=65535)
    QDRANT_USE_EMBEDDED: bool = True
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_TEXT_COLLECTION: str = Field(default="text_collection", pattern=r"^[A-Za-z0-9_-]{1,255}$")
    QDRANT_VISUAL_COLLECTION: str = Field(default="visual_collection", pattern=r"^[A-Za-z0-9_-]{1,255}$")

    # Models
    TEXT_EMBEDDING_MODEL: str = Field(default="BAAI/bge-m3", min_length=1)
    IMAGE_EMBEDDING_MODEL: str = Field(default="clip-ViT-B-32", min_length=1)
    RERANKER_MODEL: str = Field(default="BAAI/bge-reranker-large", min_length=1)
    EMBEDDING_DEVICE: Literal["cpu", "cuda", "mps"] | None = None
    EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=1024)

    # Retrieval
    RETRIEVAL_CANDIDATES: int = Field(default=50, ge=1, le=1000)
    # Which retrievers run for a text query. All three by default; drop one to measure what it adds
    # (an ablation), e.g. RETRIEVAL_SOURCES='["dense"]' for dense-only search. A query image always
    # runs CLIP image-to-image search regardless of this setting.
    RETRIEVAL_SOURCES: set[Literal["dense", "sparse", "visual"]] = Field(
        default_factory=lambda: {"dense", "sparse", "visual"}, min_length=1
    )
    RRF_K: int = Field(default=60, ge=1)
    FUSION_TOP_K: int = Field(default=25, ge=1, le=1000)
    # CLIP text-to-image search always returns the nearest images, even for queries with no visual
    # intent, which would give every image an RRF vote. Hits below this cosine similarity are dropped.
    # 0.28 separates matching from unrelated queries for clip-ViT-B-32 (relevant pairs scored
    # 0.297-0.340, unrelated queries at most 0.272 on synthetic charts and diagrams); recalibrate
    # when changing IMAGE_EMBEDDING_MODEL. None disables the floor.
    VISUAL_TEXT_MIN_SCORE: float | None = Field(default=0.28, ge=-1.0, le=1.0)

    # Reranking (hybrid top FUSION_TOP_K -> cross-encoder -> RERANK_TOP_K)
    RERANKER_ENABLED: bool = True
    RERANK_TOP_K: int = Field(default=5, ge=1, le=100)
    RERANKER_BATCH_SIZE: int = Field(default=16, ge=1, le=512)
    RERANKER_MAX_LENGTH: int = Field(default=512, ge=16, le=8192)
    # Candidates whose final rerank score (0-1) is below this are dropped as false positives.
    # Default None (keep top-k) because bge-reranker-large scores are strongly polarised but not
    # calibrated across content types: measured 0.999 for a relevant paragraph and 0.988 for a matching
    # caption, yet only 0.045 for a Markdown table that literally contains the answer and 0.001 for a
    # relevant schema catalogue entry, against 0.0001 for unrelated text. A threshold near 0.5 would
    # discard correct tables; if enabling one, ~0.001 was the measured separation point. Recalibrate
    # per RERANKER_MODEL before turning this on.
    RERANKER_MIN_SCORE: float | None = Field(default=None, ge=0.0, le=1.0)
    # Image chunks: score = (1 - w) * cross_encoder(query, caption) + w * normalised CLIP similarity.
    RERANKER_VISUAL_WEIGHT: float = Field(default=0.5, ge=0.0, le=1.0)
    # Raw CLIP cosine similarities are mapped linearly from [low, high] onto [0, 1] (clamped) before
    # blending. Measured for clip-ViT-B-32 on synthetic charts and diagrams: text-to-image scores
    # 0.18-0.27 when unrelated and 0.30-0.34 when matching (the low end matches VISUAL_TEXT_MIN_SCORE,
    # which already filters below it); image-to-image scores 0.60-0.80 for unrelated images, 0.88 for a
    # different chart type and 0.96-1.00 for the same chart restyled or resized.
    VISUAL_TEXT_SCORE_RANGE: tuple[float, float] = (0.28, 0.36)
    VISUAL_IMAGE_SCORE_RANGE: tuple[float, float] = (0.75, 0.95)

    # LLM providers (routing, text-to-SQL, answer generation)
    LLM_PROVIDER: Literal["auto", "anthropic", "openai", "none"] = "auto"
    ANTHROPIC_API_KEY: SecretStr | None = None
    OPENAI_API_KEY: SecretStr | None = None
    # Anthropic defaults to claude-opus-5; OpenAI has no safe default, so set this explicitly for it.
    LLM_MODEL: str | None = None
    # Point the OpenAI-compatible client somewhere else — e.g. http://localhost:11434/v1 for a
    # local Ollama model, which needs no account and costs nothing.
    OPENAI_BASE_URL: str | None = None
    LLM_MAX_TOKENS: int = Field(default=16_000, ge=256, le=128_000)
    LLM_STRUCTURED_MAX_TOKENS: int = Field(default=2_000, ge=256, le=32_000)
    LLM_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0, le=900)
    LLM_THINKING: bool = True
    SQL_AGENT_MAX_SCHEMA_TABLES: int = Field(default=12, ge=1, le=200)

    # Prompt context assembly
    CONTEXT_TOKEN_BUDGET: int = Field(default=8000, ge=256, le=1_000_000)
    CONTEXT_MAX_IMAGES: int = Field(default=4, ge=0, le=20)
    CONTEXT_MAX_IMAGE_BYTES: int = Field(default=5 * 1024 * 1024, ge=1024)
    CONTEXT_IMAGE_MAX_SIDE: int = Field(default=1568, ge=64, le=8192)

    # Ingestion
    PDF_DO_OCR: bool = True
    PDF_IMAGES_SCALE: float = Field(default=2.0, gt=0, le=8)
    CHUNK_MAX_CHARS: int = Field(default=1500, ge=200, le=20_000)

    # Text-to-SQL sandbox: may be tightened, never raised above the ceilings.
    SQL_EXECUTION_TIMEOUT_SECONDS: float = Field(default=3.0, gt=0, le=SQL_TIMEOUT_CEILING_SECONDS)
    SQL_ROW_LIMIT: int = Field(default=100, ge=1, le=SQL_ROW_LIMIT_CEILING)
    SQL_MEMORY_LIMIT: str = Field(default="1GB", pattern=r"^\d+(\.\d+)?\s*(KB|MB|GB|TB|KiB|MiB|GiB|TiB)$")
    SQL_THREADS: int = Field(default=2, ge=1, le=64)

    @field_validator(
        "VISUAL_TEXT_MIN_SCORE",
        "RERANKER_MIN_SCORE",
        "EMBEDDING_DEVICE",
        "QDRANT_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "LLM_MODEL",
        "OPENAI_BASE_URL",
        mode="before",
    )
    @classmethod
    def _blank_means_unset(cls, value: object) -> object:
        # `KEY=` in a .env file means "no value", not an empty string.
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("VISUAL_TEXT_SCORE_RANGE", "VISUAL_IMAGE_SCORE_RANGE")
    @classmethod
    def _valid_score_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if not -1.0 <= low < high <= 1.0:
            raise ValueError("score range must satisfy -1 <= low < high <= 1")
        return value

    @field_validator("API_V1_PREFIX")
    @classmethod
    def _normalise_prefix(cls, value: str) -> str:
        stripped = value.strip().strip("/")
        if not stripped:
            raise ValueError("API_V1_PREFIX must not be empty")
        return f"/{stripped}"

    @model_validator(mode="after")
    def _derive_paths_and_create_directories(self) -> Self:
        # Frozen model: derived defaults are written once, here, during validation.
        if "DATA_DIR" in self.model_fields_set:
            if "EXTRACTED_DIR" not in self.model_fields_set:
                object.__setattr__(self, "EXTRACTED_DIR", self.DATA_DIR / _EXTRACTED_SUBDIR)
            if "DUCKDB_PATH" not in self.model_fields_set:
                object.__setattr__(self, "DUCKDB_PATH", self.DATA_DIR / _DUCKDB_FILENAME)

        if self.DUCKDB_PATH.exists() and self.DUCKDB_PATH.is_dir():
            raise ValueError(f"DUCKDB_PATH points to a directory: {self.DUCKDB_PATH}")
        if not self.QDRANT_USE_EMBEDDED and self.QDRANT_PORT == self.QDRANT_GRPC_PORT:
            raise ValueError("QDRANT_PORT and QDRANT_GRPC_PORT must differ")
        if self.QDRANT_TEXT_COLLECTION == self.QDRANT_VISUAL_COLLECTION:
            raise ValueError("QDRANT_TEXT_COLLECTION and QDRANT_VISUAL_COLLECTION must differ")
        data_root = self.DATA_DIR.resolve()
        for name, path in (("EXTRACTED_DIR", self.EXTRACTED_DIR), ("DUCKDB_PATH", self.DUCKDB_PATH)):
            if not path.resolve().is_relative_to(data_root):
                raise ValueError(f"{name} must be inside DATA_DIR so it can be stored as a relative path: {path}")

        for directory in (self.DATA_DIR, self.EXTRACTED_DIR, self.DUCKDB_PATH.parent):
            directory.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def QDRANT_STORAGE_PATH(self) -> Path:
        """On-disk location of the embedded Qdrant store when ``QDRANT_USE_EMBEDDED`` is set."""
        return self.DATA_DIR / _QDRANT_SUBDIR

    @property
    def UPLOADS_DIR(self) -> Path:
        """Where uploaded files are stored; inside DATA_DIR so their paths stay data-relative."""
        return self.DATA_DIR / _UPLOADS_SUBDIR

    @property
    def BM25_INDEX_PATH(self) -> Path:
        return self.DATA_DIR / _BM25_FILENAME

    def to_data_relative(self, path: Path) -> str:
        """POSIX path of ``path`` relative to ``DATA_DIR``; raises ``ValueError`` outside it."""
        return relative_to_root(path, self.DATA_DIR)

    def resolve_data_path(self, relative: str) -> Path:
        """Absolute path for a stored relative path, refusing anything that escapes ``DATA_DIR``."""
        return resolve_under_root(self.DATA_DIR, relative)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton; call ``get_settings.cache_clear()`` to reload."""
    return Settings()
