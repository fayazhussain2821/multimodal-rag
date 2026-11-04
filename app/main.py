"""FastAPI application: lifespan-managed singletons, CORS, error handling, API v1.

Run with ``uvicorn app.main:app --reload``.

Embedded Qdrant permits one client per storage directory and the models are
expensive to load, so :func:`~app.api.dependencies.build_components` runs once in
the lifespan and every request reuses the result. Tests inject their own
components through :func:`create_app`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent.llm import LLMError, LLMUnavailableError
from app.api.dependencies import AppComponents, build_components
from app.api.routes import router as v1_router
from app.api.schemas import ErrorBody, ErrorResponse
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.ingestion.models import IngestionError, UnsupportedFileTypeError
from app.retrieval.models import RetrievalError
from app.sql_engine.executor import SQLExecutionError, SQLTimeoutError
from app.sql_engine.validator import UnsafeSQLError

logger = get_logger(__name__)

API_DESCRIPTION = "Enterprise multimodal RAG over PDFs, images, CSV/Parquet tables and SQL databases."


def create_app(settings: Settings | None = None, *, components: AppComponents | None = None) -> FastAPI:
    """Build the application. Passing ``components`` skips construction (used by tests)."""
    settings = settings or (components.settings if components else get_settings())
    configure_logging("DEBUG" if settings.DEBUG else "INFO")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = components is None
        app.state.components = components or build_components(settings)
        if settings.API_WARMUP_MODELS:
            await app.state.components.vector_store.initialize()
        logger.info(
            "api started",
            extra={
                "prefix": settings.API_V1_PREFIX,
                "owns_components": owned,
                "warmed_up": settings.API_WARMUP_MODELS,
            },
        )
        try:
            yield
        finally:
            if owned:
                await app.state.components.aclose()
            app.state.components = None
            logger.info("api stopped")

    app = FastAPI(
        title=settings.PROJECT_NAME,
        description=API_DESCRIPTION,
        version="0.1.0",
        debug=settings.DEBUG,
        lifespan=lifespan,
    )
    if settings.CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.CORS_ORIGINS,
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    app.include_router(v1_router, prefix=settings.API_V1_PREFIX, tags=["v1"])
    _register_exception_handlers(app)
    return app


def _error(status_code: int, error_type: str, message: str, detail: Any | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(type=error_type, message=message, detail=detail))
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "validation_error",
            "the request body or form is invalid",
            detail=_serialisable_errors(exc),
        )

    @app.exception_handler(UnsafeSQLError)
    async def unsafe_sql(request: Request, exc: UnsafeSQLError) -> JSONResponse:
        logger.warning("unsafe sql rejected", extra={"path": request.url.path, "error": str(exc)})
        return _error(status.HTTP_400_BAD_REQUEST, "unsafe_sql", str(exc))

    @app.exception_handler(SQLTimeoutError)
    async def sql_timeout(request: Request, exc: SQLTimeoutError) -> JSONResponse:
        return _error(status.HTTP_504_GATEWAY_TIMEOUT, "sql_timeout", str(exc))

    @app.exception_handler(SQLExecutionError)
    async def sql_failed(request: Request, exc: SQLExecutionError) -> JSONResponse:
        return _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "sql_execution_error", str(exc))

    @app.exception_handler(UnsupportedFileTypeError)
    async def unsupported_file(request: Request, exc: UnsupportedFileTypeError) -> JSONResponse:
        return _error(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "unsupported_file_type", str(exc))

    @app.exception_handler(IngestionError)
    async def ingestion_failed(request: Request, exc: IngestionError) -> JSONResponse:
        return _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "ingestion_error", str(exc))

    @app.exception_handler(RetrievalError)
    async def retrieval_failed(request: Request, exc: RetrievalError) -> JSONResponse:
        logger.error("retrieval failed", extra={"path": request.url.path, "error": str(exc)})
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "retrieval_unavailable", str(exc))

    @app.exception_handler(LLMUnavailableError)
    async def llm_unavailable(request: Request, exc: LLMUnavailableError) -> JSONResponse:
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "llm_unavailable", str(exc))

    @app.exception_handler(LLMError)
    async def llm_failed(request: Request, exc: LLMError) -> JSONResponse:
        logger.error("llm call failed", extra={"path": request.url.path, "error": str(exc)})
        return _error(status.HTTP_502_BAD_GATEWAY, "llm_error", str(exc))

    @app.exception_handler(ValueError)
    async def invalid_value(request: Request, exc: ValueError) -> JSONResponse:
        # Tenant validation and empty-query guards raise ValueError from the domain layer.
        logger.warning("invalid request", extra={"path": request.url.path, "error": str(exc)})
        return _error(status.HTTP_400_BAD_REQUEST, "invalid_request", str(exc))


def _serialisable_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    return [
        {"loc": [str(part) for part in error.get("loc", ())], "msg": error.get("msg", ""), "type": error.get("type", "")}
        for error in exc.errors()
    ]


_app: FastAPI | None = None


def __getattr__(name: str) -> FastAPI:
    """Build ``app`` on first access so ``uvicorn app.main:app`` works without
    importing the module having side effects (constructing Settings creates the
    data directories, which importers such as the test suite should not trigger)."""
    if name != "app":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global _app
    if _app is None:
        _app = create_app()
    return _app
