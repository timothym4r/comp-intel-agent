"""FastAPI application and router wiring."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes.health import router as health_router
from app.api.routes.pipeline import router as pipeline_router
from app.api.routes.qa import router as qa_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.container import build_service_container

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
    )
    app.state.services = build_service_container(settings)
    _register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(pipeline_router)
    app.include_router(qa_router)
    return app


def _register_exception_handlers(app: FastAPI) -> None:
    """Register JSON exception handlers."""

    @app.exception_handler(FileNotFoundError)
    async def handle_file_not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
        logger.warning("Returning file-not-found error response", extra={"error": str(exc)})
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def handle_value_error(_: Request, exc: ValueError) -> JSONResponse:
        logger.warning("Returning bad-request error response", extra={"error": str(exc)})
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        logger.warning("Returning request validation error response", extra={"errors": exc.errors()})
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
        logger.warning("Returning HTTP exception response", extra={"status_code": exc.status_code, "detail": exc.detail})
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Returning unexpected server error response", extra={"error": str(exc)})
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})
