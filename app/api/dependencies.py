"""FastAPI dependency helpers."""

from __future__ import annotations

from fastapi import Request

from app.services.container import ServiceContainer


def get_service_container(request: Request) -> ServiceContainer:
    """Return the shared service container from app state."""
    return request.app.state.services  # type: ignore[no-any-return]
