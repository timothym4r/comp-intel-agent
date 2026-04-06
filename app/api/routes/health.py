"""Health and readiness endpoints."""

from fastapi import APIRouter

from app.api.schemas import HealthResponse
from app.core.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Health check")
def health_check() -> HealthResponse:
    """Return a lightweight health response."""
    settings = get_settings()
    return HealthResponse(status="ok", service=settings.app_name, environment=settings.environment)
