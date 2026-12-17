"""Health-check endpoints for backend, frontend, and container probes."""

from fastapi import APIRouter

from backend.schemas.health import HealthResponse
from backend.services.system_service import get_system_health

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check backend service and ML runtime health",
)
def health_check() -> HealthResponse:
    """Return service status, ML runtime diagnostics, and database probe."""
    return get_system_health()
