"""System diagnostics service for runtime and dependency verification."""

from datetime import datetime, timezone
import platform
import sklearn
import torch

from backend.config import get_settings
from backend.database import check_database_health
from backend.schemas.health import ComputeRuntime, DatabaseHealth, HealthResponse


def get_system_health() -> HealthResponse:
    """Collect backend status, ML framework readiness, and database reachability."""
    settings = get_settings()
    mps_available = bool(
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    )
    compute_device = "mps" if mps_available else "cpu"
    db_status = check_database_health()

    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp_utc=datetime.now(timezone.utc),
        database=DatabaseHealth(**db_status),
        compute=ComputeRuntime(
            python_version=platform.python_version(),
            platform=platform.system(),
            machine=platform.machine(),
            pytorch_version=torch.__version__,
            mps_available=mps_available,
            compute_device=compute_device,
            sklearn_version=sklearn.__version__,
        ),
    )
