"""Pydantic response schemas for health and runtime diagnostics."""

from datetime import datetime
from typing import Literal
from pydantic import BaseModel


class DatabaseHealth(BaseModel):
    """Database connectivity status without sensitive credentials."""

    status: Literal["connected", "unavailable"]
    dialect: str
    detail: str


class ComputeRuntime(BaseModel):
    """Local Python and ML framework diagnostics."""

    python_version: str
    platform: str
    machine: str
    pytorch_version: str
    mps_available: bool
    compute_device: Literal["mps", "cpu"]
    sklearn_version: str


class HealthResponse(BaseModel):
    """Standardized response payload for health-check endpoints."""

    status: Literal["ok"]
    service: str
    version: str
    environment: str
    timestamp_utc: datetime
    database: DatabaseHealth
    compute: ComputeRuntime
