"""FastAPI application entrypoint for VerifyCart AI."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

from backend.config import get_settings
from backend.database import init_db
from backend.routes.ai import router as ai_router
from backend.routes.auth import router as auth_router
from backend.routes.health import router as health_router
from backend.routes.orders import router as orders_router
from backend.routes.reports import router as reports_router
from backend.routes.verify import router as verify_router

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database tables safely on startup when PostgreSQL is reachable."""
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
    description=(
        "Backend API for VerifyCart AI — an end-to-end e-commerce delivery "
        "verification platform powered by PaddleOCR, CLIP, Siamese, CNN, YOLO, "
        "XGBoost, Gemini, and ReportLab."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ROUTERS = [
    health_router,
    auth_router,
    orders_router,
    verify_router,
    reports_router,
    ai_router,
]

# Mount API routes under /api (documented in OpenAPI) and root aliases.
for _router in _ROUTERS:
    app.include_router(_router, prefix=settings.api_prefix)
    app.include_router(_router, include_in_schema=False)


@app.exception_handler(OperationalError)
async def handle_database_unavailable(
    _request: Request, _exc: OperationalError
) -> JSONResponse:
    """Return an explicit 503 JSON error instead of HTTP 500 when PostgreSQL is offline."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "detail": (
                "Database unavailable: PostgreSQL is not running or unreachable. "
                "Start PostgreSQL (e.g. brew services start postgresql@16 or "
                "docker compose up -d postgres) and try again."
            )
        },
    )


@app.get("/", tags=["Root"])
def read_root() -> dict[str, str]:
    """Provide top-level API metadata and discovery links."""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": f"{settings.api_prefix}/health",
    }
