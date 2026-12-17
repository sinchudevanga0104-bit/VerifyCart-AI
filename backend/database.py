"""SQLAlchemy database engine, session management, and connectivity probe."""

from collections.abc import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings


class Base(DeclarativeBase):
    """Base class for ORM models added in upcoming backend modules."""


settings = get_settings()

_connect_args: dict[str, object] = (
    {"connect_timeout": 2}
    if settings.database_url.startswith("postgresql")
    else {"check_same_thread": False}
    if settings.database_url.startswith("sqlite")
    else {}
)

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    connect_args=_connect_args,
    future=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy database session and close it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> bool:
    """Create database tables if the configured database is reachable."""
    import backend.models  # noqa: F401  Ensure all ORM models are registered on Base

    try:
        Base.metadata.create_all(bind=engine)
        return True
    except SQLAlchemyError:
        return False


def check_database_health() -> dict[str, str]:
    """Verify database connectivity without leaking connection credentials."""
    dialect = engine.dialect.name
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {
            "status": "connected",
            "dialect": dialect,
            "detail": "Database connection verified.",
        }
    except SQLAlchemyError:
        return {
            "status": "unavailable",
            "dialect": dialect,
            "detail": (
                "Database is not currently reachable. "
                "Start PostgreSQL via Docker Compose when database persistence is needed."
            ),
        }
