"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEV_JWT_FALLBACK = "dev-only-insecure-secret-change-before-production"


class Settings(BaseSettings):
    """Runtime settings for the VerifyCart AI FastAPI backend."""

    app_name: str = "VerifyCart AI"
    app_env: str = "development"
    app_version: str = "0.1.0"
    debug: bool = True
    api_prefix: str = "/api"

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    database_url: str = (
        "postgresql+psycopg://verifycart:change_me_in_local_env@localhost:5432/verifycart_db"
    )

    jwt_secret_key: str = _DEV_JWT_FALLBACK
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 120

    upload_dir: str = "uploads"
    max_image_size_bytes: int = 10 * 1024 * 1024
    max_video_size_bytes: int = 100 * 1024 * 1024
    max_images_per_verification: int = 8

    product_classifier_checkpoint: str = "models/product_classifier.pt"
    clip_matcher_checkpoint: str = "models/clip_pair_matcher.joblib"
    damage_yolo_checkpoint: str = "models/damage_yolo.pt"
    damage_cnn_checkpoint: str = "models/damage_cnn_baseline.pt"
    accessory_yolo_checkpoint: str = "models/accessory_yolo.pt"
    decision_engine_checkpoint: str = "models/decision_engine_xgb.joblib"

    video_sample_interval_sec: float = 1.0
    video_max_frames: int = 30
    video_min_blur_variance: float = 25.0

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    @model_validator(mode="after")
    def validate_and_normalize(self) -> "Settings":
        """Normalize managed Postgres URLs/CORS and enforce safe production secrets."""
        if self.database_url.startswith("postgres://"):
            self.database_url = self.database_url.replace(
                "postgres://", "postgresql+psycopg://", 1
            )
        elif self.database_url.startswith("postgresql://"):
            self.database_url = self.database_url.replace(
                "postgresql://", "postgresql+psycopg://", 1
            )

        self.cors_origins = [origin.rstrip("/") for origin in self.cors_origins]

        if (
            self.app_env.lower() == "production"
            and (
                self.jwt_secret_key == _DEV_JWT_FALLBACK
                or "change_me" in self.jwt_secret_key
                or len(self.jwt_secret_key) < 32
            )
        ):
            raise ValueError(
                "JWT_SECRET_KEY must be set to a strong >=32-char secret in production."
            )
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
