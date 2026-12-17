"""Database entities covering Users, Orders, Media, Verifications, Defects, and Reports."""

from datetime import datetime, timezone
from typing import Any
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Registered application user."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    orders: Mapped[list["Order"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    verifications: Mapped[list["VerificationResult"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    reports: Mapped[list["Report"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Order(Base):
    """Uploaded invoice/order metadata and expected box contents."""

    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    order_reference: Mapped[str | None] = mapped_column(String(100), nullable=True)
    category: Mapped[str] = mapped_column(String(80), default="Other", nullable=False)
    product_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    brand: Mapped[str | None] = mapped_column(String(120), nullable=True)
    colour: Mapped[str | None] = mapped_column(String(80), nullable=True)
    quantity: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    price: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expected_accessories: Mapped[list[str]] = mapped_column(
        JSON, default=list, nullable=False
    )
    invoice_file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    invoice_file_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ocr_status: Mapped[str] = mapped_column(
        String(40), default="pending_module_5", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="orders")
    media_items: Mapped[list["ProductImage"]] = relationship(
        back_populates="order", cascade="all, delete-orphan"
    )
    verifications: Mapped[list["VerificationResult"]] = relationship(
        back_populates="order", cascade="all, delete-orphan"
    )


class ProductImage(Base):
    """Uploaded received product photos and unboxing videos."""

    __tablename__ = "product_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    order_id: Mapped[int | None] = mapped_column(
        ForeignKey("orders.id", ondelete="CASCADE"), index=True, nullable=True
    )
    verification_id: Mapped[int | None] = mapped_column(
        ForeignKey("verification_results.id", ondelete="CASCADE"),
        index=True,
        nullable=True,
    )
    media_type: Mapped[str] = mapped_column(String(20), default="image", nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    order: Mapped["Order | None"] = relationship(back_populates="media_items")
    verification: Mapped["VerificationResult | None"] = relationship(
        back_populates="media_items"
    )
    defects: Mapped[list["DetectedDefect"]] = relationship(
        back_populates="product_image"
    )


class VerificationResult(Base):
    """Combined verification run record linking order, media, defects, and report."""

    __tablename__ = "verification_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    order_id: Mapped[int | None] = mapped_column(
        ForeignKey("orders.id", ondelete="CASCADE"), index=True, nullable=True
    )
    decision: Mapped[str] = mapped_column(
        String(64), default="pending_inference", nullable=False
    )
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    category_match: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    accessories_status: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    video_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    pipeline_status: Mapped[dict[str, str]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="verifications")
    order: Mapped["Order | None"] = relationship(back_populates="verifications")
    media_items: Mapped[list["ProductImage"]] = relationship(
        back_populates="verification", cascade="all, delete-orphan"
    )
    defects: Mapped[list["DetectedDefect"]] = relationship(
        back_populates="verification", cascade="all, delete-orphan"
    )
    report: Mapped["Report | None"] = relationship(
        back_populates="verification", uselist=False, cascade="all, delete-orphan"
    )


class DetectedDefect(Base):
    """Visible defect region localized on an uploaded product image."""

    __tablename__ = "detected_defects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    verification_id: Mapped[int] = mapped_column(
        ForeignKey("verification_results.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    product_image_id: Mapped[int | None] = mapped_column(
        ForeignKey("product_images.id", ondelete="SET NULL"), nullable=True
    )
    defect_type: Mapped[str] = mapped_column(String(80), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    source_model: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    verification: Mapped["VerificationResult"] = relationship(back_populates="defects")
    product_image: Mapped["ProductImage | None"] = relationship(
        back_populates="defects"
    )


class Report(Base):
    """Private verification evidence report owned by a specific user."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    verification_id: Mapped[int] = mapped_column(
        ForeignKey("verification_results.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    report_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    summary_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    masked_pii: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    report_payload: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    verification: Mapped["VerificationResult"] = relationship(back_populates="report")
    user: Mapped["User"] = relationship(back_populates="reports")
