"""Pydantic schemas for verification submissions, history, and private reports."""

from datetime import datetime
from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class MediaItemOut(BaseModel):
    """Metadata for an uploaded product image or unboxing video."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    media_type: str
    original_filename: str
    content_type: str
    file_size: int
    created_at: datetime


class DefectOut(BaseModel):
    """Detected visible defect representation."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    product_image_id: int | None = None
    defect_type: str
    confidence: float | None = None
    bbox_json: dict[str, Any] | None = None
    source_model: str | None = None


class VerificationResponse(BaseModel):
    """Structured verification response persisted in PostgreSQL."""

    verification_id: int
    report_id: int
    report_code: str
    order_id: int | None
    decision: str
    decision_status: str = "model_not_trained"
    decision_confidence: float | None = None
    decision_probabilities: dict[str, float] = {}
    decision_features: dict[str, float] = {}
    predicted_category: str | None = None
    category_confidence: float | None = None
    category_status: str = "model_not_trained"
    similarity_score: float | None = None
    text_similarity_score: float | None = None
    similarity_status: str = "model_not_trained"
    match_probability: float | None = None
    calibrated_threshold: float | None = None
    is_product_match: bool | None = None
    category_match: bool | None = None
    damage_status: str = "model_not_trained"
    max_damage_confidence: float | None = None
    defects: list[DefectOut] = []
    accessory_status: str = "model_not_trained"
    detected_accessories: list[str] = []
    missing_accessories: list[str] = []
    accessory_checklist: list[dict[str, Any]] = []
    video_status: str = "not_submitted"
    video_summary: dict[str, Any] | None = None
    pipeline_status: dict[str, str]
    explanation: str
    uploaded_media: list[MediaItemOut] = []
    created_at: datetime


class ModulePendingResponse(BaseModel):
    """Honest response for standalone verification endpoints awaiting ML modules."""

    status: str
    verification_id: int | None = None
    uploaded_count: int
    uploaded_media: list[MediaItemOut] = []
    results: dict[str, Any] = {}
    message: str


class HistoryItem(BaseModel):
    """Summary entry returned by GET /history."""

    id: int
    report_id: int | None = None
    report_code: str | None = None
    order_id: int | None = None
    product_name: str | None = None
    category: str | None = None
    decision: str
    similarity_score: float | None = None
    media_count: int
    created_at: datetime


class ReportDetailResponse(BaseModel):
    """Private verification report returned by GET /reports/{id}."""

    id: int
    report_code: str
    verification_id: int
    masked_pii: bool
    created_at: datetime
    order_details: dict[str, Any]
    verification_result: dict[str, Any]
    uploaded_media: list[MediaItemOut] = []
    detected_defects: list[DefectOut] = []
    summary_text: str | None = None


class ReportReviewUpdate(BaseModel):
    """Customer-reviewed summary and complaint draft updates for a private report."""

    summary_text: str | None = Field(default=None, max_length=8000)
    complaint_subject: str | None = Field(default=None, max_length=300)
    complaint_body: str | None = Field(default=None, max_length=8000)
