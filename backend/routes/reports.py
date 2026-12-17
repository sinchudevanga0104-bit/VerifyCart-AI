"""Private verification history and report retrieval routes."""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.config import get_settings
from backend.database import get_db
from backend.models import Report, User, VerificationResult
from backend.schemas.verification import (
    DefectOut,
    HistoryItem,
    MediaItemOut,
    ReportDetailResponse,
    ReportReviewUpdate,
)
from backend.services.auth_service import get_current_user
from backend.services.pdf_report_service import (
    generate_verification_pdf,
    mask_report_pii,
)

router = APIRouter(tags=["Reports & History"])


@router.get(
    "/history",
    response_model=list[HistoryItem],
    summary="Fetch authenticated user's verification history",
)
def get_verification_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[HistoryItem]:
    """Return all verification runs owned by the authenticated user."""
    stmt = (
        select(VerificationResult)
        .where(VerificationResult.user_id == current_user.id)
        .options(
            selectinload(VerificationResult.order),
            selectinload(VerificationResult.report),
            selectinload(VerificationResult.media_items),
        )
        .order_by(VerificationResult.created_at.desc())
    )
    rows = list(db.scalars(stmt).all())

    return [
        HistoryItem(
            id=row.id,
            report_id=row.report.id if row.report else None,
            report_code=row.report.report_code if row.report else None,
            order_id=row.order_id,
            product_name=row.order.product_name if row.order else None,
            category=row.order.category if row.order else None,
            decision=row.decision,
            similarity_score=row.similarity_score,
            media_count=len(row.media_items),
            created_at=row.created_at,
        )
        for row in rows
    ]


def _get_owned_report(
    db: Session,
    report_id: int,
    current_user_id: int,
) -> Report:
    """Load a report with verification relations and enforce private ownership."""
    stmt = (
        select(Report)
        .where(Report.id == report_id)
        .options(
            selectinload(Report.verification).selectinload(VerificationResult.order),
            selectinload(Report.verification).selectinload(
                VerificationResult.media_items
            ),
            selectinload(Report.verification).selectinload(VerificationResult.defects),
        )
    )
    report = db.scalar(stmt)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report #{report_id} was not found.",
        )
    if report.user_id != current_user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: this report belongs to another account.",
        )
    return report


def _build_report_response(report: Report) -> ReportDetailResponse:
    """Serialize a loaded Report ORM instance into ReportDetailResponse."""
    verification = report.verification
    order = verification.order if verification else None

    order_details = (
        {
            "orderId": order.order_reference,
            "category": order.category,
            "productName": order.product_name,
            "brand": order.brand,
            "colour": order.colour,
            "quantity": order.quantity,
            "price": order.price,
            "expectedAccessories": order.expected_accessories,
        }
        if order
        else report.report_payload.get("order_details", {})
    )

    recognition_data = report.report_payload.get("product_recognition", {})
    matching_data = report.report_payload.get("product_matching", {})
    damage_data = report.report_payload.get("damage_detection", {})
    accessory_data = report.report_payload.get("accessory_detection", {})
    video_data = report.report_payload.get("video_analysis") or (
        verification.video_summary if verification else None
    )
    decision_data = report.report_payload.get("decision_engine", {})
    complaint_data = report.report_payload.get("complaint_draft")
    verification_data = (
        {
            "id": verification.id,
            "decision": verification.decision,
            "decision_status": decision_data.get("status"),
            "decision_confidence": decision_data.get("confidence"),
            "decision_probabilities": decision_data.get("probabilities", {}),
            "decision_features": decision_data.get("features", {}),
            "complaint_draft": complaint_data,
            "predicted_category": recognition_data.get("predicted_category"),
            "category_confidence": recognition_data.get("confidence"),
            "category_match": verification.category_match,
            "similarity_score": verification.similarity_score,
            "text_similarity_score": matching_data.get("text_similarity_score"),
            "similarity_status": matching_data.get("status"),
            "match_probability": matching_data.get("match_probability"),
            "calibrated_threshold": matching_data.get("calibrated_threshold"),
            "is_product_match": matching_data.get("is_match"),
            "damage_status": damage_data.get("status"),
            "max_damage_confidence": damage_data.get("max_damage_confidence"),
            "accessory_status": accessory_data.get("status"),
            "detected_accessories": accessory_data.get("detected_accessories", []),
            "missing_accessories": accessory_data.get("missing_accessories", []),
            "accessory_checklist": accessory_data.get("checklist", []),
            "video_status": (video_data or {}).get("status", "not_submitted"),
            "video_summary": video_data,
            "pipeline_status": verification.pipeline_status,
            "explanation": verification.explanation,
        }
        if verification
        else {}
    )

    return ReportDetailResponse(
        id=report.id,
        report_code=report.report_code,
        verification_id=report.verification_id,
        masked_pii=report.masked_pii,
        created_at=report.created_at,
        order_details=order_details,
        verification_result=verification_data,
        uploaded_media=[
            MediaItemOut.model_validate(item)
            for item in (verification.media_items if verification else [])
        ],
        detected_defects=[
            DefectOut.model_validate(defect)
            for defect in (verification.defects if verification else [])
        ],
        summary_text=report.summary_text,
    )


@router.get(
    "/reports/{report_id}",
    response_model=ReportDetailResponse,
    summary="Retrieve a private verification report by ID",
)
def get_private_report(
    report_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ReportDetailResponse:
    """Return a single report only if it belongs to the authenticated user."""
    report = _get_owned_report(db, report_id, current_user.id)
    return _build_report_response(report)


@router.get(
    "/reports/{report_id}/pdf",
    summary="Download a PII-masked PDF evidence report by ID",
)
async def download_report_pdf(
    report_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Render and return the downloadable PDF evidence report for the owner."""
    report = _get_owned_report(db, report_id, current_user.id)
    upload_dir = Path(get_settings().upload_dir).resolve()
    pdf_bytes = await run_in_threadpool(
        generate_verification_pdf,
        report,
        upload_dir=upload_dir,
    )
    safe_code = "".join(
        ch if ch.isalnum() or ch in "-_" else "_" for ch in report.report_code
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_code}_evidence_report.pdf"'
        },
    )


@router.patch(
    "/reports/{report_id}/review",
    response_model=ReportDetailResponse,
    summary="Update customer-reviewed summary and complaint draft on a report",
)
def update_report_review(
    report_id: int,
    payload: ReportReviewUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ReportDetailResponse:
    """Save customer-reviewed summary text and complaint draft edits onto a private report."""
    report = _get_owned_report(db, report_id, current_user.id)

    if payload.summary_text is not None:
        cleaned_summary = payload.summary_text.strip()
        report.summary_text = (
            mask_report_pii(cleaned_summary) if report.masked_pii else cleaned_summary
        )

    if payload.complaint_subject is not None or payload.complaint_body is not None:
        updated_payload = dict(report.report_payload or {})
        existing_draft = dict(updated_payload.get("complaint_draft") or {})
        if payload.complaint_subject is not None:
            cleaned_subject = payload.complaint_subject.strip()
            existing_draft["subject"] = (
                mask_report_pii(cleaned_subject)
                if report.masked_pii
                else cleaned_subject
            )
        if payload.complaint_body is not None:
            cleaned_body = payload.complaint_body.strip()
            existing_draft["body"] = (
                mask_report_pii(cleaned_body) if report.masked_pii else cleaned_body
            )
        existing_draft.setdefault("status", "customer_reviewed")
        existing_draft["customer_reviewed"] = True
        updated_payload["complaint_draft"] = existing_draft
        report.report_payload = updated_payload

    db.commit()
    refreshed = _get_owned_report(db, report_id, current_user.id)
    return _build_report_response(refreshed)
