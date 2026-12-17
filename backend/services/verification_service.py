"""Shared verification persistence and ownership validation helpers."""

from uuid import uuid4
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.models import Order, ProductImage, Report, VerificationResult
from backend.schemas.orders import OrderDetailsInput
from backend.services.storage_service import (
    IMAGE_ALLOWED_TYPES,
    VIDEO_ALLOWED_TYPES,
    save_validated_upload,
)


def get_owned_order(db: Session, order_id: int, user_id: int) -> Order:
    """Fetch an order by ID and enforce owner-only access."""
    order = db.get(Order, order_id)
    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order #{order_id} was not found.",
        )
    if order.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: this order belongs to another user.",
        )
    return order


def get_owned_verification(
    db: Session, verification_id: int, user_id: int
) -> VerificationResult:
    """Fetch a verification record by ID and enforce owner-only access."""
    verification = db.get(VerificationResult, verification_id)
    if verification is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Verification #{verification_id} was not found.",
        )
    if verification.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: this verification belongs to another user.",
        )
    return verification


async def persist_media_uploads(
    db: Session,
    *,
    user_id: int,
    images: list[UploadFile],
    video: UploadFile | None = None,
    order_id: int | None = None,
    verification_id: int | None = None,
) -> list[ProductImage]:
    """Validate and persist uploaded images and optional video in the database."""
    settings = get_settings()
    if len(images) > settings.max_images_per_verification:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Too many images uploaded ({len(images)}). "
                f"Maximum allowed is {settings.max_images_per_verification}."
            ),
        )

    records: list[ProductImage] = []
    for image in images:
        saved = await save_validated_upload(
            image,
            user_id=user_id,
            bucket="images",
            allowed_types=IMAGE_ALLOWED_TYPES,
            max_size_bytes=settings.max_image_size_bytes,
        )
        item = ProductImage(
            user_id=user_id,
            order_id=order_id,
            verification_id=verification_id,
            media_type="image",
            file_path=saved.relative_path,
            original_filename=saved.original_filename,
            content_type=saved.content_type,
            file_size=saved.file_size,
        )
        db.add(item)
        records.append(item)

    if video is not None and video.filename:
        saved_video = await save_validated_upload(
            video,
            user_id=user_id,
            bucket="videos",
            allowed_types=VIDEO_ALLOWED_TYPES,
            max_size_bytes=settings.max_video_size_bytes,
        )
        video_item = ProductImage(
            user_id=user_id,
            order_id=order_id,
            verification_id=verification_id,
            media_type="video",
            file_path=saved_video.relative_path,
            original_filename=saved_video.original_filename,
            content_type=saved_video.content_type,
            file_size=saved_video.file_size,
        )
        db.add(video_item)
        records.append(video_item)

    db.flush()
    return records


def create_or_update_order(
    db: Session,
    *,
    user_id: int,
    order_id: int | None,
    details: OrderDetailsInput,
) -> Order:
    """Resolve an owned order or create a new order record from user details."""
    if order_id is not None:
        order = get_owned_order(db, order_id, user_id)
        order.order_reference = details.order_id or order.order_reference
        order.category = details.category or order.category
        order.product_name = details.product_name or order.product_name
        order.brand = details.brand or order.brand
        order.colour = details.colour or order.colour
        order.quantity = details.quantity
        order.price = details.price or order.price
        if details.expected_accessories:
            order.expected_accessories = details.expected_accessories
        db.flush()
        return order

    order = Order(
        user_id=user_id,
        order_reference=details.order_id,
        category=details.category,
        product_name=details.product_name,
        brand=details.brand,
        colour=details.colour,
        quantity=details.quantity,
        price=details.price,
        expected_accessories=details.expected_accessories,
    )
    db.add(order)
    db.flush()
    return order


def create_verification_and_report(
    db: Session,
    *,
    user_id: int,
    order: Order,
    has_video: bool,
) -> tuple[VerificationResult, Report]:
    """Create a pending VerificationResult and its private Report record."""
    pipeline_status = {
        "ocr": order.ocr_status,
        "product_recognition": "model_not_trained",
        "product_matching": "model_not_trained",
        "damage_detection": "model_not_trained",
        "accessory_detection": "model_not_trained",
        "video_analysis": "pending_module_10" if has_video else "not_submitted",
        "decision_engine": "model_not_trained",
        "explanation": "pending_module_12",
    }
    explanation = (
        "Uploaded order details and delivery media passed backend validation and "
        "were stored securely. Remaining ML verification models are not yet trained "
        "or connected, so no final decision was generated."
    )

    verification = VerificationResult(
        user_id=user_id,
        order_id=order.id,
        decision="pending_inference",
        similarity_score=None,
        category_match=None,
        accessories_status=None,
        video_summary=None,
        pipeline_status=pipeline_status,
        explanation=explanation,
    )
    db.add(verification)
    db.flush()

    report_code = f"VC-{uuid4().hex[:8].upper()}"
    report_payload = {
        "order_details": {
            "orderId": order.order_reference,
            "category": order.category,
            "productName": order.product_name,
            "brand": order.brand,
            "colour": order.colour,
            "quantity": order.quantity,
            "price": order.price,
            "expectedAccessories": order.expected_accessories,
        },
        "pipeline_status": pipeline_status,
    }
    report = Report(
        verification_id=verification.id,
        user_id=user_id,
        report_code=report_code,
        summary_text=explanation,
        masked_pii=True,
        report_payload=report_payload,
    )
    db.add(report)
    db.flush()
    return verification, report
