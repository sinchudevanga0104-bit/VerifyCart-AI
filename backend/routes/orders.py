"""Order upload, PaddleOCR extraction, and manual order correction routes."""

from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import Order, User
from backend.schemas.orders import (
    ExtractedOrderData,
    OrderDetailsInput,
    OrderExtractResponse,
)
from backend.services.auth_service import get_current_user
from backend.services.storage_service import (
    ORDER_ALLOWED_TYPES,
    save_validated_upload,
)
from backend.services.verification_service import get_owned_order
from ml.ocr.ocr_engine import extract_order_from_file

router = APIRouter(prefix="/orders", tags=["Orders"])


@router.post(
    "/extract",
    response_model=OrderExtractResponse,
    summary="Upload invoice or order screenshot and extract details via PaddleOCR",
)
async def extract_order_details(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrderExtractResponse:
    """Validate, store, and run PaddleOCR over an uploaded invoice or screenshot."""
    settings = get_settings()
    saved = await save_validated_upload(
        file,
        user_id=current_user.id,
        bucket="orders",
        allowed_types=ORDER_ALLOWED_TYPES,
        max_size_bytes=settings.max_image_size_bytes,
    )

    saved_path = Path(settings.upload_dir).resolve() / saved.relative_path
    try:
        ocr_output = await run_in_threadpool(extract_order_from_file, saved_path)
    except ValueError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if not ocr_output.raw.lines:
        order = Order(
            user_id=current_user.id,
            invoice_file_path=saved.relative_path,
            invoice_file_size=saved.file_size,
            ocr_status="no_text_detected",
        )
        db.add(order)
        db.commit()
        db.refresh(order)
        return OrderExtractResponse(
            order_id=order.id,
            filename=saved.original_filename,
            file_size=saved.file_size,
            ocr_status="no_text_detected",
            ocr_confidence=0.0,
            extracted=None,
            message=(
                "Invoice saved, but PaddleOCR detected no readable text. "
                "Please enter the order details manually."
            ),
        )

    parsed = ocr_output.parsed
    order = Order(
        user_id=current_user.id,
        order_reference=parsed.order_id,
        category=parsed.category,
        product_name=parsed.product,
        brand=parsed.brand,
        colour=parsed.colour,
        quantity=parsed.quantity or 1,
        price=parsed.price,
        expected_accessories=parsed.expected_accessories,
        invoice_file_path=saved.relative_path,
        invoice_file_size=saved.file_size,
        ocr_status="extracted",
    )
    db.add(order)
    db.commit()
    db.refresh(order)

    return OrderExtractResponse(
        order_id=order.id,
        filename=saved.original_filename,
        file_size=saved.file_size,
        ocr_status="extracted",
        ocr_confidence=ocr_output.raw.mean_confidence,
        extracted=ExtractedOrderData(
            order_id=parsed.order_id,
            product=parsed.product,
            category=parsed.category,
            brand=parsed.brand,
            colour=parsed.colour,
            quantity=parsed.quantity,
            price=parsed.price,
            expected_accessories=parsed.expected_accessories,
            raw_lines=parsed.raw_lines,
        ),
        message=(
            "Order details extracted via PaddleOCR. Review or correct any fields "
            "and add expected accessories if missing."
        ),
    )


@router.patch(
    "/{order_id}",
    response_model=OrderExtractResponse,
    summary="Update corrected order details and expected accessories",
)
def update_order_details(
    order_id: int,
    payload: OrderDetailsInput,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrderExtractResponse:
    """Persist user corrections to extracted order metadata and accessories."""
    order = get_owned_order(db, order_id, current_user.id)
    order.order_reference = payload.order_id
    order.category = payload.category
    order.product_name = payload.product_name
    order.brand = payload.brand
    order.colour = payload.colour
    order.quantity = payload.quantity
    order.price = payload.price
    order.expected_accessories = payload.expected_accessories
    db.commit()
    db.refresh(order)

    return OrderExtractResponse(
        order_id=order.id,
        filename=Path(order.invoice_file_path).name if order.invoice_file_path else "manual",
        file_size=order.invoice_file_size or 0,
        ocr_status=order.ocr_status,
        extracted=ExtractedOrderData(
            order_id=order.order_reference,
            product=order.product_name,
            category=order.category,
            brand=order.brand,
            colour=order.colour,
            quantity=order.quantity,
            price=order.price,
            expected_accessories=order.expected_accessories,
            raw_lines=[],
        ),
        message="Order details updated.",
    )
