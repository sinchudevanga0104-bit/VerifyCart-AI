"""Verification endpoints for product matching, damage, accessories, and video."""

import json
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from backend.config import get_settings
from backend.database import get_db
from backend.models import DetectedDefect, User
from backend.schemas.orders import OrderDetailsInput
from backend.schemas.verification import (
    DefectOut,
    MediaItemOut,
    ModulePendingResponse,
    VerificationResponse,
)
from backend.services.auth_service import get_current_user
from backend.services.storage_service import (
    IMAGE_ALLOWED_TYPES,
    VIDEO_ALLOWED_TYPES,
    save_validated_upload,
)
from backend.services.verification_service import (
    create_or_update_order,
    create_verification_and_report,
    get_owned_order,
    get_owned_verification,
    persist_media_uploads,
)
from ml.accessory_detection.predictor import detect_accessories
from ml.damage_detection.predictor import detect_visible_damage
from ml.decision_engine.features import (
    build_decision_features,
    compute_colour_match,
    compute_model_number_match,
)
from ml.decision_engine.predictor import predict_verification_decision
from ml.product_matching.predictor import predict_product_similarity
from ml.product_recognition.predictor import predict_product_categories
from ml.video_analysis.analyzer import analyze_unboxing_video

router = APIRouter(prefix="/verify", tags=["Verification"])


def _parse_order_details(raw_json: str | None) -> OrderDetailsInput:
    if not raw_json:
        return OrderDetailsInput()
    try:
        parsed = json.loads(raw_json)
        return OrderDetailsInput.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid order_details JSON payload.",
        ) from exc


@router.post(
    "/product",
    response_model=VerificationResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit delivery photos/video and order metadata for verification",
)
async def verify_product(
    images: list[UploadFile] = File(...),
    video: UploadFile | None = File(default=None),
    reference_image: UploadFile | None = File(default=None),
    order_id: int | None = Form(default=None),
    order_details: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> VerificationResponse:
    """Validate/persist verification media and create a private pending report."""
    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one product image is required.",
        )

    parsed_details = _parse_order_details(order_details)
    prior_ocr_product: str | None = None
    prior_ocr_colour: str | None = None
    if order_id is not None:
        existing_order = get_owned_order(db, order_id, current_user.id)
        if existing_order.ocr_status == "extracted":
            prior_ocr_product = existing_order.product_name
            prior_ocr_colour = existing_order.colour

    order = create_or_update_order(
        db,
        user_id=current_user.id,
        order_id=order_id,
        details=parsed_details,
    )
    has_video = bool(video is not None and video.filename)
    verification, report = create_verification_and_report(
        db,
        user_id=current_user.id,
        order=order,
        has_video=has_video,
    )
    media_records = await persist_media_uploads(
        db,
        user_id=current_user.id,
        images=images,
        video=video,
        order_id=order.id,
        verification_id=verification.id,
    )

    settings = get_settings()
    reference_path: Path | None = None
    if reference_image is not None and reference_image.filename:
        saved_ref = await save_validated_upload(
            reference_image,
            user_id=current_user.id,
            bucket="references",
            allowed_types=IMAGE_ALLOWED_TYPES,
            max_size_bytes=settings.max_image_size_bytes,
        )
        reference_path = Path(settings.upload_dir).resolve() / saved_ref.relative_path

    image_records = [item for item in media_records if item.media_type == "image"]
    image_paths = [
        Path(settings.upload_dir).resolve() / item.file_path
        for item in image_records
    ]
    recognition = await run_in_threadpool(
        predict_product_categories,
        image_paths,
        checkpoint_path=Path(settings.product_classifier_checkpoint),
        expected_category=order.category,
    )
    similarity = await run_in_threadpool(
        predict_product_similarity,
        image_paths,
        matcher_checkpoint_path=Path(settings.clip_matcher_checkpoint),
        reference_image_path=reference_path,
        product_name=order.product_name,
        brand=order.brand,
        colour=order.colour,
        category=order.category,
    )
    damage = await run_in_threadpool(
        detect_visible_damage,
        image_paths,
        yolo_checkpoint_path=Path(settings.damage_yolo_checkpoint),
        cnn_checkpoint_path=Path(settings.damage_cnn_checkpoint),
    )
    accessory_out = await run_in_threadpool(
        detect_accessories,
        image_paths,
        checkpoint_path=Path(settings.accessory_yolo_checkpoint),
        expected_accessories=order.expected_accessories or [],
        expected_category=order.category,
    )

    video_records = [item for item in media_records if item.media_type == "video"]
    video_status = "not_submitted"
    video_summary_dict: dict | None = None
    if video_records:
        video_path = Path(settings.upload_dir).resolve() / video_records[0].file_path
        evidence_dir = (
            Path(settings.upload_dir).resolve()
            / f"user_{current_user.id}"
            / "evidence"
            / f"ver_{verification.id}"
        )
        try:
            video_out = await run_in_threadpool(
                analyze_unboxing_video,
                video_path,
                evidence_dir,
                accessory_checkpoint_path=Path(settings.accessory_yolo_checkpoint),
                damage_yolo_checkpoint_path=Path(settings.damage_yolo_checkpoint),
                damage_cnn_checkpoint_path=Path(settings.damage_cnn_checkpoint),
                expected_accessories=order.expected_accessories or [],
                expected_category=order.category,
                sample_interval_sec=settings.video_sample_interval_sec,
                max_frames=settings.video_max_frames,
                min_blur_variance=settings.video_min_blur_variance,
            )
            video_status = video_out.status
            video_summary_dict = video_out.to_dict()
        except ValueError as exc:
            video_status = "unreadable_video"
            video_summary_dict = {"status": "unreadable_video", "message": str(exc)}

    defect_records: list[DetectedDefect] = []
    for defect in damage.defects:
        img_idx = int(defect["image_index"])
        img_row_id = (
            image_records[img_idx].id if 0 <= img_idx < len(image_records) else None
        )
        defect_row = DetectedDefect(
            verification_id=verification.id,
            product_image_id=img_row_id,
            defect_type=defect["defect_type"],
            confidence=defect["confidence"],
            bbox_json=defect["bbox_json"],
            source_model=defect["source_model"],
        )
        db.add(defect_row)
        defect_records.append(defect_row)
    db.flush()

    model_num_match = compute_model_number_match(
        parsed_details.product_name, prior_ocr_product
    )
    colour_match = compute_colour_match(parsed_details.colour, prior_ocr_colour)
    decision_features = await run_in_threadpool(
        build_decision_features,
        image_similarity_score=similarity.similarity_score,
        text_similarity_score=similarity.text_similarity_score,
        category_match=recognition.category_match,
        model_number_match=model_num_match,
        colour_match=colour_match,
        damage_confidence=damage.max_damage_confidence,
        accessory_detection_ratio=accessory_out.detection_ratio,
        image_paths=image_paths,
    )
    upstream_ready = all(
        st == "predicted"
        for st in (
            recognition.status,
            similarity.status,
            damage.status,
            accessory_out.status,
        )
    )
    decision_out = await run_in_threadpool(
        predict_verification_decision,
        decision_features,
        checkpoint_path=Path(settings.decision_engine_checkpoint),
        upstream_models_ready=upstream_ready,
    )

    verification.decision = decision_out.decision
    verification.category_match = recognition.category_match
    verification.similarity_score = similarity.similarity_score
    verification.accessories_status = accessory_out.to_dict()
    verification.video_summary = video_summary_dict
    verification.pipeline_status = {
        **verification.pipeline_status,
        "product_recognition": recognition.status,
        "product_matching": similarity.status,
        "damage_detection": damage.status,
        "accessory_detection": accessory_out.status,
        "video_analysis": video_status,
        "decision_engine": decision_out.status,
    }
    flag_modified(verification, "pipeline_status")
    flag_modified(verification, "accessories_status")
    flag_modified(verification, "video_summary")

    report.report_payload = {
        **report.report_payload,
        "pipeline_status": verification.pipeline_status,
        "product_recognition": recognition.to_dict(),
        "product_matching": similarity.to_dict(),
        "damage_detection": damage.to_dict(),
        "accessory_detection": accessory_out.to_dict(),
        "video_analysis": video_summary_dict,
        "decision_engine": decision_out.to_dict(),
    }
    flag_modified(report, "report_payload")

    notes: list[str] = []
    if decision_out.status == "predicted":
        notes.append(decision_out.message)
    if recognition.status == "predicted":
        match_note = (
            "Matches expected order category."
            if recognition.category_match is True
            else "Differs from expected order category."
            if recognition.category_match is False
            else "Expected order category not specified for comparison."
        )
        notes.append(f"{recognition.message} {match_note}")
    if similarity.status == "predicted":
        notes.append(similarity.message)
    if damage.status == "predicted":
        notes.append(damage.message)
    if accessory_out.status == "predicted":
        notes.append(accessory_out.message)
    if video_summary_dict and video_summary_dict.get("message"):
        notes.append(str(video_summary_dict["message"]))
    if notes:
        suffix = (
            " Natural-language summary refinement connects in Module 12."
            if decision_out.status == "predicted"
            else " Combined XGBoost decision modeling remains pending Module 11."
        )
        verification.explanation = " ".join(notes) + suffix
        report.summary_text = verification.explanation

    db.commit()
    db.refresh(verification)
    db.refresh(report)
    for row in defect_records:
        db.refresh(row)

    return VerificationResponse(
        verification_id=verification.id,
        report_id=report.id,
        report_code=report.report_code,
        order_id=order.id,
        decision=verification.decision,
        decision_status=decision_out.status,
        decision_confidence=decision_out.confidence,
        decision_probabilities=decision_out.probabilities,
        decision_features=decision_out.features,
        predicted_category=recognition.predicted_category,
        category_confidence=recognition.confidence,
        category_status=recognition.status,
        similarity_score=verification.similarity_score,
        text_similarity_score=similarity.text_similarity_score,
        similarity_status=similarity.status,
        match_probability=similarity.match_probability,
        calibrated_threshold=similarity.calibrated_threshold,
        is_product_match=similarity.is_match,
        category_match=verification.category_match,
        damage_status=damage.status,
        max_damage_confidence=damage.max_damage_confidence,
        defects=[DefectOut.model_validate(row) for row in defect_records],
        accessory_status=accessory_out.status,
        detected_accessories=accessory_out.detected_accessories,
        missing_accessories=accessory_out.missing_accessories,
        accessory_checklist=accessory_out.checklist,
        video_status=video_status,
        video_summary=video_summary_dict,
        pipeline_status=verification.pipeline_status,
        explanation=verification.explanation or "",
        uploaded_media=[MediaItemOut.model_validate(item) for item in media_records],
        created_at=verification.created_at,
    )


@router.post(
    "/damage",
    response_model=ModulePendingResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Inspect product images for visible cracks, scratches, and dents",
)
async def verify_damage(
    images: list[UploadFile] = File(...),
    verification_id: int | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ModulePendingResponse:
    """Validate, store, and inspect uploaded images for visible product damage."""
    order_id = None
    verification = None
    if verification_id is not None:
        verification = get_owned_verification(db, verification_id, current_user.id)
        order_id = verification.order_id

    media_records = await persist_media_uploads(
        db,
        user_id=current_user.id,
        images=images,
        order_id=order_id,
        verification_id=verification_id,
    )

    settings = get_settings()
    image_paths = [
        Path(settings.upload_dir).resolve() / item.file_path
        for item in media_records
    ]
    damage = await run_in_threadpool(
        detect_visible_damage,
        image_paths,
        yolo_checkpoint_path=Path(settings.damage_yolo_checkpoint),
        cnn_checkpoint_path=Path(settings.damage_cnn_checkpoint),
    )

    if verification is not None:
        for defect in damage.defects:
            img_idx = int(defect["image_index"])
            img_row_id = (
                media_records[img_idx].id if 0 <= img_idx < len(media_records) else None
            )
            db.add(
                DetectedDefect(
                    verification_id=verification.id,
                    product_image_id=img_row_id,
                    defect_type=defect["defect_type"],
                    confidence=defect["confidence"],
                    bbox_json=defect["bbox_json"],
                    source_model=defect["source_model"],
                )
            )
        verification.pipeline_status = {
            **verification.pipeline_status,
            "damage_detection": damage.status,
        }
        flag_modified(verification, "pipeline_status")

    db.commit()

    return ModulePendingResponse(
        status=damage.status,
        verification_id=verification_id,
        uploaded_count=len(media_records),
        uploaded_media=[MediaItemOut.model_validate(item) for item in media_records],
        results={
            "source_model": damage.source_model,
            "max_damage_confidence": damage.max_damage_confidence,
            "defects": damage.defects,
        },
        message=damage.message,
    )


@router.post(
    "/accessories",
    response_model=ModulePendingResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Inspect package photos against expected accessories checklist",
)
async def verify_accessories(
    images: list[UploadFile] = File(...),
    verification_id: int | None = Form(default=None),
    expected_accessories: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ModulePendingResponse:
    """Validate, store, and compare uploaded photos against expected accessories."""
    order_id = None
    verification = None
    expected_category = None
    expected_list: list[str] = []

    if verification_id is not None:
        verification = get_owned_verification(db, verification_id, current_user.id)
        order_id = verification.order_id
        if verification.order:
            expected_category = verification.order.category
            expected_list = list(verification.order.expected_accessories or [])

    if expected_accessories:
        try:
            parsed = json.loads(expected_accessories)
            if isinstance(parsed, list):
                expected_list = [str(item) for item in parsed]
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="expected_accessories must be a JSON array of strings.",
            ) from exc

    media_records = await persist_media_uploads(
        db,
        user_id=current_user.id,
        images=images,
        order_id=order_id,
        verification_id=verification_id,
    )

    settings = get_settings()
    image_paths = [
        Path(settings.upload_dir).resolve() / item.file_path
        for item in media_records
    ]
    accessory_out = await run_in_threadpool(
        detect_accessories,
        image_paths,
        checkpoint_path=Path(settings.accessory_yolo_checkpoint),
        expected_accessories=expected_list,
        expected_category=expected_category,
    )

    if verification is not None:
        verification.accessories_status = accessory_out.to_dict()
        verification.pipeline_status = {
            **verification.pipeline_status,
            "accessory_detection": accessory_out.status,
        }
        flag_modified(verification, "accessories_status")
        flag_modified(verification, "pipeline_status")

    db.commit()

    return ModulePendingResponse(
        status=accessory_out.status,
        verification_id=verification_id,
        uploaded_count=len(media_records),
        uploaded_media=[MediaItemOut.model_validate(item) for item in media_records],
        results=accessory_out.to_dict(),
        message=accessory_out.message,
    )


@router.post(
    "/video",
    response_model=ModulePendingResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Analyze uploaded unboxing video with OpenCV frame extraction & tracking",
)
async def verify_video(
    video: UploadFile = File(...),
    verification_id: int | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ModulePendingResponse:
    """Validate, store, and analyze an unboxing video via OpenCV."""
    order_id = None
    verification = None
    expected_accessories: list[str] = []
    expected_category: str | None = None
    if verification_id is not None:
        verification = get_owned_verification(db, verification_id, current_user.id)
        order_id = verification.order_id
        if verification.order:
            expected_accessories = list(verification.order.expected_accessories or [])
            expected_category = verification.order.category

    settings = get_settings()
    saved_video = await save_validated_upload(
        video,
        user_id=current_user.id,
        bucket="videos",
        allowed_types=VIDEO_ALLOWED_TYPES,
        max_size_bytes=settings.max_video_size_bytes,
    )

    from backend.models import ProductImage

    video_record = ProductImage(
        user_id=current_user.id,
        order_id=order_id,
        verification_id=verification_id,
        media_type="video",
        file_path=saved_video.relative_path,
        original_filename=saved_video.original_filename,
        content_type=saved_video.content_type,
        file_size=saved_video.file_size,
    )
    db.add(video_record)
    db.flush()

    video_path = Path(settings.upload_dir).resolve() / saved_video.relative_path
    evidence_dir = (
        Path(settings.upload_dir).resolve()
        / f"user_{current_user.id}"
        / "evidence"
        / f"video_{video_record.id}"
    )
    try:
        video_out = await run_in_threadpool(
            analyze_unboxing_video,
            video_path,
            evidence_dir,
            accessory_checkpoint_path=Path(settings.accessory_yolo_checkpoint),
            damage_yolo_checkpoint_path=Path(settings.damage_yolo_checkpoint),
            damage_cnn_checkpoint_path=Path(settings.damage_cnn_checkpoint),
            expected_accessories=expected_accessories,
            expected_category=expected_category,
            sample_interval_sec=settings.video_sample_interval_sec,
            max_frames=settings.video_max_frames,
            min_blur_variance=settings.video_min_blur_variance,
        )
    except ValueError as exc:
        db.rollback()
        video_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if verification is not None:
        verification.video_summary = video_out.to_dict()
        verification.pipeline_status = {
            **verification.pipeline_status,
            "video_analysis": video_out.status,
        }
        flag_modified(verification, "video_summary")
        flag_modified(verification, "pipeline_status")

    db.commit()
    db.refresh(video_record)

    return ModulePendingResponse(
        status=video_out.status,
        verification_id=verification_id,
        uploaded_count=1,
        uploaded_media=[MediaItemOut.model_validate(video_record)],
        results=video_out.to_dict(),
        message=video_out.message,
    )
