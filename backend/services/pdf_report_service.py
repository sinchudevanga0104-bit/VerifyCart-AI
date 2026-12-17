"""Server-side PDF verification evidence report generator (Module 13)."""

from io import BytesIO
from pathlib import Path
import re
import tempfile
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.models import Report
from backend.services.genai_service import mask_pii_text
from ml.damage_detection.yolo_detector import annotate_damage_boxes

_ADDRESS_LINE_RE = re.compile(
    r"(?:shipping|billing|delivery)?\s*address\s*[:\-]\s*[^\n]+",
    re.IGNORECASE,
)


def mask_report_pii(text: str | None) -> str:
    """Mask personal emails, phone numbers, and address lines in report text."""
    if not text:
        return ""
    masked = mask_pii_text(text) or ""
    masked = _ADDRESS_LINE_RE.sub("Address: [MASKED_ADDRESS]", masked)
    return masked


def _safe_para(text: str | None, style: ParagraphStyle) -> Paragraph:
    cleaned = mask_report_pii(text or "—")
    escaped = escape(cleaned).replace("\n", "<br/>")
    return Paragraph(escaped, style)


def _fit_image(
    image_path: Path, *, max_w: float = 2.9 * inch, max_h: float = 2.0 * inch
) -> RLImage | None:
    if not image_path.exists():
        return None
    try:
        reader = ImageReader(str(image_path))
        iw, ih = reader.getSize()
        if iw <= 0 or ih <= 0:
            return None
        scale = min(max_w / iw, max_h / ih, 1.0)
        return RLImage(str(image_path), width=iw * scale, height=ih * scale)
    except Exception:
        return None


def _collect_discrepancies(report: Report) -> list[str]:
    verification = report.verification
    payload = report.report_payload or {}
    matching = payload.get("product_matching") or {}
    accessories = (
        (verification.accessories_status if verification else None)
        or payload.get("accessory_detection")
        or {}
    )

    items: list[str] = []
    if verification and verification.category_match is False:
        pred_cat = (payload.get("product_recognition") or {}).get("predicted_category")
        items.append(
            f"Product category mismatch: expected vs. detected '{pred_cat}'."
        )
    if matching.get("is_match") is False:
        items.append(
            f"CLIP similarity score ({matching.get('similarity_score')}) below calibrated threshold "
            f"({matching.get('calibrated_threshold')})."
        )
    for defect in (verification.defects if verification else []):
        conf_txt = (
            f" ({defect.confidence * 100:.1f}%)"
            if defect.confidence is not None
            else ""
        )
        items.append(
            f"Visible defect detected: {defect.defect_type}{conf_txt} via {defect.source_model or 'detector'}."
        )
    for missing_item in accessories.get("missing_accessories") or []:
        items.append(
            f"Expected accessory not detected: {missing_item} (requires visual confirmation)."
        )
    return items


def generate_verification_pdf(
    report: Report,
    *,
    upload_dir: Path,
) -> bytes:
    """Build a downloadable PDF evidence report with masked PII and embedded images."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"VerifyCart AI Report {report.report_code}",
    )

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "VCTitle",
        parent=base_styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1E1B4B"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "VCSubtitle",
        parent=base_styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        "VCHeading",
        parent=base_styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "VCBody",
        parent=base_styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#0F172A"),
    )
    caption_style = ParagraphStyle(
        "VCCaption",
        parent=base_styles["Normal"],
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#475569"),
    )

    verification = report.verification
    order = verification.order if verification else None
    payload = report.report_payload or {}
    fallback_order = payload.get("order_details") or {}

    order_ref = (order.order_reference if order else None) or fallback_order.get("orderId") or "—"
    product_name = (order.product_name if order else None) or fallback_order.get("productName") or "—"
    category = (order.category if order else None) or fallback_order.get("category") or "—"
    brand = (order.brand if order else None) or fallback_order.get("brand") or "—"
    colour = (order.colour if order else None) or fallback_order.get("colour") or "—"
    quantity = str((order.quantity if order else None) or fallback_order.get("quantity") or 1)
    price = (order.price if order else None) or fallback_order.get("price") or "—"
    expected_acc = (
        list(order.expected_accessories or [])
        if order
        else list(fallback_order.get("expectedAccessories") or [])
    )

    story: list[Any] = []
    verification_date = report.created_at.strftime("%Y-%m-%d %H:%M UTC")
    story.append(Paragraph("VerifyCart AI — Delivery Evidence Report", title_style))
    story.append(
        _safe_para(
            f"Report Code: {report.report_code}  |  Verification Date: {verification_date}  |  "
            "Privacy: Personal addresses & phone numbers masked",
            subtitle_style,
        )
    )

    # 1. Order Details & Expected Product
    story.append(Paragraph("1. Order Details & Expected Product", heading_style))
    order_rows = [
        ["Order Reference", mask_report_pii(str(order_ref))],
        ["Expected Product", mask_report_pii(str(product_name))],
        ["Category / Brand / Colour", f"{category} / {brand} / {colour}"],
        ["Quantity / Price", f"{quantity} / {price}"],
        [
            "Expected Accessories",
            ", ".join(expected_acc) if expected_acc else "None specified",
        ],
    ]
    order_table = Table(order_rows, colWidths=[1.8 * inch, 5.0 * inch])
    order_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(order_table)

    # 2. Model Confidence & Limitations
    story.append(Paragraph("2. Verification Outcome, Model Confidence & Limitations", heading_style))
    recognition = payload.get("product_recognition") or {}
    matching = payload.get("product_matching") or {}
    damage = payload.get("damage_detection") or {}
    decision_data = payload.get("decision_engine") or {}

    decision_label = verification.decision if verification else "pending_inference"
    decision_conf = (
        f"{decision_data['confidence'] * 100:.1f}%"
        if decision_data.get("confidence") is not None
        else "N/A"
    )
    sim_txt = (
        f"{verification.similarity_score:.3f}"
        if verification and verification.similarity_score is not None
        else f"Pending ({matching.get('status', 'not_trained')})"
    )
    rec_txt = (
        f"{recognition.get('predicted_category')} ({recognition.get('confidence', 0) * 100:.1f}%)"
        if recognition.get("predicted_category")
        else f"Pending ({recognition.get('status', 'not_trained')})"
    )

    metrics_rows = [
        ["Final Decision", f"{decision_label} (confidence: {decision_conf})"],
        ["Category Recognition (CNN)", rec_txt],
        ["Product Similarity (CLIP)", sim_txt],
        ["Damage Inspection", str(damage.get("status", "not_trained"))],
    ]
    metrics_table = Table(metrics_rows, colWidths=[2.1 * inch, 4.7 * inch])
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2FF")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D2FE")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(metrics_table)
    story.append(Spacer(1, 5))
    story.append(
        _safe_para(
            "Limitations: Automated computer vision models rely on visible angles, "
            "image sharpness, and lighting conditions. Unseen internal hardware faults "
            "or obscured accessories require human visual confirmation.",
            caption_style,
        )
    )

    # 3. Detected Discrepancies
    story.append(Paragraph("3. Detected Discrepancies", heading_style))
    discrepancies = _collect_discrepancies(report)
    if discrepancies:
        for item in discrepancies:
            story.append(_safe_para(f"• {item}", body_style))
    else:
        story.append(
            _safe_para(
                "No discrepancies flagged by executed models.", body_style
            )
        )

    # 4. Received Product Images & Highlighted Damage Regions
    story.append(
        Paragraph("4. Received Product Images & Highlighted Damage Regions", heading_style)
    )
    media_images = [
        item for item in (verification.media_items if verification else []) if item.media_type == "image"
    ]
    defects_by_img: dict[int, list[dict[str, Any]]] = {}
    for defect in (verification.defects if verification else []):
        if defect.product_image_id is not None:
            defects_by_img.setdefault(defect.product_image_id, []).append(
                {
                    "defect_type": defect.defect_type,
                    "confidence": defect.confidence,
                    "bbox_json": defect.bbox_json,
                }
            )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_cells: list[Any] = []
        for idx, media in enumerate(media_images[:6]):
            src_path = upload_dir / media.file_path
            img_defects = defects_by_img.get(media.id, [])
            render_path = src_path
            if src_path.exists() and any(d.get("bbox_json") for d in img_defects):
                annotated = tmp_path / f"annotated_{idx}.jpg"
                annotate_damage_boxes(src_path, img_defects, annotated)
                render_path = annotated

            rl_img = _fit_image(render_path, max_w=2.9 * inch, max_h=1.9 * inch)
            if rl_img is not None:
                tag = (
                    f"{media.original_filename} ({len(img_defects)} defect highlight(s))"
                    if img_defects
                    else media.original_filename
                )
                image_cells.append([rl_img, _safe_para(tag, caption_style)])

        if image_cells:
            paired_rows = [
                image_cells[i : i + 2] for i in range(0, len(image_cells), 2)
            ]
            for row in paired_rows:
                while len(row) < 2:
                    row.append(["", ""])
                img_tbl = Table(
                    [[cell[0] for cell in row], [cell[1] for cell in row]],
                    colWidths=[3.35 * inch, 3.35 * inch],
                )
                img_tbl.setStyle(
                    TableStyle(
                        [
                            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("PADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(img_tbl)
                story.append(Spacer(1, 4))
        else:
            story.append(_safe_para("No product photos attached.", body_style))

        # 5. Relevant Unboxing Video Frames
        video_data = payload.get("video_analysis") or (
            verification.video_summary if verification else None
        )
        story.append(Paragraph("5. Relevant Unboxing Video Frames", heading_style))
        evidence_frames = (video_data or {}).get("evidence_frames") or []
        observations = (video_data or {}).get("observations") or []
        obs_by_frame = {
            obs.get("evidence_frame"): obs.get("observation") for obs in observations
        }

        if evidence_frames:
            vid_cells: list[Any] = []
            for frame in evidence_frames[:4]:
                fpath = Path(str(frame.get("image_path", "")))
                rl_frame = _fit_image(fpath, max_w=2.8 * inch, max_h=1.7 * inch)
                label = (
                    f"{frame.get('timestamp_label', '00:00')} — "
                    f"{obs_by_frame.get(frame.get('filename'), 'Keyframe captured')}"
                )
                if rl_frame is not None:
                    vid_cells.append([rl_frame, _safe_para(label, caption_style)])
                else:
                    story.append(_safe_para(f"• {label}", body_style))
            if vid_cells:
                for i in range(0, len(vid_cells), 2):
                    pair = vid_cells[i : i + 2]
                    while len(pair) < 2:
                        pair.append(["", ""])
                    vtbl = Table(
                        [[c[0] for c in pair], [c[1] for c in pair]],
                        colWidths=[3.35 * inch, 3.35 * inch],
                    )
                    story.append(vtbl)
        else:
            story.append(
                _safe_para("No unboxing video frames recorded for this verification.", body_style)
            )

        # 6. Customer-Reviewed Complaint Summary
        story.append(
            Paragraph("6. Customer-Reviewed Complaint & Summary", heading_style)
        )
        complaint_draft = payload.get("complaint_draft") or {}
        if report.summary_text:
            story.append(_safe_para(report.summary_text, body_style))
        if complaint_draft.get("body"):
            story.append(Spacer(1, 4))
            story.append(
                _safe_para(
                    f"Subject: {complaint_draft.get('subject', '')}\n\n{complaint_draft.get('body', '')}",
                    body_style,
                )
            )
        elif not report.summary_text:
            story.append(
                _safe_para("No customer summary or complaint recorded yet.", body_style)
            )

        doc.build(story)

    return buffer.getvalue()
