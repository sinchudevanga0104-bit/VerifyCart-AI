"""PaddleOCR runtime engine for invoice screenshots and PDF documents."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import pypdfium2 as pdfium

from ml.ocr.invoice_parser import ParsedOrderFields, parse_order_lines


@dataclass(frozen=True)
class OcrExtractionResult:
    """Raw OCR lines and mean recognition confidence from an uploaded document."""

    lines: list[str]
    scores: list[float]
    mean_confidence: float


@dataclass(frozen=True)
class OrderOcrOutput:
    """Combined raw OCR extraction and parsed structured order fields."""

    raw: OcrExtractionResult
    parsed: ParsedOrderFields


@lru_cache(maxsize=1)
def get_ocr_engine() -> Any:
    """Lazily initialize and cache the PaddleOCR model pipeline."""
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("FLAGS_use_mkldnn", "0")
    from paddleocr import PaddleOCR

    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        lang="en",
    )


def _render_document_pages(
    file_path: Path, *, max_pdf_pages: int = 3
) -> list[np.ndarray]:
    """Load an image or render PDF pages into RGB uint8 numpy arrays."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        arrays: list[np.ndarray] = []
        pdf = pdfium.PdfDocument(str(file_path))
        try:
            page_count = min(len(pdf), max_pdf_pages)
            for idx in range(page_count):
                page = pdf[idx]
                bitmap = page.render(scale=2.0)
                pil_img = bitmap.to_pil().convert("RGB")
                arrays.append(np.asarray(pil_img, dtype=np.uint8))
        finally:
            pdf.close()
        return arrays

    with Image.open(file_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        return [np.asarray(rgb, dtype=np.uint8)]


def extract_text_from_file(
    file_path: Path, *, max_pdf_pages: int = 3
) -> OcrExtractionResult:
    """Run PaddleOCR over an image or PDF invoice and return text lines + scores."""
    try:
        page_arrays = _render_document_pages(file_path, max_pdf_pages=max_pdf_pages)
    except (UnidentifiedImageError, OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Unable to read invoice document: {exc}") from exc

    if not page_arrays:
        return OcrExtractionResult(lines=[], scores=[], mean_confidence=0.0)

    engine = get_ocr_engine()
    lines: list[str] = []
    scores: list[float] = []

    for page_arr in page_arrays:
        results = engine.predict(page_arr)
        for page_res in results:
            rec_texts = (
                page_res.get("rec_texts", [])
                if hasattr(page_res, "get")
                else getattr(page_res, "rec_texts", [])
            )
            rec_scores = (
                page_res.get("rec_scores", [])
                if hasattr(page_res, "get")
                else getattr(page_res, "rec_scores", [])
            )
            for text, score in zip(rec_texts, rec_scores):
                cleaned = str(text).strip()
                if cleaned:
                    lines.append(cleaned)
                    scores.append(float(score))

    mean_conf = round(sum(scores) / len(scores), 4) if scores else 0.0
    return OcrExtractionResult(lines=lines, scores=scores, mean_confidence=mean_conf)


def extract_order_from_file(file_path: Path) -> OrderOcrOutput:
    """Extract raw OCR text and parse structured e-commerce order fields."""
    raw = extract_text_from_file(file_path)
    parsed = parse_order_lines(raw.lines)
    return OrderOcrOutput(raw=raw, parsed=parsed)
