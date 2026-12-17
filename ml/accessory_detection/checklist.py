"""Expected-vs-detected accessory checklist comparison algorithm."""

import re
from typing import Any

_ACCESSORY_SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "charger_adapter",
        (
            "charger_adapter",
            "charging adapter",
            "power adapter",
            "wall charger",
            "wall adapter",
            "usb adapter",
            "adapter",
            "charger",
        ),
    ),
    (
        "charging_cable",
        (
            "charging_cable",
            "charging cable",
            "usb-c cable",
            "usb cable",
            "type-c cable",
            "lightning cable",
            "power cord",
            "cable",
            "cord",
        ),
    ),
    (
        "sim_ejector_pin",
        (
            "sim_ejector_pin",
            "sim ejector tool",
            "sim ejector pin",
            "sim ejector",
            "sim pin",
            "ejector tool",
            "ejector pin",
            "sim tool",
        ),
    ),
    (
        "headphones",
        (
            "headphones",
            "headphone",
            "earphones",
            "earphone",
            "earbuds",
            "earbud",
            "headset",
        ),
    ),
    (
        "smartphone",
        (
            "smartphone",
            "mobile phone",
            "cellphone",
            "phone",
        ),
    ),
)


def canonicalize_accessory_name(
    label: str,
    *,
    expected_category: str | None = None,
) -> str:
    """Map user-entered accessory strings and YOLO class names onto canonical IDs."""
    normalized = re.sub(r"[\s_-]+", " ", label.strip().lower())
    if normalized in {"main product", "device", "product"} and expected_category:
        normalized = expected_category.strip().lower()

    for canonical, aliases in _ACCESSORY_SYNONYMS:
        for alias in aliases:
            alias_norm = re.sub(r"[\s_-]+", " ", alias.lower())
            if alias_norm == normalized or alias_norm in normalized:
                return canonical

    return re.sub(r"\s+", "_", normalized)


def compare_accessory_checklist(
    expected_accessories: list[str],
    detections: list[dict[str, Any]],
    *,
    expected_category: str | None = None,
) -> dict[str, Any]:
    """Compare expected package contents against detected accessory objects."""
    detected_by_canonical: dict[str, float] = {}
    for det in detections:
        raw_cls = str(det.get("accessory_class", ""))
        canonical = canonicalize_accessory_name(
            raw_cls, expected_category=expected_category
        )
        conf = float(det.get("confidence", 0.0))
        if canonical not in detected_by_canonical or conf > detected_by_canonical[canonical]:
            detected_by_canonical[canonical] = round(conf, 4)

    checklist: list[dict[str, Any]] = []
    detected_items: list[str] = []
    missing_items: list[str] = []

    for expected_label in expected_accessories:
        cleaned = expected_label.strip()
        if not cleaned:
            continue
        canonical = canonicalize_accessory_name(
            cleaned, expected_category=expected_category
        )
        confidence = detected_by_canonical.get(canonical)
        is_detected = confidence is not None

        if is_detected:
            detected_items.append(cleaned)
        else:
            missing_items.append(cleaned)

        checklist.append(
            {
                "expected_item": cleaned,
                "canonical_label": canonical,
                "detected": is_detected,
                "status": "detected" if is_detected else "not_detected",
                "confidence": confidence,
                "note": (
                    "Detected in uploaded image(s)."
                    if is_detected
                    else "Not detected — requires further visual confirmation."
                ),
            }
        )

    expected_count = len(checklist)
    detected_count = len(detected_items)
    ratio = round(detected_count / expected_count, 4) if expected_count > 0 else None

    return {
        "checklist": checklist,
        "detected_accessories": detected_items,
        "missing_accessories": missing_items,
        "expected_count": expected_count,
        "detected_count": detected_count,
        "detection_ratio": ratio,
    }
