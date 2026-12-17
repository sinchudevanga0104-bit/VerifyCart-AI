"""YOLO bounding-box annotation validation and data.yaml generation."""

from pathlib import Path
import yaml

from ml.datasets.schema import YOLO_OBJECT_CLASSES


def validate_yolo_annotation_file(
    label_path: Path,
    *,
    num_classes: int = len(YOLO_OBJECT_CLASSES),
) -> list[str]:
    """Validate normalized YOLO bounding-box label lines (`cls cx cy w h`)."""
    if not label_path.exists():
        return [f"Annotation file not found: {label_path}"]

    errors: list[str] = []
    lines = label_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        parts = stripped.split()
        if len(parts) != 5:
            errors.append(
                f"Line {line_no}: expected 5 fields (class cx cy w h), got {len(parts)}."
            )
            continue

        try:
            class_id = int(parts[0])
            cx, cy, width, height = (float(val) for val in parts[1:])
        except ValueError:
            errors.append(f"Line {line_no}: non-numeric annotation token.")
            continue

        if not (0 <= class_id < num_classes):
            errors.append(
                f"Line {line_no}: class_id {class_id} out of range [0, {num_classes - 1}]."
            )
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            errors.append(
                f"Line {line_no}: box center ({cx}, {cy}) must be within [0, 1]."
            )
        if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
            errors.append(
                f"Line {line_no}: box size ({width}, {height}) must be within (0, 1]."
            )

    return errors


def write_yolo_data_yaml(
    annotations_dir: Path,
    processed_dir: Path,
    *,
    class_names: tuple[str, ...] = YOLO_OBJECT_CLASSES,
) -> Path:
    """Write a YOLO-compatible data.yaml pointing to processed train/val/test splits."""
    annotations_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = annotations_dir / "data.yaml"
    config = {
        "path": str(processed_dir.resolve()),
        "train": "train",
        "val": "val",
        "test": "test",
        "nc": len(class_names),
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    yaml_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    return yaml_path
