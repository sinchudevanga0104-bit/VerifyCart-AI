"""Dataset builder for YOLO accessory & package-contents detection."""

import csv
from pathlib import Path
import shutil
import yaml

ACCESSORY_CLASSES: tuple[str, ...] = (
    "smartphone",
    "headphones",
    "charger_adapter",
    "charging_cable",
    "sim_ejector_pin",
)


def _filter_accessory_labels(label_path: Path) -> list[str]:
    kept: list[str] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if 0 <= cls_id < len(ACCESSORY_CLASSES):
            kept.append(f"{cls_id} {' '.join(parts[1:])}")
    return kept


def prepare_yolo_accessory_dataset(
    *,
    manifest_path: Path,
    yolo_dataset_dir: Path,
) -> dict[str, object]:
    """Assemble Ultralytics YOLO images/labels layout and accessory_data.yaml."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    yolo_dataset_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    annotated_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    with manifest_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("is_augmented") == "True":
                continue
            split = row.get("split", "")
            if split not in counts:
                continue
            src_img = Path(row.get("processed_path", ""))
            if not src_img.exists():
                continue

            img_dir = yolo_dataset_dir / "images" / split
            lbl_dir = yolo_dataset_dir / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            shutil.copy2(src_img, img_dir / src_img.name)

            ann_raw = row.get("annotation_path", "").strip()
            label_lines: list[str] = []
            if ann_raw and Path(ann_raw).exists():
                label_lines = _filter_accessory_labels(Path(ann_raw))

            (lbl_dir / f"{src_img.stem}.txt").write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )
            counts[split] += 1
            if label_lines:
                annotated_counts[split] += 1

    yaml_path = yolo_dataset_dir / "accessory_data.yaml"
    yaml_payload = {
        "path": str(yolo_dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if counts["val"] > 0 else "images/train",
        "test": "images/test" if counts["test"] > 0 else "images/val",
        "nc": len(ACCESSORY_CLASSES),
        "names": {idx: name for idx, name in enumerate(ACCESSORY_CLASSES)},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    return {
        "yaml_path": str(yaml_path),
        "image_counts": counts,
        "annotated_counts": annotated_counts,
    }
