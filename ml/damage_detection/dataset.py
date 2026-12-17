"""Dataset loaders for Module 8 CNN baseline and YOLO damage localization."""

import csv
from pathlib import Path
import shutil
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import yaml

from ml.datasets.schema import SplitName
from ml.product_recognition.dataset import (
    build_eval_transforms,
    build_train_transforms,
)

DAMAGE_BINARY_CLASSES: tuple[str, ...] = ("normal", "damaged")
DAMAGE_DEFECT_CLASSES: tuple[str, ...] = ("crack", "scratch", "dent")

# Map global YOLO_OBJECT_CLASSES indices (crack=5, scratch=6, dent=7) to local 0..2.
_GLOBAL_TO_DAMAGE_CLASS: dict[int, int] = {5: 0, 6: 1, 7: 2}


class ManifestDamageBinaryDataset(Dataset):
    """Binary normal-vs-damaged dataset built from Module 4's manifest.csv."""

    def __init__(
        self,
        manifest_path: Path,
        split: SplitName,
        *,
        transform: transforms.Compose | None = None,
        include_augmented: bool = True,
    ) -> None:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        self.class_names = DAMAGE_BINARY_CLASSES
        self.samples: list[tuple[Path, int]] = []

        with manifest_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("split") != split:
                    continue
                if not include_augmented and row.get("is_augmented") == "True":
                    continue
                img_path = Path(row.get("processed_path", ""))
                if not img_path.exists():
                    continue
                is_damaged = (
                    row.get("category") == "damaged_products"
                    or bool(row.get("annotation_path", "").strip())
                )
                label = 1 if is_damaged else 0
                self.samples.append((img_path, label))

        self.transform = transform or (
            build_train_transforms() if split == "train" else build_eval_transforms()
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        return self.transform(rgb), label


def _remap_damage_label_lines(
    label_path: Path, *, allow_direct_damage_indices: bool = True
) -> list[str]:
    remapped: list[str] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if cls_id in _GLOBAL_TO_DAMAGE_CLASS:
            local_cls = _GLOBAL_TO_DAMAGE_CLASS[cls_id]
        elif allow_direct_damage_indices and 0 <= cls_id < len(DAMAGE_DEFECT_CLASSES):
            local_cls = cls_id
        else:
            continue
        remapped.append(f"{local_cls} {' '.join(parts[1:])}")
    return remapped


def prepare_yolo_damage_dataset(
    *,
    manifest_path: Path,
    yolo_dataset_dir: Path,
    allow_direct_damage_indices: bool = True,
) -> dict[str, object]:
    """Assemble Ultralytics YOLO images/labels layout and damage_data.yaml."""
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

            dest_img = img_dir / src_img.name
            shutil.copy2(src_img, dest_img)

            ann_raw = row.get("annotation_path", "").strip()
            label_lines: list[str] = []
            if ann_raw and Path(ann_raw).exists():
                label_lines = _remap_damage_label_lines(
                    Path(ann_raw),
                    allow_direct_damage_indices=allow_direct_damage_indices,
                )

            dest_lbl = lbl_dir / f"{src_img.stem}.txt"
            dest_lbl.write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )
            counts[split] += 1
            if label_lines:
                annotated_counts[split] += 1

    yaml_path = yolo_dataset_dir / "damage_data.yaml"
    yaml_payload = {
        "path": str(yolo_dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if counts["val"] > 0 else "images/train",
        "test": "images/test" if counts["test"] > 0 else "images/val",
        "nc": len(DAMAGE_DEFECT_CLASSES),
        "names": {idx: name for idx, name in enumerate(DAMAGE_DEFECT_CLASSES)},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    return {
        "yaml_path": str(yaml_path),
        "image_counts": counts,
        "annotated_counts": annotated_counts,
    }
