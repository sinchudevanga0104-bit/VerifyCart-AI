"""Tests for Module 4 dataset deduplication, preprocessing, splitting, and annotations."""

import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import yaml

from ml.datasets.annotations import (
    validate_yolo_annotation_file,
    write_yolo_data_yaml,
)
from ml.datasets.deduplication import InspectableImage, deduplicate_images
from ml.datasets.prepare_dataset import prepare_dataset
from ml.datasets.preprocessing import (
    load_and_resize_image,
    normalize_pixels_array,
)
from ml.datasets.schema import RawImageRecord, YOLO_OBJECT_CLASSES
from ml.datasets.splitting import split_by_physical_item


def _make_patterned_image(
    path: Path, *, size: tuple[int, int] = (240, 240), pattern: str = "diagonal"
) -> None:
    """Create distinct synthetic images with non-trivial spatial gradients for dHash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (30, 30, 40))
    draw = ImageDraw.Draw(img)
    w, h = size

    if pattern == "diagonal":
        for x in range(0, w, 12):
            draw.line([(x, 0), (0, x)], fill=(230, 180, 60), width=4)
        draw.ellipse([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=(80, 160, 240))
    elif pattern == "checker":
        step = max(16, w // 6)
        for y in range(0, h, step):
            for x in range(0, w, step):
                if ((x // step) + (y // step)) % 2 == 0:
                    draw.rectangle([x, y, x + step - 1, y + step - 1], fill=(240, 80, 90))
    elif pattern == "stripes":
        for y in range(0, h, 20):
            draw.rectangle([0, y, w, y + 8], fill=(60, 220, 150))
        draw.rectangle([w // 3, h // 3, 2 * w // 3, 2 * h // 3], fill=(250, 250, 250))
    else:
        for i in range(0, min(w, h) // 2, 16):
            color = (220 - i, 90 + i // 2, 200)
            draw.rectangle([i, i, w - i - 1, h - i - 1], outline=color, width=5)

    img.save(path, format="PNG")


def test_deduplication_removes_exact_and_near_duplicates_and_skips_corrupt(
    tmp_path: Path,
) -> None:
    high_res = tmp_path / "item_high.png"
    exact_copy = tmp_path / "item_exact.png"
    near_dup = tmp_path / "item_near.jpg"
    distinct = tmp_path / "other.png"
    corrupt = tmp_path / "broken.jpg"

    _make_patterned_image(high_res, size=(320, 320), pattern="diagonal")
    exact_copy.write_bytes(high_res.read_bytes())

    with Image.open(high_res) as img:
        img.resize((160, 160), Image.Resampling.BILINEAR).save(
            near_dup, format="JPEG", quality=85
        )

    _make_patterned_image(distinct, size=(320, 320), pattern="checker")
    corrupt.write_bytes(b"corrupt non-image bytes")

    records = [
        RawImageRecord(str(near_dup), "smartphones", "smartphones:unit1"),
        RawImageRecord(str(high_res), "smartphones", "smartphones:unit1"),
        RawImageRecord(str(exact_copy), "smartphones", "smartphones:unit1"),
        RawImageRecord(str(distinct), "smartphones", "smartphones:unit2"),
        RawImageRecord(str(corrupt), "smartphones", "smartphones:broken"),
    ]

    result = deduplicate_images(records, max_hamming_distance=4)
    kept_paths = {item.record.source_path for item in result.kept}

    assert len(kept_paths) == 2
    assert str(distinct) in kept_paths
    assert str(near_dup) not in kept_paths
    assert len(kept_paths & {str(high_res), str(exact_copy)}) == 1
    assert len(result.duplicates) == 2
    assert result.corrupt_files == [str(corrupt)]


def test_group_aware_split_prevents_physical_item_leakage(tmp_path: Path) -> None:
    items: list[InspectableImage] = []
    for cat in ("smartphones", "headphones"):
        for unit_idx in range(10):
            group_id = f"{cat}:unit_{unit_idx}"
            for shot_idx in range(3):
                img_path = tmp_path / cat / f"unit_{unit_idx}" / f"shot_{shot_idx}.png"
                items.append(
                    InspectableImage(
                        record=RawImageRecord(str(img_path), cat, group_id),
                        width=224,
                        height=224,
                        sha256=f"{group_id}_{shot_idx}",
                        dhash_int=unit_idx * 10 + shot_idx,
                        dhash_hex=f"{unit_idx:016x}",
                    )
                )

    splits = split_by_physical_item(items, ratios=(0.70, 0.15, 0.15), seed=42)
    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["test"]) > 0

    train_groups = {x.record.physical_item_id for x in splits["train"]}
    val_groups = {x.record.physical_item_id for x in splits["val"]}
    test_groups = {x.record.physical_item_id for x in splits["test"]}

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert len(train_groups | val_groups | test_groups) == 20


def test_preprocessing_exif_resize_and_pixel_normalization(tmp_path: Path) -> None:
    img_path = tmp_path / "rotated.jpg"
    img = Image.new("RGB", (400, 200), (120, 60, 200))
    exif = img.getexif()
    exif[274] = 6  # EXIF Orientation: Rotate 90 CW
    img.save(img_path, format="JPEG", exif=exif.tobytes())

    resized = load_and_resize_image(img_path, target_size=(224, 224))
    assert resized.size == (224, 224)
    assert resized.mode == "RGB"

    tensor_arr = normalize_pixels_array(resized)
    assert tensor_arr.shape == (3, 224, 224)
    assert tensor_arr.dtype == np.float32
    assert float(tensor_arr.min()) >= -3.0
    assert float(tensor_arr.max()) <= 3.0


def test_yolo_annotation_validation_and_data_yaml(tmp_path: Path) -> None:
    valid_lbl = tmp_path / "valid.txt"
    valid_lbl.write_text("0 0.5 0.5 0.4 0.3\n5 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    assert validate_yolo_annotation_file(valid_lbl) == []

    invalid_lbl = tmp_path / "invalid.txt"
    invalid_lbl.write_text(
        "99 0.5 0.5 0.2 0.2\n0 1.4 0.5 0.2 0.2\nbad_line\n",
        encoding="utf-8",
    )
    errors = validate_yolo_annotation_file(invalid_lbl)
    assert len(errors) == 3

    yaml_path = write_yolo_data_yaml(tmp_path / "ann", tmp_path / "proc")
    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert loaded["nc"] == len(YOLO_OBJECT_CLASSES)
    assert loaded["train"] == "train"
    assert loaded["val"] == "val"
    assert loaded["test"] == "test"


def test_prepare_dataset_end_to_end_and_empty_dir(tmp_path: Path) -> None:
    # 1. Empty raw directory runs cleanly and reports zero collected images
    empty_report = prepare_dataset(
        raw_dir=tmp_path / "empty_raw",
        output_dir=tmp_path / "empty_out",
        annotations_dir=tmp_path / "empty_ann",
    )
    assert empty_report["unique_kept"] == 0
    assert empty_report["total_target_images"] == 1200
    assert Path(empty_report["manifest_path"]).exists()
    assert Path(empty_report["yolo_data_yaml"]).exists()

    # 2. Populated raw directory with duplicates, label, and train-only augmentation
    raw_dir = tmp_path / "raw"
    patterns = ["diagonal", "checker", "stripes", "boxes"]
    for idx, pat in enumerate(patterns):
        item_dir = raw_dir / "smartphones" / f"phone_{idx}"
        shot1 = item_dir / "front.png"
        shot2 = item_dir / "side.png"
        _make_patterned_image(shot1, size=(280, 280), pattern=pat)
        # Distinct rotated variant for second shot of same physical phone
        with Image.open(shot1) as base_img:
            base_img.rotate(90).save(shot2, format="PNG")
        shot1.with_suffix(".txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    # Add an exact duplicate that must be removed
    dup_path = raw_dir / "smartphones" / "phone_0" / "front_dup.png"
    dup_path.write_bytes((raw_dir / "smartphones" / "phone_0" / "front.png").read_bytes())

    out_dir = tmp_path / "processed"
    ann_dir = tmp_path / "annotations"
    report = prepare_dataset(
        raw_dir=raw_dir,
        output_dir=out_dir,
        annotations_dir=ann_dir,
        image_size=128,
        augment_train=2,
        seed=42,
    )

    assert report["duplicates_removed"] >= 1
    assert report["unique_kept"] > 0
    assert report["train_augmented_added"] == report["splits_unique_counts"]["train"] * 2
    assert report["annotation_errors"] == {}

    with Path(report["manifest_path"]).open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    # Verify augmentation never leaks into val or test splits
    for row in rows:
        if row["is_augmented"] == "True":
            assert row["split"] == "train"
        assert Path(row["processed_path"]).exists()

    saved_report = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert saved_report["category_progress"]["smartphones"]["target"] == 300
