"""End-to-end Module 4 dataset preprocessing, deduplication, and leak-free split CLI."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
from typing import Any

from ml.datasets.annotations import (
    validate_yolo_annotation_file,
    write_yolo_data_yaml,
)
from ml.datasets.deduplication import deduplicate_images
from ml.datasets.preprocessing import (
    generate_augmented_copies,
    load_and_resize_image,
)
from ml.datasets.schema import (
    COLLECTION_TARGETS,
    ManifestRecord,
    PRODUCT_CATEGORIES,
    RawImageRecord,
    SplitName,
    TOTAL_TARGET_IMAGES,
)
from ml.datasets.splitting import split_by_physical_item

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
)


def discover_raw_images(raw_dir: Path) -> list[RawImageRecord]:
    """Scan raw_dir/<category>/[<physical_item_id>/]<image> recursively."""
    if not raw_dir.exists():
        return []

    records: list[RawImageRecord] = []
    for category_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        category = category_dir.name.lower()
        for file_path in sorted(category_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            relative_parts = file_path.relative_to(category_dir).parts
            # Use parent subfolder as physical_item_id when organized per item;
            # fall back to category+stem when files sit directly under category/.
            if len(relative_parts) >= 2:
                physical_item_id = f"{category}:{relative_parts[0]}"
            else:
                physical_item_id = f"{category}:{file_path.stem}"

            candidate_label = file_path.with_suffix(".txt")
            annotation_path = (
                str(candidate_label) if candidate_label.exists() else None
            )

            records.append(
                RawImageRecord(
                    source_path=str(file_path),
                    category=category,
                    physical_item_id=physical_item_id,
                    source_dataset="custom",
                    annotation_path=annotation_path,
                )
            )
    return records


def _save_manifest(manifest_path: Path, rows: list[ManifestRecord]) -> None:
    fieldnames = [
        "image_id",
        "category",
        "physical_item_id",
        "split",
        "is_augmented",
        "source_dataset",
        "original_path",
        "processed_path",
        "annotation_path",
        "width",
        "height",
        "sha256",
        "dhash",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def prepare_dataset(
    *,
    raw_dir: Path,
    output_dir: Path,
    annotations_dir: Path,
    image_size: int = 224,
    augment_train: int = 0,
    max_hamming_distance: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run discovery, deduplication, 70/15/15 grouped split, resize, and export."""
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    raw_records = discover_raw_images(raw_dir)
    dedup = deduplicate_images(
        raw_records, max_hamming_distance=max_hamming_distance
    )

    manifest_rows: list[ManifestRecord] = []
    annotation_errors: dict[str, list[str]] = {}
    split_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    augmented_counts: Counter[str] = Counter()

    target_size = (image_size, image_size)

    if dedup.kept:
        splits = split_by_physical_item(dedup.kept, seed=seed)
        split_order: tuple[SplitName, ...] = ("train", "val", "test")

        for split_name in split_order:
            for idx, item in enumerate(splits[split_name], start=1):
                rec = item.record
                split_cat_dir = output_dir / split_name / rec.category
                split_cat_dir.mkdir(parents=True, exist_ok=True)

                safe_item_slug = rec.physical_item_id.replace(":", "_").replace("/", "_")
                base_stem = f"{safe_item_slug}_{idx:04d}"
                out_img_path = split_cat_dir / f"{base_stem}.jpg"

                resized = load_and_resize_image(
                    Path(rec.source_path), target_size=target_size
                )
                resized.save(out_img_path, format="JPEG", quality=95)

                out_label_str = ""
                if rec.annotation_path:
                    label_src = Path(rec.annotation_path)
                    errors = validate_yolo_annotation_file(label_src)
                    if errors:
                        annotation_errors[rec.annotation_path] = errors
                    else:
                        label_dest = annotations_dir / split_name / f"{base_stem}.txt"
                        label_dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(label_src, label_dest)
                        out_label_str = str(label_dest)

                manifest_rows.append(
                    ManifestRecord(
                        image_id=base_stem,
                        category=rec.category,
                        physical_item_id=rec.physical_item_id,
                        split=split_name,
                        is_augmented=False,
                        source_dataset=rec.source_dataset,
                        original_path=rec.source_path,
                        processed_path=str(out_img_path),
                        annotation_path=out_label_str,
                        width=image_size,
                        height=image_size,
                        sha256=item.sha256,
                        dhash=item.dhash_hex,
                    )
                )
                split_counts[split_name] += 1
                category_counts[rec.category] += 1

                # Apply augmentation strictly on the training split to avoid leakage.
                if split_name == "train" and augment_train > 0:
                    aug_images = generate_augmented_copies(
                        resized,
                        num_copies=augment_train,
                        target_size=target_size,
                        seed=seed + idx,
                    )
                    for aug_idx, aug_img in enumerate(aug_images, start=1):
                        aug_stem = f"{base_stem}_aug{aug_idx}"
                        aug_path = split_cat_dir / f"{aug_stem}.jpg"
                        aug_img.save(aug_path, format="JPEG", quality=92)
                        manifest_rows.append(
                            ManifestRecord(
                                image_id=aug_stem,
                                category=rec.category,
                                physical_item_id=rec.physical_item_id,
                                split="train",
                                is_augmented=True,
                                source_dataset=rec.source_dataset,
                                original_path=rec.source_path,
                                processed_path=str(aug_path),
                                annotation_path="",
                                width=image_size,
                                height=image_size,
                                sha256="",
                                dhash="",
                            )
                        )
                        augmented_counts["train"] += 1

    manifest_path = output_dir / "manifest.csv"
    _save_manifest(manifest_path, manifest_rows)

    data_yaml_path = write_yolo_data_yaml(annotations_dir, output_dir)

    target_progress = {
        cat: {
            "observed_unique": category_counts.get(cat, 0),
            "target": COLLECTION_TARGETS[cat],
            "remaining": max(0, COLLECTION_TARGETS[cat] - category_counts.get(cat, 0)),
        }
        for cat in PRODUCT_CATEGORIES
    }

    report: dict[str, Any] = {
        "raw_discovered": len(raw_records),
        "corrupt_skipped": len(dedup.corrupt_files),
        "duplicates_removed": len(dedup.duplicates),
        "unique_kept": len(dedup.kept),
        "splits_unique_counts": {
            "train": split_counts.get("train", 0),
            "val": split_counts.get("val", 0),
            "test": split_counts.get("test", 0),
        },
        "train_augmented_added": augmented_counts.get("train", 0),
        "total_processed_files": len(manifest_rows),
        "total_target_images": TOTAL_TARGET_IMAGES,
        "category_progress": target_progress,
        "annotation_errors": annotation_errors,
        "manifest_path": str(manifest_path),
        "yolo_data_yaml": str(data_yaml_path),
    }

    report_path = output_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """CLI entrypoint for dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare VerifyCart AI image dataset with deduplication and leak-free splits."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/processed"))
    parser.add_argument(
        "--annotations-dir", type=Path, default=Path("datasets/annotations")
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--augment-train",
        type=int,
        default=0,
        help="Number of augmented copies to generate per training image.",
    )
    parser.add_argument("--max-hamming", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        annotations_dir=args.annotations_dir,
        image_size=args.image_size,
        augment_train=args.augment_train,
        max_hamming_distance=args.max_hamming,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
