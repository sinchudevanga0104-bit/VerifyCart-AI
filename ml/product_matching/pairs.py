"""Labelled matching and non-matching image pair builder from manifest.csv."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import random

from ml.datasets.schema import SplitName


@dataclass(frozen=True)
class ImagePair:
    """Pair of image paths with binary match label (1=same physical item, 0=mismatch)."""

    path_a: str
    path_b: str
    label: int
    category_a: str
    category_b: str


def build_split_pairs(
    manifest_path: Path,
    split: SplitName,
    *,
    max_negatives_per_positive: int = 2,
    include_augmented: bool = False,
    seed: int = 42,
) -> list[ImagePair]:
    """Generate balanced positive and negative pairs strictly inside one split."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    items_by_group: dict[str, list[tuple[str, str]]] = defaultdict(list)
    all_entries: list[tuple[str, str, str]] = []  # (path, group_id, category)

    with manifest_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") != split:
                continue
            if not include_augmented and row.get("is_augmented") == "True":
                continue
            proc_path = row.get("processed_path", "")
            if not proc_path or not Path(proc_path).exists():
                continue
            group_id = row["physical_item_id"]
            category = row["category"]
            items_by_group[group_id].append((proc_path, category))
            all_entries.append((proc_path, group_id, category))

    positive_pairs: list[ImagePair] = []
    for group_id in sorted(items_by_group.keys()):
        shots = sorted(items_by_group[group_id])
        for (path_a, cat_a), (path_b, cat_b) in combinations(shots, 2):
            positive_pairs.append(
                ImagePair(
                    path_a=path_a,
                    path_b=path_b,
                    label=1,
                    category_a=cat_a,
                    category_b=cat_b,
                )
            )

    if not positive_pairs or len(all_entries) < 2:
        return positive_pairs

    rng = random.Random(seed)
    negative_candidates: list[ImagePair] = []
    seen_neg_keys: set[tuple[str, str]] = set()

    # Sample negatives preferring same-category hard negatives first, then cross-category.
    for path_a, group_a, cat_a in all_entries:
        other_entries = [e for e in all_entries if e[1] != group_a]
        same_cat = [e for e in other_entries if e[2] == cat_a]
        diff_cat = [e for e in other_entries if e[2] != cat_a]
        ordered_pool = same_cat + diff_cat
        rng.shuffle(ordered_pool)

        for path_b, _group_b, cat_b in ordered_pool[:max_negatives_per_positive]:
            key = (min(path_a, path_b), max(path_a, path_b))
            if key in seen_neg_keys:
                continue
            seen_neg_keys.add(key)
            negative_candidates.append(
                ImagePair(
                    path_a=path_a,
                    path_b=path_b,
                    label=0,
                    category_a=cat_a,
                    category_b=cat_b,
                )
            )

    target_neg_count = min(
        len(negative_candidates),
        len(positive_pairs) * max_negatives_per_positive,
    )
    rng.shuffle(negative_candidates)
    selected_negatives = negative_candidates[:target_neg_count]

    combined = positive_pairs + selected_negatives
    rng.shuffle(combined)
    return combined
