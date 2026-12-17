"""Group-aware dataset splitting that keeps physical items together."""

from collections import defaultdict
import random

from ml.datasets.deduplication import InspectableImage
from ml.datasets.schema import DEFAULT_SPLIT_RATIOS, SplitName


def split_by_physical_item(
    images: list[InspectableImage],
    *,
    ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
    seed: int = 42,
) -> dict[SplitName, list[InspectableImage]]:
    """Split images into train/val/test without splitting any physical_item_id."""
    train_ratio, val_ratio, test_ratio = ratios
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    # Group strictly by physical_item_id across the dataset to prevent any leakage.
    groups_by_category: dict[str, dict[str, list[InspectableImage]]] = defaultdict(
        lambda: defaultdict(list)
    )
    item_to_primary_category: dict[str, str] = {}

    for item in images:
        item_id = item.record.physical_item_id
        if item_id not in item_to_primary_category:
            item_to_primary_category[item_id] = item.record.category
        primary_cat = item_to_primary_category[item_id]
        groups_by_category[primary_cat][item_id].append(item)

    rng = random.Random(seed)
    splits: dict[SplitName, list[InspectableImage]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    for category in sorted(groups_by_category.keys()):
        item_map = groups_by_category[category]
        item_ids = sorted(item_map.keys())
        rng.shuffle(item_ids)

        n_groups = len(item_ids)
        if n_groups == 1:
            val_count, test_count = 0, 0
        elif n_groups == 2:
            val_count, test_count = 1, 0
        else:
            val_count = max(1, round(n_groups * val_ratio))
            test_count = max(1, round(n_groups * test_ratio))
            while val_count + test_count >= n_groups:
                if val_count > test_count and val_count > 1:
                    val_count -= 1
                elif test_count > 1:
                    test_count -= 1
                else:
                    val_count = max(0, val_count - 1)
                    break

        train_count = n_groups - val_count - test_count
        train_ids = item_ids[:train_count]
        val_ids = item_ids[train_count : train_count + val_count]
        test_ids = item_ids[train_count + val_count :]

        for gid in train_ids:
            splits["train"].extend(item_map[gid])
        for gid in val_ids:
            splits["val"].extend(item_map[gid])
        for gid in test_ids:
            splits["test"].extend(item_map[gid])

    verify_no_group_leakage(splits)
    return splits


def verify_no_group_leakage(
    splits: dict[SplitName, list[InspectableImage]],
) -> None:
    """Raise ValueError if any physical_item_id appears in multiple splits."""
    split_groups: dict[SplitName, set[str]] = {
        name: {item.record.physical_item_id for item in items}
        for name, items in splits.items()
    }

    pairs: tuple[tuple[SplitName, SplitName], ...] = (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    )
    for left, right in pairs:
        overlap = split_groups[left] & split_groups[right]
        if overlap:
            raise ValueError(
                f"Data leakage detected between {left} and {right}: {sorted(overlap)}"
            )
