"""Dataset schemas, category definitions, and Module 4 collection targets."""

from dataclasses import asdict, dataclass
from typing import Literal

SplitName = Literal["train", "val", "test"]

PRODUCT_CATEGORIES: tuple[str, ...] = (
    "smartphones",
    "headphones",
    "chargers",
    "cables",
    "damaged_products",
)

# Collection targets from Module 4 plan (planning benchmarks, not guarantees).
COLLECTION_TARGETS: dict[str, int] = {
    "smartphones": 300,
    "headphones": 300,
    "chargers": 200,
    "cables": 200,
    "damaged_products": 200,
}

TOTAL_TARGET_IMAGES: int = sum(COLLECTION_TARGETS.values())

DEFAULT_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)

YOLO_OBJECT_CLASSES: tuple[str, ...] = (
    "smartphone",
    "headphones",
    "charger_adapter",
    "charging_cable",
    "sim_ejector_pin",
    "crack",
    "scratch",
    "dent",
)


@dataclass(frozen=True)
class RawImageRecord:
    """Discovered raw image paired with its physical item group ID."""

    source_path: str
    category: str
    physical_item_id: str
    source_dataset: str = "custom"
    annotation_path: str | None = None


@dataclass(frozen=True)
class ManifestRecord:
    """Processed dataset entry recorded in manifest.csv."""

    image_id: str
    category: str
    physical_item_id: str
    split: SplitName
    is_augmented: bool
    source_dataset: str
    original_path: str
    processed_path: str
    annotation_path: str
    width: int
    height: int
    sha256: str
    dhash: str

    def to_dict(self) -> dict[str, object]:
        """Return a serializable dictionary for CSV/JSON export."""
        return asdict(self)
