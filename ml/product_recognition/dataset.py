"""PyTorch Dataset reading leak-free splits from Module 4's manifest.csv."""

import csv
from pathlib import Path
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from ml.datasets.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from ml.datasets.schema import SplitName

# Categories representing distinct product types (damaged_products excluded by default
# unless explicitly requested, since defect classification belongs to Module 8).
DEFAULT_RECOGNITION_CATEGORIES: tuple[str, ...] = (
    "smartphones",
    "headphones",
    "chargers",
    "cables",
)


def build_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Deterministic RGB resize and ImageNet normalization for val/test/inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Training transforms with mild geometric and lighting jitter."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ManifestProductDataset(Dataset):
    """PyTorch Dataset loading images for a specific split from manifest.csv."""

    def __init__(
        self,
        manifest_path: Path,
        split: SplitName,
        *,
        class_names: tuple[str, ...] | None = None,
        transform: transforms.Compose | None = None,
        include_augmented: bool = True,
    ) -> None:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        rows: list[dict[str, str]] = []
        with manifest_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("split") != split:
                    continue
                if not include_augmented and row.get("is_augmented") == "True":
                    continue
                if class_names and row.get("category") not in class_names:
                    continue
                if not Path(row["processed_path"]).exists():
                    continue
                rows.append(row)

        if class_names is None:
            discovered = sorted({row["category"] for row in rows})
            self.class_names: tuple[str, ...] = tuple(discovered)
        else:
            self.class_names = tuple(class_names)

        self.class_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(self.class_names)
        }
        self.samples: list[tuple[Path, int]] = [
            (Path(row["processed_path"]), self.class_to_idx[row["category"]])
            for row in rows
            if row["category"] in self.class_to_idx
        ]
        self.transform = transform or build_eval_transforms()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        tensor = self.transform(rgb)
        return tensor, label
