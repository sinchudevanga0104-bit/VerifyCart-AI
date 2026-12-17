"""Image resizing, pixel normalization, and training-only augmentation helpers."""

from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


def resize_rgb_image(
    image: Image.Image,
    target_size: tuple[int, int] = (224, 224),
    *,
    preserve_aspect: bool = True,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> Image.Image:
    """Fix EXIF orientation, convert to RGB, and resize (with optional letterboxing)."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    if not preserve_aspect:
        return rgb.resize(target_size, Image.Resampling.LANCZOS)

    target_w, target_h = target_size
    fitted = ImageOps.contain(rgb, (target_w, target_h), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), pad_color)
    offset_x = (target_w - fitted.width) // 2
    offset_y = (target_h - fitted.height) // 2
    canvas.paste(fitted, (offset_x, offset_y))
    return canvas


def load_and_resize_image(
    file_path: Path,
    target_size: tuple[int, int] = (224, 224),
    *,
    preserve_aspect: bool = True,
) -> Image.Image:
    """Load an image file safely and return a resized RGB PIL image."""
    with Image.open(file_path) as img:
        return resize_rgb_image(img, target_size, preserve_aspect=preserve_aspect)


def normalize_pixels_array(
    image: Image.Image,
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert an RGB PIL image into a channel-first float32 normalized tensor array."""
    rgb = image.convert("RGB")
    scaled = np.asarray(rgb, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    normalized = (scaled - mean_arr) / std_arr
    return np.transpose(normalized, (2, 0, 1))


def build_train_augmentor(
    target_size: tuple[int, int] = (224, 224),
) -> transforms.Compose:
    """Build photometric and geometric augmentations for training images only."""
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)],
                p=0.8,
            ),
            transforms.RandomRotation(degrees=12, fill=(114, 114, 114)),
            transforms.RandomResizedCrop(
                size=target_size,
                scale=(0.85, 1.0),
                ratio=(0.9, 1.1),
            ),
        ]
    )


def generate_augmented_copies(
    image: Image.Image,
    *,
    num_copies: int,
    target_size: tuple[int, int] = (224, 224),
    seed: int = 42,
) -> list[Image.Image]:
    """Generate deterministic augmented RGB variants of a training image."""
    if num_copies <= 0:
        return []

    augmentor = build_train_augmentor(target_size=target_size)
    random.seed(seed)
    torch.manual_seed(seed)
    return [augmentor(image) for _ in range(num_copies)]
