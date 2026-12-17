"""Exact SHA-256 and perceptual dHash image deduplication utilities."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ml.datasets.schema import RawImageRecord


@dataclass(frozen=True)
class InspectableImage:
    """Validated image metadata collected during deduplication."""

    record: RawImageRecord
    width: int
    height: int
    sha256: str
    dhash_int: int
    dhash_hex: str


@dataclass(frozen=True)
class DeduplicationResult:
    """Summary of kept, duplicate, and unreadable image files."""

    kept: list[InspectableImage]
    duplicates: list[tuple[str, str]]  # (dropped_path, matched_kept_path)
    corrupt_files: list[str]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for exact byte-level deduplication."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) resistant to minor scaling/compression."""
    grayscale = ImageOps.exif_transpose(image).convert("L")
    resized = grayscale.resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS,
    )
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]

    hash_value = 0
    for bit in diff.flatten():
        hash_value = (hash_value << 1) | int(bool(bit))
    return hash_value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def deduplicate_images(
    records: list[RawImageRecord],
    *,
    max_hamming_distance: int = 4,
) -> DeduplicationResult:
    """Remove exact and near-duplicate images, keeping the sharpest copy."""
    inspected: list[InspectableImage] = []
    corrupt_files: list[str] = []

    for record in records:
        path = Path(record.source_path)
        try:
            with Image.open(path) as img:
                oriented = ImageOps.exif_transpose(img)
                oriented.load()
                width, height = oriented.size
                dhash_int = compute_dhash(oriented)
            sha256 = compute_sha256(path)
        except (UnidentifiedImageError, OSError, ValueError):
            corrupt_files.append(record.source_path)
            continue

        inspected.append(
            InspectableImage(
                record=record,
                width=width,
                height=height,
                sha256=sha256,
                dhash_int=dhash_int,
                dhash_hex=f"{dhash_int:016x}",
            )
        )

    # Prefer higher-resolution images first so sharper shots survive deduplication.
    inspected.sort(
        key=lambda item: (-(item.width * item.height), item.record.source_path)
    )

    kept: list[InspectableImage] = []
    seen_sha256: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []

    for candidate in inspected:
        if candidate.sha256 in seen_sha256:
            duplicates.append(
                (candidate.record.source_path, seen_sha256[candidate.sha256])
            )
            continue

        matched_kept_path: str | None = None
        for existing in kept:
            if (
                hamming_distance(candidate.dhash_int, existing.dhash_int)
                <= max_hamming_distance
            ):
                matched_kept_path = existing.record.source_path
                break

        if matched_kept_path is not None:
            duplicates.append((candidate.record.source_path, matched_kept_path))
            continue

        seen_sha256[candidate.sha256] = candidate.record.source_path
        kept.append(candidate)

    return DeduplicationResult(
        kept=kept,
        duplicates=duplicates,
        corrupt_files=corrupt_files,
    )
