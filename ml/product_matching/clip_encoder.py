"""OpenCLIP image/text embedding extractor and cosine similarity helpers."""

from functools import lru_cache
from pathlib import Path
from typing import Any
import numpy as np
import open_clip
from PIL import Image, ImageOps
import torch

from ml.product_recognition.model import select_compute_device

DEFAULT_CLIP_MODEL = "ViT-B-32"
DEFAULT_CLIP_PRETRAINED = "laion2b_s34b_b79k"


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity (A · B) / (||A|| ||B||) safely."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize 1D or 2D embedding arrays row-wise."""
    if vectors.ndim == 1:
        norm = float(np.linalg.norm(vectors))
        return vectors / norm if norm > 0.0 else vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return vectors / safe_norms


def compute_pair_features(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Compute scale-invariant geometric comparison features for an embedding pair."""
    a = l2_normalize(np.asarray(emb_a, dtype=np.float32))
    b = l2_normalize(np.asarray(emb_b, dtype=np.float32))
    diff = np.abs(a - b)
    cos_sim = cosine_similarity(a, b)
    l2_dist = float(np.linalg.norm(a - b))
    l1_dist = float(np.sum(diff))
    return np.array(
        [
            cos_sim,
            l2_dist,
            l1_dist,
            float(np.mean(diff)),
            float(np.std(diff)),
            float(np.max(diff)),
        ],
        dtype=np.float32,
    )


def build_product_description(
    *,
    product_name: str | None = None,
    brand: str | None = None,
    colour: str | None = None,
    category: str | None = None,
) -> str:
    """Build a normalized text prompt describing the ordered product."""
    parts = [
        part.strip()
        for part in (brand, colour, product_name, category)
        if part and part.strip() and part.strip().lower() != "other"
    ]
    if not parts:
        return "e-commerce consumer electronics product"
    return f"a product photo of {' '.join(parts)}"


@lru_cache(maxsize=2)
def load_clip_components(
    model_name: str = DEFAULT_CLIP_MODEL,
    pretrained: str | None = DEFAULT_CLIP_PRETRAINED,
    device_str: str | None = None,
) -> tuple[Any, Any, Any, torch.device]:
    """Load and cache OpenCLIP model, preprocess transform, and tokenizer."""
    device = select_compute_device(device_str)
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=device,
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, preprocess, tokenizer, device


class ClipEmbedder:
    """Extracts L2-normalized CLIP embeddings for images and text queries."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_CLIP_MODEL,
        pretrained: str | None = DEFAULT_CLIP_PRETRAINED,
        device_str: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.model, self.preprocess, self.tokenizer, self.device = load_clip_components(
            model_name, pretrained, device_str
        )

    def encode_pil_images(
        self, images: list[Image.Image], *, batch_size: int = 16
    ) -> np.ndarray:
        """Encode in-memory PIL images into L2-normalized float32 embeddings."""
        if not images:
            return np.empty((0, 0), dtype=np.float32)

        all_embeddings: list[np.ndarray] = []
        for idx in range(0, len(images), batch_size):
            batch_imgs = images[idx : idx + batch_size]
            tensors = [
                self.preprocess(ImageOps.exif_transpose(img).convert("RGB"))
                for img in batch_imgs
            ]
            batch_tensor = torch.stack(tensors).to(self.device)
            with torch.no_grad():
                features = self.model.encode_image(batch_tensor)
                features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            all_embeddings.append(features.cpu().numpy().astype(np.float32))

        return np.vstack(all_embeddings)

    def encode_images(
        self, image_paths: list[Path], *, batch_size: int = 16
    ) -> np.ndarray:
        """Encode image files into L2-normalized float32 embeddings."""
        if not image_paths:
            return np.empty((0, 0), dtype=np.float32)

        loaded: list[Image.Image] = []
        for path in image_paths:
            with Image.open(path) as img:
                loaded.append(ImageOps.exif_transpose(img).convert("RGB"))
        return self.encode_pil_images(loaded, batch_size=batch_size)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode product text descriptions into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return features.cpu().numpy().astype(np.float32)
