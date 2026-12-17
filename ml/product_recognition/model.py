"""CNN backbone construction, Apple Silicon MPS device selection, and checkpointing."""

from pathlib import Path
from typing import Any, Literal
import torch
from torch import nn
from torchvision import models

BackboneName = Literal["mobilenet_v3_small", "resnet18"]


def select_compute_device(preferred: str | None = None) -> torch.device:
    """Choose Apple Silicon MPS when available, else CPU (or explicit override)."""
    if preferred:
        return torch.device(preferred)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_product_classifier(
    *,
    num_classes: int,
    backbone: BackboneName = "mobilenet_v3_small",
    pretrained: bool = True,
    freeze_features: bool = False,
) -> nn.Module:
    """Instantiate a CNN product classifier from a torchvision backbone."""
    if num_classes < 2:
        raise ValueError("Product classifier requires at least 2 classes.")

    if backbone == "mobilenet_v3_small":
        weights = (
            models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
        model = models.mobilenet_v3_small(weights=weights)
        if freeze_features:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if freeze_features:
            for name, param in model.named_parameters():
                if not name.startswith("fc."):
                    param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported backbone '{backbone}'.")


def save_classifier_checkpoint(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    class_names: tuple[str, ...],
    backbone: BackboneName,
    image_size: int,
    metrics: dict[str, Any],
) -> Path:
    """Save trained weights and metadata needed for reproducible inference."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "class_names": list(class_names),
        "backbone": backbone,
        "image_size": image_size,
        "metrics": metrics,
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_classifier_checkpoint(
    checkpoint_path: Path,
    *,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trained product classifier checkpoint onto the target device."""
    target_device = device or select_compute_device()
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    class_names = tuple(checkpoint["class_names"])
    backbone: BackboneName = checkpoint["backbone"]

    model = build_product_classifier(
        num_classes=len(class_names),
        backbone=backbone,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, checkpoint
