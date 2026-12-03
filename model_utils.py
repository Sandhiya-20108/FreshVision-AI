"""Shared model architecture, image validation, preprocessing, and inference utilities."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

MODEL_PATH = Path("models") / "freshvision_model.pth"
DEFAULT_CLASSES = ["fresh", "rotten"]
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_mobilenet_v2(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    """Create a MobileNetV2 classifier head adapted to `num_classes`."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def get_train_transform() -> transforms.Compose:
    """Return data-augmented transforms for training images."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    """Return deterministic preprocessing transforms for validation and inference."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def validate_and_load_image(file_obj: BinaryIO | Path | str) -> Image.Image:
    """Validate an uploaded file or path and return an RGB PIL Image.

    Raises:
        ValueError: If the file extension is unsupported or the image cannot be decoded.
    """
    filename = getattr(file_obj, "name", None)
    if filename is None and isinstance(file_obj, (str, Path)):
        filename = str(file_obj)

    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported file type '{ext}'. Please upload an image ({supported})."
            )

    try:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        with Image.open(file_obj) as img:
            img.verify()

        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        with Image.open(file_obj) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, PNG, WEBP, or BMP image."
        ) from exc


def load_trained_model(
    model_path: Path | str = MODEL_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, list[str]]:
    """Load a trained MobileNetV2 checkpoint from disk.

    Returns:
        A tuple of `(model, class_names)` ready for evaluation.

    Raises:
        FileNotFoundError: If `model_path` does not exist.
        ValueError: If the checkpoint format is invalid.
    """
    resolved_path = Path(model_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Trained model not found at '{resolved_path}'.")

    target_device = device or get_device()
    checkpoint = torch.load(resolved_path, map_location=target_device, weights_only=True)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint format in '{resolved_path}'. Expected 'model_state_dict'."
        )

    class_names = checkpoint.get("class_names", DEFAULT_CLASSES)
    if not isinstance(class_names, list) or len(class_names) < 2:
        raise ValueError("Checkpoint 'class_names' must be a list of at least 2 classes.")

    model = build_mobilenet_v2(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, class_names


def predict_image(
    model: nn.Module,
    image: Image.Image,
    class_names: list[str],
    device: torch.device | None = None,
) -> tuple[str, float, dict[str, float]]:
    """Run inference on an RGB PIL Image and return label, confidence, and all probabilities."""
    target_device = device or get_device()
    transform = get_eval_transform()
    input_tensor = transform(image).unsqueeze(0).to(target_device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

    prob_map = {name: float(prob) for name, prob in zip(class_names, probs)}
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    return class_names[best_idx], float(probs[best_idx]), prob_map
