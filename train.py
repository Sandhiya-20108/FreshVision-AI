"""Train a MobileNetV2 Fresh vs. Rotten food classifier using transfer learning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from model_utils import (
    MODEL_PATH,
    build_mobilenet_v2,
    get_device,
    get_eval_transform,
    get_train_transform,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(
        description="Train FreshVision AI MobileNetV2 model on Fresh vs Rotten images."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"), help="Root dataset folder.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=MODEL_PATH,
        help="Path to save the best trained model checkpoint.",
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Unfreeze the MobileNetV2 backbone instead of training only the classifier head.",
    )
    return parser.parse_args()


def load_datasets(data_dir: Path) -> tuple[ImageFolder, ImageFolder]:
    """Validate dataset folders and return train and validation ImageFolder datasets."""
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected '{train_dir}' and '{val_dir}' directories. "
            "Place images inside 'fresh' and 'rotten' subfolders."
        )

    train_dataset = ImageFolder(root=train_dir, transform=get_train_transform())
    val_dataset = ImageFolder(root=val_dir, transform=get_eval_transform())

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError(
            "Dataset folders are empty. Add images to "
            "'dataset/train/fresh', 'dataset/train/rotten', "
            "'dataset/val/fresh', and 'dataset/val/rotten'."
        )

    if train_dataset.classes != val_dataset.classes:
        raise ValueError(
            f"Class mismatch between train {train_dataset.classes} and val {val_dataset.classes}."
        )

    return train_dataset, val_dataset


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return `(avg_loss, accuracy)`."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def main() -> int:
    """Train the model and save the checkpoint with the highest validation accuracy."""
    args = parse_args()

    try:
        train_dataset, val_dataset = load_datasets(args.data_dir)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 1

    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes: {train_dataset.classes}")
    print(f"Training images: {len(train_dataset)} | Validation images: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = build_mobilenet_v2(num_classes=len(train_dataset.classes), pretrained=True)
    if not args.fine_tune:
        for param in model.features.parameters():
            param.requires_grad = False

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": train_dataset.classes,
                    "val_accuracy": best_val_acc,
                },
                args.output,
            )
            print(f"  -> Saved best model to '{args.output}' (Val Acc: {best_val_acc:.2%})")

    print(f"Training complete. Best validation accuracy: {best_val_acc:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
