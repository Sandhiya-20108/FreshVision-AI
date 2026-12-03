"""Create a stratified 80/20 train-validation split from the extracted dataset."""

from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

SOURCE_ROOT = Path(r"C:\Users\Sandhiya\Downloads\Original Image\Original Image")
TARGET_ROOT = Path("dataset")
TRAIN_RATIO = 0.8
RANDOM_SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_folder_metadata(folder_name: str) -> tuple[str, str]:
    """Return `(label, fruit)` from a folder name like `FreshApple` or `RottenBanana`."""
    if folder_name.startswith("Fresh"):
        return "fresh", folder_name[len("Fresh") :]
    if folder_name.startswith("Rotten"):
        return "rotten", folder_name[len("Rotten") :]
    raise ValueError(f"Unexpected folder name '{folder_name}'. Expected Fresh* or Rotten*.")


def prepare_dataset(
    source_root: Path = SOURCE_ROOT,
    target_root: Path = TARGET_ROOT,
    train_ratio: float = TRAIN_RATIO,
    seed: int = RANDOM_SEED,
) -> dict:
    """Copy a stratified 80/20 split into `dataset/{train,val}/{fresh,rotten}`."""
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source dataset folder not found: {source_root}")

    rng = random.Random(seed)
    counts: dict[str, dict[str, int]] = {
        "train": {"fresh": 0, "rotten": 0},
        "val": {"fresh": 0, "rotten": 0},
    }
    per_folder: dict[str, dict[str, int]] = defaultdict(dict)

    for split in ("train", "val"):
        for label in ("fresh", "rotten"):
            (target_root / split / label).mkdir(parents=True, exist_ok=True)

    subfolders = sorted(p for p in source_root.iterdir() if p.is_dir())
    if not subfolders:
        raise RuntimeError(f"No class subfolders found in {source_root}")

    for folder in subfolders:
        label, fruit = parse_folder_metadata(folder.name)
        images = sorted(
            f
            for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        rng.shuffle(images)

        split_idx = int(len(images) * train_ratio)
        train_files = images[:split_idx]
        val_files = images[split_idx:]

        for split_name, files in (("train", train_files), ("val", val_files)):
            dest_dir = target_root / split_name / label
            for src_file in files:
                # Prefix with source folder name to guarantee unique filenames across fruits.
                dest_name = f"{folder.name}_{src_file.name}"
                dest_path = dest_dir / dest_name
                if not dest_path.exists():
                    shutil.copy2(src_file, dest_path)
            counts[split_name][label] += len(files)
            per_folder[folder.name][split_name] = len(files)

        per_folder[folder.name]["label"] = label
        per_folder[folder.name]["fruit"] = fruit
        per_folder[folder.name]["total"] = len(images)

    summary = {
        "source_root": str(source_root),
        "target_root": str(target_root.resolve()),
        "random_seed": seed,
        "train_ratio": train_ratio,
        "split_counts": counts,
        "total_images": sum(counts["train"].values()) + sum(counts["val"].values()),
        "per_folder": dict(per_folder),
    }

    summary_path = target_root / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = prepare_dataset()
    print(json.dumps(result["split_counts"], indent=2))
    print(f"Total images copied/verified: {result['total_images']}")
