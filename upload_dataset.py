"""Upload prepared FreshVision AI dataset images and metadata to MongoDB Atlas GridFS."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from gridfs import GridFS
from PIL import Image
from pymongo import ASCENDING, MongoClient

DATASET_ROOT = Path("dataset")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_fruit_from_filename(filename: str) -> str:
    """Extract fruit name from a prefixed filename like `FreshApple_001.jpg`."""
    prefix = filename.split("_", 1)[0]
    for marker in ("Fresh", "Rotten"):
        if prefix.startswith(marker):
            return prefix[len(marker) :] or "Unknown"
    return "Unknown"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file to support deduplication."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_mongo_client() -> tuple[MongoClient, str, str]:
    """Read MongoDB Atlas settings from environment variables without hard-coded secrets."""
    load_dotenv()
    uri = os.environ.get("MONGODB_URI", "").strip()
    if not uri:
        raise EnvironmentError(
            "MONGODB_URI is not set. Add it to your environment or a local .env file."
        )
    db_name = os.environ.get("MONGODB_DB", "freshvision_ai").strip() or "freshvision_ai"
    collection_name = (
        os.environ.get("MONGODB_COLLECTION", "dataset_images").strip() or "dataset_images"
    )
    client = MongoClient(uri, serverSelectionTimeoutMS=10000)
    return client, db_name, collection_name


def upload_dataset(dataset_root: Path = DATASET_ROOT) -> dict[str, int]:
    """Upload images from `dataset/{train,val}/{fresh,rotten}` to GridFS without duplicates."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    client, db_name, collection_name = get_mongo_client()
    try:
        client.admin.command("ping")
        db = client[db_name]
        fs = GridFS(db)
        metadata_col = db[collection_name]

        # Enforce uniqueness on (split, filename) and sha256 to prevent duplicate uploads.
        metadata_col.create_index(
            [("split", ASCENDING), ("filename", ASCENDING)], unique=True
        )
        metadata_col.create_index([("sha256", ASCENDING)])

        stats = {"uploaded": 0, "skipped_existing": 0, "total_scanned": 0}

        for split in ("train", "val"):
            for label in ("fresh", "rotten"):
                folder = dataset_root / split / label
                if not folder.is_dir():
                    continue

                for img_path in sorted(folder.iterdir()):
                    if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue

                    stats["total_scanned"] += 1
                    filename = img_path.name
                    sha256 = compute_sha256(img_path)

                    existing = metadata_col.find_one(
                        {"$or": [{"split": split, "filename": filename}, {"sha256": sha256}]},
                        {"_id": 1},
                    )
                    if existing is not None:
                        stats["skipped_existing"] += 1
                        continue

                    with Image.open(img_path) as img:
                        img_format = img.format or img_path.suffix.lstrip(".").upper()

                    fruit = parse_fruit_from_filename(filename)

                    with img_path.open("rb") as f:
                        gridfs_id = fs.put(
                            f,
                            filename=filename,
                            content_type=f"image/{img_format.lower()}",
                        )

                    metadata_col.insert_one(
                        {
                            "filename": filename,
                            "fruit": fruit,
                            "label": label,
                            "split": split,
                            "format": img_format,
                            "gridfs_id": gridfs_id,
                            "sha256": sha256,
                        }
                    )
                    stats["uploaded"] += 1

        return stats
    finally:
        client.close()


if __name__ == "__main__":
    try:
        result = upload_dataset()
        print(
            f"Upload complete | Scanned: {result['total_scanned']} | "
            f"Uploaded: {result['uploaded']} | Skipped duplicates: {result['skipped_existing']}"
        )
    except Exception as exc:
        print(f"MongoDB upload error: {exc}", file=sys.stderr)
        raise SystemExit(1)
