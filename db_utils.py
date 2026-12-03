"""Non-destructive MongoDB Atlas helpers for saving and reading prediction history."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from gridfs import GridFS
from pymongo import DESCENDING, MongoClient

DEFAULT_DB_NAME = "freshvision_ai"
DEFAULT_DATASET_COLLECTION = "dataset_images"
DEFAULT_HISTORY_COLLECTION = "prediction_history"


def _sanitize_error(exc: Exception) -> str:
    """Return a safe error description without leaking connection strings or credentials."""
    msg = str(exc)
    if "@" in msg:
        msg = msg.split("@")[-1]
    return f"{type(exc).__name__}: {msg}"


def _get_config_value(key: str, default: str = "") -> str:
    """Read a config value from environment/.env first, then top-level Streamlit Secrets."""
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        # Running outside Streamlit or no secrets.toml configured.
        pass

    return default


def _get_mongo_settings() -> tuple[str, str, str]:
    """Load MongoDB Atlas URI, database name, and history collection safely."""
    load_dotenv()
    uri = _get_config_value("MONGODB_URI")
    if not uri:
        raise EnvironmentError(
            "MONGODB_URI is not configured in environment, .env, or Streamlit Secrets."
        )
    db_name = _get_config_value("MONGODB_DB", DEFAULT_DB_NAME) or DEFAULT_DB_NAME
    # Keep dataset collection key supported without altering prediction history collection.
    _ = _get_config_value("MONGODB_COLLECTION", DEFAULT_DATASET_COLLECTION)
    history_col = (
        _get_config_value("MONGODB_HISTORY_COLLECTION", DEFAULT_HISTORY_COLLECTION)
        or DEFAULT_HISTORY_COLLECTION
    )
    return uri, db_name, history_col


def save_prediction_record(
    *,
    filename: str,
    image_bytes: bytes,
    image_format: str,
    prediction: str,
    confidence: float,
    probabilities: dict[str, float],
    fruit_class: str | None = None,
) -> tuple[bool, str]:
    """Save a prediction record and deduplicated image reference to MongoDB Atlas.

    Never raises on database errors so UI predictions keep working if MongoDB is offline.
    """
    try:
        uri, db_name, history_col_name = _get_mongo_settings()
    except Exception as exc:
        return False, _sanitize_error(exc)

    client: MongoClient | None = None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        db = client[db_name]
        fs = GridFS(db)
        history_col = db[history_col_name]

        sha256 = hashlib.sha256(image_bytes).hexdigest()
        existing_file = db["fs.files"].find_one({"metadata.sha256": sha256}, {"_id": 1})
        if existing_file is not None:
            gridfs_id = existing_file["_id"]
        else:
            gridfs_id = fs.put(
                image_bytes,
                filename=filename,
                content_type=f"image/{image_format.lower()}",
                metadata={"sha256": sha256, "source": "streamlit_prediction"},
            )

        doc: dict[str, Any] = {
            "filename": filename,
            "fruit_class": fruit_class or "Not specified (Fresh/Rotten model)",
            "prediction": prediction.lower(),
            "confidence_percent": round(float(confidence) * 100.0, 2),
            "probabilities": {
                k: round(float(v) * 100.0, 2) for k, v in probabilities.items()
            },
            "image_format": image_format.upper(),
            "file_size_bytes": len(image_bytes),
            "image_sha256": sha256,
            "gridfs_id": gridfs_id,
            "predicted_at": datetime.now(timezone.utc),
        }
        history_col.insert_one(doc)
        return True, "Saved prediction to MongoDB Atlas."
    except Exception as exc:
        return False, _sanitize_error(exc)
    finally:
        if client is not None:
            client.close()


def fetch_prediction_history(limit: int = 20) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch recent prediction history records from MongoDB Atlas."""
    try:
        uri, db_name, history_col_name = _get_mongo_settings()
    except Exception as exc:
        return [], _sanitize_error(exc)

    client: MongoClient | None = None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        db = client[db_name]
        history_col = db[history_col_name]

        cursor = (
            history_col.find(
                {},
                {
                    "_id": 0,
                    "filename": 1,
                    "fruit_class": 1,
                    "prediction": 1,
                    "confidence_percent": 1,
                    "predicted_at": 1,
                    "gridfs_id": 1,
                },
            )
            .sort("predicted_at", DESCENDING)
            .limit(limit)
        )

        rows: list[dict[str, Any]] = []
        for doc in cursor:
            ts = doc.get("predicted_at")
            ts_str = (
                ts.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if isinstance(ts, datetime)
                else str(ts or "")
            )
            rows.append(
                {
                    "Filename": doc.get("filename", ""),
                    "Prediction": str(doc.get("prediction", "")).capitalize(),
                    "Confidence (%)": doc.get("confidence_percent", 0.0),
                    "Fruit Class": doc.get("fruit_class", "Not specified"),
                    "GridFS ID": str(doc.get("gridfs_id", "")),
                    "Timestamp": ts_str,
                }
            )
        return rows, None
    except Exception as exc:
        return [], _sanitize_error(exc)
    finally:
        if client is not None:
            client.close()
