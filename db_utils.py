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


def fetch_prediction_analytics(recent_limit: int = 10) -> tuple[dict[str, Any], str | None]:
    """Compute read-only analytics and recent statistics from MongoDB `prediction_history`."""
    empty_stats: dict[str, Any] = {
        "total_count": 0,
        "fresh_count": 0,
        "rotten_count": 0,
        "avg_confidence": 0.0,
        "recent_avg_confidence": 0.0,
        "latest_timestamp": None,
        "recent_records": [],
    }
    try:
        uri, db_name, history_col_name = _get_mongo_settings()
    except Exception as exc:
        return empty_stats, _sanitize_error(exc)

    client: MongoClient | None = None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        db = client[db_name]
        history_col = db[history_col_name]

        agg_pipeline = [
            {
                "$group": {
                    "_id": None,
                    "total_count": {"$sum": 1},
                    "fresh_count": {
                        "$sum": {"$cond": [{"$eq": ["$prediction", "fresh"]}, 1, 0]}
                    },
                    "rotten_count": {
                        "$sum": {"$cond": [{"$eq": ["$prediction", "rotten"]}, 1, 0]}
                    },
                    "avg_confidence": {"$avg": "$confidence_percent"},
                }
            }
        ]
        agg_results = list(history_col.aggregate(agg_pipeline))
        if not agg_results:
            return empty_stats, None

        summary = agg_results[0]
        recent_cursor = (
            history_col.find(
                {},
                {
                    "_id": 0,
                    "filename": 1,
                    "prediction": 1,
                    "confidence_percent": 1,
                    "predicted_at": 1,
                },
            )
            .sort("predicted_at", DESCENDING)
            .limit(recent_limit)
        )

        recent_records: list[dict[str, Any]] = []
        recent_conf_values: list[float] = []
        latest_ts: str | None = None

        for doc in recent_cursor:
            ts = doc.get("predicted_at")
            ts_str = (
                ts.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if isinstance(ts, datetime)
                else str(ts or "")
            )
            if latest_ts is None and ts_str:
                latest_ts = ts_str

            conf_val = float(doc.get("confidence_percent", 0.0) or 0.0)
            recent_conf_values.append(conf_val)
            recent_records.append(
                {
                    "Filename": doc.get("filename", ""),
                    "Prediction": str(doc.get("prediction", "")).capitalize(),
                    "Confidence (%)": round(conf_val, 2),
                    "Timestamp": ts_str,
                }
            )

        recent_avg = (
            round(sum(recent_conf_values) / len(recent_conf_values), 2)
            if recent_conf_values
            else 0.0
        )

        return (
            {
                "total_count": int(summary.get("total_count", 0)),
                "fresh_count": int(summary.get("fresh_count", 0)),
                "rotten_count": int(summary.get("rotten_count", 0)),
                "avg_confidence": round(float(summary.get("avg_confidence", 0.0) or 0.0), 2),
                "recent_avg_confidence": recent_avg,
                "latest_timestamp": latest_ts,
                "recent_records": recent_records,
            },
            None,
        )
    except Exception as exc:
        return empty_stats, _sanitize_error(exc)
    finally:
        if client is not None:
            client.close()
