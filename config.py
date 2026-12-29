"""Application configuration, paths, environment loading, and zone config helpers."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Core filesystem paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
ALERTS_DIR: Path = BASE_DIR / "alerts"

DEFAULT_VIDEO_PATH: Path = DATA_DIR / "test_cctv.mp4"
PREVIEW_FRAME_PATH: Path = DATA_DIR / "preview_frame.jpg"
ZONE_CONFIG_PATH: Path = BASE_DIR / "zone_config.json"
ALERT_LOG_PATH: Path = ALERTS_DIR / "alert_log.csv"

# Load environment variables from local .env if present
load_dotenv(BASE_DIR / ".env")

# Anomaly mode constants
ANOMALY_MODE_INTRUSION = "intrusion"
ANOMALY_MODE_LOITERING = "loitering"
VALID_ANOMALY_MODES = (ANOMALY_MODE_INTRUSION, ANOMALY_MODE_LOITERING)

ANOMALY_LABELS: dict[str, str] = {
    ANOMALY_MODE_INTRUSION: "Restricted-Zone Intrusion",
    ANOMALY_MODE_LOITERING: "Loitering",
}

# COCO class ID for person
PERSON_CLASS_ID = 0

# Default detection & alerting thresholds
DEFAULT_ZONE_NAME = "Restricted Work Zone"
DEFAULT_ZONE_FRACTIONS: list[list[float]] = [
    [0.28, 0.35],
    [0.72, 0.35],
    [0.78, 0.90],
    [0.22, 0.90],
]
DEFAULT_CONF_THRESHOLD = 0.35
DEFAULT_DWELL_SECONDS = 3.0
DEFAULT_FRAME_STRIDE = 6
DEFAULT_INFERENCE_SIZE = 416
DEFAULT_DISPLAY_WIDTH = 854
DEFAULT_JPEG_QUALITY = 75
DEFAULT_MODEL_PATH: str = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt").strip() or "yolov8n.pt"


def _parse_float_env(name: str, default: float, min_value: float = 0.0) -> float:
    """Safely parse a float environment variable with a fallback default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %.1f", name, raw, default)
        return default
    return max(min_value, value)


DEFAULT_ALERT_COOLDOWN_SEC: float = _parse_float_env("ALERT_COOLDOWN_SEC", 10.0, min_value=0.0)

# Webhook settings (optional, loaded from env only — never hardcoded)
def get_webhook_config() -> dict[str, str]:
    """Return current webhook environment configuration."""
    return {
        "telegram_bot_token": os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        "telegram_chat_id": os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        "slack_webhook_url": os.getenv("SLACK_WEBHOOK_URL", "").strip(),
    }


def get_webhook_status() -> dict[str, bool]:
    """Return boolean readiness flags for optional webhook integrations."""
    cfg = get_webhook_config()
    return {
        "telegram": bool(cfg["telegram_bot_token"] and cfg["telegram_chat_id"]),
        "slack": bool(cfg["slack_webhook_url"]),
    }


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)


def clamp_fraction(value: float) -> float:
    """Clamp a normalized coordinate value into [0.0, 1.0]."""
    return round(float(max(0.0, min(1.0, value))), 4)


def validate_zone_fractions(raw_points: Any) -> list[list[float]]:
    """Validate and normalize a polygon coordinate list into [[x, y], ...].

    Raises ValueError if fewer than 3 valid coordinate pairs are supplied.
    """
    if not isinstance(raw_points, (list, tuple)):
        raise ValueError("ZONE_FRACTIONS must be a list of [x, y] coordinate pairs.")

    cleaned: list[list[float]] = []
    for idx, pt in enumerate(raw_points):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Point at index {idx} must have exactly two values [x, y].")
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Point at index {idx} contains non-numeric coordinates.") from exc
        cleaned.append([clamp_fraction(x), clamp_fraction(y)])

    if len(cleaned) < 3:
        raise ValueError("A zone polygon requires at least 3 vertices (4+ recommended).")
    return cleaned


def default_zone_config() -> dict[str, Any]:
    """Return default zone configuration payload."""
    return {
        "zone_name": DEFAULT_ZONE_NAME,
        "ZONE_FRACTIONS": [list(pt) for pt in DEFAULT_ZONE_FRACTIONS],
        "confidence_threshold": DEFAULT_CONF_THRESHOLD,
        "cooldown_sec": DEFAULT_ALERT_COOLDOWN_SEC,
        "dwell_seconds": DEFAULT_DWELL_SECONDS,
        "default_mode": ANOMALY_MODE_INTRUSION,
    }


def load_zone_config(path: Path = ZONE_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate zone configuration JSON, falling back cleanly to defaults."""
    defaults = default_zone_config()
    if not path.exists():
        logger.warning("Zone config %s not found; using defaults.", path)
        return defaults

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Failed to read zone config %s (%s); using defaults.", path, exc)
        return defaults

    if not isinstance(raw, dict):
        logger.error("Zone config %s is not a JSON object; using defaults.", path)
        return defaults

    config = dict(defaults)
    zone_name = raw.get("zone_name")
    if isinstance(zone_name, str) and zone_name.strip():
        config["zone_name"] = zone_name.strip()

    fractions_raw = raw.get("ZONE_FRACTIONS", raw.get("zone_fractions"))
    if fractions_raw is not None:
        try:
            config["ZONE_FRACTIONS"] = validate_zone_fractions(fractions_raw)
        except ValueError as exc:
            logger.warning("Invalid ZONE_FRACTIONS in %s (%s); using defaults.", path, exc)

    for key, low, high in (
        ("confidence_threshold", 0.05, 0.95),
        ("cooldown_sec", 0.0, 300.0),
        ("dwell_seconds", 0.5, 120.0),
    ):
        val = raw.get(key)
        if val is not None:
            try:
                config[key] = round(float(max(low, min(high, float(val)))), 2)
            except (TypeError, ValueError):
                logger.warning("Invalid numeric value for %s in %s; keeping default.", key, path)

    mode = raw.get("default_mode")
    if isinstance(mode, str) and mode.strip().lower() in VALID_ANOMALY_MODES:
        config["default_mode"] = mode.strip().lower()

    return config


def save_zone_config(config_data: dict[str, Any], path: Path = ZONE_CONFIG_PATH) -> Path:
    """Validate and atomically write zone configuration JSON to disk."""
    merged = default_zone_config()
    if "zone_name" in config_data and str(config_data["zone_name"]).strip():
        merged["zone_name"] = str(config_data["zone_name"]).strip()

    fractions_raw = config_data.get("ZONE_FRACTIONS", config_data.get("zone_fractions"))
    merged["ZONE_FRACTIONS"] = validate_zone_fractions(fractions_raw)

    if "confidence_threshold" in config_data:
        merged["confidence_threshold"] = round(
            float(max(0.05, min(0.95, float(config_data["confidence_threshold"])))), 2
        )
    if "cooldown_sec" in config_data:
        merged["cooldown_sec"] = round(
            float(max(0.0, min(300.0, float(config_data["cooldown_sec"])))), 2
        )
    if "dwell_seconds" in config_data:
        merged["dwell_seconds"] = round(
            float(max(0.5, min(120.0, float(config_data["dwell_seconds"])))), 2
        )
    if "default_mode" in config_data:
        mode = str(config_data["default_mode"]).strip().lower()
        merged["default_mode"] = mode if mode in VALID_ANOMALY_MODES else ANOMALY_MODE_INTRUSION

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".zone_cfg_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(merged, tmp_file, indent=2)
            tmp_file.write("\n")
        os.replace(tmp_name, path)
    except OSError:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return path


def scale_polygon(
    zone_fractions: list[list[float]],
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """Convert normalized polygon coordinates into clamped int32 pixel points."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(f"Invalid frame dimensions: {frame_width}x{frame_height}")

    points = [
        [
            int(round(max(0.0, min(1.0, x)) * (frame_width - 1))),
            int(round(max(0.0, min(1.0, y)) * (frame_height - 1))),
        ]
        for x, y in zone_fractions
    ]
    return np.array(points, dtype=np.int32)
