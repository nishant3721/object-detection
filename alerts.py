"""Alert persistence, cooldown throttling, snapshot saving, and optional webhooks."""

from __future__ import annotations

import csv
import logging
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import requests

from config import (
    ALERT_LOG_PATH,
    ALERTS_DIR,
    DEFAULT_ALERT_COOLDOWN_SEC,
    get_webhook_config,
)

logger = logging.getLogger(__name__)

ALERT_LOG_COLUMNS: list[str] = [
    "alert_id",
    "timestamp",
    "anomaly_type",
    "zone_name",
    "track_id",
    "people_in_zone",
    "confidence",
    "snapshot_path",
]

_CSV_LOCK = threading.Lock()


@dataclass
class AlertRecord:
    """Structured record persisted to alerts/alert_log.csv for each alert event."""

    alert_id: str
    timestamp: str
    anomaly_type: str
    zone_name: str
    track_id: str
    people_in_zone: int
    confidence: float
    snapshot_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "alert"


def send_telegram_alert(
    record: AlertRecord,
    snapshot_path: Path | None = None,
    timeout_sec: float = 5.0,
) -> bool:
    """Send an optional Telegram alert when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set.

    Skips silently (logging status) when unconfigured and never raises on network errors.
    """
    cfg = get_webhook_config()
    token = cfg["telegram_bot_token"]
    chat_id = cfg["telegram_chat_id"]
    if not token or not chat_id:
        logger.debug("Telegram webhook skipped: credentials not configured.")
        return False

    caption = (
        f"[ALERT] {record.anomaly_type}\n"
        f"ID: {record.alert_id}\n"
        f"Zone: {record.zone_name}\n"
        f"People in zone: {record.people_in_zone}\n"
        f"Track ID: {record.track_id or 'N/A'}\n"
        f"Confidence: {record.confidence:.2f}\n"
        f"Time: {record.timestamp}"
    )

    try:
        if snapshot_path and snapshot_path.exists():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            with snapshot_path.open("rb") as img_file:
                resp = requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": caption},
                    files={"photo": img_file},
                    timeout=timeout_sec,
                )
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            resp = requests.post(
                url,
                data={"chat_id": chat_id, "text": caption},
                timeout=timeout_sec,
            )

        if resp.ok:
            logger.info("Telegram alert sent for %s.", record.alert_id)
            return True
        logger.warning("Telegram alert failed with HTTP %d for %s.", resp.status_code, record.alert_id)
        return False
    except (requests.RequestException, OSError) as exc:
        # Log exception type only to avoid accidentally leaking bot token embedded in URLs.
        logger.warning("Telegram alert error (%s) for %s.", type(exc).__name__, record.alert_id)
        return False


def send_slack_alert(record: AlertRecord, timeout_sec: float = 5.0) -> bool:
    """Send an optional Slack incoming webhook alert when SLACK_WEBHOOK_URL is set.

    Skips silently (logging status) when unconfigured and never raises on network errors.
    """
    cfg = get_webhook_config()
    webhook_url = cfg["slack_webhook_url"]
    if not webhook_url:
        logger.debug("Slack webhook skipped: SLACK_WEBHOOK_URL not configured.")
        return False

    text = (
        f":rotating_light: *CCTV Anomaly Alert — {record.anomaly_type}*\n"
        f"• *Alert ID:* `{record.alert_id}`\n"
        f"• *Zone:* {record.zone_name}\n"
        f"• *People in Zone:* {record.people_in_zone}\n"
        f"• *Track ID:* {record.track_id or 'N/A'}\n"
        f"• *Confidence:* {record.confidence:.2f}\n"
        f"• *Timestamp:* {record.timestamp}"
    )

    try:
        resp = requests.post(webhook_url, json={"text": text}, timeout=timeout_sec)
        if resp.ok:
            logger.info("Slack alert sent for %s.", record.alert_id)
            return True
        logger.warning("Slack alert failed with HTTP %d for %s.", resp.status_code, record.alert_id)
        return False
    except (requests.RequestException, OSError) as exc:
        logger.warning("Slack alert error (%s) for %s.", type(exc).__name__, record.alert_id)
        return False


class AlertManager:
    """Handles alert cooldown gating, JPEG snapshot saving, CSV logging, and webhooks."""

    def __init__(
        self,
        alerts_dir: Path = ALERTS_DIR,
        csv_path: Path = ALERT_LOG_PATH,
        cooldown_sec: float = DEFAULT_ALERT_COOLDOWN_SEC,
        async_webhooks: bool = True,
    ) -> None:
        self.alerts_dir = Path(alerts_dir)
        self.csv_path = Path(csv_path)
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.async_webhooks = async_webhooks
        self._last_alert_time: dict[tuple[str, str, str], float] = {}
        self.suppressed_count: int = 0
        self.session_alert_count: int = 0

        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_csv_header()

    def _ensure_csv_header(self) -> None:
        with _CSV_LOCK:
            if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
                with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=ALERT_LOG_COLUMNS)
                    writer.writeheader()

    def reset_cooldowns(self) -> None:
        """Clear cooldown timers and session counters."""
        self._last_alert_time.clear()
        self.suppressed_count = 0
        self.session_alert_count = 0

    def _dispatch_webhooks(self, record: AlertRecord, snapshot_path: Path | None) -> None:
        def _send() -> None:
            send_telegram_alert(record, snapshot_path=snapshot_path)
            send_slack_alert(record)

        if self.async_webhooks:
            thread = threading.Thread(target=_send, daemon=True)
            thread.start()
        else:
            _send()

    def _write_snapshot(self, frame: np.ndarray, ts_dt: datetime, alert_id: str, anomaly_type: str) -> Path:
        filename = f"alert_{ts_dt.strftime('%Y%m%d_%H%M%S_%f')}_{_slugify(anomaly_type)}_{alert_id}.jpg"
        out_path = self.alerts_dir / filename
        ok = cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            logger.error("Failed to write alert snapshot to %s", out_path)
            raise OSError(f"cv2.imwrite failed for {out_path}")
        return out_path

    def _append_record(self, record: AlertRecord) -> None:
        self._ensure_csv_header()
        with _CSV_LOCK:
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=ALERT_LOG_COLUMNS)
                writer.writerow(record.to_dict())

    def trigger_alerts(
        self,
        annotated_frame: np.ndarray,
        anomaly_type: str,
        zone_name: str,
        people_in_zone: int,
        confidence: float,
        track_ids: list[int | None] | None = None,
        event_time: float | None = None,
        cooldown_sec: float | None = None,
    ) -> list[AlertRecord]:
        """Evaluate cooldown and persist alert snapshot + CSV row if allowed.

        Args:
            annotated_frame: Annotated BGR frame saved as JPEG evidence.
            anomaly_type: Human-readable anomaly label.
            zone_name: Configured zone name.
            people_in_zone: Number of people currently inside the polygon.
            confidence: Peak detection confidence among triggering detections.
            track_ids: Triggering ByteTrack IDs (or [None] for intrusion mode).
            event_time: Logical clock (e.g. frame_idx / fps for video files).
                Defaults to time.monotonic() for live camera/RTSP streams.
            cooldown_sec: Optional per-call cooldown override.
        """
        effective_cooldown = self.cooldown_sec if cooldown_sec is None else max(0.0, float(cooldown_sec))
        now_clock = time.monotonic() if event_time is None else float(event_time)

        # In intrusion mode track_ids is [None]; in loitering mode dedupe per unique track ID.
        if not track_ids:
            candidate_ids: list[str] = [""]
        else:
            seen: list[str] = []
            for tid in track_ids:
                val = str(tid) if tid is not None else ""
                if val not in seen:
                    seen.append(val)
            candidate_ids = seen

        emitted: list[AlertRecord] = []
        for tid_key in candidate_ids:
            cooldown_key = (anomaly_type, zone_name, tid_key)
            last_time = self._last_alert_time.get(cooldown_key)
            # Handle backward jump (e.g. video loop reset) gracefully
            if last_time is not None and 0.0 <= (now_clock - last_time) < effective_cooldown:
                self.suppressed_count += 1
                continue

            ts_dt = datetime.now()
            alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
            snapshot_path: Path | None = None
            snapshot_str = ""
            try:
                snapshot_path = self._write_snapshot(annotated_frame, ts_dt, alert_id, anomaly_type)
                try:
                    snapshot_str = str(snapshot_path.relative_to(self.alerts_dir.parent))
                except ValueError:
                    snapshot_str = str(snapshot_path)
            except OSError as exc:
                logger.error("Snapshot save failed for %s: %s", alert_id, exc)

            record = AlertRecord(
                alert_id=alert_id,
                timestamp=ts_dt.strftime("%Y-%m-%d %H:%M:%S"),
                anomaly_type=anomaly_type,
                zone_name=zone_name,
                track_id=tid_key,
                people_in_zone=int(people_in_zone),
                confidence=round(float(confidence), 3),
                snapshot_path=snapshot_str,
            )

            try:
                self._append_record(record)
            except OSError as exc:
                logger.error("Alert CSV append failed for %s: %s", alert_id, exc)

            self._last_alert_time[cooldown_key] = now_clock
            self.session_alert_count += 1
            emitted.append(record)
            self._dispatch_webhooks(record, snapshot_path=snapshot_path)

        return emitted


def load_alert_log(csv_path: Path = ALERT_LOG_PATH) -> pd.DataFrame:
    """Load alert_log.csv into a pandas DataFrame with guaranteed columns."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=ALERT_LOG_COLUMNS)

    try:
        df = pd.read_csv(csv_path, dtype={"track_id": str, "alert_id": str, "snapshot_path": str})
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.warning("Could not load alert log %s: %s", csv_path, exc)
        return pd.DataFrame(columns=ALERT_LOG_COLUMNS)

    for col in ALERT_LOG_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df["track_id"] = df["track_id"].fillna("").astype(str)
    df["snapshot_path"] = df["snapshot_path"].fillna("").astype(str)
    return df[ALERT_LOG_COLUMNS]


def clear_alert_history(alerts_dir: Path = ALERTS_DIR, csv_path: Path = ALERT_LOG_PATH) -> int:
    """Delete saved snapshot JPEGs and reset alert_log.csv header. Returns deleted file count."""
    removed = 0
    if alerts_dir.exists():
        for img_path in alerts_dir.glob("*.jpg"):
            try:
                img_path.unlink()
                removed += 1
            except OSError as exc:
                logger.warning("Failed to delete snapshot %s: %s", img_path, exc)

    with _CSV_LOCK:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ALERT_LOG_COLUMNS)
            writer.writeheader()
    return removed
