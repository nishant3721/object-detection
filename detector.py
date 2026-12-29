"""YOLOv8 person detection, tracking, polygon zone testing, and frame annotation engine."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    ANOMALY_LABELS,
    ANOMALY_MODE_INTRUSION,
    ANOMALY_MODE_LOITERING,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_DWELL_SECONDS,
    DEFAULT_INFERENCE_SIZE,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MODEL_PATH,
    PERSON_CLASS_ID,
    scale_polygon,
)

logger = logging.getLogger(__name__)

# BGR color palette tailored for a modern security-ops overlay
COLOR_GREEN = (129, 185, 16)       # Emerald (#10b981)
COLOR_GREEN_DARK = (72, 118, 22)
COLOR_RED = (68, 68, 239)          # Crimson (#ef4444)
COLOR_RED_DARK = (38, 38, 170)
COLOR_AMBER = (11, 158, 245)       # Amber (#f59e0b)
COLOR_CYAN = (232, 184, 56)        # Sky/Cyan (#38b8e8)
COLOR_BG_DARK = (25, 15, 11)       # Slate dark (#0b0f19)
COLOR_TEXT = (248, 250, 252)       # Crisp white (#f8fafc)
COLOR_TEXT_MUTED = (203, 213, 225) # Slate light (#cbd5e1)


@dataclass
class PersonDetection:
    """Single detected person record for one frame."""

    bbox: tuple[int, int, int, int]
    confidence: float
    foot_point: tuple[int, int]
    in_zone: bool
    track_id: int | None = None
    dwell_seconds: float = 0.0
    is_loitering: bool = False


@dataclass
class DetectionResult:
    """Structured output of processing a single video frame."""

    annotated_frame: np.ndarray
    people_detected: int
    people_in_zone: int
    is_alert: bool
    anomaly_type: str
    alert_reason: str
    trigger_track_ids: list[int | None] = field(default_factory=list)
    max_confidence: float = 0.0
    detections: list[PersonDetection] = field(default_factory=list)
    fps: float = 0.0


def load_yolo_model(model_path: str = DEFAULT_MODEL_PATH) -> YOLO:
    """Load and return a YOLOv8 model (auto-downloads weights if absent)."""
    logger.info("Loading YOLOv8 model from %s", model_path)
    return YOLO(model_path)


def resize_for_processing(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale wide frames proportionally to speed up CPU inference and streaming."""
    if max_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    new_h = max(1, int(round(h * (max_width / w))))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_LINEAR)


def encode_jpeg_bytes(frame: np.ndarray, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """Encode a BGR frame to compact JPEG bytes (much faster/smaller than PNG in Streamlit)."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame.")
    return buf.tobytes()


def draw_zone_overlay(
    frame: np.ndarray,
    polygon: np.ndarray,
    zone_name: str,
    is_alert: bool = False,
    fill_alpha: float | None = None,
) -> np.ndarray:
    """Draw a translucent zone polygon with border, vertices, and label pill using ROI blending."""
    h, w = frame.shape[:2]
    scale = max(0.45, min(1.05, w / 960.0))
    color = COLOR_RED if is_alert else COLOR_GREEN
    alpha = fill_alpha if fill_alpha is not None else (0.28 if is_alert else 0.18)

    # Blend only within the polygon's tight bounding ROI to avoid full-frame copies
    px1 = max(0, int(np.min(polygon[:, 0])))
    py1 = max(0, int(np.min(polygon[:, 1])))
    px2 = min(w, int(np.max(polygon[:, 0])) + 1)
    py2 = min(h, int(np.max(polygon[:, 1])) + 1)
    if px2 > px1 and py2 > py1:
        roi = frame[py1:py2, px1:px2]
        roi_overlay = roi.copy()
        shifted_poly = polygon - np.array([px1, py1], dtype=np.int32)
        cv2.fillPoly(roi_overlay, [shifted_poly], color)
        cv2.addWeighted(roi_overlay, alpha, roi, 1.0 - alpha, 0, roi)

    thickness = max(2, int(round(2.5 * scale)))
    cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

    for px, py in polygon:
        cv2.circle(frame, (int(px), int(py)), max(3, int(round(4 * scale))), color, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(px), int(py)), max(4, int(round(6 * scale))), COLOR_BG_DARK, 1, cv2.LINE_AA)

    # Position zone label neatly near the top-leftmost vertex
    label_text = zone_name.upper() if zone_name else "RESTRICTED ZONE"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.56 * scale
    text_thick = max(1, int(round(1.6 * scale)))
    (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, text_thick)

    top_idx = int(np.argmin(polygon[:, 1]))
    anchor_x = int(polygon[top_idx][0])
    anchor_y = int(polygon[top_idx][1]) - 10

    pad_x = int(round(8 * scale))
    pad_y = int(round(5 * scale))
    box_w = tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    # Clamp label box cleanly within frame and below top status bar
    min_top = max(38, int(h * 0.068)) + 6
    x1 = max(6, min(w - box_w - 6, anchor_x))
    y2 = max(min_top + box_h, min(h - 6, anchor_y))
    y1 = y2 - box_h
    x2 = min(w, x1 + box_w)

    if x2 > x1 and y2 > y1:
        pill_roi = frame[y1:y2, x1:x2]
        pill_bg = np.full_like(pill_roi, COLOR_BG_DARK, dtype=np.uint8)
        cv2.addWeighted(pill_bg, 0.80, pill_roi, 0.20, 0, pill_roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        label_text,
        (x1 + pad_x, y2 - pad_y - baseline + 1),
        font,
        font_scale,
        COLOR_TEXT,
        text_thick,
        cv2.LINE_AA,
    )
    return frame


def draw_zone_preview(
    frame: np.ndarray,
    zone_fractions: list[list[float]],
    zone_name: str,
) -> np.ndarray:
    """Render a clean zone-only preview frame (used in Settings and idle states)."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    polygon = scale_polygon(zone_fractions, w, h)
    draw_zone_overlay(canvas, polygon, zone_name, is_alert=False, fill_alpha=0.22)

    scale = max(0.45, min(1.0, w / 960.0))
    bar_h = max(34, int(h * 0.06))
    bar_roi = canvas[0:bar_h, 0:w]
    bar_bg = np.full_like(bar_roi, COLOR_BG_DARK, dtype=np.uint8)
    cv2.addWeighted(bar_bg, 0.82, bar_roi, 0.18, 0, bar_roi)
    cv2.line(canvas, (0, bar_h), (w, bar_h), (51, 65, 85), 1)
    cv2.putText(
        canvas,
        f"ZONE PREVIEW  |  {w}x{h}  |  {len(zone_fractions)} vertices",
        (14, int(bar_h * 0.65)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52 * scale,
        COLOR_TEXT_MUTED,
        max(1, int(round(1.4 * scale))),
        cv2.LINE_AA,
    )
    return canvas


def _draw_status_bar(
    frame: np.ndarray,
    fps: float,
    people_detected: int,
    people_in_zone: int,
    mode: str,
    is_alert: bool,
) -> None:
    """Draw a compact security-ops top status bar with NORMAL / ALERT badge."""
    h, w = frame.shape[:2]
    scale = max(0.45, min(1.05, w / 960.0))
    bar_h = max(38, int(h * 0.068))

    bar_roi = frame[0:bar_h, 0:w]
    bar_bg = np.full_like(bar_roi, COLOR_BG_DARK, dtype=np.uint8)
    cv2.addWeighted(bar_bg, 0.86, bar_roi, 0.14, 0, bar_roi)

    accent = COLOR_RED if is_alert else COLOR_GREEN
    cv2.line(frame, (0, bar_h), (w, bar_h), accent, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.60 * scale
    thick = max(1, int(round(1.6 * scale)))
    mode_short = "Loitering" if mode == ANOMALY_MODE_LOITERING else "Intrusion"
    status_line = (
        f"FPS: {fps:4.1f}  |  People: {people_detected}  |  "
        f"In Zone: {people_in_zone}  |  Mode: {mode_short}"
    )
    text_y = int(bar_h * 0.66)
    cv2.putText(
        frame,
        status_line,
        (max(10, int(14 * scale)), text_y),
        font,
        font_scale,
        COLOR_TEXT,
        thick,
        cv2.LINE_AA,
    )

    # Right-aligned NORMAL / ALERT badge
    badge_text = "ALERT" if is_alert else "NORMAL"
    badge_font_scale = 0.62 * scale
    badge_thick = max(2, int(round(2.0 * scale)))
    (bw, bh), _ = cv2.getTextSize(badge_text, font, badge_font_scale, badge_thick)
    pad_x = max(10, int(round(14 * scale)))
    pad_y = max(4, int(round(6 * scale)))
    bx2 = w - max(10, int(14 * scale))
    bx1 = bx2 - (bw + 2 * pad_x)
    by1 = max(4, (bar_h - (bh + 2 * pad_y)) // 2)
    by2 = min(bar_h - 4, by1 + bh + 2 * pad_y)

    cv2.rectangle(frame, (bx1, by1), (bx2, by2), accent, -1, cv2.LINE_AA)
    text_x = bx1 + pad_x
    text_by = by1 + ((by2 - by1) + bh) // 2 - 1
    cv2.putText(
        frame,
        badge_text,
        (text_x, text_by),
        font,
        badge_font_scale,
        COLOR_TEXT,
        badge_thick,
        cv2.LINE_AA,
    )


def _draw_person_box(
    frame: np.ndarray,
    det: PersonDetection,
    mode: str,
) -> None:
    """Draw bounding box, corner ticks, foot-point marker, and label pill."""
    h, w = frame.shape[:2]
    scale = max(0.45, min(1.05, w / 960.0))
    x1, y1, x2, y2 = det.bbox
    cx, fy = det.foot_point

    if mode == ANOMALY_MODE_LOITERING:
        if det.is_loitering:
            color = COLOR_RED
        elif det.in_zone:
            color = COLOR_AMBER
        else:
            color = COLOR_CYAN
    else:
        color = COLOR_RED if det.in_zone else COLOR_CYAN

    thickness = max(2, int(round(2.0 * scale)))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, thickness - 1), cv2.LINE_AA)

    # Crisp corner brackets
    corner = max(8, min(18, int(round(min(x2 - x1, y2 - y1) * 0.22))))
    for (px, py, dx, dy) in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(frame, (px, py), (px + dx * corner, py), color, thickness + 1, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * corner), color, thickness + 1, cv2.LINE_AA)

    # Bottom-center foot-point indicator tested against the zone polygon
    dot_r = max(4, int(round(5 * scale)))
    cv2.circle(frame, (cx, fy), dot_r + 2, COLOR_BG_DARK, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, fy), dot_r, color, -1, cv2.LINE_AA)

    # Build readable label
    if mode == ANOMALY_MODE_LOITERING:
        id_part = f"ID #{det.track_id}" if det.track_id is not None else "ID ?"
        if det.in_zone:
            label = f"{id_part} {det.confidence:.2f} | {det.dwell_seconds:.1f}s"
        else:
            label = f"{id_part} {det.confidence:.2f}"
    else:
        tag = "INTRUDER" if det.in_zone else "Person"
        label = f"{tag} {det.confidence:.2f}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.54 * scale
    text_thick = max(1, int(round(1.6 * scale)))
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thick)
    pad_x = max(4, int(round(6 * scale)))
    pad_y = max(3, int(round(4 * scale)))
    min_top = max(38, int(h * 0.068)) + 2

    lx1 = max(2, min(w - tw - 2 * pad_x - 2, x1))
    ly2 = y1 - 3 if y1 - (th + baseline + 2 * pad_y + 3) >= min_top else min(h - 2, y1 + th + baseline + 2 * pad_y + 2)
    ly1 = max(min_top, ly2 - (th + baseline + 2 * pad_y))
    lx2 = lx1 + tw + 2 * pad_x

    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        label,
        (lx1 + pad_x, ly2 - pad_y - baseline + 1),
        font,
        font_scale,
        COLOR_BG_DARK if color == COLOR_AMBER else COLOR_TEXT,
        text_thick,
        cv2.LINE_AA,
    )


class ZoneDetector:
    """Modular person detector and zone-anomaly evaluator backed by YOLOv8."""

    def __init__(
        self,
        model: YOLO,
        grace_period_sec: float = 1.0,
    ) -> None:
        self.model = model
        self.grace_period_sec = grace_period_sec
        self._zone_enter_times: dict[int, float] = {}
        self._last_seen_in_zone: dict[int, float] = {}
        self._last_frame_perf: float | None = None
        self._smoothed_fps: float = 0.0
        self._last_timestamp: float | None = None

    def reset_tracking(self) -> None:
        """Reset ByteTrack state and per-ID dwell timers (call on loop/source switch)."""
        self._zone_enter_times.clear()
        self._last_seen_in_zone.clear()
        self._last_timestamp = None
        self._last_frame_perf = None

        try:
            predictor = getattr(self.model, "predictor", None)
            trackers = getattr(predictor, "trackers", None) if predictor is not None else None
            if trackers:
                for tracker in trackers:
                    if hasattr(tracker, "reset"):
                        tracker.reset()
        except Exception as exc:  # pragma: no cover - defensive for ultralytics internals
            logger.debug("Could not reset tracker state cleanly: %s", exc)

    def _update_fps(self) -> float:
        now = time.perf_counter()
        if self._last_frame_perf is not None:
            dt = max(1e-6, now - self._last_frame_perf)
            inst_fps = 1.0 / dt
            if self._smoothed_fps <= 0.0:
                self._smoothed_fps = inst_fps
            else:
                self._smoothed_fps = 0.8 * self._smoothed_fps + 0.2 * inst_fps
        self._last_frame_perf = now
        return self._smoothed_fps

    def _prune_stale_tracks(self, current_time: float) -> None:
        stale_ids = [
            tid
            for tid, last_seen in self._last_seen_in_zone.items()
            if (current_time - last_seen) > self.grace_period_sec
        ]
        for tid in stale_ids:
            self._zone_enter_times.pop(tid, None)
            self._last_seen_in_zone.pop(tid, None)

    def _run_inference(
        self,
        frame: np.ndarray,
        mode: str,
        conf_threshold: float,
        imgsz: int = DEFAULT_INFERENCE_SIZE,
    ) -> Any:
        if mode == ANOMALY_MODE_LOITERING:
            return self.model.track(
                source=frame,
                classes=[PERSON_CLASS_ID],
                conf=conf_threshold,
                imgsz=imgsz,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )
        return self.model.predict(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=conf_threshold,
            imgsz=imgsz,
            verbose=False,
        )

    def process_frame(
        self,
        frame: np.ndarray,
        zone_fractions: list[list[float]],
        zone_name: str,
        mode: str = ANOMALY_MODE_INTRUSION,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        dwell_seconds: float = DEFAULT_DWELL_SECONDS,
        timestamp_sec: float | None = None,
        imgsz: int = DEFAULT_INFERENCE_SIZE,
    ) -> DetectionResult:
        """Analyze one BGR frame, evaluate zone anomalies, and return annotated output.

        Args:
            frame: Input BGR frame from OpenCV.
            zone_fractions: Normalized polygon vertices [[x, y], ...] in [0.0, 1.0].
            zone_name: Display name for the monitored polygon zone.
            mode: Either "intrusion" (immediate) or "loitering" (ByteTrack dwell time).
            conf_threshold: Minimum YOLOv8 confidence score for person detections.
            dwell_seconds: Seconds inside the zone before loitering alert triggers.
            timestamp_sec: Optional logical clock (e.g. frame_idx / source_fps for files).
                Uses time.monotonic() when omitted (ideal for live webcams/RTSP).
        """
        if frame is None or frame.size == 0:
            raise ValueError("Received empty frame for detection.")

        h, w = frame.shape[:2]
        polygon = scale_polygon(zone_fractions, w, h)
        current_time = time.monotonic() if timestamp_sec is None else float(timestamp_sec)

        # Auto-reset dwell timers if logical video clock jumped backward (e.g. loop/seek)
        if self._last_timestamp is not None and current_time < self._last_timestamp:
            self._zone_enter_times.clear()
            self._last_seen_in_zone.clear()
        self._last_timestamp = current_time

        results = self._run_inference(frame, mode=mode, conf_threshold=conf_threshold, imgsz=imgsz)
        detections: list[PersonDetection] = []
        active_zone_ids: set[int] = set()

        result = results[0] if results else None
        boxes = getattr(result, "boxes", None) if result is not None else None

        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            ids_arr = boxes.id.int().cpu().numpy() if getattr(boxes, "id", None) is not None else None

            for idx, (coords, conf) in enumerate(zip(xyxy_arr, conf_arr)):
                x1 = max(0, min(w - 1, int(round(coords[0]))))
                y1 = max(0, min(h - 1, int(round(coords[1]))))
                x2 = max(0, min(w - 1, int(round(coords[2]))))
                y2 = max(0, min(h - 1, int(round(coords[3]))))
                cx = (x1 + x2) // 2
                fy = y2

                in_zone = cv2.pointPolygonTest(polygon, (float(cx), float(fy)), False) >= 0
                track_id = int(ids_arr[idx]) if ids_arr is not None else None
                dwell = 0.0
                is_loitering = False

                if mode == ANOMALY_MODE_LOITERING and track_id is not None:
                    if in_zone:
                        active_zone_ids.add(track_id)
                        enter_time = self._zone_enter_times.setdefault(track_id, current_time)
                        self._last_seen_in_zone[track_id] = current_time
                        dwell = max(0.0, current_time - enter_time)
                        is_loitering = dwell >= dwell_seconds
                    else:
                        self._zone_enter_times.pop(track_id, None)
                        self._last_seen_in_zone.pop(track_id, None)

                detections.append(
                    PersonDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(conf),
                        foot_point=(cx, fy),
                        in_zone=in_zone,
                        track_id=track_id,
                        dwell_seconds=dwell,
                        is_loitering=is_loitering,
                    )
                )

        if mode == ANOMALY_MODE_LOITERING:
            self._prune_stale_tracks(current_time)

        in_zone_dets = [d for d in detections if d.in_zone]
        people_detected = len(detections)
        people_in_zone = len(in_zone_dets)

        if mode == ANOMALY_MODE_LOITERING:
            alert_dets = [d for d in in_zone_dets if d.is_loitering]
            is_alert = len(alert_dets) > 0
            anomaly_type = ANOMALY_LABELS[ANOMALY_MODE_LOITERING] if is_alert else ""
            trigger_track_ids = [d.track_id for d in alert_dets]
            max_confidence = max((d.confidence for d in alert_dets), default=0.0)
            alert_reason = (
                f"{len(alert_dets)} person(s) exceeded {dwell_seconds:.1f}s dwell in {zone_name}"
                if is_alert
                else ""
            )
        else:
            is_alert = people_in_zone > 0
            anomaly_type = ANOMALY_LABELS[ANOMALY_MODE_INTRUSION] if is_alert else ""
            trigger_track_ids = [None] if is_alert else []
            max_confidence = max((d.confidence for d in in_zone_dets), default=0.0)
            alert_reason = (
                f"{people_in_zone} person(s) detected inside {zone_name}" if is_alert else ""
            )

        fps = self._update_fps()

        # Render layered annotations onto a copy of the frame
        annotated = frame.copy()
        draw_zone_overlay(annotated, polygon, zone_name, is_alert=is_alert)
        for det in detections:
            _draw_person_box(annotated, det, mode=mode)
        _draw_status_bar(
            annotated,
            fps=fps,
            people_detected=people_detected,
            people_in_zone=people_in_zone,
            mode=mode,
            is_alert=is_alert,
        )

        return DetectionResult(
            annotated_frame=annotated,
            people_detected=people_detected,
            people_in_zone=people_in_zone,
            is_alert=is_alert,
            anomaly_type=anomaly_type,
            alert_reason=alert_reason,
            trigger_track_ids=trigger_track_ids,
            max_confidence=max_confidence,
            detections=detections,
            fps=fps,
        )
