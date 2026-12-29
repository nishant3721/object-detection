"""Dark-themed Streamlit dashboard for AI CCTV Anomaly Detection (PoC)."""

from __future__ import annotations

import base64
import hashlib
import html
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from alerts import (
    ALERT_LOG_COLUMNS,
    AlertManager,
    AlertRecord,
    clear_alert_history,
    load_alert_log,
)
from config import (
    ALERT_LOG_PATH,
    ALERTS_DIR,
    ANOMALY_LABELS,
    ANOMALY_MODE_INTRUSION,
    ANOMALY_MODE_LOITERING,
    BASE_DIR,
    DEFAULT_DISPLAY_WIDTH,
    DEFAULT_FRAME_STRIDE,
    DEFAULT_INFERENCE_SIZE,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MODEL_PATH,
    DEFAULT_VIDEO_PATH,
    UPLOADS_DIR,
    ZONE_CONFIG_PATH,
    ensure_directories,
    get_webhook_status,
    load_zone_config,
    save_zone_config,
    validate_zone_fractions,
)
from detector import (
    ZoneDetector,
    draw_zone_preview,
    encode_jpeg_bytes,
    load_yolo_model,
    resize_for_processing,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Source selector options
SOURCE_SAMPLE = "Default Sample Clip"
SOURCE_UPLOAD = "Upload MP4"
SOURCE_WEBCAM = "Webcam (Index 0)"
SOURCE_RTSP = "RTSP URL"
SOURCE_OPTIONS = [SOURCE_SAMPLE, SOURCE_UPLOAD, SOURCE_WEBCAM, SOURCE_RTSP]


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at top right, #111b2e 0%, #090d16 42%, #060910 100%);
                color: #f1f5f9;
            }
            /* Match Streamlit's top toolbar to the dark ops theme and prevent overlap */
            header[data-testid="stHeader"] {
                background: rgba(9, 13, 22, 0.82);
                backdrop-filter: blur(8px);
                height: 2.4rem;
                border-bottom: 1px solid rgba(30, 41, 59, 0.45);
            }
            [data-testid="stDecoration"],
            [data-testid="stAppDeployButton"] {
                display: none !important;
            }
            .block-container {
                padding-top: 3.1rem;
                padding-bottom: 2rem;
                max-width: 1480px;
            }
            /* Header bar */
            .ops-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
                padding: 0.9rem 1.25rem;
                margin-bottom: 1rem;
                background: linear-gradient(135deg, rgba(17, 24, 39, 0.95), rgba(15, 23, 42, 0.88));
                border: 1px solid #1e293b;
                border-radius: 14px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
            }
            .ops-title-wrap {
                display: flex;
                flex-direction: column;
                gap: 0.25rem;
            }
            .ops-title {
                font-size: 1.32rem;
                font-weight: 700;
                letter-spacing: 0.01em;
                color: #f8fafc;
                margin: 0;
                display: flex;
                align-items: center;
                gap: 0.55rem;
            }
            .ops-meta-row {
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 0.5rem;
                font-size: 0.78rem;
                color: #94a3b8;
            }
            .ops-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                padding: 0.16rem 0.58rem;
                border-radius: 999px;
                background: rgba(30, 41, 59, 0.85);
                border: 1px solid #334155;
                color: #cbd5e1;
                font-size: 0.73rem;
                font-weight: 500;
            }
            .ops-pill-ok {
                border-color: rgba(16, 185, 129, 0.45);
                color: #6ee7b7;
                background: rgba(16, 185, 129, 0.10);
            }
            .status-badge {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                gap: 0.5rem;
                min-width: 132px;
                padding: 0.52rem 1.05rem;
                border-radius: 10px;
                font-size: 0.88rem;
                font-weight: 800;
                letter-spacing: 0.1em;
                text-transform: uppercase;
            }
            .status-normal {
                background: rgba(16, 185, 129, 0.15);
                border: 1px solid rgba(16, 185, 129, 0.65);
                color: #34d399;
                box-shadow: 0 0 18px rgba(16, 185, 129, 0.18);
            }
            .status-alert {
                background: rgba(239, 68, 68, 0.22);
                border: 1px solid rgba(239, 68, 68, 0.85);
                color: #fca5a5;
                box-shadow: 0 0 24px rgba(239, 68, 68, 0.42);
                animation: alertPulse 1.4s ease-in-out infinite;
            }
            @keyframes alertPulse {
                0%, 100% { box-shadow: 0 0 14px rgba(239, 68, 68, 0.35); }
                50% { box-shadow: 0 0 28px rgba(239, 68, 68, 0.65); }
            }
            .status-dot {
                width: 9px;
                height: 9px;
                border-radius: 50%;
                display: inline-block;
            }
            .dot-normal { background: #10b981; }
            .dot-alert { background: #ef4444; }

            /* KPI grid */
            .kpi-grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.65rem;
                margin-top: 0.6rem;
                margin-bottom: 0.65rem;
            }
            .kpi-card {
                background: rgba(17, 24, 39, 0.92);
                border: 1px solid #1f2937;
                border-radius: 12px;
                padding: 0.72rem 0.9rem;
            }
            .kpi-label {
                font-size: 0.69rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #94a3b8;
                margin-bottom: 0.22rem;
                white-space: nowrap;
            }
            .kpi-value {
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                font-size: 1.55rem;
                font-weight: 700;
                line-height: 1.15;
                color: #f8fafc;
            }
            .kpi-accent-red { color: #f87171; }
            .kpi-accent-amber { color: #fbbf24; }
            .kpi-accent-green { color: #34d399; }
            .kpi-accent-cyan { color: #38bdf8; }

            /* Latest alert card */
            .panel-card {
                background: rgba(17, 24, 39, 0.92);
                border: 1px solid #1f2937;
                border-radius: 12px;
                padding: 0.85rem 0.95rem;
                margin-bottom: 0.6rem;
            }
            .panel-card-alert {
                border-color: rgba(239, 68, 68, 0.55);
                background: linear-gradient(160deg, rgba(69, 10, 10, 0.35), rgba(17, 24, 39, 0.95));
            }
            .panel-heading {
                font-size: 0.76rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #94a3b8;
                font-weight: 600;
                margin-bottom: 0.45rem;
            }
            .alert-meta {
                font-size: 0.82rem;
                color: #e2e8f0;
                line-height: 1.5;
            }
            .alert-meta span.muted { color: #94a3b8; }

            /* Stream info bar */
            .stream-strip {
                display: flex;
                flex-wrap: wrap;
                gap: 0.9rem;
                padding: 0.5rem 0.85rem;
                margin-top: 0.45rem;
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid #1e293b;
                border-radius: 10px;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                font-size: 0.77rem;
                color: #cbd5e1;
            }
            .gallery-card {
                background: rgba(17, 24, 39, 0.92);
                border: 1px solid #1f2937;
                border-radius: 11px;
                padding: 0.65rem;
                margin-bottom: 0.75rem;
            }
            .gallery-title {
                font-size: 0.82rem;
                font-weight: 600;
                color: #f8fafc;
                margin-top: 0.4rem;
            }
            .gallery-sub {
                font-size: 0.74rem;
                color: #94a3b8;
                line-height: 1.45;
            }
            /* Tweak tab styling */
            div[data-baseweb="tab-list"] {
                gap: 0.35rem;
                border-bottom: 1px solid #1f2937;
            }
            button[data-baseweb="tab"] {
                border-radius: 8px 8px 0 0;
                padding: 0.45rem 0.95rem;
                color: #94a3b8;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                color: #f8fafc;
                background: rgba(30, 41, 59, 0.65);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading YOLOv8n model weights...")
def get_cached_model(model_path: str = DEFAULT_MODEL_PATH):
    """Cache the YOLOv8 model across Streamlit reruns so weights load once."""
    return load_yolo_model(model_path)


def _init_session_state() -> None:
    """Initialize all Streamlit session state entries cleanly on first load."""
    ensure_directories()
    cfg = load_zone_config(ZONE_CONFIG_PATH)

    defaults: dict[str, Any] = {
        "running": False,
        "loop_video": True,
        "frame_stride": DEFAULT_FRAME_STRIDE,
        "inference_size": DEFAULT_INFERENCE_SIZE,
        "source_type": SOURCE_SAMPLE,
        "uploaded_video_path": None,
        "uploaded_file_hash": None,
        "rtsp_url": "",
        "zone_name": cfg["zone_name"],
        "zone_fractions": cfg["ZONE_FRACTIONS"],
        "confidence_threshold": float(cfg["confidence_threshold"]),
        "cooldown_sec": float(cfg["cooldown_sec"]),
        "dwell_seconds": float(cfg["dwell_seconds"]),
        "anomaly_mode": cfg["default_mode"],
        "is_alert": False,
        "people_detected": 0,
        "people_in_zone": 0,
        "last_fps": 0.0,
        "last_frame_idx": 0,
        "last_source_res": "—",
        "last_error": None,
        "last_info": None,
        "last_annotated_jpg": None,
        "latest_alert_record": None,
        "chart_version": 0,
        "zone_editor_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "alert_manager" not in st.session_state:
        st.session_state.alert_manager = AlertManager(
            alerts_dir=ALERTS_DIR,
            csv_path=ALERT_LOG_PATH,
            cooldown_sec=st.session_state.cooldown_sec,
            async_webhooks=True,
        )
    if "detector" not in st.session_state:
        st.session_state.detector = ZoneDetector(model=get_cached_model(DEFAULT_MODEL_PATH))


def _resolve_active_source() -> tuple[int | str | None, str, bool, str | None]:
    """Return (cv2_source, display_label, is_live, error_message)."""
    src_type = st.session_state.source_type
    if src_type == SOURCE_SAMPLE:
        if not DEFAULT_VIDEO_PATH.exists():
            return None, "test_cctv.mp4 (missing)", False, f"Sample clip not found: {DEFAULT_VIDEO_PATH}"
        return str(DEFAULT_VIDEO_PATH), DEFAULT_VIDEO_PATH.name, False, None

    if src_type == SOURCE_UPLOAD:
        path_str = st.session_state.uploaded_video_path
        if not path_str or not Path(path_str).exists():
            return None, "No video uploaded", False, "Upload an MP4/AVI/MOV clip in Settings & Zone first."
        return path_str, Path(path_str).name, False, None

    if src_type == SOURCE_WEBCAM:
        return 0, "Webcam #0", True, None

    if src_type == SOURCE_RTSP:
        url = st.session_state.rtsp_url.strip()
        if not url:
            return None, "RTSP URL not set", True, "Enter an RTSP stream URL in Settings & Zone first."
        display = url if len(url) <= 44 else f"{url[:41]}..."
        return url, display, True, None

    return None, "Unknown source", False, "Unsupported video source selected."


def _read_first_frame(source: int | str | None, is_live: bool) -> tuple[np.ndarray | None, str | None]:
    """Safely read frame 0 from a file source for idle and zone previews."""
    if source is None:
        return None, "Source not configured."
    if is_live:
        return None, "Live preview activates when you click Start."

    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            return None, f"Could not open video source: {source}"
        ok, frame = cap.read()
        if not ok or frame is None:
            return None, f"Could not read frame 0 from: {source}"
        return frame, None
    finally:
        cap.release()


def _resolve_snapshot_path(raw_path: str) -> Path | None:
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    rel_candidate = BASE_DIR / raw_path
    if rel_candidate.exists():
        return rel_candidate
    return None


def _render_header(
    placeholder: st.delta_generator.DeltaGenerator,
    source_label: str,
    mode: str,
    is_alert: bool,
) -> None:
    webhooks = get_webhook_status()
    mode_label = ANOMALY_LABELS.get(mode, "Restricted-Zone Intrusion")
    badge_cls = "status-alert" if is_alert else "status-normal"
    dot_cls = "dot-alert" if is_alert else "dot-normal"
    badge_text = "ALERT" if is_alert else "NORMAL"

    tg_cls = "ops-pill ops-pill-ok" if webhooks["telegram"] else "ops-pill"
    tg_txt = "Telegram: Active" if webhooks["telegram"] else "Telegram: Local Only"
    sl_cls = "ops-pill ops-pill-ok" if webhooks["slack"] else "ops-pill"
    sl_txt = "Slack: Active" if webhooks["slack"] else "Slack: Local Only"

    placeholder.markdown(
        f"""
        <div class="ops-header">
            <div class="ops-title-wrap">
                <div class="ops-title">AI CCTV Anomaly Detection</div>
                <div class="ops-meta-row">
                    <span class="ops-pill">Source: {html.escape(source_label)}</span>
                    <span class="ops-pill">Mode: {html.escape(mode_label)}</span>
                    <span class="ops-pill">Zone: {html.escape(st.session_state.zone_name)}</span>
                    <span class="{tg_cls}">{tg_txt}</span>
                    <span class="{sl_cls}">{sl_txt}</span>
                </div>
            </div>
            <div class="status-badge {badge_cls}">
                <span class="status-dot {dot_cls}"></span>
                {badge_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpis(
    placeholder: st.delta_generator.DeltaGenerator,
    total_alerts: int,
    session_alerts: int,
    people_in_zone: int,
    people_detected: int,
) -> None:
    zone_cls = "kpi-accent-red" if people_in_zone > 0 else "kpi-accent-green"
    sess_cls = "kpi-accent-amber" if session_alerts > 0 else ""
    placeholder.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Alerts</div>
                <div class="kpi-value">{total_alerts}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Session Alerts</div>
                <div class="kpi-value {sess_cls}">{session_alerts}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Active in Zone</div>
                <div class="kpi-value {zone_cls}">{people_in_zone}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">People Detected</div>
                <div class="kpi-value kpi-accent-cyan">{people_detected}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_latest_alert(
    placeholder: st.delta_generator.DeltaGenerator,
    record: dict[str, Any] | None,
) -> None:
    with placeholder.container():
        if not record:
            st.markdown(
                """
                <div class="panel-card">
                    <div class="panel-heading">Latest Alert Snapshot</div>
                    <div class="alert-meta">
                        <span class="muted">Standby — no alerts recorded yet. Start monitoring to capture timestamped evidence snapshots.</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        alert_id = html.escape(str(record.get("alert_id", "—")))
        ts = html.escape(str(record.get("timestamp", "—")))
        anomaly = html.escape(str(record.get("anomaly_type", "Alert")))
        zone = html.escape(str(record.get("zone_name", "—")))
        track_id = str(record.get("track_id", "") or "").strip() or "N/A"
        in_zone = record.get("people_in_zone", 0)
        conf = float(record.get("confidence", 0.0) or 0.0)
        snap_path = _resolve_snapshot_path(str(record.get("snapshot_path", "")))

        st.markdown(
            f"""
            <div class="panel-card panel-card-alert">
                <div class="panel-heading">Latest Alert · {alert_id}</div>
                <div class="alert-meta">
                    <strong>{anomaly}</strong><br/>
                    <span class="muted">Time:</span> {ts} &nbsp;·&nbsp;
                    <span class="muted">Zone:</span> {zone}<br/>
                    <span class="muted">In Zone:</span> {in_zone} &nbsp;·&nbsp;
                    <span class="muted">Track:</span> {html.escape(track_id)} &nbsp;·&nbsp;
                    <span class="muted">Conf:</span> {conf:.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if snap_path is not None:
            st.image(str(snap_path), width="stretch")


def _build_alerts_chart(df: pd.DataFrame) -> go.Figure:
    """Create a dark-themed Alerts Over Time Plotly figure."""
    fig = go.Figure()

    if not df.empty and "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce").dropna()
        if not ts.empty:
            span_sec = (ts.max() - ts.min()).total_seconds()
            if span_sec <= 180:
                freq = "10s"
                title_suffix = "10s buckets"
            elif span_sec <= 3600:
                freq = "1min"
                title_suffix = "1m buckets"
            else:
                freq = "5min"
                title_suffix = "5m buckets"

            counts = ts.dt.floor(freq).value_counts().sort_index()
            fig.add_trace(
                go.Bar(
                    x=counts.index,
                    y=counts.values,
                    marker=dict(
                        color="#ef4444",
                        line=dict(color="#fca5a5", width=1),
                    ),
                    hovertemplate="%{x|%H:%M:%S}<br>Alerts: %{y}<extra></extra>",
                    name="Alerts",
                )
            )
            chart_title = f"Alerts Over Time ({title_suffix})"
        else:
            chart_title = "Alerts Over Time"
    else:
        chart_title = "Alerts Over Time"
        fig.add_annotation(
            text="No alert events logged yet",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#64748b", size=13),
        )

    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=13, color="#cbd5e1"), x=0.02, y=0.94),
        paper_bgcolor="rgba(17, 24, 39, 0.92)",
        plot_bgcolor="rgba(9, 13, 22, 0.72)",
        height=230,
        margin=dict(l=38, r=14, t=38, b=32),
        xaxis=dict(
            showgrid=False,
            color="#94a3b8",
            tickfont=dict(size=10),
            linecolor="#1f2937",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(51, 65, 85, 0.4)",
            color="#94a3b8",
            tickfont=dict(size=10),
            dtick=1,
            rangemode="tozero",
            linecolor="#1f2937",
        ),
        showlegend=False,
    )
    return fig


def _render_frame_inline(placeholder: st.delta_generator.DeltaGenerator, jpg_bytes: bytes) -> None:
    """Render JPEG bytes inline via a base64 data URI over WebSocket.

    Avoids Streamlit's /~/+/media/*.jpg external HTTP fetches, which get canceled
    (net::ERR_ABORTED) during rapid live streaming on cloud proxies.
    """
    b64 = base64.b64encode(jpg_bytes).decode("ascii")
    placeholder.markdown(
        f'<img src="data:image/jpeg;base64,{b64}" '
        'style="width:100%;height:auto;border-radius:10px;display:block;'
        'border:1px solid #1e293b;background:#090d16;" alt="CCTV Live Feed" />',
        unsafe_allow_html=True,
    )


def _render_stream_strip(
    placeholder: st.delta_generator.DeltaGenerator,
    state_text: str,
    frame_idx: int,
    fps: float,
    res_text: str,
    suppressed: int,
) -> None:
    placeholder.markdown(
        f"""
        <div class="stream-strip">
            <span>STATUS: <strong>{html.escape(state_text)}</strong></span>
            <span>FRAME: {frame_idx}</span>
            <span>FPS: {fps:.1f}</span>
            <span>RES: {html.escape(res_text)}</span>
            <span>COOLDOWN SKIPPED: {suppressed}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _persist_uploaded_file(uploaded_file) -> Path:
    """Save an uploaded video file once (deduplicated by content hash)."""
    data = uploaded_file.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:10]
    safe_name = Path(uploaded_file.name).name.replace(" ", "_")
    target = UPLOADS_DIR / f"{digest}_{safe_name}"
    if not target.exists():
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return target


def _run_stream_loop(
    header_ph: st.delta_generator.DeltaGenerator,
    frame_ph: st.delta_generator.DeltaGenerator,
    stream_strip_ph: st.delta_generator.DeltaGenerator,
    latest_alert_ph: st.delta_generator.DeltaGenerator,
    kpi_ph: st.delta_generator.DeltaGenerator,
    chart_ph: st.delta_generator.DeltaGenerator,
    source: int | str,
    source_label: str,
    is_live: bool,
    initial_total_alerts: int,
) -> None:
    """Process video frames live, updating dashboard placeholders and logging alerts."""
    detector: ZoneDetector = st.session_state.detector
    alert_mgr: AlertManager = st.session_state.alert_manager

    detector.reset_tracking()
    mode = st.session_state.anomaly_mode
    zone_name = st.session_state.zone_name
    zone_fractions = st.session_state.zone_fractions
    conf_threshold = float(st.session_state.confidence_threshold)
    cooldown_sec = float(st.session_state.cooldown_sec)
    dwell_seconds = float(st.session_state.dwell_seconds)
    frame_stride = max(1, int(st.session_state.frame_stride))
    imgsz = int(st.session_state.inference_size)
    loop_video = bool(st.session_state.loop_video)

    alert_mgr.cooldown_sec = cooldown_sec
    total_alerts = initial_total_alerts

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        st.session_state.running = False
        st.session_state.last_error = f"Unable to open video source: {source_label}"
        st.rerun()
        return

    if is_live:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    proc_w = min(width, DEFAULT_DISPLAY_WIDTH) if width else DEFAULT_DISPLAY_WIDTH
    proc_h = int(round(height * (proc_w / width))) if width and height else 0
    st.session_state.last_source_res = f"{width}x{height}" if width and height else "—"
    if proc_h:
        res_display = f"{width}x{height} → {proc_w}x{proc_h}" if width > proc_w else f"{width}x{height}"
    else:
        res_display = st.session_state.last_source_res
    st.session_state.last_error = None
    st.session_state.last_info = None

    frame_idx = 0
    consecutive_failures = 0
    max_failures = 20
    last_alert_state = st.session_state.is_alert
    last_kpi_state: tuple[int, int, int, int] | None = None
    last_strip_update = 0.0
    last_push_time = 0.0
    # Pace playback to ~1x real time (capped at 12 FPS) so WebSocket stays silky smooth
    target_interval = (1.0 / 12.0) if is_live else max(1.0 / 12.0, min(0.25, frame_stride / src_fps))

    try:
        while st.session_state.running:
            # Fast-skip intermediate frames with cap.grab() (avoids full H.264 decode)
            grabbed = cap.grab()
            if not grabbed:
                if not is_live:
                    if loop_video and frame_idx > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frame_idx = 0
                        detector.reset_tracking()
                        continue
                    st.session_state.running = False
                    st.session_state.last_info = "Reached end of video clip."
                    break

                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    st.session_state.running = False
                    st.session_state.last_error = (
                        f"Lost stream after {max_failures} unreadable frames from {source_label}."
                    )
                    break
                time.sleep(0.03)
                continue

            frame_idx += 1
            if (frame_idx - 1) % frame_stride != 0:
                continue

            ok, frame = cap.retrieve()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    st.session_state.running = False
                    st.session_state.last_error = (
                        f"Lost stream after {max_failures} unreadable frames from {source_label}."
                    )
                    break
                continue

            consecutive_failures = 0
            # Resize once to compact display resolution (normalized polygon scales automatically)
            proc_frame = resize_for_processing(frame, DEFAULT_DISPLAY_WIDTH)
            logical_ts = None if is_live else (frame_idx / src_fps)

            try:
                result = detector.process_frame(
                    frame=proc_frame,
                    zone_fractions=zone_fractions,
                    zone_name=zone_name,
                    mode=mode,
                    conf_threshold=conf_threshold,
                    dwell_seconds=dwell_seconds,
                    timestamp_sec=logical_ts,
                    imgsz=imgsz,
                )
            except Exception as exc:
                logger.exception("Frame processing error on frame %d", frame_idx)
                st.session_state.last_error = f"Frame processing error: {exc}"
                continue

            emitted: list[AlertRecord] = []
            if result.is_alert:
                emitted = alert_mgr.trigger_alerts(
                    annotated_frame=result.annotated_frame,
                    anomaly_type=result.anomaly_type,
                    zone_name=zone_name,
                    people_in_zone=result.people_in_zone,
                    confidence=result.max_confidence,
                    track_ids=result.trigger_track_ids,
                    event_time=logical_ts,
                    cooldown_sec=cooldown_sec,
                )

            jpg_bytes = encode_jpeg_bytes(result.annotated_frame, quality=DEFAULT_JPEG_QUALITY)

            st.session_state.is_alert = result.is_alert
            st.session_state.people_detected = result.people_detected
            st.session_state.people_in_zone = result.people_in_zone
            st.session_state.last_fps = result.fps
            st.session_state.last_frame_idx = frame_idx
            st.session_state.last_annotated_jpg = jpg_bytes

            # Deliver JPEG inline over WebSocket (zero /~/+/media/ HTTP roundtrips or aborts)
            _render_frame_inline(frame_ph, jpg_bytes)

            # Only push header/KPI/strip HTML over WebSocket when state actually changes
            if result.is_alert != last_alert_state:
                last_alert_state = result.is_alert
                _render_header(header_ph, source_label, mode, result.is_alert)

            now_mono = time.monotonic()
            if emitted or (now_mono - last_strip_update) >= 0.4:
                last_strip_update = now_mono
                _render_stream_strip(
                    stream_strip_ph,
                    state_text="LIVE",
                    frame_idx=frame_idx,
                    fps=result.fps,
                    res_text=res_display,
                    suppressed=alert_mgr.suppressed_count,
                )

            if emitted:
                total_alerts += len(emitted)
                latest_dict = emitted[-1].to_dict()
                st.session_state.latest_alert_record = latest_dict
                _render_latest_alert(latest_alert_ph, latest_dict)

                st.session_state.chart_version += 1
                updated_df = load_alert_log(ALERT_LOG_PATH)
                chart_ph.plotly_chart(
                    _build_alerts_chart(updated_df),
                    width="stretch",
                    key=f"alerts_chart_live_{st.session_state.chart_version}",
                )

            kpi_state = (total_alerts, alert_mgr.session_alert_count, result.people_in_zone, result.people_detected)
            if kpi_state != last_kpi_state:
                last_kpi_state = kpi_state
                _render_kpis(
                    kpi_ph,
                    total_alerts=total_alerts,
                    session_alerts=alert_mgr.session_alert_count,
                    people_in_zone=result.people_in_zone,
                    people_detected=result.people_detected,
                )

            # Pace total frame-to-frame interval to ~1x real time (max 12 FPS)
            now_after = time.monotonic()
            if last_push_time > 0.0:
                since_prev = now_after - last_push_time
                if since_prev < target_interval:
                    time.sleep(target_interval - since_prev)
                else:
                    time.sleep(0.002)
            last_push_time = time.monotonic()
    finally:
        cap.release()

    # Refresh lower tabs (Alert Log / Snapshot Gallery) cleanly once playback finishes
    if not st.session_state.running:
        st.rerun()


def _render_alert_log_tab(df_alerts: pd.DataFrame) -> None:
    if df_alerts.empty:
        st.info("No alerts logged yet. Click **Start** to run detection and populate `alerts/alert_log.csv`.")
        return

    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    with f1:
        type_opts = sorted(df_alerts["anomaly_type"].dropna().unique().tolist())
        sel_types = st.multiselect("Anomaly Type", options=type_opts, default=type_opts)
    with f2:
        zone_opts = ["All"] + sorted(df_alerts["zone_name"].dropna().unique().tolist())
        sel_zone = st.selectbox("Zone", options=zone_opts, index=0)
    with f3:
        query = st.text_input("Search (Alert ID, Track ID, Timestamp)", value="", placeholder="e.g. ALT- or 2026-12-29")

    filtered = df_alerts.copy()
    if sel_types:
        filtered = filtered[filtered["anomaly_type"].isin(sel_types)]
    else:
        filtered = filtered.iloc[0:0]
    if sel_zone != "All":
        filtered = filtered[filtered["zone_name"] == sel_zone]
    if query.strip():
        q = query.strip().lower()
        mask = (
            filtered["alert_id"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["track_id"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["timestamp"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["zone_name"].astype(str).str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    filtered = filtered.sort_values("timestamp", ascending=False).reset_index(drop=True)

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        column_config={
            "alert_id": "Alert ID",
            "timestamp": "Timestamp",
            "anomaly_type": "Anomaly Type",
            "zone_name": "Zone",
            "track_id": "Track ID",
            "people_in_zone": st.column_config.NumberColumn("People in Zone", format="%d"),
            "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
            "snapshot_path": "Snapshot Path",
        },
    )

    c_dl, c_count = st.columns([1.2, 2.8])
    with c_dl:
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered CSV",
            data=csv_bytes,
            file_name="cctv_alert_log.csv",
            mime="text/csv",
            width="stretch",
        )
    with c_count:
        st.caption(f"Showing {len(filtered)} of {len(df_alerts)} logged alert(s) from `alerts/alert_log.csv`.")

    with st.expander("Danger Zone — Clear Saved Alert History"):
        st.warning("This permanently deletes all JPEG snapshots inside `alerts/` and resets `alerts/alert_log.csv`.")
        confirm = st.checkbox("I confirm I want to delete all saved alert evidence", key="confirm_clear_history")
        if st.button("Delete All Saved Alerts", disabled=not confirm, type="secondary"):
            removed = clear_alert_history(ALERTS_DIR, ALERT_LOG_PATH)
            st.session_state.alert_manager.reset_cooldowns()
            st.session_state.latest_alert_record = None
            st.session_state.chart_version += 1
            st.success(f"Removed {removed} snapshot(s) and reset alert_log.csv.")
            st.rerun()


def _render_gallery_tab(df_alerts: pd.DataFrame) -> None:
    if df_alerts.empty:
        st.info("No alert snapshots saved yet. Snapshots appear here automatically when anomalies trigger.")
        return

    c_sort, c_limit = st.columns([1.2, 1.0])
    with c_sort:
        limit_choice = st.selectbox("Snapshots to display", options=["12", "24", "48", "All"], index=0)
    with c_limit:
        st.caption(f"Total saved records: {len(df_alerts)}")

    ordered = df_alerts.sort_values("timestamp", ascending=False)
    if limit_choice != "All":
        ordered = ordered.head(int(limit_choice))

    cols = st.columns(3)
    for idx, row in enumerate(ordered.itertuples(index=False)):
        col = cols[idx % 3]
        with col:
            snap_path = _resolve_snapshot_path(str(row.snapshot_path))
            st.markdown('<div class="gallery-card">', unsafe_allow_html=True)
            if snap_path is not None:
                st.image(str(snap_path), width="stretch")
            else:
                st.caption("Snapshot image file missing on disk.")
            track_label = str(row.track_id).strip() or "N/A"
            st.markdown(
                f"""
                <div class="gallery-title">{html.escape(str(row.anomaly_type))} · {html.escape(str(row.alert_id))}</div>
                <div class="gallery-sub">
                    {html.escape(str(row.timestamp))}<br/>
                    Zone: {html.escape(str(row.zone_name))} · In Zone: {row.people_in_zone}<br/>
                    Track: {html.escape(track_label)} · Conf: {float(row.confidence):.2f}
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_settings_tab() -> None:
    col_cfg, col_prev = st.columns([1.25, 1.0], gap="large")

    with col_cfg:
        st.subheader("Video Source")
        cur_src_idx = (
            SOURCE_OPTIONS.index(st.session_state.source_type)
            if st.session_state.source_type in SOURCE_OPTIONS
            else 0
        )
        new_source_type = st.radio(
            "Select stream input",
            options=SOURCE_OPTIONS,
            index=cur_src_idx,
            horizontal=True,
        )
        if new_source_type != st.session_state.source_type:
            st.session_state.source_type = new_source_type
            st.session_state.running = False
            st.session_state.detector.reset_tracking()
            st.session_state.last_annotated_jpg = None

        if new_source_type == SOURCE_UPLOAD:
            uploaded = st.file_uploader(
                "Upload a CCTV video file",
                type=["mp4", "avi", "mov", "mkv"],
                help="Stored locally under data/uploads/ (ignored by git).",
            )
            if uploaded is not None:
                saved_path = _persist_uploaded_file(uploaded)
                if str(saved_path) != st.session_state.uploaded_video_path:
                    st.session_state.uploaded_video_path = str(saved_path)
                    st.session_state.running = False
                    st.session_state.detector.reset_tracking()
                    st.session_state.last_annotated_jpg = None
                st.success(f"Loaded `{saved_path.name}`")
            elif st.session_state.uploaded_video_path:
                st.caption(f"Current uploaded file: `{Path(st.session_state.uploaded_video_path).name}`")

        elif new_source_type == SOURCE_RTSP:
            rtsp_val = st.text_input(
                "RTSP Stream URL",
                value=st.session_state.rtsp_url,
                placeholder="rtsp://user:password@camera-ip:554/stream1",
            )
            st.session_state.rtsp_url = rtsp_val

        elif new_source_type == SOURCE_WEBCAM:
            st.caption("Uses local webcam device index `0`. Click **Start** in the live panel to capture.")

        st.divider()
        st.subheader("Detection & Alert Parameters")

        mode_keys = [ANOMALY_MODE_INTRUSION, ANOMALY_MODE_LOITERING]
        cur_mode_idx = mode_keys.index(st.session_state.anomaly_mode) if st.session_state.anomaly_mode in mode_keys else 0
        selected_mode = st.radio(
            "Anomaly detection mode",
            options=mode_keys,
            index=cur_mode_idx,
            format_func=lambda k: ANOMALY_LABELS[k],
            horizontal=True,
        )
        if selected_mode != st.session_state.anomaly_mode:
            st.session_state.anomaly_mode = selected_mode
            st.session_state.detector.reset_tracking()

        p1, p2, p3 = st.columns(3)
        with p1:
            conf_val = st.slider(
                "Confidence",
                min_value=0.05,
                max_value=0.95,
                value=float(st.session_state.confidence_threshold),
                step=0.05,
            )
        with p2:
            cooldown_val = st.slider(
                "Cooldown (sec)",
                min_value=0.0,
                max_value=60.0,
                value=float(st.session_state.cooldown_sec),
                step=1.0,
            )
        with p3:
            dwell_val = st.slider(
                "Dwell Time (sec)",
                min_value=0.5,
                max_value=30.0,
                value=float(st.session_state.dwell_seconds),
                step=0.5,
                help="Used in Loitering mode.",
            )

        st.session_state.confidence_threshold = float(conf_val)
        st.session_state.cooldown_sec = float(cooldown_val)
        st.session_state.dwell_seconds = float(dwell_val)
        st.session_state.alert_manager.cooldown_sec = float(cooldown_val)

        st.divider()
        st.subheader("Monitored Zone Polygon (`ZONE_FRACTIONS`)")
        zone_name_input = st.text_input("Zone label", value=st.session_state.zone_name)

        pts_df = pd.DataFrame(st.session_state.zone_fractions, columns=["X (0-1)", "Y (0-1)"])
        edited_df = st.data_editor(
            pts_df,
            num_rows="dynamic",
            width="stretch",
            key=f"zone_editor_{st.session_state.zone_editor_version}",
            column_config={
                "X (0-1)": st.column_config.NumberColumn("X (0.0 – 1.0)", min_value=0.0, max_value=1.0, step=0.01, format="%.4f"),
                "Y (0-1)": st.column_config.NumberColumn("Y (0.0 – 1.0)", min_value=0.0, max_value=1.0, step=0.01, format="%.4f"),
            },
        )

        # Parse current unsaved table rows for live preview
        candidate_fractions: list[list[float]] | None = None
        parse_error: str | None = None
        try:
            raw_rows = edited_df.dropna().values.tolist()
            candidate_fractions = validate_zone_fractions(raw_rows)
        except ValueError as exc:
            parse_error = str(exc)

        b1, b2 = st.columns([1.2, 1.0])
        with b1:
            if st.button("Save Zone & Settings", type="primary", width="stretch"):
                if parse_error or candidate_fractions is None:
                    st.error(f"Cannot save polygon: {parse_error or 'Invalid coordinates.'}")
                else:
                    payload = {
                        "zone_name": zone_name_input.strip() or st.session_state.zone_name,
                        "ZONE_FRACTIONS": candidate_fractions,
                        "confidence_threshold": float(conf_val),
                        "cooldown_sec": float(cooldown_val),
                        "dwell_seconds": float(dwell_val),
                        "default_mode": selected_mode,
                    }
                    save_zone_config(payload, ZONE_CONFIG_PATH)
                    st.session_state.zone_name = payload["zone_name"]
                    st.session_state.zone_fractions = candidate_fractions
                    st.session_state.last_annotated_jpg = None
                    st.success(f"Saved settings and {len(candidate_fractions)}-point polygon to `zone_config.json`.")
                    st.rerun()
        with b2:
            if st.button("Reload Saved Config", width="stretch"):
                reloaded = load_zone_config(ZONE_CONFIG_PATH)
                st.session_state.zone_name = reloaded["zone_name"]
                st.session_state.zone_fractions = reloaded["ZONE_FRACTIONS"]
                st.session_state.confidence_threshold = float(reloaded["confidence_threshold"])
                st.session_state.cooldown_sec = float(reloaded["cooldown_sec"])
                st.session_state.dwell_seconds = float(reloaded["dwell_seconds"])
                st.session_state.anomaly_mode = reloaded["default_mode"]
                st.session_state.zone_editor_version += 1
                st.session_state.last_annotated_jpg = None
                st.rerun()

        st.caption("Tip: Prefer clicking points directly on the frame? Run `python zone_picker.py` locally.")

    with col_prev:
        st.subheader("Live Zone Preview (Frame 0)")
        if parse_error:
            st.warning(f"Polygon preview paused: {parse_error}")
        preview_fractions = candidate_fractions if candidate_fractions is not None else st.session_state.zone_fractions
        preview_name = zone_name_input.strip() or st.session_state.zone_name

        source, _src_label, is_live, src_err = _resolve_active_source()
        if src_err:
            st.info(src_err)
        else:
            frame0, read_err = _read_first_frame(source, is_live)
            if frame0 is not None:
                preview_src = resize_for_processing(frame0, DEFAULT_DISPLAY_WIDTH)
                preview_img = draw_zone_preview(preview_src, preview_fractions, preview_name)
                st.image(encode_jpeg_bytes(preview_img, quality=DEFAULT_JPEG_QUALITY), width="stretch")
                h, w = frame0.shape[:2]
                st.caption(f"Frame 0 resolution: `{w}×{h}` · Polygon scales automatically to any camera resolution.")
            else:
                st.info(read_err or "Preview unavailable.")

        with st.expander("Current `ZONE_FRACTIONS` JSON", expanded=False):
            st.json({"zone_name": preview_name, "ZONE_FRACTIONS": preview_fractions})


def main() -> None:
    st.set_page_config(
        page_title="AI CCTV Anomaly Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_custom_css()
    _init_session_state()

    source, source_label, is_live, source_err = _resolve_active_source()
    df_alerts = load_alert_log(ALERT_LOG_PATH)
    total_alerts = len(df_alerts)

    # Seed latest alert card from CSV on fresh load if empty
    if st.session_state.latest_alert_record is None and not df_alerts.empty:
        latest_row = df_alerts.sort_values("timestamp", ascending=False).iloc[0]
        st.session_state.latest_alert_record = latest_row.to_dict()

    # Header bar
    header_ph = st.empty()
    _render_header(
        header_ph,
        source_label=source_label,
        mode=st.session_state.anomaly_mode,
        is_alert=st.session_state.is_alert,
    )

    if st.session_state.last_error:
        st.error(st.session_state.last_error)
    elif st.session_state.last_info:
        st.info(st.session_state.last_info)

    # Main monitoring layout
    col_live, col_side = st.columns([1.85, 1.0], gap="medium")

    with col_live:
        frame_ph = st.empty()

        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([0.95, 0.95, 1.35, 1.05], vertical_alignment="center")
        with ctrl1:
            if st.button("Start", type="primary", width="stretch", disabled=st.session_state.running):
                if source_err:
                    st.session_state.last_error = source_err
                else:
                    st.session_state.running = True
                    st.session_state.last_error = None
                    st.session_state.last_info = None
                    st.rerun()
        with ctrl2:
            if st.button("Stop", width="stretch", disabled=not st.session_state.running):
                st.session_state.running = False
                st.session_state.last_info = "Stream stopped."
                st.rerun()
        with ctrl3:
            if st.button("Clear Session", width="stretch"):
                st.session_state.running = False
                st.session_state.is_alert = False
                st.session_state.people_detected = 0
                st.session_state.people_in_zone = 0
                st.session_state.last_fps = 0.0
                st.session_state.last_frame_idx = 0
                st.session_state.last_error = None
                st.session_state.last_info = "Session counters and tracker reset."
                st.session_state.last_annotated_jpg = None
                st.session_state.detector.reset_tracking()
                st.session_state.alert_manager.reset_cooldowns()
                st.rerun()
        with ctrl4:
            st.session_state.loop_video = st.toggle(
                "Loop",
                value=bool(st.session_state.loop_video),
                help="Continuously replay local video clips for demos.",
            )

        perf1, perf2 = st.columns([1.45, 1.0], vertical_alignment="center")
        with perf1:
            st.session_state.frame_stride = st.slider(
                "Frame Stride (skip frames for smooth CPU playback)",
                min_value=1,
                max_value=15,
                value=int(st.session_state.frame_stride),
                help="Higher values skip more frames between YOLO inferences (6 is smooth on 60 FPS video).",
            )
        with perf2:
            imgsz_opts = [320, 416, 640]
            cur_imgsz_idx = imgsz_opts.index(int(st.session_state.inference_size)) if int(st.session_state.inference_size) in imgsz_opts else 1
            st.session_state.inference_size = st.selectbox(
                "Inference Size",
                options=imgsz_opts,
                index=cur_imgsz_idx,
                format_func=lambda s: {320: "320 px (Fastest)", 416: "416 px (Balanced)", 640: "640 px (Sharpest)"}[s],
                help="Lower resolution speeds up CPU detection significantly on cloud hosting.",
            )

        stream_strip_ph = st.empty()

    with col_side:
        latest_alert_ph = st.empty()
        kpi_ph = st.empty()
        chart_ph = st.empty()

    # Populate idle state placeholders before launching active loop
    if not st.session_state.running:
        if st.session_state.last_annotated_jpg is not None:
            _render_frame_inline(frame_ph, st.session_state.last_annotated_jpg)
        elif source_err:
            frame_ph.warning(source_err)
        else:
            frame0, read_err = _read_first_frame(source, is_live)
            if frame0 is not None:
                preview_src = resize_for_processing(frame0, DEFAULT_DISPLAY_WIDTH)
                preview = draw_zone_preview(preview_src, st.session_state.zone_fractions, st.session_state.zone_name)
                st.session_state.last_source_res = f"{frame0.shape[1]}x{frame0.shape[0]}"
                _render_frame_inline(frame_ph, encode_jpeg_bytes(preview, quality=DEFAULT_JPEG_QUALITY))
            else:
                frame_ph.info(read_err or "Click Start to begin monitoring.")

        _render_stream_strip(
            stream_strip_ph,
            state_text="IDLE",
            frame_idx=st.session_state.last_frame_idx,
            fps=st.session_state.last_fps,
            res_text=st.session_state.last_source_res,
            suppressed=st.session_state.alert_manager.suppressed_count,
        )

    _render_latest_alert(latest_alert_ph, st.session_state.latest_alert_record)
    _render_kpis(
        kpi_ph,
        total_alerts=total_alerts,
        session_alerts=st.session_state.alert_manager.session_alert_count,
        people_in_zone=st.session_state.people_in_zone,
        people_detected=st.session_state.people_detected,
    )
    chart_ph.plotly_chart(
        _build_alerts_chart(df_alerts),
        width="stretch",
        key=f"alerts_chart_idle_{st.session_state.chart_version}",
    )

    # Lower tabs
    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    tab_log, tab_gallery, tab_settings = st.tabs(["Alert Log", "Snapshot Gallery", "Settings & Zone"])
    with tab_log:
        _render_alert_log_tab(df_alerts)
    with tab_gallery:
        _render_gallery_tab(df_alerts)
    with tab_settings:
        _render_settings_tab()

    # Run streaming loop AFTER lower tabs render so the entire page is visible during live playback
    if st.session_state.running and source is not None and not source_err:
        _run_stream_loop(
            header_ph=header_ph,
            frame_ph=frame_ph,
            stream_strip_ph=stream_strip_ph,
            latest_alert_ph=latest_alert_ph,
            kpi_ph=kpi_ph,
            chart_ph=chart_ph,
            source=source,
            source_label=source_label,
            is_live=is_live,
            initial_total_alerts=total_alerts,
        )


if __name__ == "__main__":
    main()
