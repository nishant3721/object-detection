# AI CCTV Anomaly Detection (PoC)

A runnable local proof-of-concept for real-time **restricted-zone intrusion** and **loitering (dwell-time)** detection built with Python, YOLOv8 (`ultralytics`), OpenCV, and Streamlit. Designed to run smoothly on a laptop CPU and screen-share cleanly in stakeholder demos.

## Features

- **Real-time Person Detection:** Filters YOLOv8 (`yolov8n.pt`) to COCO class `0` (`person`) and tests each person's bottom-center foot point `(center_x, y2)` against the configured polygon with `cv2.pointPolygonTest`.
- **Two Switchable Anomaly Modes:**
  1. **Restricted-Zone Intrusion** (default): alerts immediately when any person enters the polygon.
  2. **Loitering / Dwell Time:** tracks individuals across frames with ByteTrack (`bytetrack.yaml`) and alerts only when a track ID remains inside the polygon longer than `dwell_seconds`.
- **Cooldown & Evidence Logging:** Throttles duplicate alerts with `ALERT_COOLDOWN_SEC` (default `10s`), saves annotated JPEG snapshots to `alerts/`, and appends structured rows to `alerts/alert_log.csv`.
- **Flexible Video Sources:** Sample CCTV clip (`data/test_cctv.mp4`), uploaded MP4, local webcam index `0`, or RTSP URL.
- **Security-Ops Streamlit Dashboard:** Dark-themed live stream view, prominent `NORMAL` / `ALERT` status badge, KPI summary cards, latest alert card, Plotly **Alerts Over Time** chart, filterable **Alert Log** with CSV export, **Snapshot Gallery**, and interactive **Settings & Zone** editor with live frame-0 preview.
- **Optional Webhooks:** Env-gated **Telegram** and **Slack** alert dispatchers that skip silently when unconfigured and never crash playback if offline.

## Project Structure

```text
object-detection/
├── app.py                 # Dark-themed Streamlit monitoring dashboard
├── detector.py            # YOLOv8 detection, ByteTrack loitering, overlays
├── alerts.py              # Cooldown gating, snapshots, CSV log, webhooks
├── config.py              # Paths, env loading, zone config validation/helpers
├── zone_picker.py         # Standalone OpenCV polygon editor
├── zone_config.json       # Normalized ZONE_FRACTIONS & default thresholds
├── requirements.txt       # Python dependencies
├── .env.example           # Optional Telegram/Slack webhook configuration
└── data/
    ├── test_cctv.mp4      # Intel CC-BY-4.0 worker-zone-detection sample clip
    └── preview_frame.jpg  # Reference frame extracted from sample clip
```

## Setup

Use Python 3.12 (recommended for PyTorch/OpenCV wheel compatibility):

```bash
# Using uv (recommended; includes OpenCV GUI support for zone_picker.py)
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-local.txt

# Or standard python3.12
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
```

## Run the Dashboard

```bash
source .venv/bin/activate
streamlit run app.py
```

On first run, `yolov8n.pt` auto-downloads locally (~6 MB) and is cached across Streamlit reruns via `@st.cache_resource`.

## Tuning the Monitored Zone

Zone coordinates in `zone_config.json` are normalized `(x, y)` fractions in `[0.0, 1.0]`, so the polygon adapts automatically across different camera resolutions.

**Option 1 — Inside the Dashboard:**
Open **Settings & Zone**, edit the polygon vertex table (or zone name / thresholds), inspect the live frame-0 preview, and click **Save Zone & Settings**.

**Option 2 — Interactive OpenCV Picker:**
```bash
python zone_picker.py --video data/test_cctv.mp4 --config zone_config.json
```
Controls: Left-click to add 4+ points, `u` to undo, `r` to reset, `s` to save normalized `ZONE_FRACTIONS`, `q`/`Esc` to quit.

## Optional Telegram & Slack Alerts

Copy `.env.example` to `.env` and fill in whichever channels you want:

```bash
cp .env.example .env
```

- **Telegram:** set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (sends annotated snapshot JPEG via `sendPhoto`).
- **Slack:** set `SLACK_WEBHOOK_URL` (posts formatted alert summary JSON).
- **Cooldown override:** optionally set `ALERT_COOLDOWN_SEC=10`.

When unset, webhooks are skipped cleanly with no prompts or errors. Outbound sends run on a background daemon thread with a 5-second timeout so live video never stalls.

## Quick Stakeholder Demo Walkthrough

1. Launch `streamlit run app.py` and keep the default **Sample Clip** source.
2. Point out the **NORMAL** badge and translucent green polygon rendered on frame 0.
3. Click **Start** (with **Loop** enabled and **Frame Stride** at `2` or `3` for smooth laptop-CPU playback).
4. Watch the polygon and top status badge switch to **ALERT** (red) when a worker steps into the zone, triggering a snapshot thumbnail in the right sidebar, incrementing KPIs, and plotting a bar on **Alerts Over Time**.
5. Pause or stop, then walk through **Alert Log** (with CSV download), **Snapshot Gallery**, and **Settings & Zone** (demonstrate switching to **Loitering / Dwell Time** or editing polygon vertices live).

## Deploy to Streamlit Community Cloud (Free)

This repo is pre-configured for **Streamlit Community Cloud** (`packages.txt`, headless OpenCV + CPU-only PyTorch in `requirements.txt`, and `.streamlit/config.toml` dark theme).

1. Push this folder to a **GitHub repository** (private works — `.gitignore` excludes `.env`, `.venv`, `yolov8n.pt`, and `alerts/`, while keeping `data/test_cctv.mp4` at ~12 MB):
   ```bash
   git init -b main
   git add .
   git commit -m "AI CCTV Anomaly Detection PoC"
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
   git push -u origin main
   ```
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub** (or choose your private repo).
3. Configure:
   - **Repository:** `<YOUR_USERNAME>/<YOUR_REPO_NAME>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** `3.12`
4. *(Optional)* In **Advanced settings → Secrets** (or **App settings → Secrets**), add root-level keys (automatically exposed as env vars):
   ```toml
   TELEGRAM_BOT_TOKEN = ""
   TELEGRAM_CHAT_ID = ""
   SLACK_WEBHOOK_URL = ""
   ALERT_COOLDOWN_SEC = "10"
   ```
5. Click **Deploy**. On first launch, `yolov8n.pt` auto-downloads (~6 MB) and caches via `@st.cache_resource`.

*Note: On Streamlit Cloud, use **Default Sample Clip** or **Upload MP4** (local webcam index `0` works locally only). Saved `alerts/` and `zone_config.json` edits reset when the container restarts. A `Dockerfile` + `requirements-docker.txt` are also included if you later move to a VPS or paid container host.*

## Test Video Attribution

`data/test_cctv.mp4` is Intel's `worker-zone-detection.mp4` sample clip from [`intel-iot-devkit/sample-videos`](https://github.com/intel-iot-devkit/sample-videos), licensed under **CC-BY-4.0**.
