FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

# System libraries needed by OpenCV headless and PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 matches Hugging Face Spaces runtime requirement)
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only PyTorch first to keep the image small and fast on CPU Spaces
COPY requirements-docker.txt ./
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r requirements-docker.txt

# Copy application files owned by UID 1000
COPY --chown=user:user app.py config.py detector.py alerts.py zone_picker.py zone_config.json ./
COPY --chown=user:user .streamlit/ ./.streamlit/
COPY --chown=user:user data/test_cctv.mp4 data/preview_frame.jpg ./data/

# Prepare writable runtime directories
RUN mkdir -p /app/alerts /app/data/uploads /tmp/Ultralytics /tmp/matplotlib \
    && chown -R user:user /app /tmp/Ultralytics /tmp/matplotlib

USER user

# Pre-download yolov8n.pt during build so the Space starts quickly without cold-start downloads
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

EXPOSE 7860

CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=false", \
     "--browser.gatherUsageStats=false"]
