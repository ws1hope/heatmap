# syntax=docker/dockerfile:1.6
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HEATMAP_DATA_DIR=/data

# OpenCV-headless and Pillow need a few system libs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first to maximize Docker cache hits.
COPY requirements.txt /app/requirements.txt
# Install CPU-only torch wheels to keep the image lean — switch to the CUDA
# index URL or to a runtime-with-CUDA base image for GPU deployments.
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        torch torchvision && \
    pip install -r requirements.txt

COPY app /app/app

# Pre-create the data dir so the StaticFiles mount works on first boot.
RUN mkdir -p /data/images /data/models /data/results

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
