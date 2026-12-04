# IMPACT-Seg (KonfAI) — Blackwell-capable (PyTorch cu128).
# Weights are NOT baked in; mount host HF_HOME cache at /models.
#
#   docker build -t websub/impactseg:cu128 \
#     -f impactseg/docker/Dockerfile impactseg/docker

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/root \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    IMPACTSEG_DEVICE=cuda \
    IMPACTSEG_MODEL=fine-3d \
    IMPACTSEG_ENSEMBLE=1 \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        ca-certificates \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && python3 -m venv /opt/venv

# cu128 wheels for RTX 50 / sm_120; KonfAI needs Python >=3.11 (Ubuntu 24.04).
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision \
    && pip install "impact-seg-konfai==1.9.0" \
    && pip install --index-url https://download.pytorch.org/whl/cu128 --force-reinstall torchvision

WORKDIR /app
COPY entrypoint.py /app/entrypoint.py

RUN mkdir -p /models /data/input /data/output

ENTRYPOINT ["python", "/app/entrypoint.py"]
