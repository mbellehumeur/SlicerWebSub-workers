# FleXray clinical X-ray segmentation — Blackwell-capable (PyTorch cu128).
# Weights are NOT baked in; mount host cache at /models (HF bundle tree).
#
#   docker build -t websub/flexray:cu128 \
#     -f flexray/docker/Dockerfile flexray/docker

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/root \
    FLEXRAY_DEVICE=cuda \
    FLEXRAY_QUALITY=low \
    FLEXRAY_THRESHOLD=0.5 \
    HF_HUB_OFFLINE=1 \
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

# cu128 wheels for RTX 50 / sm_120
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision \
    && pip install "flexray[dicom]==1.0.3" highdicom pydicom pillow numpy \
        "pylibjpeg>=2.0" "pylibjpeg-libjpeg>=2.1" \
    && pip install --index-url https://download.pytorch.org/whl/cu128 --force-reinstall torchvision

WORKDIR /app
COPY entrypoint.py /app/entrypoint.py

RUN mkdir -p /models /data/input /data/output

ENTRYPOINT ["python", "/app/entrypoint.py"]
