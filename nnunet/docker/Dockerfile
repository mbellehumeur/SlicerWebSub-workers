# Official nnU-Net Model Hub inference — Blackwell-capable (PyTorch cu128).
# Weights are NOT baked in; mount host hub cache at /models.
#
#   docker build -t websub/nnunet:cu128 \
#     -f nnunet/docker/Dockerfile nnunet/docker

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/root \
    nnUNet_hub_cache=/models \
    HF_HOME=/models/hf \
    TORCHINDUCTOR_CACHE_DIR=/models/torchinductor \
    NNUNET_DEVICE=cuda \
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

# cu128 wheels for RTX 50 / sm_120. nnU-Net v2.9 needs Python >= 3.11.
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu128 torch \
    && pip install "nnunetv2==2.9.0" \
    && pip install --index-url https://download.pytorch.org/whl/cu128 --force-reinstall torch

WORKDIR /app
COPY entrypoint.py /app/entrypoint.py

RUN mkdir -p /models /data/input /data/output

ENTRYPOINT ["python", "/app/entrypoint.py"]
