# TANGERINE / 3D-MAE encoder embeddings — Blackwell-capable (PyTorch cu128).
# Weights are NOT baked in; mount host cache at /models (tangerine.pth).
#
#   docker build -t websub/tangerine:cu128 \
#     -f tangerine/docker/Dockerfile tangerine/docker

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TANGERINE_DEVICE=cuda \
    TANGERINE_EMBEDDING_TYPE=pre_logits \
    TANGERINE_INPUT_SIZE=256 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/3d-mae

ARG MAE_GIT_URL=https://github.com/niccolo246/3D-MAE-MedImaging.git
ARG MAE_GIT_REF=5bc575f593197097e4d68503bb94bb1c9bb4f1d3

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        ca-certificates \
        curl \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && python3 -m venv /opt/venv

RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision \
    && pip install \
        numpy==1.26.4 \
        pandas==2.2.2 \
        monai==1.3.0 \
        SimpleITK==2.3.1 \
        timm==0.9.16 \
        scikit-learn==1.4.2 \
        scipy==1.13.0

RUN git clone "${MAE_GIT_URL}" /opt/3d-mae \
    && cd /opt/3d-mae \
    && git checkout "${MAE_GIT_REF}" \
    && rm -rf /opt/3d-mae/.git /opt/3d-mae/.idea /opt/3d-mae/__pycache__

WORKDIR /app
COPY entrypoint.py /app/entrypoint.py

RUN mkdir -p /models /data/input /data/output

ENTRYPOINT ["python", "/app/entrypoint.py"]
