# FennecSeg compact CT segmentation — Blackwell-capable (PyTorch cu128).
# Weights are NOT baked in; mount host HF_HOME cache at /models.
#
#   docker build -t websub/fennecseg:cu128 \
#     -f fennecseg/docker/Dockerfile fennecseg/docker

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/root \
    HF_HOME=/models \
    FENNECSEG_DEVICE=cuda \
    FENNECSEG_MODEL=abdomen14 \
    PATH=/opt/venv/bin:$PATH

ARG FENNECSEG_GIT_URL=https://github.com/pycadd/FennecSeg.git
ARG FENNECSEG_GIT_REF=03eff0694f74226beb1604b1bf8517e392f2ccdf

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

# cu128 wheels for RTX 50 / sm_120. Library 0.4.0 (fennecseg[hub]).
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu128 torch \
    && pip install "fennecseg[hub] @ git+${FENNECSEG_GIT_URL}@${FENNECSEG_GIT_REF}" \
    && pip install --index-url https://download.pytorch.org/whl/cu128 --force-reinstall torch

WORKDIR /app
COPY entrypoint.py /app/entrypoint.py

RUN mkdir -p /models /data/input /data/output

ENTRYPOINT ["python", "/app/entrypoint.py"]
