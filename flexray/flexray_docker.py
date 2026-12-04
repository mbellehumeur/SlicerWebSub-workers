#!/usr/bin/env python3
"""FLEXRAY Hub worker — Docker cu128 backend (Blackwell-friendly).

Same product as ``flexray.py``, but runs inference in ``websub/flexray:cu128``.

Build the image once (from repo root)::

    docker build -t websub/flexray:cu128 \\
      -f flexray/docker/Dockerfile flexray/docker

Download HF weights once (see ``flexray/docker/README.md``)::

    mkdir -p /var/lib/websub-workers/models/flexray
    huggingface-cli download VictorButoi/flexray \\
      --revision 6b63ddf09cfdff99aea494e3738cf243a4e22cdb \\
      --local-dir /var/lib/websub-workers/models/flexray/hf \\
      --include "members/flux0375/*" "ensemble.json" --exclude "*.onnx"

Then::

    python flexray/flexray_docker.py
    python flexray/flexray_docker.py --local

Env:
  FLEXRAY_DOCKER_IMAGE  — override image tag (default websub/flexray:cu128)
  FLEXRAY_DEVICE        — cuda | cpu
  FLEXRAY_GPUS          — Docker --gpus value (default all; none/cpu to omit)
  FLEXRAY_QUALITY       — low | normal | high | xhigh (default low)
  FLEXRAY_THRESHOLD     — mask threshold (default 0.5)

Research-only / CC-BY-NC: not for diagnostic or clinical decision making.

Point the Service Provider onMessage at this script for GPU Docker inference.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_WORKERS_ROOT = _SCRIPT_DIR.parent
for _extra in (
    _SCRIPT_DIR,
    _WORKERS_ROOT,
    _WORKERS_ROOT / "runtime",
    _WORKERS_ROOT / "python_client" / "src",
):
    _extra_str = str(_extra)
    if _extra.is_dir() and _extra_str not in sys.path:
        sys.path.insert(0, _extra_str)

import flexray as fxr  # noqa: E402
from docker_runner import run_flexray_docker_job  # noqa: E402
from result_cache import models_dir  # noqa: E402
from worker import ServiceProviderConfig, run_sync  # noqa: E402


def _run_docker_inference(
    image_path: Path,
    job_dir: Path,
    *,
    quality: str,
    on_status=None,
) -> Path:
    models_cache = models_dir() / fxr.MODEL_ID
    return run_flexray_docker_job(
        image_path,
        job_dir,
        models_cache,
        quality_override=quality,
        on_status=on_status,
        log_path=job_dir / "docker_flexray.log",
    )


fxr._run_inference = _run_docker_inference  # type: ignore[assignment]


if __name__ == "__main__":
    run_sync(
        ServiceProviderConfig(
            product_name=fxr.PRODUCT_NAME,
            events=["dicom-send", "nifti-send", "status-request"],
        ),
        fxr.HANDLERS,
    )
