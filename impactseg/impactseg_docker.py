#!/usr/bin/env python3
"""IMPACTSeg Hub worker — Docker cu128 backend (Blackwell-friendly).

Same product as ``impactseg.py``, but runs inference in
``websub/impactseg:cu128``.

Build images once (from repo root)::

    docker build -t websub/impactseg:cu128 \\
      -f impactseg/docker/Dockerfile impactseg/docker
    docker build -t websub/tools:cpu \\
      -f tools/docker/Dockerfile tools/docker

Weights (not baked in)::

    mkdir -p /var/lib/websub-workers/models/impactseg
    HF_HOME=/var/lib/websub-workers/models/impactseg \\
      hf download HCedric/IMPACTSeg \\
      --revision 21c630b7987c70fac1bd5dd4613f5b3bab56a3d8

Then::

    python impactseg/impactseg_docker.py
    python impactseg/impactseg_docker.py --local

Env:
  IMPACTSEG_DOCKER_IMAGE    — override image tag
  IMPACTSEG_DEVICE          — cuda | cpu
  IMPACTSEG_GPUS            — Docker --gpus value (default all)
  IMPACTSEG_DOCKER_SHM_SIZE — Docker --shm-size (default 8g)
  IMPACTSEG_MODEL           — fine-3d (default) | fine-2.5d | coarse-3d
                              (alias: coarse)
  IMPACTSEG_ENSEMBLE        — 1 (default) | 5
  WEBSUB_TOOLS_DOCKER_IMAGE — override tools sidecar tag

Point the Service Provider onMessage at this script for GPU Docker inference.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional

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

import impactseg as ims  # noqa: E402
from docker_runner import run_impactseg_docker_job  # noqa: E402
from worker import ServiceProviderConfig, run_sync  # noqa: E402


def _run_inference_docker(
    nifti_path: Path,
    output_dir: Path,
    *,
    job_dir: Optional[Path] = None,
    model: str = ims.DEFAULT_MODEL,
    ensemble: int = ims.DEFAULT_ENSEMBLE,
    on_status: Optional[Callable[[str], None]] = None,
) -> Path:
    resolved_job = job_dir or Path(output_dir).resolve().parent
    return run_impactseg_docker_job(
        nifti_path,
        output_dir,
        job_dir=resolved_job,
        model=model,
        ensemble=ensemble,
        on_status=on_status,
        log_path=resolved_job / "docker_impactseg.log",
    )


# Swap inference backend; keep download / publish / status from the host module.
ims._run_inference = _run_inference_docker


if __name__ == "__main__":
    run_sync(
        ServiceProviderConfig(
            product_name=ims.PRODUCT_NAME,
            events=["dicom-send", "nifti-send", "status-request"],
        ),
        ims.HANDLERS,
    )
