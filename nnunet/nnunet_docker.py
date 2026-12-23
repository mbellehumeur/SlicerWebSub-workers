#!/usr/bin/env python3
"""NNUNET Hub worker — Docker cu128 backend (Blackwell-friendly).

Same product as ``nnunet.py``, but runs inference in
``websub/nnunet:cu128``.

Build images once (from repo root)::

    docker build -t websub/nnunet:cu128 \\
      -f nnunet/docker/Dockerfile nnunet/docker
    docker build -t websub/tools:cpu \\
      -f tools/docker/Dockerfile tools/docker

Weights download on first use into
``/var/lib/websub-workers/models/nnunet`` (``nnUNet_hub_cache``).

Then::

    python nnunet/nnunet_docker.py
    python nnunet/nnunet_docker.py --local

Env:
  NNUNET_DOCKER_IMAGE    — override image tag
  NNUNET_DEVICE          — cuda | cpu
  NNUNET_GPUS            — Docker --gpus value (default all)
  NNUNET_DOCKER_SHM_SIZE — Docker --shm-size (default 8g)
  NNUNET_MODEL           — default catalog id if context omits models
  NNUNET_MODELS          — comma-separated default ids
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

import nnunet as nnunet_worker  # noqa: E402
from docker_runner import run_nnunet_docker_job  # noqa: E402
from worker import ServiceProviderConfig, run_sync  # noqa: E402


def _run_nnunet_docker(
    nifti_path: Path,
    output_dir: Path,
    *,
    model: str,
    job_dir: Optional[Path] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> Optional[Path]:
    resolved_job = job_dir or Path(output_dir).resolve().parent
    return run_nnunet_docker_job(
        nifti_path,
        output_dir,
        model=model,
        job_dir=resolved_job,
        on_status=on_status,
        log_path=resolved_job / f"docker_nnunet_{model}.log",
    )


# Swap inference backend; keep download / publish / status from the host module.
nnunet_worker._run_nnunet = _run_nnunet_docker


if __name__ == "__main__":
    run_sync(
        ServiceProviderConfig(
            product_name=nnunet_worker.PRODUCT_NAME,
            events=["dicom-send", "nifti-send", "status-request"],
        ),
        nnunet_worker.HANDLERS,
    )
