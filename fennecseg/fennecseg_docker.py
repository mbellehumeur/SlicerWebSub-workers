#!/usr/bin/env python3
"""FENNECSEG Hub worker — Docker cu128 backend (Blackwell-friendly).

Same product as ``fennecseg.py``, but runs inference in
``websub/fennecseg:cu128``.

Build images once (from repo root)::

    docker build -t websub/fennecseg:cu128 \\
      -f fennecseg/docker/Dockerfile fennecseg/docker
    docker build -t websub/tools:cpu \\
      -f tools/docker/Dockerfile tools/docker

Weights (not baked in)::

    mkdir -p /var/lib/websub-workers/models/fennecseg
    HF_HOME=/var/lib/websub-workers/models/fennecseg \\
      hf download amine0110/fennecseg \\
      --revision 2176e59e34cf913309130e83bce01d5a26ae2233

Then::

    python fennecseg/fennecseg_docker.py
    python fennecseg/fennecseg_docker.py --local

Env:
  FENNECSEG_DOCKER_IMAGE    — override image tag
  FENNECSEG_DEVICE          — cuda | cpu
  FENNECSEG_GPUS            — Docker --gpus value (default all)
  FENNECSEG_DOCKER_SHM_SIZE — Docker --shm-size (default 8g)
  FENNECSEG_MODEL           — default catalog id if context omits models
  FENNECSEG_MODELS          — comma-separated default ids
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

import fennecseg as fs  # noqa: E402
from docker_runner import run_fennecseg_docker_job  # noqa: E402
from worker import ServiceProviderConfig, run_sync  # noqa: E402


def _run_fennecseg_docker(
    nifti_path: Path,
    output_dir: Path,
    *,
    model: str,
    job_dir: Optional[Path] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> Optional[Path]:
    resolved_job = job_dir or Path(output_dir).resolve().parent
    return run_fennecseg_docker_job(
        nifti_path,
        output_dir,
        model=model,
        job_dir=resolved_job,
        on_status=on_status,
        log_path=resolved_job / f"docker_fennecseg_{model}.log",
    )


# Swap inference backend; keep download / publish / status from the host module.
fs._run_fennecseg = _run_fennecseg_docker


if __name__ == "__main__":
    run_sync(
        ServiceProviderConfig(
            product_name=fs.PRODUCT_NAME,
            events=["dicom-send", "nifti-send", "status-request"],
        ),
        fs.HANDLERS,
    )
