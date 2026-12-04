#!/usr/bin/env python3
"""TANGERINE Hub worker — Docker cu128 backend (Blackwell-friendly).

Same product as ``tangerine.py``, but runs inference in
``websub/tangerine:cu128``.

Build the image once (from repo root)::

    docker build -t websub/tangerine:cu128 \\
      -f tangerine/docker/Dockerfile tangerine/docker
    docker build -t websub/tools:cpu \\
      -f tools/docker/Dockerfile tools/docker

Download Zenodo weights once::

    mkdir -p /var/lib/websub-workers/models/tangerine
    # place tangerine.pth from https://zenodo.org/records/18835750

Then::

    python tangerine/tangerine_docker.py
    python tangerine/tangerine_docker.py --local

Env:
  TANGERINE_DOCKER_IMAGE    — override image tag (default websub/tangerine:cu128)
  TANGERINE_DEVICE          — cuda | cpu
  TANGERINE_GPUS            — Docker --gpus value (default all; none/cpu to omit)
  TANGERINE_EMBEDDING_TYPE  — class | pooled | concat | pre_logits (default)
  TANGERINE_INPUT_SIZE      — cubic resample size (default 256)
  TANGERINE_WEIGHTS         — checkpoint filename under models/tangerine/

Research-only / CC-BY-NC: not for diagnostic or clinical decision making.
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

import tangerine as tg  # noqa: E402
from docker_runner import run_tangerine_docker_job  # noqa: E402
from result_cache import models_dir  # noqa: E402
from worker import ServiceProviderConfig, run_sync  # noqa: E402


def _run_docker_inference(
    nifti_path: Path,
    job_dir: Path,
    *,
    embedding_type: str,
    on_status=None,
) -> Path:
    models_cache = models_dir() / tg.MODEL_ID
    return run_tangerine_docker_job(
        nifti_path,
        job_dir,
        models_cache,
        embedding_type_override=embedding_type,
        on_status=on_status,
        log_path=job_dir / "docker_tangerine.log",
    )


tg._run_inference = _run_docker_inference  # type: ignore[assignment]


if __name__ == "__main__":
    run_sync(
        ServiceProviderConfig(
            product_name=tg.PRODUCT_NAME,
            events=["dicom-send", "nifti-send", "status-request"],
        ),
        tg.HANDLERS,
    )
