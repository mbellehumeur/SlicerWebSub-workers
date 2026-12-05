"""Run IMPACT-Seg via the local cu128 Docker image."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, List, Optional

LOGGER = logging.getLogger("IMPACTSEG.docker")
StatusFn = Callable[[str], None]

DEFAULT_IMAGE = "websub/impactseg:cu128"
IMAGE_ENV = "IMPACTSEG_DOCKER_IMAGE"
DEVICE_ENV = "IMPACTSEG_DEVICE"
GPUS_ENV = "IMPACTSEG_GPUS"
SHM_SIZE_ENV = "IMPACTSEG_DOCKER_SHM_SIZE"
DEFAULT_GPUS = "all"
DEFAULT_SHM_SIZE = "8g"
DEFAULT_MODEL = "fine-3d"
DEFAULT_ENSEMBLE = 5
HF_REPO = "HCedric/IMPACTSeg"


def image_tag() -> str:
    return (os.environ.get(IMAGE_ENV) or DEFAULT_IMAGE).strip() or DEFAULT_IMAGE


def image_is_local(tag: str) -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", tag],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def ensure_image(*, on_status: Optional[StatusFn] = None) -> str:
    tag = image_tag()
    if image_is_local(tag):
        LOGGER.info("IMPACTSEG docker image local: %s", tag)
        return tag
    hint = (
        f"Docker image {tag} not found. Build it once:\n"
        "  docker build -t websub/impactseg:cu128 "
        "-f impactseg/docker/Dockerfile impactseg/docker"
    )
    LOGGER.error(hint)
    if on_status:
        on_status(f"ERROR: missing image {tag} — build impactseg/docker")
    raise RuntimeError(hint)


def ensure_weights(
    models_dir: Path, *, on_status: Optional[StatusFn] = None
) -> None:
    """Require a pre-fetched Hugging Face snapshot under ``models_dir``."""
    models_dir = Path(models_dir).resolve()
    hub_marker = (
        models_dir
        / "hub"
        / "models--HCedric--IMPACTSeg"
    )
    flat_fine = models_dir / "fine-3d"
    flat_coarse = models_dir / "coarse"
    flat_coarse_3d = models_dir / "coarse-3d"
    if hub_marker.is_dir() or flat_fine.is_dir() or flat_coarse.is_dir() or flat_coarse_3d.is_dir():
        return
    hint = (
        f"IMPACTSeg weights not found under {models_dir}. Download once:\n"
        f"  mkdir -p {models_dir}\n"
        f"  HF_HOME={models_dir} hf download {HF_REPO} "
        f"--revision 21c630b7987c70fac1bd5dd4613f5b3bab56a3d8"
    )
    LOGGER.error(hint)
    if on_status:
        on_status("ERROR: missing IMPACTSeg weights — see impactseg/README.md")
    raise FileNotFoundError(hint)


def _resolve_gpus() -> str:
    device = (os.environ.get(DEVICE_ENV) or "").strip().lower()
    if device in ("cpu",):
        return ""
    raw = (os.environ.get(GPUS_ENV) or "").strip()
    if raw.lower() in ("none", "off", "cpu", "false", "0", "no"):
        return ""
    if raw:
        return raw
    return DEFAULT_GPUS


def model_value(model: Optional[str] = None) -> str:
    raw = (model or "").strip().lower().replace("_", "-")
    if raw == "coarse":
        raw = "coarse-3d"
    if raw in ("fine-3d", "fine-2.5d", "coarse-3d"):
        return raw
    return DEFAULT_MODEL


def ensemble_value(ensemble: Optional[int] = None, *, model: str = DEFAULT_MODEL) -> int:
    if model.startswith("coarse"):
        return 1
    if ensemble in (1, 5):
        return int(ensemble)
    return DEFAULT_ENSEMBLE


def _prepare_io(nifti_path: Path, job_dir: Path) -> tuple[Path, Path, str]:
    """Return (host_in, host_out, container input path)."""
    docker_in = job_dir / "docker_in"
    docker_out = job_dir / "docker_out"
    if docker_in.exists():
        shutil.rmtree(docker_in)
    if docker_out.exists():
        shutil.rmtree(docker_out)
    docker_in.mkdir(parents=True)
    docker_out.mkdir(parents=True)

    nifti_path = Path(nifti_path).resolve()
    if not nifti_path.is_file():
        raise FileNotFoundError(f"IMPACTSeg input not found: {nifti_path}")
    dest = docker_in / nifti_path.name
    try:
        os.link(nifti_path, dest)
    except OSError:
        shutil.copy2(nifti_path, dest)
    container_i = f"/data/input/{nifti_path.name}"
    return docker_in, docker_out, container_i


def _find_seg_nifti(pred_dir: Path) -> Optional[Path]:
    preferred = pred_dir / "segmentation.nii.gz"
    if preferred.is_file():
        return preferred
    preferred_nii = pred_dir / "segmentation.nii"
    if preferred_nii.is_file():
        return preferred_nii
    matches = sorted(pred_dir.glob("*_seg.nii.gz")) + sorted(
        pred_dir.glob("*_seg.nii")
    )
    if matches:
        return matches[0]
    candidates = [
        p
        for p in sorted(pred_dir.rglob("*.nii*"))
        if p.is_file() and "prepared" not in p.parts
    ]
    return candidates[0] if candidates else None


def _clear_dir(path: Path) -> None:
    if not path.is_dir():
        return
    for entry in path.iterdir():
        if entry.is_file():
            entry.unlink()
        elif entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)


def _docker_once(
    *,
    tag: str,
    docker_in: Path,
    docker_out: Path,
    models_dir: Path,
    gpus: str,
    shm_size: str,
    model: str,
    ensemble: int,
    device: str,
    log_fh,
    on_status: Optional[StatusFn],
) -> str:
    """Run one container; return combined stdout. Raises RuntimeError on failure."""
    command: List[str] = ["docker", "run", "--rm", "-t", "--shm-size", shm_size]
    if gpus:
        command += ["--gpus", gpus]
    # Do not set HF_HUB_OFFLINE: KonfAI still lists the Hub app tree over HTTP
    # even when weights are already cached under HF_HOME. Blobs stay local.
    command += [
        "-e",
        "HF_HOME=/models",
        "-e",
        f"IMPACTSEG_MODEL={model}",
        "-e",
        f"IMPACTSEG_ENSEMBLE={ensemble}",
        "-e",
        f"IMPACTSEG_DEVICE={device}",
        "-v",
        f"{docker_in}:/data/input:ro",
        "-v",
        f"{docker_out}:/data/output",
        "-v",
        f"{models_dir}:/models",
        tag,
    ]

    log_fh.write(" ".join(command) + "\n\n")
    log_fh.flush()
    LOGGER.info("IMPACTSEG docker: %s", " ".join(command))

    chunks: List[str] = []
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        text = line.rstrip()
        log_fh.write(line)
        log_fh.flush()
        if text:
            chunks.append(text)
            LOGGER.info("IMPACTSEG.docker| %s", text)
            if on_status and text.startswith("IMPACTSEG.docker:"):
                on_status(text[:180])
            elif on_status and len(text) <= 200:
                on_status(text[:180])
    proc.wait()
    output = "\n".join(chunks)
    if proc.returncode != 0:
        raise RuntimeError(
            f"docker exit {proc.returncode}\n{output[-4000:]}"
        )
    return output


def run_impactseg_docker_job(
    nifti_path: Path,
    output_dir: Path,
    *,
    job_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    model: str = DEFAULT_MODEL,
    ensemble: int = DEFAULT_ENSEMBLE,
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Run IMPACT-Seg in Docker; return path to ``segmentation.nii.gz``."""
    tag = ensure_image(on_status=on_status)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    job_dir = Path(job_dir or output_dir.parent).resolve()
    if models_dir is None:
        from result_cache import models_dir as _models_root

        models_dir = _models_root() / "impactseg"
    models_dir = Path(models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    ensure_weights(models_dir, on_status=on_status)

    model = model_value(model)
    ensemble = ensemble_value(ensemble, model=model)
    docker_in, docker_out, _container_i = _prepare_io(Path(nifti_path), job_dir)
    gpus = _resolve_gpus()
    shm_size = (
        os.environ.get(SHM_SIZE_ENV) or DEFAULT_SHM_SIZE
    ).strip() or DEFAULT_SHM_SIZE
    log_file = Path(log_path) if log_path else job_dir / "docker_impactseg.log"

    preferred_device = "cpu" if not gpus else (
        (os.environ.get(DEVICE_ENV) or "cuda").strip().lower() or "cuda"
    )
    if preferred_device not in ("cuda", "cpu"):
        preferred_device = "cuda" if gpus else "cpu"
    devices = (
        [preferred_device]
        if preferred_device == "cpu"
        else [preferred_device, "cpu"]
    )

    last_error: Optional[Exception] = None
    with open(log_file, "w", encoding="utf-8") as log_fh:
        for device in devices:
            run_gpus = gpus if device == "cuda" else ""
            try:
                started = time.monotonic()
                if on_status:
                    on_status(
                        f"Running IMPACTSeg (Docker {tag}, "
                        f"device={device}, model={model}, ensemble={ensemble})…"
                    )
                _clear_dir(docker_out)
                _docker_once(
                    tag=tag,
                    docker_in=docker_in,
                    docker_out=docker_out,
                    models_dir=models_dir,
                    gpus=run_gpus,
                    shm_size=shm_size,
                    model=model,
                    ensemble=ensemble,
                    device=device,
                    log_fh=log_fh,
                    on_status=on_status,
                )
                elapsed = time.monotonic() - started
                if on_status:
                    on_status(
                        f"Segmentation finished ({device}, {elapsed:.0f}s)"
                    )
                result = _find_seg_nifti(docker_out)
                if result is None:
                    raise RuntimeError(
                        "IMPACTSeg container exited without a NIfTI labelmap"
                    )
                dest = output_dir / "segmentation.nii.gz"
                if result.resolve() != dest.resolve():
                    shutil.copy2(result, dest)
                meta_src = docker_out / "meta.json"
                if meta_src.is_file():
                    shutil.copy2(meta_src, output_dir / "meta.json")
                return dest.resolve()
            except Exception as exc:
                last_error = exc
                LOGGER.exception("IMPACTSEG docker failed device=%s", device)
                if on_status:
                    on_status(f"Segmentation failed ({device}): {exc}")
                _clear_dir(docker_out)

    raise RuntimeError(
        f"IMPACTSeg Docker job failed: {last_error}"
    )
