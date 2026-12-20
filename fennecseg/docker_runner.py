"""Run FennecSeg via the local cu128 Docker image."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional

LOGGER = logging.getLogger("FENNECSEG.docker")
StatusFn = Callable[[str], None]

_FENNECSEG_DIR = Path(__file__).resolve().parent
_MODELS_JSON = _FENNECSEG_DIR / "models.json"

DEFAULT_IMAGE = "websub/fennecseg:cu128"
IMAGE_ENV = "FENNECSEG_DOCKER_IMAGE"
DEVICE_ENV = "FENNECSEG_DEVICE"
GPUS_ENV = "FENNECSEG_GPUS"
SHM_SIZE_ENV = "FENNECSEG_DOCKER_SHM_SIZE"
DEFAULT_GPUS = "all"
DEFAULT_SHM_SIZE = "8g"
HF_REPO = "amine0110/fennecseg"
HF_REVISION = "2176e59e34cf913309130e83bce01d5a26ae2233"


@lru_cache(maxsize=1)
def load_models_catalog() -> Dict[str, dict]:
    """Return model id → metadata from ``models.json``."""
    if not _MODELS_JSON.is_file():
        raise FileNotFoundError(f"missing catalog: {_MODELS_JSON}")
    data = json.loads(_MODELS_JSON.read_text(encoding="utf-8"))
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise ValueError(
            f"invalid models.json: expected models array in {_MODELS_JSON}"
        )
    out: Dict[str, dict] = {}
    for entry in models:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or entry.get("name") or "").strip()
        if not model_id:
            continue
        out[model_id] = dict(entry)
    if not out:
        raise ValueError(f"no models found in {_MODELS_JSON}")
    return out


def canonicalize_model_id(model_name: str) -> str:
    return str(validate_model(model_name)["id"]).strip()


def validate_model(model_name: str) -> dict:
    """Return model metadata or raise ValueError if unknown."""
    name = (model_name or "").strip()
    if not name:
        raise ValueError("model name is empty")
    catalog = load_models_catalog()
    model = catalog.get(name)
    if model is None and "-" in name:
        model = catalog.get(name.replace("-", "_"))
    if model is None:
        model = catalog.get(name.lower())
    if not model:
        known = ", ".join(sorted(catalog))
        raise ValueError(f"unknown FennecSeg model: {name} (known: {known})")
    return model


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
        LOGGER.info("FENNECSEG docker image local: %s", tag)
        return tag
    hint = (
        f"Docker image {tag} not found. Build it once:\n"
        "  docker build -t websub/fennecseg:cu128 "
        "-f fennecseg/docker/Dockerfile fennecseg/docker"
    )
    LOGGER.error(hint)
    if on_status:
        on_status(f"ERROR: missing image {tag} — build fennecseg/docker")
    raise RuntimeError(hint)


def ensure_weights(
    models_dir: Path, *, on_status: Optional[StatusFn] = None
) -> None:
    """Require a pre-fetched Hugging Face snapshot or a flat model package."""
    models_dir = Path(models_dir).resolve()
    hub_marker = models_dir / "hub" / "models--amine0110--fennecseg"
    catalog = load_models_catalog()
    flat_hit = any(
        (models_dir / model_id / "weights.safetensors").is_file()
        for model_id in catalog
    )
    if hub_marker.is_dir() or flat_hit:
        return
    hint = (
        f"FennecSeg weights not found under {models_dir}. Download once:\n"
        f"  mkdir -p {models_dir}\n"
        f"  HF_HOME={models_dir} hf download {HF_REPO} "
        f"--revision {HF_REVISION}"
    )
    LOGGER.error(hint)
    if on_status:
        on_status("ERROR: missing FennecSeg weights — see fennecseg/README.md")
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


def _cli_device(gpus: str) -> str:
    if not gpus:
        return "cpu"
    raw = (os.environ.get(DEVICE_ENV) or "").strip().lower()
    if raw in ("cpu",):
        return "cpu"
    return "cuda"


def _prepare_input(nifti_path: Path, job_dir: Path) -> Path:
    """Stage the input NIfTI once; return host docker_in dir."""
    docker_in = job_dir / "docker_in"
    if docker_in.exists():
        shutil.rmtree(docker_in)
    docker_in.mkdir(parents=True)

    nifti_path = Path(nifti_path).resolve()
    if not nifti_path.is_file():
        raise FileNotFoundError(f"FennecSeg input not found: {nifti_path}")
    dest = docker_in / nifti_path.name
    try:
        os.link(nifti_path, dest)
    except OSError:
        shutil.copy2(nifti_path, dest)
    return docker_in


def model_docker_out(job_dir: Path, model: str) -> Path:
    return Path(job_dir) / "docker_out" / model


def _find_seg_nifti(pred_dir: Path, model: str) -> Optional[Path]:
    preferred = pred_dir / f"{model}_seg.nii.gz"
    if preferred.is_file():
        return preferred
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
    model: str,
    device: str,
    gpus: str,
    shm_size: str,
    log_fh,
    on_status: Optional[StatusFn],
) -> str:
    """Run one container; return combined stdout. Raises RuntimeError on failure."""
    command: List[str] = ["docker", "run", "--rm", "-t", "--shm-size", shm_size]
    if gpus:
        command += ["--gpus", gpus]
    command += [
        "-e",
        "HF_HOME=/models",
        "-e",
        f"FENNECSEG_HUB_REVISION={HF_REVISION}",
        "-e",
        f"FENNECSEG_MODEL={model}",
        "-e",
        f"FENNECSEG_DEVICE={device}",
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
    LOGGER.info("FENNECSEG docker: %s", " ".join(command))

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
            LOGGER.info("FENNECSEG.docker| %s", text)
            if on_status and text.startswith("FENNECSEG.docker:"):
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


def run_fennecseg_docker_job(
    nifti_path: Path,
    output_dir: Path,
    *,
    model: str,
    job_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Run one FennecSeg model in Docker; return path to ``{model}_seg.nii.gz``."""
    model = canonicalize_model_id(model)
    tag = ensure_image(on_status=on_status)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    job_dir = Path(job_dir or output_dir.parent).resolve()
    if models_dir is None:
        from result_cache import models_dir as _models_root

        models_dir = _models_root() / "fennecseg"
    models_dir = Path(models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    ensure_weights(models_dir, on_status=on_status)

    docker_in = job_dir / "docker_in"
    if not docker_in.is_dir() or not any(docker_in.iterdir()):
        docker_in = _prepare_input(Path(nifti_path), job_dir)
    docker_out = model_docker_out(job_dir, model)
    docker_out.mkdir(parents=True, exist_ok=True)

    gpus = _resolve_gpus()
    shm_size = (
        os.environ.get(SHM_SIZE_ENV) or DEFAULT_SHM_SIZE
    ).strip() or DEFAULT_SHM_SIZE
    log_file = (
        Path(log_path) if log_path else job_dir / f"docker_fennecseg_{model}.log"
    )

    preferred_device = _cli_device(gpus)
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
                        f"Running FennecSeg (Docker {tag}, "
                        f"device={device}, model={model})…"
                    )
                _clear_dir(docker_out)
                _docker_once(
                    tag=tag,
                    docker_in=docker_in,
                    docker_out=docker_out,
                    models_dir=models_dir,
                    model=model,
                    device=device,
                    gpus=run_gpus,
                    shm_size=shm_size,
                    log_fh=log_fh,
                    on_status=on_status,
                )
                elapsed = time.monotonic() - started
                if on_status:
                    on_status(
                        f"Segmentation finished ({model}, {device}, "
                        f"{elapsed:.0f}s)"
                    )
                result = _find_seg_nifti(docker_out, model)
                if result is None:
                    raise RuntimeError(
                        "FennecSeg container exited without a NIfTI labelmap"
                    )
                dest = output_dir / f"{model}_seg.nii.gz"
                if result.resolve() != dest.resolve():
                    shutil.copy2(result, dest)
                tsv_src = docker_out / "structures.tsv"
                if tsv_src.is_file():
                    shutil.copy2(tsv_src, output_dir / f"{model}_structures.tsv")
                meta_src = docker_out / "meta.json"
                if meta_src.is_file():
                    shutil.copy2(meta_src, output_dir / f"{model}_meta.json")
                return dest.resolve()
            except Exception as exc:
                last_error = exc
                LOGGER.exception(
                    "FENNECSEG docker failed model=%s device=%s", model, device
                )
                if on_status:
                    on_status(f"Segmentation failed ({model}, {device}): {exc}")
                _clear_dir(docker_out)

    raise RuntimeError(f"FennecSeg Docker job failed ({model}): {last_error}")
