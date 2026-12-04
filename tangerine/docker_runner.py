"""Run TANGERINE encoder embedding extraction via the local cu128 Docker image."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional

LOGGER = logging.getLogger("TANGERINE.docker")
StatusFn = Callable[[str], None]

DEFAULT_IMAGE = "websub/tangerine:cu128"
IMAGE_ENV = "TANGERINE_DOCKER_IMAGE"
DEVICE_ENV = "TANGERINE_DEVICE"
GPUS_ENV = "TANGERINE_GPUS"
EMBEDDING_TYPE_ENV = "TANGERINE_EMBEDDING_TYPE"
WEIGHTS_ENV = "TANGERINE_WEIGHTS"
INPUT_SIZE_ENV = "TANGERINE_INPUT_SIZE"
DEFAULT_GPUS = "all"
DEFAULT_EMBEDDING_TYPE = "pre_logits"
DEFAULT_WEIGHTS = "tangerine.pth"
DEFAULT_INPUT_SIZE = "256"
ZENODO_URL = "https://zenodo.org/records/18835750"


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
        LOGGER.info("TANGERINE docker image local: %s", tag)
        return tag
    hint = (
        f"Docker image {tag} not found. Build it once:\n"
        "  docker build -t websub/tangerine:cu128 "
        "-f tangerine/docker/Dockerfile tangerine/docker"
    )
    LOGGER.error(hint)
    if on_status:
        on_status(f"ERROR: missing image {tag} — build tangerine/docker")
    raise RuntimeError(hint)


def _resolve_gpus() -> str:
    device = (os.environ.get(DEVICE_ENV) or "").strip().lower()
    if device == "cpu":
        return ""
    raw = (os.environ.get(GPUS_ENV) or "").strip()
    if raw.lower() in ("none", "off", "cpu", "false", "0", "no"):
        return ""
    if raw:
        return raw
    return DEFAULT_GPUS


def embedding_type(override: Optional[str] = None) -> str:
    raw = (override if override is not None else os.environ.get(EMBEDDING_TYPE_ENV) or "")
    value = str(raw).strip() or DEFAULT_EMBEDDING_TYPE
    if value == "normalized_concat":
        return "pre_logits"
    return value


def weights_name() -> str:
    return (
        os.environ.get(WEIGHTS_ENV) or DEFAULT_WEIGHTS
    ).strip() or DEFAULT_WEIGHTS


def input_size() -> str:
    return (
        os.environ.get(INPUT_SIZE_ENV) or DEFAULT_INPUT_SIZE
    ).strip() or DEFAULT_INPUT_SIZE


def ensure_weights(
    models_dir: Path, *, on_status: Optional[StatusFn] = None
) -> Path:
    """Require host-mounted ``tangerine.pth`` (do not bake into the image)."""
    models_dir = Path(models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / weights_name()
    if path.is_file():
        return path
    hint = (
        f"Missing TANGERINE weights at {path}. "
        f"Download {weights_name()} from {ZENODO_URL} into {models_dir}."
    )
    LOGGER.error(hint)
    if on_status:
        on_status(f"ERROR: missing weights {path.name} — see Zenodo 18835750")
    raise FileNotFoundError(hint)


def _hardlink_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _prepare_io(nifti_path: Path, job_dir: Path) -> tuple[Path, Path]:
    docker_in = job_dir / "docker_in"
    docker_out = job_dir / "docker_out"
    if docker_in.exists():
        shutil.rmtree(docker_in)
    if docker_out.exists():
        shutil.rmtree(docker_out)
    docker_in.mkdir(parents=True)
    docker_out.mkdir(parents=True)
    dest_name = nifti_path.name
    if not dest_name.lower().endswith((".nii", ".nii.gz")):
        dest_name = f"{nifti_path.name}.nii.gz"
    _hardlink_or_copy(nifti_path, docker_in / dest_name)
    return docker_in, docker_out


def _find_embeddings_json(out_dir: Path) -> Optional[Path]:
    preferred = out_dir / "embeddings.json"
    if preferred.is_file():
        return preferred
    matches = sorted(out_dir.glob("*.json"))
    return matches[0] if matches else None


def run_tangerine_docker_job(
    nifti_path: Path,
    job_dir: Path,
    models_dir: Path,
    *,
    embedding_type_override: Optional[str] = None,
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Run the TANGERINE container; return host path to ``embeddings.json``."""
    tag = ensure_image(on_status=on_status)
    nifti_path = Path(nifti_path).resolve()
    job_dir = Path(job_dir).resolve()
    models_dir = Path(models_dir).resolve()
    ensure_weights(models_dir, on_status=on_status)

    docker_in, docker_out = _prepare_io(nifti_path, job_dir)
    gpus = _resolve_gpus()
    device = "cpu" if not gpus else (
        (os.environ.get(DEVICE_ENV) or "cuda").strip().lower() or "cuda"
    )
    emb_type = embedding_type(embedding_type_override)
    size = input_size()
    weights = weights_name()

    command: List[str] = ["docker", "run", "--rm", "-t"]
    if gpus:
        command += ["--gpus", gpus]
    command += [
        "-e",
        f"TANGERINE_DEVICE={device}",
        "-e",
        f"TANGERINE_EMBEDDING_TYPE={emb_type}",
        "-e",
        f"TANGERINE_INPUT_SIZE={size}",
        "-e",
        f"TANGERINE_WEIGHTS={weights}",
        "-v",
        f"{docker_in}:/data/input:ro",
        "-v",
        f"{docker_out}:/data/output",
        "-v",
        f"{models_dir}:/models:ro",
        tag,
    ]

    log_file = Path(log_path) if log_path else job_dir / "docker_tangerine.log"
    LOGGER.info(
        "TANGERINE docker run image=%s gpus=%s embedding_type=%s "
        "models=%s log=%s",
        tag,
        gpus or "cpu",
        emb_type,
        models_dir,
        log_file,
    )
    if on_status:
        on_status(f"Running TANGERINE (Docker {tag}, device={device})…")

    with open(log_file, "w", encoding="utf-8") as log_fh:
        log_fh.write(" ".join(command) + "\n\n")
        log_fh.flush()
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
                LOGGER.info("TANGERINE.docker| %s", text)
                if on_status and len(text) <= 200 and (
                    text.startswith("TANGERINE.docker:")
                    or "resampling" in text
                ):
                    on_status(text[:180])
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(
            f"docker run exited {proc.returncode} (see {log_file})"
        )

    result = _find_embeddings_json(docker_out)
    if result is None:
        raise FileNotFoundError(
            f"No embeddings.json under {docker_out} (see {log_file})"
        )
    return result.resolve()
