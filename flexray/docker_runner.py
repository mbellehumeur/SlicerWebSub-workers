"""Run FleXray via the local cu128 Docker image."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Sequence

LOGGER = logging.getLogger("FLEXRAY.docker")
StatusFn = Callable[[str], None]

DEFAULT_IMAGE = "websub/flexray:cu128"
IMAGE_ENV = "FLEXRAY_DOCKER_IMAGE"
DEVICE_ENV = "FLEXRAY_DEVICE"
GPUS_ENV = "FLEXRAY_GPUS"
QUALITY_ENV = "FLEXRAY_QUALITY"
THRESHOLD_ENV = "FLEXRAY_THRESHOLD"
MODEL_ROOT_ENV = "FLEXRAY_MODEL_ROOT"
MEMBER_ENV = "FLEXRAY_MEMBER"
DEFAULT_GPUS = "all"
DEFAULT_QUALITY = "low"
DEFAULT_THRESHOLD = "0.5"
DEFAULT_MODEL_ROOT = "hf"
DEFAULT_MEMBER = "members/flux0375"
HF_REPO = "VictorButoi/flexray"
HF_REVISION = "6b63ddf09cfdff99aea494e3738cf243a4e22cdb"
ENSEMBLE_MEMBERS = (
    "members/flux0375",
    "members/flux000",
    "members/flux025",
    "members/flux050",
    "members/flux075",
)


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
        LOGGER.info("FLEXRAY docker image local: %s", tag)
        return tag
    hint = (
        f"Docker image {tag} not found. Build it once:\n"
        "  docker build -t websub/flexray:cu128 "
        "-f flexray/docker/Dockerfile flexray/docker"
    )
    LOGGER.error(hint)
    if on_status:
        on_status(f"ERROR: missing image {tag} — build flexray/docker")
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


def quality_value(override: Optional[str] = None) -> str:
    raw = override if override is not None else os.environ.get(QUALITY_ENV)
    value = str(raw or DEFAULT_QUALITY).strip().lower() or DEFAULT_QUALITY
    if value not in ("low", "normal", "high", "xhigh"):
        return DEFAULT_QUALITY
    return value


def threshold_value() -> float:
    raw = (os.environ.get(THRESHOLD_ENV) or DEFAULT_THRESHOLD).strip()
    try:
        value = float(raw or DEFAULT_THRESHOLD)
    except ValueError:
        return float(DEFAULT_THRESHOLD)
    if value <= 0.0 or value >= 1.0:
        return float(DEFAULT_THRESHOLD)
    return value


def model_root_name() -> str:
    return (
        os.environ.get(MODEL_ROOT_ENV) or DEFAULT_MODEL_ROOT
    ).strip() or DEFAULT_MODEL_ROOT


def member_subfolder() -> str:
    return (
        os.environ.get(MEMBER_ENV) or DEFAULT_MEMBER
    ).strip() or DEFAULT_MEMBER


def _weights_hint(models_dir: Path) -> str:
    return (
        f"Missing FleXray weights under {models_dir}. Download once:\n"
        f"  huggingface-cli download {HF_REPO} "
        f"--revision {HF_REVISION} "
        f"--local-dir {models_dir / model_root_name()} "
        f'--include "members/flux0375/*" "ensemble.json" --exclude "*.onnx"'
    )


def ensure_weights(
    models_dir: Path,
    *,
    quality: str = DEFAULT_QUALITY,
    on_status: Optional[StatusFn] = None,
) -> Path:
    """Require host-mounted HF bundles (do not bake into the image)."""
    models_dir = Path(models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    repo = models_dir / model_root_name()
    flagship = repo / member_subfolder()
    weights_file = flagship / "model.safetensors"
    if not weights_file.is_file():
        hint = _weights_hint(models_dir)
        LOGGER.error(hint)
        if on_status:
            on_status(
                f"ERROR: missing weights {weights_file.name} — see flexray/docker/README.md"
            )
        raise FileNotFoundError(hint)

    if quality in ("high", "xhigh"):
        missing: List[str] = []
        if not (repo / "ensemble.json").is_file():
            missing.append("ensemble.json")
        for member in ENSEMBLE_MEMBERS:
            if not (repo / member / "model.safetensors").is_file():
                missing.append(f"{member}/model.safetensors")
        if missing:
            hint = (
                f"quality={quality} needs the full ensemble under {repo}. "
                f"Missing: {', '.join(missing[:4])}"
                + ("…" if len(missing) > 4 else "")
            )
            LOGGER.error(hint)
            if on_status:
                on_status("ERROR: ensemble weights missing — see flexray/docker/README.md")
            raise FileNotFoundError(hint)
    return flagship


def _hardlink_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _prepare_io(image_path: Path, job_dir: Path) -> tuple[Path, Path]:
    docker_in = job_dir / "docker_in"
    docker_out = job_dir / "docker_out"
    if docker_in.exists():
        shutil.rmtree(docker_in)
    if docker_out.exists():
        shutil.rmtree(docker_out)
    docker_in.mkdir(parents=True)
    docker_out.mkdir(parents=True)
    _hardlink_or_copy(image_path, docker_in / image_path.name)
    return docker_in, docker_out


def _find_seg_dcm(out_dir: Path) -> Optional[Path]:
    preferred = out_dir / "segmentation.seg.dcm"
    if preferred.is_file():
        return preferred
    matches = sorted(out_dir.glob("*.seg.dcm")) + sorted(out_dir.glob("*.dcm"))
    return matches[0] if matches else None


def run_flexray_docker_job(
    image_path: Path,
    job_dir: Path,
    models_dir: Path,
    *,
    quality_override: Optional[str] = None,
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Run the FleXray container; return host path to ``segmentation.seg.dcm``."""
    tag = ensure_image(on_status=on_status)
    image_path = Path(image_path).resolve()
    job_dir = Path(job_dir).resolve()
    models_dir = Path(models_dir).resolve()
    quality = quality_value(quality_override)
    ensure_weights(models_dir, quality=quality, on_status=on_status)

    docker_in, docker_out = _prepare_io(image_path, job_dir)
    gpus = _resolve_gpus()
    device = "cpu" if not gpus else (
        (os.environ.get(DEVICE_ENV) or "cuda").strip().lower() or "cuda"
    )
    threshold = str(threshold_value())

    command: List[str] = ["docker", "run", "--rm", "-t"]
    if gpus:
        command += ["--gpus", gpus]
    command += [
        "-e",
        f"FLEXRAY_DEVICE={device}",
        "-e",
        f"FLEXRAY_QUALITY={quality}",
        "-e",
        f"FLEXRAY_THRESHOLD={threshold}",
        "-e",
        f"FLEXRAY_MODEL_ROOT={model_root_name()}",
        "-e",
        f"FLEXRAY_MEMBER={member_subfolder()}",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-v",
        f"{docker_in}:/data/input:ro",
        "-v",
        f"{docker_out}:/data/output",
        "-v",
        f"{models_dir}:/models:ro",
        tag,
    ]

    log_file = Path(log_path) if log_path else job_dir / "docker_flexray.log"
    LOGGER.info(
        "FLEXRAY docker run image=%s gpus=%s quality=%s models=%s log=%s",
        tag,
        gpus or "cpu",
        quality,
        models_dir,
        log_file,
    )
    if on_status:
        on_status(f"Running FleXray (Docker {tag}, device={device})…")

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
                LOGGER.info("FLEXRAY.docker| %s", text)
                if on_status and len(text) <= 200 and text.startswith(
                    "FLEXRAY.docker:"
                ):
                    on_status(text[:180])
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(
            f"docker run exited {proc.returncode} (see {log_file})"
        )

    result = _find_seg_dcm(docker_out)
    if result is None:
        raise FileNotFoundError(
            f"No segmentation.seg.dcm under {docker_out} (see {log_file})"
        )
    return result.resolve()


def collect_output_files(seg_path: Path) -> Sequence[Path]:
    """SEG plus optional meta.json sidecar for the results cache."""
    files: List[Path] = [seg_path]
    meta = seg_path.parent / "meta.json"
    if meta.is_file():
        files.append(meta)
    return files
