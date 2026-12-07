"""Run shared ``websub/tools:cpu`` conversion sidecars.

Workers call these helpers for DICOM ↔ NIfTI / DICOM-SEG / landmarks SR /
SEG → LiveSync mesh without baking conversion deps into product GPU images.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Sequence

LOGGER = logging.getLogger("websub.tools")
StatusFn = Callable[[str], None]

DEFAULT_IMAGE = "websub/tools:cpu"
IMAGE_ENV = "WEBSUB_TOOLS_DOCKER_IMAGE"
BUILD_HINT = (
    "docker build -t websub/tools:cpu "
    "-f tools/docker/Dockerfile tools/docker"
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


def ensure_tools_image(*, on_status: Optional[StatusFn] = None) -> str:
    tag = image_tag()
    if image_is_local(tag):
        LOGGER.info("websub tools image local: %s", tag)
        return tag
    hint = f"Docker image {tag} not found. Build it once:\n  {BUILD_HINT}"
    LOGGER.error(hint)
    if on_status:
        on_status(f"ERROR: missing image {tag} — build tools/docker")
    raise RuntimeError(hint)


def _hardlink_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.is_dir():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    try:
        os_link = getattr(os, "link", None)
        if os_link is not None:
            os_link(src, dest)
            return
    except OSError:
        pass
    shutil.copy2(src, dest)


def _stage_tree(src_dir: Path, dest_dir: Path) -> None:
    """Hardlink/copy all files under ``src_dir`` into ``dest_dir`` (flat-ish)."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)
    src_dir = Path(src_dir).resolve()
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src_dir)
        target = dest_dir / rel
        _hardlink_or_copy(path, target)


def _docker_run(
    *,
    tag: str,
    docker_in: Path,
    docker_out: Path,
    args: Sequence[str],
    log_path: Path,
    on_status: Optional[StatusFn],
) -> None:
    command: List[str] = [
        "docker",
        "run",
        "--rm",
        "-t",
        "-v",
        f"{docker_in.resolve()}:/data/input:ro",
        "-v",
        f"{docker_out.resolve()}:/data/output",
        tag,
        *args,
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("websub tools docker: %s", " ".join(command))
    with open(log_path, "a", encoding="utf-8") as log_fh:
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
        chunks: List[str] = []
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            log_fh.write(line)
            log_fh.flush()
            text = line.rstrip()
            if text:
                chunks.append(text)
                LOGGER.info("websub.tools| %s", text)
                if on_status and len(text) <= 200:
                    on_status(text[:180])
        proc.wait()
        if proc.returncode != 0:
            tail = "\n".join(chunks[-40:])
            raise RuntimeError(
                f"tools docker exit {proc.returncode}\n{tail[-4000:]}"
            )


def run_dicom_to_nifti(
    input_dir: Path,
    job_dir: Path,
    *,
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Convert a DICOM series dir to ``job_dir/volume.nii.gz``; return that path."""
    tag = ensure_tools_image(on_status=on_status)
    job_dir = Path(job_dir).resolve()
    input_dir = Path(input_dir).resolve()
    docker_in = job_dir / "tools_in_dicom"
    docker_out = job_dir / "tools_out_nifti"
    _stage_tree(input_dir, docker_in)
    if docker_out.exists():
        shutil.rmtree(docker_out)
    docker_out.mkdir(parents=True)

    if on_status:
        on_status("Converting DICOM to NIfTI…")
    _docker_run(
        tag=tag,
        docker_in=docker_in,
        docker_out=docker_out,
        args=["dicom-to-nifti"],
        log_path=Path(log_path) if log_path else job_dir / "docker_tools.log",
        on_status=on_status,
    )

    produced = docker_out / "volume.nii.gz"
    if not produced.is_file():
        # Accept uncompressed fallback
        alt = docker_out / "volume.nii"
        if alt.is_file():
            produced = alt
        else:
            raise RuntimeError(
                "tools dicom-to-nifti produced no volume.nii.gz"
            )

    dest = job_dir / produced.name
    if dest.exists():
        dest.unlink()
    shutil.copy2(produced, dest)
    if on_status:
        on_status(f"NIfTI ready: {dest.name}")
    return dest.resolve()


def run_nifti_to_dicom_seg(
    seg_nifti: Path,
    ref_dicom_dir: Path,
    job_dir: Path,
    *,
    structures_tsv: Optional[Path] = None,
    algorithm_name: str = "websub-tools",
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Convert a labelmap NIfTI + reference series to ``segmentation.seg.dcm``."""
    tag = ensure_tools_image(on_status=on_status)
    job_dir = Path(job_dir).resolve()
    seg_nifti = Path(seg_nifti).resolve()
    ref_dicom_dir = Path(ref_dicom_dir).resolve()
    if not seg_nifti.is_file():
        raise FileNotFoundError(f"seg NIfTI not found: {seg_nifti}")
    if not ref_dicom_dir.is_dir():
        raise FileNotFoundError(f"reference DICOM dir missing: {ref_dicom_dir}")

    docker_in = job_dir / "tools_in_seg"
    docker_out = job_dir / "tools_out_seg"
    if docker_in.exists():
        shutil.rmtree(docker_in)
    docker_in.mkdir(parents=True)
    _hardlink_or_copy(seg_nifti, docker_in / seg_nifti.name)
    _stage_tree(ref_dicom_dir, docker_in / "reference")
    cli_args: List[str] = [
        "nifti-to-dicom-seg",
        "--seg",
        f"/data/input/{seg_nifti.name}",
        "--reference",
        "/data/input/reference",
        "--algorithm-name",
        algorithm_name,
    ]
    if structures_tsv is not None:
        structures_tsv = Path(structures_tsv).resolve()
        if not structures_tsv.is_file():
            raise FileNotFoundError(
                f"structures TSV not found: {structures_tsv}"
            )
        _hardlink_or_copy(structures_tsv, docker_in / "structures.tsv")
        cli_args += [
            "--structures-tsv",
            "/data/input/structures.tsv",
        ]
    if docker_out.exists():
        shutil.rmtree(docker_out)
    docker_out.mkdir(parents=True)

    if on_status:
        on_status("Converting NIfTI seg to DICOM SEG…")
    _docker_run(
        tag=tag,
        docker_in=docker_in,
        docker_out=docker_out,
        args=cli_args,
        log_path=Path(log_path) if log_path else job_dir / "docker_tools.log",
        on_status=on_status,
    )

    produced = docker_out / "segmentation.seg.dcm"
    if not produced.is_file():
        # Any .dcm fallback
        dcms = sorted(docker_out.glob("*.dcm")) + sorted(
            docker_out.glob("*.dicom")
        )
        if not dcms:
            raise RuntimeError(
                "tools nifti-to-dicom-seg produced no segmentation.seg.dcm"
            )
        produced = dcms[0]

    dest = job_dir / "output" / produced.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    shutil.copy2(produced, dest)
    if on_status:
        on_status(f"DICOM SEG ready: {dest.name}")
    return dest.resolve()


def run_landmarks_to_dicom_sr(
    landmarks_csv: Path,
    ref_dicom_dir: Path,
    job_dir: Path,
    *,
    algorithm_name: str = "websub-tools",
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Convert landmarks.csv + reference series to ``landmarks.sr.dcm``."""
    tag = ensure_tools_image(on_status=on_status)
    job_dir = Path(job_dir).resolve()
    landmarks_csv = Path(landmarks_csv).resolve()
    ref_dicom_dir = Path(ref_dicom_dir).resolve()
    if not landmarks_csv.is_file():
        raise FileNotFoundError(f"landmarks CSV not found: {landmarks_csv}")
    if not ref_dicom_dir.is_dir():
        raise FileNotFoundError(f"reference DICOM dir missing: {ref_dicom_dir}")

    docker_in = job_dir / "tools_in_sr"
    docker_out = job_dir / "tools_out_sr"
    if docker_in.exists():
        shutil.rmtree(docker_in)
    docker_in.mkdir(parents=True)
    _hardlink_or_copy(landmarks_csv, docker_in / "landmarks.csv")
    _stage_tree(ref_dicom_dir, docker_in / "reference")
    if docker_out.exists():
        shutil.rmtree(docker_out)
    docker_out.mkdir(parents=True)

    if on_status:
        on_status("Converting landmarks to DICOM SR…")
    _docker_run(
        tag=tag,
        docker_in=docker_in,
        docker_out=docker_out,
        args=[
            "landmarks-to-dicom-sr",
            "--landmarks",
            "/data/input/landmarks.csv",
            "--reference",
            "/data/input/reference",
            "--algorithm-name",
            algorithm_name,
        ],
        log_path=Path(log_path) if log_path else job_dir / "docker_tools.log",
        on_status=on_status,
    )

    produced = docker_out / "landmarks.sr.dcm"
    if not produced.is_file():
        dcms = sorted(docker_out.glob("*.dcm")) + sorted(
            docker_out.glob("*.dicom")
        )
        if not dcms:
            raise RuntimeError(
                "tools landmarks-to-dicom-sr produced no landmarks.sr.dcm"
            )
        produced = dcms[0]

    dest = job_dir / "output" / produced.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    shutil.copy2(produced, dest)
    if on_status:
        on_status(f"DICOM SR ready: {dest.name}")
    return dest.resolve()


def run_dicom_seg_to_mesh(
    input_dir: Path,
    output_dir: Path,
    *,
    job_dir: Optional[Path] = None,
    on_status: Optional[StatusFn] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Convert DICOM SEG under ``input_dir`` to ``output_dir/scene.json`` + blobs.

    Returns the path to ``scene.json``. Staging uses ``job_dir`` (default:
    parent of ``output_dir``) for Docker mount trees.
    """
    tag = ensure_tools_image(on_status=on_status)
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if job_dir is None:
        job_dir = output_dir.parent
    job_dir = Path(job_dir).resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"SEG input dir missing: {input_dir}")

    docker_in = job_dir / "tools_in_segmesh"
    docker_out = job_dir / "tools_out_segmesh"
    _stage_tree(input_dir, docker_in)
    if docker_out.exists():
        shutil.rmtree(docker_out)
    docker_out.mkdir(parents=True)

    if on_status:
        on_status("Converting SEG to meshes…")
    _docker_run(
        tag=tag,
        docker_in=docker_in,
        docker_out=docker_out,
        args=["dicom-seg-to-mesh"],
        log_path=Path(log_path) if log_path else job_dir / "docker_tools.log",
        on_status=on_status,
    )

    produced = docker_out / "scene.json"
    if not produced.is_file():
        raise RuntimeError(
            "tools dicom-seg-to-mesh produced no scene.json"
        )
    blobs_src = docker_out / "blobs"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    shutil.copy2(produced, output_dir / "scene.json")
    if blobs_src.is_dir():
        dest_blobs = output_dir / "blobs"
        dest_blobs.mkdir(parents=True)
        for path in sorted(blobs_src.glob("sha256-*.bin")):
            shutil.copy2(path, dest_blobs / path.name)
    if on_status:
        on_status("Meshes ready: scene.json")
    return (output_dir / "scene.json").resolve()
