#!/usr/bin/env python3
"""Container entry: run IMPACT-Seg via impact-seg-konfai.

Expects mounts:
  /data/input   — one NIfTI volume (*.nii / *.nii.gz)
  /data/output  — segmentation.nii.gz + meta.json written here
  /models       — host HF_HOME with HCedric/IMPACTSeg snapshot (read-only)

Env:
  IMPACTSEG_MODEL     — fine-3d | fine-2.5d | coarse-3d (default fine-3d;
                        alias ``coarse`` → coarse-3d)
  IMPACTSEG_ENSEMBLE  — 1 | 5 (default 5; coarse-* forced to 1)
  IMPACTSEG_DEVICE    — cuda | cpu (default cuda)
  HF_HOME             — Hugging Face home (default /models)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ALLOWED_MODELS = ("fine-3d", "fine-2.5d", "coarse-3d")
ALLOWED_ENSEMBLES = (1, 5)


def _log(msg: str) -> None:
    print(f"IMPACTSEG.docker: {msg}", flush=True)


def _pick_input_nifti(input_dir: Path) -> Path:
    if not input_dir.is_dir():
        raise SystemExit(f"Missing input dir {input_dir}")
    files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file()
        and (
            p.name.lower().endswith(".nii")
            or p.name.lower().endswith(".nii.gz")
        )
    )
    if not files:
        raise SystemExit(f"No NIfTI under {input_dir}")
    return files[0]


def _resolve_model() -> str:
    raw = (os.environ.get("IMPACTSEG_MODEL") or "fine-3d").strip().lower()
    raw = raw.replace("_", "-")
    if raw == "coarse":
        raw = "coarse-3d"
    if raw not in ALLOWED_MODELS:
        _log(f"unknown IMPACTSEG_MODEL={raw!r}; using fine-3d")
        return "fine-3d"
    return raw


def _resolve_ensemble(model: str) -> int:
    if model.startswith("coarse"):
        return 1
    raw = (os.environ.get("IMPACTSEG_ENSEMBLE") or "5").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 5
    if value not in ALLOWED_ENSEMBLES:
        _log(f"unknown IMPACTSEG_ENSEMBLE={raw!r}; using 5")
        return 5
    return value


def _resolve_device() -> str:
    device = (os.environ.get("IMPACTSEG_DEVICE") or "cuda").strip().lower()
    if device not in ("cuda", "cpu"):
        device = "cuda"
    if device != "cuda":
        return "cpu"
    try:
        import torch

        _log(
            f"torch={torch.__version__} cuda={torch.version.cuda} "
            f"available={torch.cuda.is_available()}"
        )
        if not torch.cuda.is_available():
            _log("CUDA not available inside container; falling back to cpu")
            return "cpu"
    except Exception as exc:  # noqa: BLE001
        _log(f"torch probe failed ({exc}); using cuda env as-is")
    return "cuda"


def _is_label_candidate(path: Path) -> bool:
    if not path.is_file():
        return False
    if "prepared" in path.parts:
        return False
    lower = path.name.lower()
    if lower.endswith("_image.nii.gz") or lower.endswith("_image.nii"):
        return False
    return True


def _prefer_label(candidates: List[Path]) -> Optional[Path]:
    if not candidates:
        return None
    for path in candidates:
        lower = path.name.lower()
        if lower in ("output.mha", "output.nii", "output.nii.gz"):
            return path
    for path in candidates:
        lower = path.name.lower()
        if "seg" in lower or "mask" in lower or "label" in lower or lower.startswith(
            "output."
        ):
            return path
    return candidates[0]


def _find_label_volume(output_dir: Path) -> Optional[Path]:
    """Locate KonfAI label output (.mha preferred; NIfTI accepted)."""
    preferred = output_dir / "segmentation.nii.gz"
    if preferred.is_file():
        return preferred

    mha = [
        p
        for p in sorted(output_dir.rglob("*.mha"))
        if _is_label_candidate(p)
    ]
    found = _prefer_label(mha)
    if found is not None:
        return found

    nifti: List[Path] = []
    for pattern in ("*.nii.gz", "*.nii"):
        nifti.extend(
            p for p in sorted(output_dir.rglob(pattern)) if _is_label_candidate(p)
        )
    return _prefer_label(nifti)


def _write_segmentation_nifti(label: Path, dest: Path) -> None:
    """Copy NIfTI or convert MetaImage (.mha) → compressed NIfTI."""
    lower = label.name.lower()
    if lower.endswith(".nii.gz"):
        shutil.copy2(label, dest)
        return
    if lower.endswith(".nii"):
        # Re-write as .nii.gz for a stable host contract.
        import SimpleITK as sitk

        sitk.WriteImage(sitk.ReadImage(str(label)), str(dest), True)
        return
    if lower.endswith(".mha") or lower.endswith(".mhd"):
        import SimpleITK as sitk

        _log(f"converting {label.name} → {dest.name}")
        sitk.WriteImage(sitk.ReadImage(str(label)), str(dest), True)
        return
    raise RuntimeError(f"unsupported label format: {label}")


def main() -> int:
    input_dir = Path("/data/input")
    output_dir = Path("/data/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", "/models")
    # Leave HF_HUB_OFFLINE unset: KonfAI verifies app folders via the Hub API.
    # Weights under HF_HOME remain cached and are not re-downloaded.

    nifti = _pick_input_nifti(input_dir)
    model = _resolve_model()
    ensemble = _resolve_ensemble(model)
    device = _resolve_device()

    _log(f"input={nifti.name} model={model} ensemble={ensemble} device={device}")

    # KonfAI writes under -o; keep a clean scratch then normalize.
    scratch = output_dir / "konfai_out"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [
        "impact-seg-konfai",
        "segment",
        model,
        "-i",
        str(nifti),
        "-o",
        str(scratch),
        "--ensemble",
        str(ensemble),
    ]
    if device == "cuda":
        cmd += ["--gpu", "0"]
    else:
        # Leave GPU unset for CPU; KonfAI falls back when --gpu is omitted.
        pass

    _log("running: " + " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        _log(f"impact-seg-konfai exited {proc.returncode}")
        return proc.returncode

    label = _find_label_volume(scratch)
    if label is None:
        _log(f"no label volume (.mha/.nii*) under {scratch}")
        return 2

    dest = output_dir / "segmentation.nii.gz"
    try:
        _write_segmentation_nifti(label, dest)
    except Exception as exc:  # noqa: BLE001
        _log(f"failed to normalize label {label}: {exc}")
        return 3

    meta = {
        "model": model,
        "ensemble": ensemble,
        "device": device,
        "input": nifti.name,
        "seg": dest.name,
        "source_label": str(label.relative_to(scratch)),
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    _log(f"wrote {dest.name} (from {label.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
