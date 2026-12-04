#!/usr/bin/env python3
"""Container entry: run IMPACT-Seg via impact-seg-konfai.

Expects mounts:
  /data/input   — one NIfTI volume (*.nii / *.nii.gz)
  /data/output  — segmentation.nii.gz + meta.json written here
  /models       — host HF_HOME with HCedric/IMPACTSeg snapshot (read-only)

Env:
  IMPACTSEG_MODEL     — fine-3d | fine-2.5d | coarse (default fine-3d)
  IMPACTSEG_ENSEMBLE  — 1 | 5 (default 1; coarse forced to 1)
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

ALLOWED_MODELS = ("fine-3d", "fine-2.5d", "coarse")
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
    if raw in ("coarse-3d", "coarse_3d"):
        raw = "coarse"
    if raw not in ALLOWED_MODELS:
        _log(f"unknown IMPACTSEG_MODEL={raw!r}; using fine-3d")
        return "fine-3d"
    return raw


def _resolve_ensemble(model: str) -> int:
    if model == "coarse":
        return 1
    raw = (os.environ.get("IMPACTSEG_ENSEMBLE") or "1").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 1
    if value not in ALLOWED_ENSEMBLES:
        _log(f"unknown IMPACTSEG_ENSEMBLE={raw!r}; using 1")
        return 1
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


def _find_label_nifti(output_dir: Path, exclude: Optional[Path] = None) -> Optional[Path]:
    preferred = output_dir / "segmentation.nii.gz"
    if preferred.is_file():
        return preferred
    candidates: List[Path] = []
    for pattern in ("*.nii.gz", "*.nii"):
        for path in sorted(output_dir.rglob(pattern)):
            if not path.is_file():
                continue
            if exclude is not None and path.resolve() == exclude.resolve():
                continue
            # Skip obvious non-label intermediates if present.
            lower = path.name.lower()
            if "prepared" in path.parts:
                continue
            if lower.endswith("_image.nii.gz") or lower.endswith("_image.nii"):
                continue
            candidates.append(path)
    if not candidates:
        return None
    # Prefer names that look like segmentations.
    for path in candidates:
        lower = path.name.lower()
        if "seg" in lower or "mask" in lower or "label" in lower:
            return path
    return candidates[0]


def main() -> int:
    input_dir = Path("/data/input")
    output_dir = Path("/data/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", "/models")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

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

    label = _find_label_nifti(scratch)
    if label is None:
        _log(f"no label NIfTI under {scratch}")
        return 2

    dest = output_dir / "segmentation.nii.gz"
    if label.suffixes[-2:] == [".nii", ".gz"] or label.name.endswith(".nii.gz"):
        shutil.copy2(label, dest)
    else:
        # Plain .nii — still publish as .nii.gz name expected by the host runner
        # by copying content; host accepts either via _find_seg_nifti.
        dest_nii = output_dir / "segmentation.nii"
        shutil.copy2(label, dest_nii)
        dest = dest_nii

    meta = {
        "model": model,
        "ensemble": ensemble,
        "device": device,
        "input": nifti.name,
        "seg": dest.name,
        "source_label": label.name,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    _log(f"wrote {dest.name} (from {label.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
