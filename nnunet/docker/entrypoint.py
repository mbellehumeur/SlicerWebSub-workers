#!/usr/bin/env python3
"""Container entry: run one official nnU-Net hub model on a NIfTI volume.

Expects mounts:
  /data/input   — one NIfTI volume (*.nii / *.nii.gz)
  /data/output  — {model}_seg.nii.gz + structures.tsv + meta.json
  /models       — host nnUNet_hub_cache (read-write)

Env:
  NNUNET_MODEL        — catalog / hub short name
  NNUNET_REVISION     — pinned Hugging Face commit
  NNUNET_FILE_ENDING  — model file ending (default .nii.gz)
  NNUNET_DEVICE       — cuda | cpu (default cuda)
  nnUNet_hub_cache    — hub cache (default /models)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

DEFAULT_FILE_ENDING = ".nii.gz"


def _log(msg: str) -> None:
    print(f"NNUNET.docker: {msg}", flush=True)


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


def _resolve_device() -> str:
    device = (os.environ.get("NNUNET_DEVICE") or "cuda").strip().lower()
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


def _stage_input(src: Path, work_dir: Path, file_ending: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    dest = work_dir / f"case{file_ending}"
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    return dest


def _write_structures_tsv(labels: list, dest: Path) -> None:
    lines = ["index\tname"]
    for row in labels:
        index = int(row.get("index") or 0)
        name = str(row.get("name") or "").strip()
        if index <= 0 or not name:
            continue
        lines.append(f"{index}\t{name}")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    input_dir = Path("/data/input")
    output_dir = Path("/data/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("nnUNet_hub_cache", "/models")
    os.environ.setdefault("HF_HOME", "/models/hf")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    model_id = (os.environ.get("NNUNET_MODEL") or "").strip()
    if not model_id:
        raise SystemExit("NNUNET_MODEL is required")
    revision = (os.environ.get("NNUNET_REVISION") or "").strip() or None
    file_ending = (
        os.environ.get("NNUNET_FILE_ENDING") or DEFAULT_FILE_ENDING
    ).strip() or DEFAULT_FILE_ENDING
    device = _resolve_device()

    nifti = _pick_input_nifti(input_dir)
    staged = _stage_input(nifti, Path("/tmp/nnunet_in"), file_ending)
    dest = output_dir / f"{model_id}_seg{file_ending}"

    _log(
        f"input={nifti.name} staged={staged.name} model={model_id} "
        f"revision={(revision or '')[:8]} device={device}"
    )

    from nnunetv2.hub import load

    with load(model_id, revision=revision, device=device, tta=False) as model:
        _log(f"loaded {model_id} backend ready")
        model.predict(str(staged), output=str(dest))

    labels_env = os.environ.get("NNUNET_LABELS_JSON") or ""
    labels = []
    if labels_env:
        labels = json.loads(labels_env)
    tsv = output_dir / "structures.tsv"
    if labels:
        _write_structures_tsv(labels, tsv)

    meta = {
        "model": model_id,
        "revision": revision,
        "device": device,
        "input": nifti.name,
        "seg": dest.name,
        "structures": tsv.name if tsv.is_file() else None,
        "nnunetv2": "2.9.0",
        "tta": False,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    _log(f"wrote {dest.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
