#!/usr/bin/env python3
"""Container entry: run one FennecSeg model on a NIfTI CT.

Expects mounts:
  /data/input   — one NIfTI volume (*.nii / *.nii.gz)
  /data/output  — {model}_seg.nii.gz + structures.tsv + meta.json
  /models       — host HF_HOME / local model packages (read-write cache)

Env:
  FENNECSEG_MODEL   — catalog id (default abdomen14)
  FENNECSEG_DEVICE  — cuda | cpu (default cuda)
  HF_HOME           — Hugging Face home (default /models)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

ALLOWED_MODELS = (
    "abdomen14",
    "thorax7",
    "vessels14",
    "spine26",
    "ribs26",
    "skeleton11",
    "muscles10",
    "organs9",
    "limbs28",
)
HF_REPO_DIR = "models--amine0110--fennecseg"
DEFAULT_HUB_REVISION = "2176e59e34cf913309130e83bce01d5a26ae2233"


def _log(msg: str) -> None:
    print(f"FENNECSEG.docker: {msg}", flush=True)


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
    raw = (os.environ.get("FENNECSEG_MODEL") or "abdomen14").strip().lower()
    raw = raw.replace("-", "_")
    if raw not in ALLOWED_MODELS:
        raise SystemExit(f"unknown FENNECSEG_MODEL={raw!r}")
    return raw


def _resolve_device() -> str:
    device = (os.environ.get("FENNECSEG_DEVICE") or "cuda").strip().lower()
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


def _package_if_complete(candidate: Path) -> Optional[Path]:
    if (candidate / "weights.safetensors").is_file() and (
        candidate / "model.json"
    ).is_file():
        return candidate
    return None


def _local_package(models_root: Path, model_id: str) -> Optional[Path]:
    """Prefer a flat package, then the pinned Hugging Face snapshot."""
    flat = _package_if_complete(models_root / model_id)
    if flat is not None:
        return flat
    revision = (
        os.environ.get("FENNECSEG_HUB_REVISION") or DEFAULT_HUB_REVISION
    ).strip() or DEFAULT_HUB_REVISION
    snapshots = models_root / "hub" / HF_REPO_DIR / "snapshots"
    pinned = _package_if_complete(snapshots / revision / model_id)
    if pinned is not None:
        return pinned
    if snapshots.is_dir():
        for snap in sorted(snapshots.iterdir()):
            found = _package_if_complete(snap / model_id)
            if found is not None:
                return found
    return None


def _write_structures_tsv(labels: Dict[int, str], dest: Path) -> None:
    lines: List[str] = ["index\tname"]
    for index in sorted(labels):
        if int(index) <= 0:
            continue
        lines.append(f"{int(index)}\t{labels[index]}")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    input_dir = Path("/data/input")
    output_dir = Path("/data/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", "/models")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    nifti = _pick_input_nifti(input_dir)
    model_id = _resolve_model()
    device = _resolve_device()
    models_root = Path(os.environ.get("HF_HOME") or "/models")

    _log(f"input={nifti.name} model={model_id} device={device}")

    import fennecseg
    import nibabel as nib

    spec: str
    local = _local_package(models_root, model_id)
    if local is not None:
        spec = str(local)
        _log(f"loading local package {local}")
    else:
        spec = model_id
        _log(f"loading hub model {model_id}")

    model = fennecseg.load(spec, device=device)
    image = fennecseg.read_image(str(nifti))
    seg = fennecseg.predict(model, image)

    dest = output_dir / f"{model_id}_seg.nii.gz"
    nib.save(seg, str(dest))

    labels = {int(k): str(v) for k, v in model.labels.items()}
    tsv = output_dir / "structures.tsv"
    _write_structures_tsv(labels, tsv)

    version = str((model.manifest or {}).get("version") or "")
    meta = {
        "model": model_id,
        "version": version,
        "device": device,
        "input": nifti.name,
        "seg": dest.name,
        "structures": tsv.name,
        "label_count": len(labels),
        "library": getattr(fennecseg, "__version__", ""),
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    _log(f"wrote {dest.name} ({len(labels)} structures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
