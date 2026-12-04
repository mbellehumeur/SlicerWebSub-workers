#!/usr/bin/env python3
"""Container entry: extract TANGERINE / 3D-MAE encoder embeddings.

Expects mounts:
  /data/input   — one NIfTI volume (*.nii / *.nii.gz)
  /data/output  — embeddings.json + embeddings.npy written here
  /models       — host weight cache; expects tangerine.pth

Env:
  TANGERINE_DEVICE          — cuda | cpu (default cuda)
  TANGERINE_EMBEDDING_TYPE  — class | pooled | concat | pre_logits (default)
  TANGERINE_INPUT_SIZE      — cubic resample size (default 256)
  TANGERINE_WEIGHTS         — checkpoint filename under /models (default tangerine.pth)
  TANGERINE_AMP             — 1/true to enable CUDA autocast
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict

import numpy as np
import SimpleITK as sitk
import torch
import torch.backends.cudnn as cudnn

# Upstream 3D-MAE repo is on PYTHONPATH (/opt/3d-mae).
import models_vit  # noqa: E402
from util.pos_embed import interpolate_pos_embed  # noqa: E402

EMBEDDING_TYPES = ("class", "pooled", "concat", "pre_logits")
DEFAULT_MODEL = "vit_large_patch16_yo"
DEFAULT_WEIGHTS = "tangerine.pth"
DEFAULT_EMBEDDING_TYPE = "pre_logits"
DEFAULT_INPUT_SIZE = 256


def _log(msg: str) -> None:
    print(f"TANGERINE.docker: {msg}", flush=True)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _resolve_device(requested: str) -> str:
    device = (requested or "cuda").strip().lower()
    if device not in ("cuda", "cpu"):
        device = "cuda"
    if device != "cuda":
        return "cpu"
    _log(
        f"torch={torch.__version__} cuda={torch.version.cuda} "
        f"arch={torch.cuda.get_arch_list() if torch.cuda.is_available() else []}"
    )
    if not torch.cuda.is_available():
        _log("CUDA not available inside container; falling back to cpu")
        return "cpu"
    return "cuda"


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


def _resample_isotropic(image: sitk.Image, size: int) -> sitk.Image:
    """Resample to ``size³`` voxels, preserving physical extent (BSpline)."""
    original_size = image.GetSize()
    original_spacing = image.GetSpacing()
    new_size = (int(size), int(size), int(size))
    new_spacing = [
        osz * osp / nsz
        for osz, osp, nsz in zip(original_size, original_spacing, new_size)
    ]
    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetInterpolator(sitk.sitkBSpline)
    return resample.Execute(image)


def _load_volume(path: Path, input_size: int) -> np.ndarray:
    image = sitk.ReadImage(str(path))
    if tuple(int(v) for v in image.GetSize()) != (input_size,) * 3:
        _log(
            f"resampling {path.name} from {image.GetSize()} → "
            f"{input_size}³"
        )
        image = _resample_isotropic(image, input_size)
    volume = sitk.GetArrayFromImage(image).astype(np.float32)
    if volume.ndim != 3:
        raise SystemExit(f"Expected 3D volume, got shape {volume.shape}")
    # Upstream HU window used for chest CT finetune / embedding scripts.
    volume = np.clip(volume, -1200.0, 800.0)
    volume = (volume + 1200.0) / 2000.0
    return volume


def _clean_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        for prefix in ("module.", "model.", "encoder."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        if key.startswith("decoder.") or key.startswith("mask_token"):
            continue
        cleaned[key] = value
    return cleaned


def _get_checkpoint_state_dict(
    checkpoint_path: Path,
) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("model", "model_state", "state_dict", "model_state_dict"):
            nested = checkpoint.get(key)
            if isinstance(nested, dict):
                return _clean_state_dict_keys(nested)
        return _clean_state_dict_keys(checkpoint)
    raise TypeError(f"Unsupported checkpoint object: {type(checkpoint)}")


def _load_model(
    *,
    checkpoint_path: Path,
    embedding_type: str,
    input_size: int,
    device: torch.device,
) -> torch.nn.Module:
    global_pool = True
    model = models_vit.__dict__[DEFAULT_MODEL](
        num_classes=1,
        drop_path_rate=0.0,
        global_pool=global_pool,
        img_size=input_size,
    )
    checkpoint_model = _get_checkpoint_state_dict(checkpoint_path)
    if "pos_embed" in checkpoint_model:
        interpolate_pos_embed(model, checkpoint_model)

    model_dict = model.state_dict()
    filtered = {
        key: value
        for key, value in checkpoint_model.items()
        if key in model_dict and model_dict[key].shape == value.shape
    }
    dropped = sorted(set(checkpoint_model) - set(filtered))
    msg = model.load_state_dict(filtered, strict=False)
    _log(f"loaded checkpoint {checkpoint_path} ({len(filtered)} tensors)")
    _log(str(msg))
    if dropped:
        preview = ", ".join(dropped[:12])
        extra = "" if len(dropped) <= 12 else f", … ({len(dropped)} total)"
        _log(f"dropped unmatched keys: {preview}{extra}")

    if embedding_type in ("pre_logits",) and not hasattr(model, "fc_norm"):
        raise SystemExit(
            "Model has no fc_norm; use embedding_type class|pooled|concat"
        )

    model.to(device)
    model.eval()
    return model


def _forward_encoder_tokens(
    model: torch.nn.Module, volume: torch.Tensor
) -> torch.Tensor:
    batch_size = volume.shape[0]
    x = model.patch_embed(volume)
    cls_tokens = model.cls_token.expand(batch_size, -1, -1)
    x = torch.cat((cls_tokens, x), dim=1)
    x = x + model.pos_embed
    x = model.pos_drop(x)
    for block in model.blocks:
        x = block(x)
    return x


def _embedding_from_tokens(
    model: torch.nn.Module, tokens: torch.Tensor, embedding_type: str
) -> torch.Tensor:
    cls_token = tokens[:, 0]
    pooled = tokens[:, 1:, :].mean(dim=1)
    concat = torch.cat((cls_token, pooled), dim=1)
    if embedding_type == "class":
        return cls_token
    if embedding_type == "pooled":
        return pooled
    if embedding_type == "concat":
        return concat
    return model.fc_norm(concat)


@torch.no_grad()
def _extract(
    model: torch.nn.Module,
    volume: np.ndarray,
    *,
    embedding_type: str,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    tensor = (
        torch.from_numpy(volume)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )
    autocast = (
        torch.cuda.amp.autocast(enabled=True)
        if device.type == "cuda" and use_amp
        else nullcontext()
    )
    with autocast:
        tokens = _forward_encoder_tokens(model, tensor)
        embedding = _embedding_from_tokens(model, tokens, embedding_type)
    return embedding.detach().float().cpu().numpy().reshape(-1)


def main() -> int:
    input_dir = Path("/data/input")
    output_dir = Path("/data/output")
    models_dir = Path("/models")
    output_dir.mkdir(parents=True, exist_ok=True)

    embedding_type = (
        os.environ.get("TANGERINE_EMBEDDING_TYPE") or DEFAULT_EMBEDDING_TYPE
    ).strip() or DEFAULT_EMBEDDING_TYPE
    if embedding_type == "normalized_concat":
        embedding_type = "pre_logits"
    if embedding_type not in EMBEDDING_TYPES:
        raise SystemExit(
            f"Unsupported TANGERINE_EMBEDDING_TYPE={embedding_type!r}; "
            f"choose from {EMBEDDING_TYPES}"
        )

    try:
        input_size = int(
            (os.environ.get("TANGERINE_INPUT_SIZE") or str(DEFAULT_INPUT_SIZE)).strip()
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid TANGERINE_INPUT_SIZE: {exc}") from exc
    if input_size <= 0:
        raise SystemExit("TANGERINE_INPUT_SIZE must be positive")

    weights_name = (
        os.environ.get("TANGERINE_WEIGHTS") or DEFAULT_WEIGHTS
    ).strip() or DEFAULT_WEIGHTS
    checkpoint = models_dir / weights_name
    if not checkpoint.is_file():
        raise SystemExit(
            f"Missing weights at {checkpoint}. Download Zenodo 18835750 "
            f"tangerine.pth into the host models dir mounted at /models."
        )

    nifti_path = _pick_input_nifti(input_dir)
    _log(f"input={nifti_path.name} embedding_type={embedding_type} size={input_size}")

    device_name = _resolve_device(os.environ.get("TANGERINE_DEVICE") or "cuda")
    device = torch.device(device_name)
    cudnn.benchmark = True

    volume = _load_volume(nifti_path, input_size)
    _log(f"volume shape={volume.shape} dtype={volume.dtype}")

    model = _load_model(
        checkpoint_path=checkpoint,
        embedding_type=embedding_type,
        input_size=input_size,
        device=device,
    )
    use_amp = _env_bool("TANGERINE_AMP", default=False)
    vector = _extract(
        model,
        volume,
        embedding_type=embedding_type,
        device=device,
        use_amp=use_amp,
    )
    norm = float(np.linalg.norm(vector))
    _log(f"embedding dim={vector.shape[0]} L2={norm:.4f}")

    payload = {
        "model": "tangerine",
        "embedding_type": embedding_type,
        "dim": int(vector.shape[0]),
        "embedding": [float(x) for x in vector.tolist()],
        "norm": norm,
        "input": nifti_path.name,
        "input_size": input_size,
        "device": device_name,
        "weights": weights_name,
    }
    json_path = output_dir / "embeddings.json"
    npy_path = output_dir / "embeddings.npy"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    np.save(npy_path, vector.astype(np.float32))
    _log(f"wrote {json_path.name} and {npy_path.name}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        _log(f"ERROR: {exc}")
        raise
