#!/usr/bin/env python3
"""Container entry: FleXray multilabel X-ray segmentation → DICOM SEG.

Expects mounts:
  /data/input   — CR/DX DICOM (or PNG/JPEG) radiograph(s)
  /data/output  — segmentation.seg.dcm + meta.json written here
  /models       — host HF bundle tree (read-only), e.g. hf/members/flux0375

Env:
  FLEXRAY_DEVICE     — cuda | cpu (default cuda)
  FLEXRAY_QUALITY    — low | normal | high | xhigh (default low)
  FLEXRAY_THRESHOLD  — mask threshold (default 0.5)
  FLEXRAY_MODEL_ROOT — relative path under /models (default hf)
  FLEXRAY_MEMBER     — flagship member subfolder (default members/flux0375)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

IMAGE_SUFFIXES = (
    ".dcm",
    ".dicom",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
)

QUALITY_SETTINGS = {
    "low": {"ensemble": False, "tta_samples": 1},
    "normal": {"ensemble": False, "tta_samples": 8},
    "high": {"ensemble": True, "tta_samples": 1},
    "xhigh": {"ensemble": True, "tta_samples": 8},
}


def _log(msg: str) -> None:
    print(f"FLEXRAY.docker: {msg}", flush=True)


def _pick_input_image(input_dir: Path) -> Path:
    if not input_dir.is_dir():
        raise SystemExit(f"Missing input dir {input_dir}")
    files: List[Path] = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        files = sorted(p for p in input_dir.iterdir() if p.is_file())
    if not files:
        raise SystemExit(f"No image files under {input_dir}")
    for path in files:
        if path.suffix.lower() in (".dcm", ".dicom") or path.suffix == "":
            return path
    return files[0]


def _resolve_device(requested: str) -> str:
    device = (requested or "cuda").strip().lower()
    if device not in ("cuda", "cpu"):
        device = "cuda"
    if device != "cuda":
        return "cpu"
    try:
        import torch

        _log(
            f"torch={torch.__version__} cuda={torch.version.cuda} "
            f"arch={torch.cuda.get_arch_list() if torch.cuda.is_available() else []}"
        )
        if not torch.cuda.is_available():
            _log("CUDA not available inside container; falling back to cpu")
            return "cpu"
    except ImportError:
        _log("torch missing; falling back to cpu")
        return "cpu"
    return "cuda"


def _quality_settings(raw: str) -> Tuple[str, Dict[str, Any]]:
    key = (raw or "low").strip().lower() or "low"
    if key not in QUALITY_SETTINGS:
        _log(f"unknown quality {raw!r}; using low")
        key = "low"
    return key, dict(QUALITY_SETTINGS[key])


def _threshold() -> float:
    raw = (os.environ.get("FLEXRAY_THRESHOLD") or "0.5").strip() or "0.5"
    try:
        value = float(raw)
    except ValueError:
        return 0.5
    if value <= 0.0 or value >= 1.0:
        return 0.5
    return value


def _model_paths() -> Tuple[Path, Path]:
    root_name = (
        os.environ.get("FLEXRAY_MODEL_ROOT") or "hf"
    ).strip() or "hf"
    member = (
        os.environ.get("FLEXRAY_MEMBER") or "members/flux0375"
    ).strip() or "members/flux0375"
    models = Path("/models")
    repo = (models / root_name).resolve()
    flagship = (repo / member).resolve()
    return repo, flagship


def _image_hw(image_path: Path) -> Tuple[int, int]:
    """Return (rows/height, cols/width) for the source radiograph."""
    suffix = image_path.suffix.lower()
    if suffix in (".dcm", ".dicom", ""):
        import pydicom

        ds = pydicom.dcmread(str(image_path), force=True)
        rows = int(getattr(ds, "Rows", 0) or 0)
        cols = int(getattr(ds, "Columns", 0) or 0)
        if rows > 0 and cols > 0:
            return rows, cols
    from PIL import Image

    with Image.open(image_path) as img:
        width, height = img.size
    return int(height), int(width)


def _unresize_mask_channel(
    mask_hw: np.ndarray,
    *,
    orig_h: int,
    orig_w: int,
    content_box: Tuple[int, int, int, int],
) -> np.ndarray:
    """Map one 256×256 mask channel back to original Rows×Columns."""
    from PIL import Image

    top, left, bottom, right = content_box
    crop = mask_hw[top:bottom, left:right]
    if crop.size == 0:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)
    pil = Image.fromarray(crop.astype(np.uint8), mode="L")
    restored = pil.resize((orig_w, orig_h), resample=Image.Resampling.NEAREST)
    return np.asarray(restored, dtype=np.uint8)


def _label_names(segmenter: Any, masks: np.ndarray) -> List[str]:
    names = getattr(segmenter, "label_names", None)
    if isinstance(names, (list, tuple)) and names:
        return [str(n) for n in names]
    return [f"label_{i}" for i in range(int(masks.shape[0]))]


def _skip_background(names: Sequence[str]) -> bool:
    if not names:
        return False
    return names[0].strip().lower() in {"background", "bg", "none", ""}


def _write_dicom_seg(
    *,
    source_path: Path,
    masks_full: np.ndarray,
    label_names: Sequence[str],
    output_path: Path,
    algorithm_name: str = "FleXray",
) -> Tuple[Path, List[str]]:
    """Write FRACTIONAL DICOM SEG from CxHxW uint8 masks (full resolution).

    BINARY (BitsAllocated=1) is avoided: when packed length is an odd byte
    count, DICOM OB even-length padding adds +1 byte and dcmjs rejects the
    PixelData size. FRACTIONAL uses 8-bit pixels and stays dcmjs-friendly.
    """
    import highdicom as hd
    import pydicom
    from pydicom.sr.codedict import codes

    if masks_full.ndim != 3:
        raise RuntimeError(f"expected CxHxW masks, got {masks_full.shape}")

    source = hd.imread(str(source_path)) if source_path.suffix.lower() in (
        ".dcm",
        ".dicom",
        "",
    ) else None
    if source is None:
        # Non-DICOM input: cannot build a standards-compliant SEG reference.
        raise RuntimeError(
            "DICOM SEG requires a DICOM source image; got "
            f"{source_path.suffix or '(no extension)'}"
        )

    # Re-read with pydicom fallback when highdicom.imread fails on CR/DX quirks.
    try:
        _ = source.SOPInstanceUID
    except Exception:
        source = pydicom.dcmread(str(source_path), force=True)

    start = 1 if _skip_background(label_names) else 0
    kept_names: List[str] = []
    kept_masks: List[np.ndarray] = []
    for idx in range(start, masks_full.shape[0]):
        channel = masks_full[idx]
        if not np.any(channel):
            continue
        name = (
            label_names[idx]
            if idx < len(label_names)
            else f"label_{idx}"
        )
        kept_names.append(str(name))
        kept_masks.append((channel > 0).astype(bool))

    if not kept_masks:
        raise RuntimeError("no non-empty FleXray segments after threshold")

    rows = int(source.Rows)
    cols = int(source.Columns)
    # FRACTIONAL expects float probabilities in [0, 1] (or uint); use 0/1.
    mask = np.zeros((1, rows, cols, len(kept_masks)), dtype=np.float32)
    for i, channel in enumerate(kept_masks):
        if channel.shape != (rows, cols):
            raise RuntimeError(
                f"mask shape {channel.shape} != DICOM {(rows, cols)}"
            )
        mask[0, ..., i] = channel.astype(np.float32)

    algorithm_identification = hd.AlgorithmIdentificationSequence(
        name=algorithm_name,
        version="1.0",
        family=codes.cid7162.ArtificialIntelligence,
    )
    descriptions = []
    for i, name in enumerate(kept_names):
        segment_label = name if len(name) <= 64 else name[:64]
        desc = hd.seg.SegmentDescription(
            segment_number=i + 1,
            segment_label=segment_label,
            segmented_property_category=codes.cid7150.AnatomicalStructure,
            segmented_property_type=codes.cid7166.Tissue,
            algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
            algorithm_identification=algorithm_identification,
        )
        desc.SegmentDescription = segment_label
        descriptions.append(desc)

    seg_dataset = hd.seg.Segmentation(
        source_images=[source],
        pixel_array=mask,
        segmentation_type=hd.seg.SegmentationTypeValues.FRACTIONAL,
        fractional_type=hd.seg.SegmentationFractionalTypeValues.PROBABILITY,
        max_fractional_value=255,
        segment_descriptions=descriptions,
        series_instance_uid=hd.UID(),
        series_number=100,
        sop_instance_uid=hd.UID(),
        instance_number=1,
        manufacturer="SlicerWebSub",
        manufacturer_model_name=algorithm_name,
        software_versions="1.0",
        device_serial_number="websub-flexray",
        series_description=f"{algorithm_name} Segmentation",
    )
    if output_path.exists():
        output_path.unlink()
    seg_dataset.save_as(str(output_path))
    return output_path, kept_names


def main() -> int:
    input_dir = Path("/data/input")
    output_dir = Path("/data/output")
    device = _resolve_device(os.environ.get("FLEXRAY_DEVICE") or "cuda")
    quality, settings = _quality_settings(
        os.environ.get("FLEXRAY_QUALITY") or "low"
    )
    threshold = _threshold()
    repo_root, flagship = _model_paths()

    image_path = _pick_input_image(input_dir)
    orig_h, orig_w = _image_hw(image_path)
    _log(
        f"input={image_path.name} size={orig_h}x{orig_w} "
        f"quality={quality} device={device} threshold={threshold}"
    )

    if settings["ensemble"]:
        if not (repo_root / "ensemble.json").is_file():
            raise SystemExit(
                f"ensemble requested but missing {repo_root / 'ensemble.json'}"
            )
        model_id: Any = str(repo_root)
        load_kwargs: Dict[str, Any] = {"ensemble": True, "device": device}
        model_label = "ensemble"
    else:
        if not (flagship / "model.safetensors").is_file():
            raise SystemExit(
                f"missing flagship weights at {flagship / 'model.safetensors'}"
            )
        model_id = str(flagship)
        load_kwargs = {"device": device}
        model_label = flagship.name

    from fxr.inference import FleXraySegmenter
    from fxr.inference.preprocessing import ImagePreprocessing

    _log(f"loading model_id={model_id} ensemble={settings['ensemble']}")
    segmenter = FleXraySegmenter.from_pretrained(model_id, **load_kwargs)

    prediction = segmenter.predict(
        str(image_path),
        threshold=threshold,
        tta_samples=int(settings["tta_samples"]),
    )
    masks = prediction.masks
    if hasattr(masks, "detach"):
        masks_np = masks.detach().cpu().numpy()
    else:
        masks_np = np.asarray(masks)
    if masks_np.ndim == 4:
        masks_np = masks_np[0]
    if masks_np.ndim != 3:
        raise SystemExit(f"unexpected mask shape {masks_np.shape}")

    preprocessing = getattr(segmenter, "preprocessing", None)
    if preprocessing is None:
        preprocessing = ImagePreprocessing.from_metadata(
            {
                "image_size": [256, 256],
                "pad_to_square": True,
                "scale": "zero_one",
            }
        )
    content_box = preprocessing.content_box(orig_h, orig_w)
    _log(f"content_box={content_box} model_hw={masks_np.shape[1:]}")

    full = np.stack(
        [
            _unresize_mask_channel(
                masks_np[i],
                orig_h=orig_h,
                orig_w=orig_w,
                content_box=content_box,
            )
            for i in range(masks_np.shape[0])
        ],
        axis=0,
    )
    names = _label_names(segmenter, full)

    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.iterdir():
        if old.is_file():
            old.unlink()

    seg_path = output_dir / "segmentation.seg.dcm"
    _, kept = _write_dicom_seg(
        source_path=image_path,
        masks_full=full,
        label_names=names,
        output_path=seg_path,
    )

    meta = {
        "model": model_label,
        "quality": quality,
        "ensemble": bool(settings["ensemble"]),
        "tta_samples": int(settings["tta_samples"]),
        "threshold": threshold,
        "device": device,
        "input": image_path.name,
        "orig_rows": orig_h,
        "orig_cols": orig_w,
        "segments": kept,
        "segment_count": len(kept),
    }
    meta_path = output_dir / "meta.json"
    meta_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _log(f"Done: {seg_path.name} segments={len(kept)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        _log(f"ERROR: {exc}")
        raise
