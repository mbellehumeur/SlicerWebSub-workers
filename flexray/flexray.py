#!/usr/bin/env python3
"""FleXray Hub service provider — universal clinical X-ray segmentation.

Host-native inference is not supported. Prefer the Docker worker::

    docker build -t websub/flexray:cu128 \\
      -f flexray/docker/Dockerfile flexray/docker
    # download HF weights under /var/lib/websub-workers/models/flexray/
    python flexray/flexray_docker.py --local

On inbound dicom-send: pick a CR/DX radiograph, run FleXray in
``websub/flexray:cu128``, publish DICOM SEG via dicom-send, then
``Segmentation complete``.

On inbound nifti-send: status error (radiograph DICOM / image only).

Research-only upstream (CC-BY-NC weights):
https://github.com/VictorButoi/FleXray

See ``flexray/README.md``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
_WORKERS_ROOT = _SCRIPT_DIR.parent
for _extra in (
    _SCRIPT_DIR,
    _WORKERS_ROOT,
    _WORKERS_ROOT / "runtime",
    _WORKERS_ROOT / "python_client" / "src",
):
    _extra_str = str(_extra)
    if _extra.is_dir() and _extra_str not in sys.path:
        sys.path.insert(0, _extra_str)

from result_cache import (  # noqa: E402
    lookup_complete,
    models_dir,
    resolve_series_key,
    series_key_from_message,
    store_complete,
)
from worker import (  # noqa: E402
    ServiceProviderConfig,
    ServiceProviderContext,
    ServiceProviderHandlers,
    run_sync,
)

LOGGER = logging.getLogger("FLEXRAY")

PRODUCT_NAME = "FLEXRAY"
FINAL_STATUS_LINE = "Segmentation complete"
MODEL_ID = "flexray"
QUALITY_ENV = "FLEXRAY_QUALITY"
THRESHOLD_ENV = "FLEXRAY_THRESHOLD"
DEFAULT_QUALITY = "low"
DEFAULT_THRESHOLD = 0.5
PREPROCESS_VERSION = "pad-square-256-pct-minmax-v1"
WEIGHTS_REVISION = "6b63ddf09cfdff99aea494e3738cf243a4e22cdb"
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

RunInferenceFn = Callable[..., Path]


def _quality_from_message(message: Optional[Dict[str, Any]] = None) -> str:
    if message:
        event = message.get("event") or {}
        ctx = event.get("context")
        if isinstance(ctx, dict):
            for key in ("quality", "Quality"):
                raw = ctx.get(key)
                if raw is not None and str(raw).strip():
                    value = str(raw).strip().lower()
                    if value in ("low", "normal", "high", "xhigh"):
                        return value
    env = (os.environ.get(QUALITY_ENV) or "").strip().lower()
    if env in ("low", "normal", "high", "xhigh"):
        return env
    return DEFAULT_QUALITY


def _threshold() -> float:
    raw = (os.environ.get(THRESHOLD_ENV) or "").strip()
    if not raw:
        return DEFAULT_THRESHOLD
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_THRESHOLD
    if value <= 0.0 or value >= 1.0:
        return DEFAULT_THRESHOLD
    return value


def _cache_model_id(quality: str) -> str:
    if quality in ("high", "xhigh"):
        return "ensemble"
    return "flux0375"


def _inference_options(message: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    quality = _quality_from_message(message)
    return {
        "model": _cache_model_id(quality),
        "quality": quality,
        "threshold": _threshold(),
        "preprocess": PREPROCESS_VERSION,
        "weights_revision": WEIGHTS_REVISION,
    }


def build_status_response(_ctx: ServiceProviderContext) -> Dict[str, Any]:
    return {
        "source": "status",
        "product": PRODUCT_NAME,
        "items": [
            {"key": "availability", "value": "online"},
            {"key": "default_quality", "value": DEFAULT_QUALITY},
        ],
    }


def _context_files(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    event = message.get("event") or {}
    ctx = event.get("context")
    if isinstance(ctx, dict):
        files = ctx.get("files")
        if isinstance(files, list):
            return [entry for entry in files if isinstance(entry, dict)]
    return []


def _manifest_file_stats(message: Dict[str, Any]) -> Tuple[int, int]:
    files = _context_files(message)
    total_bytes = 0
    for entry in files:
        byte_length = entry.get("byteLength")
        if isinstance(byte_length, int) and byte_length >= 0:
            total_bytes += byte_length
    return len(files), total_bytes


def _format_download_status_line(file_count: int, total_bytes: int) -> str:
    if total_bytes > 0:
        total_mb = total_bytes / (1024 * 1024)
        mb_text = f"{total_mb:.1f}" if total_mb < 100 else f"{total_mb:.0f}"
        return (
            f"Downloading radiograph, {file_count} files, "
            f"total {mb_text} MB."
        )
    return f"Downloading radiograph, {file_count} files."


def _publish_to_requester(
    ctx: ServiceProviderContext, message: Dict[str, Any], status_line: str
) -> None:
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip()
    target_subscriber = str(message.get("subscriber.name") or "").strip()
    if not topic or not target_subscriber:
        return
    http_status = ctx.publish_status_update_sync(
        topic, target_subscriber, status_line
    )
    LOGGER.info(
        "FLEXRAY: status-update %r -> %s (HTTP %s)",
        status_line[:120],
        target_subscriber,
        http_status,
    )


def on_send_download_start(
    ctx: ServiceProviderContext, message: Dict[str, Any], _hub_event: str
) -> None:
    file_count, total_bytes = _manifest_file_stats(message)
    if file_count <= 0:
        LOGGER.warning(
            "FLEXRAY: inbound send has no context.files[]; "
            "skipping download status-update"
        )
        return
    _publish_to_requester(
        ctx, message, _format_download_status_line(file_count, total_bytes)
    )


def _require_job_routing(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    label: str,
) -> Optional[str]:
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip()
    LOGGER.info(
        "FLEXRAY: received %s id=%s topic=%s",
        label,
        message.get("id", ""),
        topic,
    )
    ctx.write_directory_manifest(input_dir)
    if not topic:
        LOGGER.warning("FLEXRAY: inbound %s missing hub.topic", label)
        return None
    if not str(message.get("subscriber.name") or "").strip():
        LOGGER.warning(
            "FLEXRAY: inbound %s missing subscriber.name; "
            "cannot send status-update",
            label,
        )
        return None
    return topic


def _resolve_input_image(input_dir: Path) -> Optional[Path]:
    files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        files = sorted(p for p in input_dir.iterdir() if p.is_file())
    if not files:
        return None
    for path in files:
        if path.suffix.lower() in (".dcm", ".dicom") or path.suffix == "":
            return path
    return files[0]


def _result_status_line(meta_path: Optional[Path], seg_path: Path) -> str:
    payload: Dict[str, Any] = {"seg": seg_path.name}
    if meta_path is not None and meta_path.is_file():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            payload.update(
                {
                    "model": data.get("model"),
                    "quality": data.get("quality"),
                    "segment_count": data.get("segment_count"),
                    "threshold": data.get("threshold"),
                }
            )
    return "RESULT: " + json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _publish_files_sync(
    ctx: ServiceProviderContext,
    topic: str,
    files: Sequence[Path],
    *,
    target_subscriber_name: Optional[str] = None,
) -> None:
    del target_subscriber_name  # SEG fan-out uses target.actor=ID
    for path in files:
        if path.suffix.lower() not in (".dcm",) and not path.name.endswith(
            ".seg.dcm"
        ):
            # Only publish DICOM SEG (skip meta.json).
            if path.name == "meta.json":
                continue
        if not path.name.endswith(".dcm"):
            continue
        # SEG results fan out to all Image Display (ID) actors.
        future = asyncio.run_coroutine_threadsafe(
            ctx.publish_seg_dicom_send(topic, str(path)),
            ctx.loop,
        )
        http_status = future.result(timeout=300.0)
        LOGGER.info(
            "FLEXRAY: published dicom-send %s (target.actor=ID) HTTP %s",
            path.name,
            http_status,
        )


def _publish_cached_or_fresh(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    topic: str,
    output_files: Sequence[Path],
) -> None:
    target_subscriber = (
        str(message.get("subscriber.name") or "").strip() or None
    )
    seg_files = [p for p in output_files if p.name.endswith(".dcm")]
    meta_files = [p for p in output_files if p.name == "meta.json"]
    if not seg_files:
        raise FileNotFoundError("no DICOM SEG in cached/fresh outputs")
    seg_path = seg_files[0]
    meta_path = meta_files[0] if meta_files else seg_path.parent / "meta.json"
    _publish_to_requester(ctx, message, "Publishing result…")
    _publish_files_sync(
        ctx,
        topic,
        seg_files,
        target_subscriber_name=target_subscriber,
    )
    _publish_to_requester(
        ctx, message, _result_status_line(meta_path, seg_path)
    )


def on_try_cache_before_download(
    ctx: ServiceProviderContext, message: Dict[str, Any], hub_event: str
) -> bool:
    """Skip study download when SeriesInstanceUID already has a complete cache hit."""
    if hub_event != "dicom-send":
        return False
    series_key = series_key_from_message(message)
    if series_key is None:
        return False
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip()
    target_subscriber = str(message.get("subscriber.name") or "").strip()
    if not topic or not target_subscriber:
        return False

    options = _inference_options(message)
    model = str(options["model"])
    hit = lookup_complete(PRODUCT_NAME, series_key, model, options)
    if hit is None:
        return False

    _publish_to_requester(ctx, message, "Using cached result")
    LOGGER.info(
        "FLEXRAY: pre-download cache hit %s series=%s",
        hit.root,
        series_key.value,
    )
    try:
        _publish_cached_or_fresh(ctx, message, topic, hit.output_files)
    except Exception as exc:
        _publish_to_requester(
            ctx, message, f"ERROR: publish failed: {exc}"
        )
        LOGGER.exception("FLEXRAY: pre-download cached publish failed")
        return True
    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    return True


def _run_inference_stub(
    image_path: Path,
    job_dir: Path,
    *,
    quality: str,
    on_status: Optional[Any] = None,
) -> Path:
    del image_path, job_dir, quality, on_status
    raise RuntimeError(
        "Host inference is not supported. Use flexray/flexray_docker.py "
        "(websub/flexray:cu128)."
    )


# Patched by flexray_docker.py
_run_inference: RunInferenceFn = _run_inference_stub


def _handle_dicom_job(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
) -> None:
    topic = _require_job_routing(ctx, message, input_dir, "dicom-send")
    if topic is None:
        return

    _publish_to_requester(ctx, message, "Download complete.")
    image_path = _resolve_input_image(input_dir)
    if image_path is None:
        _publish_to_requester(
            ctx, message, "ERROR: no radiograph image in input"
        )
        return

    LOGGER.info("FLEXRAY: input image %s", image_path)
    job_dir = input_dir.parent
    options = _inference_options(message)
    quality = str(options["quality"])
    model = str(options["model"])
    series_key = resolve_series_key(input_dir, message)
    LOGGER.info(
        "FLEXRAY: cache key kind=%s value=%s model=%s quality=%s",
        series_key.kind,
        series_key.value,
        model,
        quality,
    )

    hit = lookup_complete(PRODUCT_NAME, series_key, model, options)
    if hit is not None:
        _publish_to_requester(ctx, message, "Using cached result")
        LOGGER.info("FLEXRAY: cache hit %s", hit.root)
        try:
            _publish_cached_or_fresh(ctx, message, topic, hit.output_files)
        except Exception as exc:
            _publish_to_requester(
                ctx, message, f"ERROR: publish failed: {exc}"
            )
            LOGGER.exception("FLEXRAY: cached publish failed")
            return
        _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
        LOGGER.info("FLEXRAY: job complete (cached)")
        return

    def _status(text: str) -> None:
        _publish_to_requester(ctx, message, text[:180])

    try:
        seg_path = _run_inference(
            image_path,
            job_dir,
            quality=quality,
            on_status=_status,
        )
    except Exception as exc:
        _publish_to_requester(ctx, message, f"ERROR: FleXray failed: {exc}")
        LOGGER.exception("FLEXRAY: inference failed")
        return

    meta_path = seg_path.parent / "meta.json"
    output_files: List[Path] = [seg_path]
    if meta_path.is_file():
        output_files.append(meta_path)

    try:
        store_complete(
            PRODUCT_NAME,
            series_key,
            model,
            options,
            output_files=output_files,
            publish_as="dicom-send",
        )
    except Exception:
        LOGGER.exception("FLEXRAY: failed to store result cache")

    try:
        _publish_cached_or_fresh(ctx, message, topic, output_files)
    except Exception as exc:
        _publish_to_requester(
            ctx, message, f"ERROR: publish failed: {exc}"
        )
        LOGGER.exception("FLEXRAY: publish failed")
        return

    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    LOGGER.info("FLEXRAY: job complete result=%s", seg_path)


def on_dicom_send(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    file_count: int,
    total_bytes: int,
) -> None:
    del file_count, total_bytes
    _handle_dicom_job(ctx, message, input_dir)


def on_nifti_send(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    file_count: int,
    total_bytes: int,
) -> None:
    del file_count, total_bytes
    topic = _require_job_routing(ctx, message, input_dir, "nifti-send")
    if topic is None:
        return
    _publish_to_requester(
        ctx,
        message,
        "ERROR: FleXray expects CR/DX DICOM (or PNG/JPEG) via dicom-send",
    )


HANDLERS = ServiceProviderHandlers(
    on_dicom_send=on_dicom_send,
    on_nifti_send=on_nifti_send,
    on_send_download_start=on_send_download_start,
    on_try_cache_before_download=on_try_cache_before_download,
    build_status_response=build_status_response,
)


if __name__ == "__main__":
    run_sync(
        ServiceProviderConfig(
            product_name=PRODUCT_NAME,
            events=["dicom-send", "nifti-send", "status-request"],
        ),
        HANDLERS,
    )
