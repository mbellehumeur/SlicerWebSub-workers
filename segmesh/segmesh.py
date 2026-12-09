#!/usr/bin/env python3
"""SEGMESH — WebXR Image Display backend (DICOM SEG → LiveSync meshes).

Not an Evidence Creator. Converts inbound Hub ``dicom-send`` Segmentation
SOP(s) to RAS triangle meshes via ``websub/tools:cpu`` (``dicom-seg-to-mesh``),
then publishes HubBlobs + Snapshot ``scene-update`` on the job topic for the
WebXR Image Display client.

    python segmesh/segmesh.py --local

See ``segmesh/README.md``.
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from livesync_publish import (  # noqa: E402
    publish_scene_dir_sync,
)
from tools_runner import (  # noqa: E402
    run_dicom_seg_to_mesh,
)
from worker import (  # noqa: E402
    ServiceProviderConfig,
    ServiceProviderContext,
    ServiceProviderHandlers,
    run_sync,
)

LOGGER = logging.getLogger("SEGMESH")

PRODUCT_NAME = "SEGMESH"
FINAL_STATUS_LINE = "Job complete"

SEG_SOP_CLASSES = (
    "1.2.840.10008.5.1.4.1.1.66.4",
    "1.2.840.10008.5.1.4.1.1.66.7",
)


def build_status_response(_ctx: ServiceProviderContext) -> Dict[str, Any]:
    return {
        "source": "status",
        "product": PRODUCT_NAME,
        "items": [
            {"key": "availability", "value": "online"},
            {"key": "role", "value": "webxr-image-display-backend"},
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
    if file_count <= 0:
        return "Downloading study…"
    if total_bytes > 0:
        mb = total_bytes / (1024 * 1024)
        return f"Downloading study ({file_count} file(s), {mb:.1f} MiB)…"
    return f"Downloading study ({file_count} file(s))…"


def _entry_url_is_directory_prefix(entry: Dict[str, Any]) -> bool:
    """True for http(s) URLs that end with ``/`` (IDC series prefixes, etc.)."""
    url = entry.get("url")
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped.startswith(("http://", "https://")):
        return False
    return stripped.endswith("/")


def _entry_looks_like_seg(entry: Dict[str, Any]) -> bool:
    """True if file metadata indicates a Segmentation instance."""
    for key in ("modality", "Modality", "seriesModality"):
        raw = entry.get(key)
        if raw is not None and str(raw).strip().upper() == "SEG":
            return True
    for key in ("sopClassUID", "SOPClassUID"):
        raw = entry.get(key)
        if raw is not None and str(raw).strip() in SEG_SOP_CLASSES:
            return True
    for key in ("fileName", "name"):
        raw = entry.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        name = raw.strip().lower()
        if ".seg." in name or name.endswith("seg.dcm") or "segmentation" in name:
            return True
    return False


def _filter_seg_candidate_files(
    files: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Pre-download filter for ImagingStudy-backed ``dicom-send``.

    Returns ``(filtered_files, mode)`` where ``mode`` is one of:
    ``filtered`` (SEG metadata matched), ``fallback`` (no SEG metadata —
    keep non-prefix URLs), ``empty`` (nothing left to download).

    Always drops http(s) URLs ending in ``/``.
    """
    usable = [
        entry
        for entry in files
        if isinstance(entry, dict) and not _entry_url_is_directory_prefix(entry)
    ]
    if not files:
        return [], "empty"
    if not usable:
        return [], "empty"

    matched = [entry for entry in usable if _entry_looks_like_seg(entry)]
    if matched:
        return matched, "filtered"
    # No SEG metadata on any entry — keep usable list; post-download SOP filter.
    if any(_entry_looks_like_seg(e) for e in files):
        # Had SEG hints only on prefix URLs that we dropped.
        return [], "empty"
    return usable, "fallback"


def _apply_seg_file_filter(message: Dict[str, Any]) -> Tuple[int, str]:
    """Mutate ``event.context.files`` in place. Returns ``(count, mode)``."""
    event = message.get("event")
    if not isinstance(event, dict):
        return 0, "empty"
    ctx = event.get("context")
    if not isinstance(ctx, dict):
        return 0, "empty"
    raw_files = ctx.get("files")
    if not isinstance(raw_files, list):
        return 0, "empty"
    files = [e for e in raw_files if isinstance(e, dict)]
    filtered, mode = _filter_seg_candidate_files(files)
    ctx["files"] = filtered
    return len(filtered), mode


def _publish_to_requester(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    text: str,
    *,
    level: str = "info",
) -> None:
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip()
    target_subscriber = str(message.get("subscriber.name") or "").strip()
    if not topic or not target_subscriber:
        return
    try:
        ctx.publish_status_update_sync(
            topic, target_subscriber, text, level=level
        )
    except Exception:
        LOGGER.exception("SEGMESH: status-update failed: %s", text[:120])


def on_send_download_start(
    ctx: ServiceProviderContext, message: Dict[str, Any], hub_event: str
) -> None:
    if hub_event != "dicom-send":
        return
    count, mode = _apply_seg_file_filter(message)
    LOGGER.info(
        "SEGMESH: pre-download file filter mode=%s count=%d", mode, count
    )
    if mode == "empty" or count <= 0:
        _publish_to_requester(
            ctx,
            message,
            "ERROR: no SEG instances to download "
            "(need modality=SEG / Segmentation SOP Class / usable object URLs)",
            level="error",
        )
        return
    if mode == "filtered":
        _publish_to_requester(
            ctx, message, f"Downloading {count} SEG instance(s)…"
        )
        return
    file_count, total_bytes = _manifest_file_stats(message)
    _publish_to_requester(
        ctx, message, _format_download_status_line(file_count, total_bytes)
    )


def on_try_cache_before_download(
    ctx: ServiceProviderContext, message: Dict[str, Any], hub_event: str
) -> bool:
    """No results-cache for SEGMESH (full Snapshot each job)."""
    del ctx, message, hub_event
    return False


def _require_job_routing(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    label: str,
) -> Optional[str]:
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip()
    LOGGER.info(
        "SEGMESH: received %s id=%s topic=%s",
        label,
        message.get("id", ""),
        topic,
    )
    ctx.write_directory_manifest(input_dir)
    if not topic:
        LOGGER.warning("SEGMESH: inbound %s missing hub.topic", label)
        return None
    if not str(message.get("subscriber.name") or "").strip():
        LOGGER.warning(
            "SEGMESH: inbound %s missing subscriber.name; "
            "cannot send status-update",
            label,
        )
        return None
    return topic


def _find_seg_files(input_dir: Path) -> List[Path]:
    """Return Segmentation SOP paths under ``input_dir`` (ignore other DICOM)."""
    try:
        import pydicom
    except ImportError:
        # Fallback: filename heuristics when pydicom is unavailable on host.
        return sorted(
            p
            for p in input_dir.rglob("*")
            if p.is_file()
            and (
                ".seg." in p.name.lower()
                or p.name.lower().endswith("seg.dcm")
                or "segmentation" in p.name.lower()
            )
        )

    found: List[Path] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(
                str(path), stop_before_pixels=True, force=True
            )
        except Exception:
            continue
        sop = str(getattr(ds, "SOPClassUID", "") or "")
        if sop in SEG_SOP_CLASSES:
            found.append(path)
    return found


def on_dicom_send(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    file_count: int,
    total_bytes: int,
) -> None:
    del file_count, total_bytes
    topic = _require_job_routing(ctx, message, input_dir, "dicom-send")
    if topic is None:
        return

    _publish_to_requester(ctx, message, "Download complete.")

    segs = _find_seg_files(input_dir)
    if not segs:
        _publish_to_requester(
            ctx,
            message,
            "ERROR: no DICOM Segmentation SOP in input "
            f"(expected {SEG_SOP_CLASSES[0]} or {SEG_SOP_CLASSES[1]})",
            level="error",
        )
        return

    job_dir = input_dir.parent
    mesh_out = job_dir / "mesh_out"
    if mesh_out.exists():
        shutil.rmtree(mesh_out)

    # Stage only SEG instances into a dedicated input tree for the tools sidecar.
    seg_only = job_dir / "seg_only"
    if seg_only.exists():
        shutil.rmtree(seg_only)
    seg_only.mkdir(parents=True)
    for idx, path in enumerate(segs):
        dest = seg_only / f"seg_{idx:03d}_{path.name}"
        try:
            dest.hardlink_to(path)
        except OSError:
            shutil.copy2(path, dest)

    def _status(line: str) -> None:
        _publish_to_requester(ctx, message, line)

    try:
        run_dicom_seg_to_mesh(
            seg_only,
            mesh_out,
            job_dir=job_dir,
            on_status=_status,
        )
    except Exception as exc:
        _publish_to_requester(ctx, message, f"ERROR: {exc}", level="error")
        LOGGER.exception("SEGMESH: conversion failed")
        return

    _publish_to_requester(ctx, message, "Publishing LiveSync scene…")
    try:
        _blobs_http, _snap_http, mesh_count = publish_scene_dir_sync(
            client=ctx.client,
            loop=ctx.loop,
            topic=topic,
            scene_dir=mesh_out,
        )
    except Exception as exc:
        _publish_to_requester(
            ctx, message, f"ERROR: scene-update publish failed: {exc}",
            level="error",
        )
        LOGGER.exception("SEGMESH: publish failed")
        return

    _publish_to_requester(
        ctx, message, f"RESULT: {{\"meshes\":{mesh_count}}}"
    )
    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    LOGGER.info(
        "SEGMESH: job complete topic=%s meshes=%d segs=%d",
        topic,
        mesh_count,
        len(segs),
    )


def on_nifti_send(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    file_count: int,
    total_bytes: int,
) -> None:
    del input_dir, file_count, total_bytes
    _publish_to_requester(
        ctx,
        message,
        "ERROR: SEGMESH accepts DICOM Segmentation via dicom-send only",
        level="error",
    )


HANDLERS = ServiceProviderHandlers(
    on_dicom_send=on_dicom_send,
    on_nifti_send=on_nifti_send,
    on_send_download_start=on_send_download_start,
    on_try_cache_before_download=on_try_cache_before_download,
    build_status_response=build_status_response,
)


if __name__ == "__main__":
    run_sync(ServiceProviderConfig(product_name=PRODUCT_NAME), HANDLERS)
