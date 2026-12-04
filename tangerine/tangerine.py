#!/usr/bin/env python3
"""TANGERINE Hub service provider — chest CT encoder embeddings.

Host-native inference is not supported. Prefer the Docker worker::

    docker build -t websub/tangerine:cu128 \\
      -f tangerine/docker/Dockerfile tangerine/docker
    docker build -t websub/tools:cpu \\
      -f tools/docker/Dockerfile tools/docker
    # place Zenodo tangerine.pth under /var/lib/websub-workers/models/tangerine/
    python tangerine/tangerine_docker.py --local

On inbound dicom-send / nifti-send: convert (if needed), run 3D-MAE ViT-Large
encoder embedding extraction in ``websub/tangerine:cu128``, publish
``RESULT: {…}`` via status-update, then ``Embeddings complete``.

Research-only upstream (CC-BY-NC):
https://github.com/niccolo246/3D-MAE-MedImaging

See ``tangerine/README.md``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from tools_runner import run_dicom_to_nifti  # noqa: E402
from worker import (  # noqa: E402
    ServiceProviderConfig,
    ServiceProviderContext,
    ServiceProviderHandlers,
    run_sync,
)

LOGGER = logging.getLogger("TANGERINE")

PRODUCT_NAME = "TANGERINE"
FINAL_STATUS_LINE = "Embeddings complete"
MODEL_ID = "tangerine"
EMBEDDING_TYPE_ENV = "TANGERINE_EMBEDDING_TYPE"
DEFAULT_EMBEDDING_TYPE = "pre_logits"
INPUT_SIZE_ENV = "TANGERINE_INPUT_SIZE"
DEFAULT_INPUT_SIZE = 256
PREPROCESS_VERSION = "hu-clip-1200-800-v1"

RunInferenceFn = Callable[..., Path]


def _embedding_type_from_message(message: Optional[Dict[str, Any]] = None) -> str:
    if message:
        event = message.get("event") or {}
        ctx = event.get("context")
        if isinstance(ctx, dict):
            for key in ("embeddingType", "embedding_type"):
                raw = ctx.get(key)
                if raw is not None and str(raw).strip():
                    value = str(raw).strip()
                    if value == "normalized_concat":
                        return "pre_logits"
                    return value
    env = (os.environ.get(EMBEDDING_TYPE_ENV) or "").strip()
    if env:
        if env == "normalized_concat":
            return "pre_logits"
        return env
    return DEFAULT_EMBEDDING_TYPE


def _input_size() -> int:
    raw = (os.environ.get(INPUT_SIZE_ENV) or "").strip()
    if not raw:
        return DEFAULT_INPUT_SIZE
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_INPUT_SIZE
    return value if value > 0 else DEFAULT_INPUT_SIZE


def _inference_options(message: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "model": MODEL_ID,
        "embedding_type": _embedding_type_from_message(message),
        "input_size": _input_size(),
        "preprocess": PREPROCESS_VERSION,
    }


def build_status_response(_ctx: ServiceProviderContext) -> Dict[str, Any]:
    return {
        "source": "status",
        "product": PRODUCT_NAME,
        "items": [{"key": "availability", "value": "online"}],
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


def _format_download_status_line(
    file_count: int, total_bytes: int, hub_event: str
) -> str:
    kind = "DICOM series" if hub_event == "dicom-send" else "NIfTI volume"
    if total_bytes > 0:
        total_mb = total_bytes / (1024 * 1024)
        mb_text = f"{total_mb:.1f}" if total_mb < 100 else f"{total_mb:.0f}"
        return (
            f"Downloading {kind}, {file_count} files, total {mb_text} MB."
        )
    return f"Downloading {kind}, {file_count} files."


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
        "TANGERINE: status-update %r -> %s (HTTP %s)",
        status_line[:120],
        target_subscriber,
        http_status,
    )


def on_send_download_start(
    ctx: ServiceProviderContext, message: Dict[str, Any], hub_event: str
) -> None:
    file_count, total_bytes = _manifest_file_stats(message)
    if file_count <= 0:
        LOGGER.warning(
            "TANGERINE: inbound send has no context.files[]; "
            "skipping download status-update"
        )
        return
    _publish_to_requester(
        ctx,
        message,
        _format_download_status_line(file_count, total_bytes, hub_event),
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
        "TANGERINE: received %s id=%s topic=%s",
        label,
        message.get("id", ""),
        topic,
    )
    ctx.write_directory_manifest(input_dir)
    if not topic:
        LOGGER.warning("TANGERINE: inbound %s missing hub.topic", label)
        return None
    if not str(message.get("subscriber.name") or "").strip():
        LOGGER.warning(
            "TANGERINE: inbound %s missing subscriber.name; "
            "cannot send status-update",
            label,
        )
        return None
    return topic


def _resolve_input_nifti(input_dir: Path) -> Optional[Path]:
    nifti_files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file()
        and (
            p.name.lower().endswith(".nii")
            or p.name.lower().endswith(".nii.gz")
        )
    )
    if not nifti_files:
        return None
    return nifti_files[0]


def _result_status_line(embeddings_path: Path) -> str:
    data = json.loads(embeddings_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return f"RESULT: {embeddings_path.name}"
    embedding = data.get("embedding")
    if not isinstance(embedding, list):
        return f"RESULT: {embeddings_path.name}"
    dim = data.get("dim")
    if not isinstance(dim, int):
        dim = len(embedding)
    norm = data.get("norm")
    if not isinstance(norm, (int, float)) or not math.isfinite(float(norm)):
        try:
            norm = float(
                math.sqrt(sum(float(x) * float(x) for x in embedding))
            )
        except (TypeError, ValueError):
            norm = 0.0
    compact = {
        "model": data.get("model") or MODEL_ID,
        "embedding_type": data.get("embedding_type"),
        "dim": dim,
        "embedding": embedding,
        "norm": float(norm),
    }
    return "RESULT: " + json.dumps(compact, separators=(",", ":"))


def _publish_result_status(
    ctx: ServiceProviderContext, message: Dict[str, Any], embeddings_path: Path
) -> None:
    _publish_to_requester(ctx, message, _result_status_line(embeddings_path))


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
    hit = lookup_complete(PRODUCT_NAME, series_key, MODEL_ID, options)
    if hit is None:
        return False

    result_path = hit.output_files[0]
    _publish_to_requester(ctx, message, "Using cached result")
    LOGGER.info(
        "TANGERINE: pre-download cache hit %s series=%s",
        hit.root,
        series_key.value,
    )
    _publish_result_status(ctx, message, result_path)
    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    return True


def _run_inference_stub(
    nifti_path: Path,
    job_dir: Path,
    *,
    embedding_type: str,
    on_status: Optional[Any] = None,
) -> Path:
    del nifti_path, job_dir, embedding_type, on_status
    raise RuntimeError(
        "Host inference is not supported. Use tangerine/tangerine_docker.py "
        "(websub/tangerine:cu128)."
    )


# Patched by tangerine_docker.py
_run_inference: RunInferenceFn = _run_inference_stub


def _handle_job(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    *,
    topic: str,
    nifti_path: Path,
    input_dir: Path,
) -> None:
    del topic
    job_dir = input_dir.parent
    options = _inference_options(message)
    series_key = resolve_series_key(input_dir, message)
    LOGGER.info(
        "TANGERINE: cache key kind=%s value=%s model=%s embedding_type=%s",
        series_key.kind,
        series_key.value,
        MODEL_ID,
        options.get("embedding_type"),
    )

    hit = lookup_complete(PRODUCT_NAME, series_key, MODEL_ID, options)
    if hit is not None:
        result_path = hit.output_files[0]
        _publish_to_requester(ctx, message, "Using cached result")
        LOGGER.info("TANGERINE: cache hit %s", hit.root)
        _publish_result_status(ctx, message, result_path)
        _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
        LOGGER.info("TANGERINE: job complete (cached) result=%s", result_path)
        return

    def _status(text: str) -> None:
        _publish_to_requester(ctx, message, text[:180])

    try:
        result_path = _run_inference(
            nifti_path,
            job_dir,
            embedding_type=str(options["embedding_type"]),
            on_status=_status,
        )
    except Exception as exc:
        _publish_to_requester(ctx, message, f"ERROR: TANGERINE failed: {exc}")
        LOGGER.exception("TANGERINE: inference failed")
        return

    output_files = [result_path]
    npy_sidecar = result_path.with_name("embeddings.npy")
    if npy_sidecar.is_file():
        output_files.append(npy_sidecar)

    try:
        store_complete(
            PRODUCT_NAME,
            series_key,
            MODEL_ID,
            options,
            output_files=output_files,
            publish_as="status-update",
        )
    except Exception:
        LOGGER.exception("TANGERINE: failed to store result cache")

    _publish_to_requester(ctx, message, "Publishing result…")
    _publish_result_status(ctx, message, result_path)
    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    LOGGER.info("TANGERINE: job complete result=%s", result_path)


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

    _publish_to_requester(ctx, message, "Download complete.")
    nifti_path = _resolve_input_nifti(input_dir)
    if nifti_path is None:
        _publish_to_requester(ctx, message, "ERROR: no NIfTI file in input")
        return

    LOGGER.info("TANGERINE: input NIfTI %s", nifti_path)
    _handle_job(
        ctx,
        message,
        topic=topic,
        nifti_path=nifti_path,
        input_dir=input_dir,
    )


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
    job_dir = input_dir.parent

    def _status(text: str) -> None:
        _publish_to_requester(ctx, message, text[:180])

    try:
        nifti_path = run_dicom_to_nifti(
            input_dir,
            job_dir,
            on_status=_status,
            log_path=job_dir / "docker_tools.log",
        )
    except Exception as exc:
        _publish_to_requester(
            ctx, message, f"ERROR: DICOM to NIfTI failed: {exc}"
        )
        LOGGER.exception("TANGERINE: dicom-to-nifti failed")
        return

    LOGGER.info("TANGERINE: converted DICOM → NIfTI %s", nifti_path)
    _handle_job(
        ctx,
        message,
        topic=topic,
        nifti_path=nifti_path,
        input_dir=input_dir,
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
