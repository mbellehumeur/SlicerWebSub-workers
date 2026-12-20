#!/usr/bin/env python3
"""IMPACTSeg Hub service provider — CT / CBCT / MRI anatomical segmentation.

Host-native inference is not supported. Prefer the Docker worker::

    docker build -t websub/impactseg:cu128 \\
      -f impactseg/docker/Dockerfile impactseg/docker
    docker build -t websub/tools:cpu \\
      -f tools/docker/Dockerfile tools/docker
    # download HF apps under /var/lib/websub-workers/models/impactseg/
    python impactseg/impactseg_docker.py --local

On inbound dicom-send: DICOM→NIfTI (tools sidecar), run IMPACT-Seg in
``websub/impactseg:cu128``, NIfTI label→DICOM SEG (tools), publish SEG.

On inbound nifti-send: run inference and publish the NIfTI labelmap only.

Research use only. Upstream: https://github.com/HEMONCedric/IMPACTSeg

See ``impactseg/README.md``.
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
    resolve_series_key,
    series_key_from_message,
    store_complete,
)
from tools_runner import (  # noqa: E402
    run_dicom_to_nifti,
    run_nifti_to_dicom_seg,
)
from worker import (  # noqa: E402
    ServiceProviderConfig,
    ServiceProviderContext,
    ServiceProviderHandlers,
    run_sync,
)

LOGGER = logging.getLogger("IMPACTSEG")

PRODUCT_NAME = "IMPACTSEG"
FINAL_STATUS_LINE = "Segmentation complete"
MODEL_ENV = "IMPACTSEG_MODEL"
ENSEMBLE_ENV = "IMPACTSEG_ENSEMBLE"
DEFAULT_MODEL = "fine-3d"
DEFAULT_ENSEMBLE = 5
# Hugging Face app folder names under HCedric/IMPACTSeg.
ALLOWED_MODELS = ("fine-3d", "fine-2.5d", "coarse-3d")
ALLOWED_ENSEMBLES = (1, 5)
PREPROCESS_VERSION = "konfai-impactseg-v1"
WEIGHTS_REVISION = "21c630b7987c70fac1bd5dd4613f5b3bab56a3d8"

RunInferenceFn = Callable[..., Path]


def _context_str(ctx: Dict[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        raw = ctx.get(key)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return None


def _normalize_model(raw: str) -> Optional[str]:
    """Map UI aliases to KonfAI/HF app folder names."""
    value = raw.strip().lower().replace("_", "-")
    if value == "coarse":
        value = "coarse-3d"
    if value in ALLOWED_MODELS:
        return value
    return None


def _is_coarse_model(model: str) -> bool:
    return model.startswith("coarse")


def _model_from_message(message: Optional[Dict[str, Any]] = None) -> str:
    if message:
        event = message.get("event") or {}
        ctx = event.get("context")
        if isinstance(ctx, dict):
            raw = _context_str(ctx, "model", "Model", "modelId", "model_id")
            if raw:
                normalized = _normalize_model(raw)
                if normalized:
                    return normalized
    env = (os.environ.get(MODEL_ENV) or "").strip()
    if env:
        normalized = _normalize_model(env)
        if normalized:
            return normalized
    return DEFAULT_MODEL


def _ensemble_from_message(message: Optional[Dict[str, Any]] = None) -> int:
    model = _model_from_message(message)
    if _is_coarse_model(model):
        return 1
    if message:
        event = message.get("event") or {}
        ctx = event.get("context")
        if isinstance(ctx, dict):
            raw = _context_str(ctx, "ensemble", "Ensemble")
            if raw is not None:
                try:
                    value = int(str(raw).strip())
                except ValueError:
                    value = DEFAULT_ENSEMBLE
                if value in ALLOWED_ENSEMBLES:
                    return value
    env = (os.environ.get(ENSEMBLE_ENV) or "").strip()
    if env:
        try:
            value = int(env)
        except ValueError:
            value = DEFAULT_ENSEMBLE
        if value in ALLOWED_ENSEMBLES:
            return value
    return DEFAULT_ENSEMBLE


def _cache_model_id(model: str, ensemble: int) -> str:
    return f"{model}-e{ensemble}"


def _inference_options(message: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    model = _model_from_message(message)
    ensemble = _ensemble_from_message(message)
    return {
        "model": _cache_model_id(model, ensemble),
        "impactseg_model": model,
        "ensemble": ensemble,
        "preprocess": PREPROCESS_VERSION,
        "weights_revision": WEIGHTS_REVISION,
    }


def _structures_tsv_for_model(model: str) -> Path:
    name = (
        "structures_coarse.tsv"
        if _is_coarse_model(model)
        else "structures_fine.tsv"
    )
    return _SCRIPT_DIR / "docker" / name


def build_status_response(_ctx: ServiceProviderContext) -> Dict[str, Any]:
    return {
        "source": "status",
        "product": PRODUCT_NAME,
        "items": [
            {"key": "availability", "value": "online"},
            {"key": "default_model", "value": DEFAULT_MODEL},
            {"key": "default_ensemble", "value": str(DEFAULT_ENSEMBLE)},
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
        "IMPACTSEG: status-update %r -> %s (HTTP %s)",
        status_line,
        target_subscriber,
        http_status,
    )


def on_send_download_start(
    ctx: ServiceProviderContext, message: Dict[str, Any], hub_event: str
) -> None:
    file_count, total_bytes = _manifest_file_stats(message)
    if file_count <= 0:
        LOGGER.warning(
            "IMPACTSEG: inbound send has no context.files[]; "
            "skipping download status-update"
        )
        return
    _publish_to_requester(
        ctx,
        message,
        _format_download_status_line(file_count, total_bytes, hub_event),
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
    target_subscriber = str(message.get("subscriber.name") or "").strip() or None
    if not topic or not target_subscriber:
        return False

    options = _inference_options(message)
    cache_model = str(options["model"])
    hit = lookup_complete(PRODUCT_NAME, series_key, cache_model, options)
    if hit is None:
        return False

    _publish_to_requester(ctx, message, "Using cached result")
    LOGGER.info(
        "IMPACTSEG: pre-download cache hit %s series=%s",
        hit.root,
        series_key.value,
    )
    try:
        _publish_outputs_sync(
            ctx,
            topic,
            hit.output_files,
            hit.publish_as,
            target_subscriber_name=target_subscriber,
        )
    except Exception as exc:
        _publish_to_requester(
            ctx, message, f"ERROR: publish cached result failed: {exc}"
        )
        LOGGER.exception("IMPACTSEG: pre-download cached publish failed")
        return True
    _publish_result_status(ctx, message, hit.output_files, options)
    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    return True


def _resolve_input_nifti(input_dir: Path) -> Optional[Path]:
    nifti_files = sorted(input_dir.glob("*.nii*"))
    if not nifti_files:
        return None
    return nifti_files[0]


def _publish_result_nifti_sync(
    ctx: ServiceProviderContext,
    topic: str,
    result_path: Path,
    *,
    target_subscriber_name: Optional[str] = None,
) -> None:
    future = asyncio.run_coroutine_threadsafe(
        ctx.publish_nifti_send(
            topic,
            str(result_path),
            target_subscriber_name=target_subscriber_name,
        ),
        ctx.loop,
    )
    http_status = future.result(timeout=300.0)
    LOGGER.info(
        "IMPACTSEG: published nifti-send %s HTTP %s",
        result_path.name,
        http_status,
    )


def _publish_result_dicom_sync(
    ctx: ServiceProviderContext,
    topic: str,
    result_path: Path,
    *,
    target_subscriber_name: Optional[str] = None,
) -> None:
    # SEG results fan out to all Image Display (ID) actors; ignore requester pin.
    del target_subscriber_name
    future = asyncio.run_coroutine_threadsafe(
        ctx.publish_seg_dicom_send(topic, str(result_path)),
        ctx.loop,
    )
    http_status = future.result(timeout=300.0)
    LOGGER.info(
        "IMPACTSEG: published dicom-send %s (target.actor=ID) HTTP %s",
        result_path.name,
        http_status,
    )


def _files_for_publish_as(
    files: Sequence[Path], publish_as: str
) -> List[Path]:
    selected: List[Path] = []
    skipped: List[str] = []
    for path in files:
        name = path.name.lower()
        if publish_as == "dicom-send":
            if name.endswith(".dcm") or name.endswith(".dicom"):
                selected.append(Path(path))
            else:
                skipped.append(path.name)
        elif publish_as == "nifti-send":
            if name.endswith(".nii") or name.endswith(".nii.gz"):
                selected.append(Path(path))
            else:
                skipped.append(path.name)
        else:
            selected.append(Path(path))
    if skipped:
        LOGGER.warning(
            "IMPACTSEG: skipping non-%s cache/publish artifacts: %s",
            publish_as,
            ", ".join(skipped),
        )
    return selected


def _publish_outputs_sync(
    ctx: ServiceProviderContext,
    topic: str,
    files: Sequence[Path],
    publish_as: str,
    *,
    target_subscriber_name: Optional[str] = None,
) -> None:
    to_send = _files_for_publish_as(files, publish_as)
    if not to_send:
        raise RuntimeError(
            f"no files left to publish as {publish_as!r} "
            f"(input={[p.name for p in files]})"
        )
    for path in to_send:
        if publish_as == "dicom-send":
            _publish_result_dicom_sync(
                ctx,
                topic,
                path,
                target_subscriber_name=target_subscriber_name,
            )
        elif publish_as == "nifti-send":
            _publish_result_nifti_sync(
                ctx,
                topic,
                path,
                target_subscriber_name=target_subscriber_name,
            )
        else:
            raise ValueError(f"unsupported publish_as: {publish_as!r}")


def _result_status_line(
    options: Dict[str, Any], output_files: Sequence[Path]
) -> str:
    primary = ""
    for path in output_files:
        name = path.name.lower()
        if name.endswith(".dcm") or name.endswith(".nii") or name.endswith(
            ".nii.gz"
        ):
            primary = path.name
            break
    if not primary and output_files:
        primary = Path(output_files[0]).name
    payload = {
        "seg": primary,
        "model": options.get("impactseg_model") or options.get("model"),
        "ensemble": options.get("ensemble"),
        "cache_model": options.get("model"),
    }
    return "RESULT: " + json.dumps(payload, separators=(",", ":"))


def _publish_result_status(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    output_files: Sequence[Path],
    options: Dict[str, Any],
) -> None:
    try:
        _publish_to_requester(
            ctx, message, _result_status_line(options, output_files)
        )
    except Exception:
        LOGGER.exception("IMPACTSEG: RESULT status line failed")


def _require_job_routing(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    label: str,
) -> Optional[str]:
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip()
    LOGGER.info(
        "IMPACTSEG: received %s id=%s topic=%s",
        label,
        message.get("id", ""),
        topic,
    )
    ctx.write_directory_manifest(input_dir)
    if not topic:
        LOGGER.warning("IMPACTSEG: inbound %s missing hub.topic", label)
        return None
    if not str(message.get("subscriber.name") or "").strip():
        LOGGER.warning(
            "IMPACTSEG: inbound %s missing subscriber.name; "
            "cannot send status-update",
            label,
        )
        return None
    return topic


def _run_inference(
    nifti_path: Path,
    output_dir: Path,
    *,
    job_dir: Optional[Path] = None,
    model: str = DEFAULT_MODEL,
    ensemble: int = DEFAULT_ENSEMBLE,
    on_status: Optional[Any] = None,
) -> Path:
    """Inference hook — replaced by ``impactseg_docker.py`` for Docker runs."""
    del nifti_path, output_dir, job_dir, model, ensemble, on_status
    raise RuntimeError(
        "Host-native IMPACTSeg is not supported. "
        "Use impactseg/impactseg_docker.py after building "
        "websub/impactseg:cu128."
    )


def _handle_job(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    *,
    topic: str,
    nifti_path: Path,
    input_dir: Path,
    inbound_label: str,
    ref_dicom_dir: Optional[Path] = None,
) -> None:
    """Shared inference / cache / publish path for nifti-send and dicom-send."""
    dicom_out = inbound_label == "dicom-send"
    target_subscriber = str(message.get("subscriber.name") or "").strip() or None
    job_dir = input_dir.parent
    output_dir = job_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    options = _inference_options(message)
    model = str(options["impactseg_model"])
    ensemble = int(options["ensemble"])
    cache_model = str(options["model"])
    series_key = resolve_series_key(
        input_dir, message, primary_nifti=nifti_path
    )
    LOGGER.info(
        "IMPACTSEG: cache key kind=%s value=%s model=%s options=%s",
        series_key.kind,
        series_key.value,
        cache_model,
        options,
    )

    hit = lookup_complete(PRODUCT_NAME, series_key, cache_model, options)
    if hit is not None:
        _publish_to_requester(ctx, message, "Using cached result")
        LOGGER.info("IMPACTSEG: cache hit %s", hit.root)
        try:
            _publish_outputs_sync(
                ctx,
                topic,
                hit.output_files,
                hit.publish_as,
                target_subscriber_name=target_subscriber,
            )
        except Exception as exc:
            _publish_to_requester(
                ctx, message, f"ERROR: publish cached result failed: {exc}"
            )
            LOGGER.exception("IMPACTSEG: cached publish failed")
            return
        _publish_result_status(ctx, message, hit.output_files, options)
        _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
        LOGGER.info(
            "IMPACTSEG: job complete (cached) files=%s",
            [p.name for p in hit.output_files],
        )
        return

    def _status(text: str) -> None:
        _publish_to_requester(ctx, message, text[:180])

    try:
        result_path = _run_inference(
            nifti_path,
            output_dir,
            job_dir=job_dir,
            model=model,
            ensemble=ensemble,
            on_status=_status,
        )
    except Exception as exc:
        _publish_to_requester(
            ctx, message, f"ERROR: segmentation failed: {exc}"
        )
        LOGGER.exception("IMPACTSEG: inference failed")
        return

    publish_as = "dicom-send" if dicom_out else "nifti-send"
    output_files: List[Path] = [] if dicom_out else [result_path]

    if dicom_out:
        ref = ref_dicom_dir or input_dir
        structures_tsv = _structures_tsv_for_model(model)
        if not structures_tsv.is_file():
            LOGGER.warning(
                "IMPACTSEG: structures TSV missing at %s; "
                "SEG SegmentLabels will fall back to label_N",
                structures_tsv,
            )
            structures_tsv_arg: Optional[Path] = None
        else:
            structures_tsv_arg = structures_tsv
        try:
            seg_dcm = run_nifti_to_dicom_seg(
                result_path,
                ref,
                job_dir,
                structures_tsv=structures_tsv_arg,
                algorithm_name="IMPACTSeg",
                on_status=_status,
                log_path=job_dir / "docker_tools.log",
            )
            output_files.append(seg_dcm)
        except Exception as exc:
            _publish_to_requester(
                ctx, message, f"ERROR: DICOM SEG conversion failed: {exc}"
            )
            LOGGER.exception("IMPACTSEG: nifti-to-dicom-seg failed")
            return

    meta_path = output_dir / "meta.json"
    try:
        meta_path.write_text(
            json.dumps(
                {
                    "model": model,
                    "ensemble": ensemble,
                    "cache_model": cache_model,
                    "preprocess": PREPROCESS_VERSION,
                    "weights_revision": WEIGHTS_REVISION,
                    "seg": next(
                        (
                            p.name
                            for p in output_files
                            if p.suffix.lower() in (".dcm", ".nii")
                            or p.name.lower().endswith(".nii.gz")
                        ),
                        result_path.name,
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if not dicom_out:
            output_files.append(meta_path)
    except Exception:
        LOGGER.exception("IMPACTSEG: failed to write meta.json")

    try:
        store_complete(
            PRODUCT_NAME,
            series_key,
            cache_model,
            options,
            output_files=output_files,
            publish_as=publish_as,
        )
    except Exception:
        LOGGER.exception("IMPACTSEG: failed to store result cache")

    _publish_to_requester(ctx, message, "Publishing result…")
    try:
        _publish_outputs_sync(
            ctx,
            topic,
            output_files,
            publish_as,
            target_subscriber_name=target_subscriber,
        )
    except Exception as exc:
        _publish_to_requester(
            ctx, message, f"ERROR: publish result failed: {exc}"
        )
        LOGGER.exception("IMPACTSEG: publish failed")
        return

    _publish_result_status(ctx, message, output_files, options)
    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    LOGGER.info(
        "IMPACTSEG: job complete files=%s",
        [p.name for p in output_files],
    )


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

    LOGGER.info("IMPACTSEG: input NIfTI %s", nifti_path)
    _handle_job(
        ctx,
        message,
        topic=topic,
        nifti_path=nifti_path,
        input_dir=input_dir,
        inbound_label="nifti-send",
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
        LOGGER.exception("IMPACTSEG: dicom-to-nifti failed")
        return

    LOGGER.info("IMPACTSEG: converted DICOM → NIfTI %s", nifti_path)
    _handle_job(
        ctx,
        message,
        topic=topic,
        nifti_path=nifti_path,
        input_dir=input_dir,
        inbound_label="dicom-send",
        ref_dicom_dir=input_dir,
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
