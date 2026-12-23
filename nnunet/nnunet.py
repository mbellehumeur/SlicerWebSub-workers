#!/usr/bin/env python3
"""nnU-Net Hub service provider — official Model Hub segmentation.

Host-native inference is not supported. Prefer the Docker worker::

    docker build -t websub/nnunet:cu128 \\
      -f nnunet/docker/Dockerfile nnunet/docker
    docker build -t websub/tools:cpu \\
      -f tools/docker/Dockerfile tools/docker
    # hub weights cache under /var/lib/websub-workers/models/nnunet/
    python nnunet/nnunet_docker.py --local

On inbound dicom-send: DICOM→NIfTI (tools sidecar), run each selected
nnU-Net hub model in ``websub/nnunet:cu128``, NIfTI label→DICOM SEG (tools),
publish one SEG per model.

On inbound nifti-send: run inference and publish the NIfTI labelmap only.

Requires ``event.context.models`` (array of catalog ids) or ``event.context.model``.
Research use only. Upstream: https://github.com/MIC-DKFZ/nnUNet

See ``nnunet/README.md``.
"""

from __future__ import annotations

import asyncio
import gzip
import logging
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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

from docker_runner import (  # noqa: E402
    canonicalize_model_id,
    load_models_catalog,
    model_docker_out,
    validate_model,
)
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

LOGGER = logging.getLogger("NNUNET")

PRODUCT_NAME = "NNUNET"
FINAL_STATUS_LINE = "Job complete"
PREPROCESS_VERSION = "nnunet-hub-v1"
NNUNETV2_VERSION = "2.9.0"
SEG_META = "structures-tsv-v2"


def _event_context(message: Mapping[str, Any]) -> Dict[str, Any]:
    event = message.get("event") or {}
    ctx = event.get("context")
    return ctx if isinstance(ctx, dict) else {}


def _context_str(ctx: Mapping[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        value = ctx.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _parse_models_list(message: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Return ordered unique catalog ids from ``context.models`` / ``model``."""
    models: List[str] = []
    if message:
        ctx = _event_context(message)
        raw_list = ctx.get("models")
        if raw_list is None:
            raw_list = ctx.get("Models")
        if isinstance(raw_list, str) and raw_list.strip():
            raw_list = [part.strip() for part in raw_list.split(",") if part.strip()]
        if isinstance(raw_list, list):
            for entry in raw_list:
                if isinstance(entry, str) and entry.strip():
                    models.append(entry.strip())
                elif isinstance(entry, dict):
                    name = _context_str(entry, "model", "id", "name", "modelId")
                    if name:
                        models.append(name)
        singular = _context_str(ctx, "model", "Model", "modelId", "model_id")
        if singular and singular not in models:
            models.append(singular)
    if not models:
        env = (os.environ.get("NNUNET_MODELS") or os.environ.get("NNUNET_MODEL") or "").strip()
        if env:
            models.extend(
                part.strip() for part in env.replace(";", ",").split(",") if part.strip()
            )
    if not models:
        raise ValueError(
            "missing event.context.models (array) or event.context.model "
            '(e.g. ["msd-spleen"] or "kits2019")'
        )
    ordered: List[str] = []
    seen = set()
    for raw in models:
        model_id = canonicalize_model_id(raw)
        if model_id in seen:
            continue
        seen.add(model_id)
        ordered.append(model_id)
    return ordered


def _inference_options(model: str, *, dicom_out: bool) -> Dict[str, Any]:
    meta = validate_model(model)
    options: Dict[str, Any] = {
        "model": model,
        "preprocess": PREPROCESS_VERSION,
        "nnunetv2": NNUNETV2_VERSION,
        "weights_revision": str(meta.get("revision") or ""),
        "dicom_out": bool(dicom_out),
        "tta": False,
    }
    if dicom_out:
        options["seg_meta"] = SEG_META
    return options


def nifti_ndim(path: Path) -> int:
    """Return NIfTI dim[0] from the 348-byte header."""
    path = Path(path)
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as fh:
        header = fh.read(348)
    if len(header) < 42:
        raise ValueError(f"NIfTI header too short: {path}")
    endian = "<" if struct.unpack_from("<i", header, 0)[0] == 348 else ">"
    return int(struct.unpack_from(endian + "h", header, 40)[0])


def require_3d_nifti(path: Path) -> None:
    ndim = nifti_ndim(path)
    if ndim != 3:
        raise ValueError(
            f"nnU-Net v1 expects one 3D volume, got {ndim}D NIfTI ({path.name})"
        )


def build_status_response(_ctx: ServiceProviderContext) -> Dict[str, Any]:
    return {
        "source": "status",
        "product": PRODUCT_NAME,
        "items": [
            {"key": "availability", "value": "online"},
            {"key": "models", "value": ",".join(sorted(load_models_catalog()))},
        ],
    }


def _context_files(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    files = _event_context(message).get("files")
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
        "NNUNET: status-update %r -> %s (HTTP %s)",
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
            "NNUNET: inbound send has no context.files[]; "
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
    """Skip study download when every requested model has a SeriesUID cache hit."""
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

    try:
        models = _parse_models_list(message)
    except ValueError:
        return False

    hits = []
    for model in models:
        options = _inference_options(model, dicom_out=True)
        hit = lookup_complete(PRODUCT_NAME, series_key, model, options)
        if hit is None:
            return False
        hits.append((model, hit))

    for model, hit in hits:
        _publish_to_requester(ctx, message, f"Using cached result ({model})")
        LOGGER.info(
            "NNUNET: pre-download cache hit %s model=%s",
            hit.root,
            model,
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
            LOGGER.exception(
                "NNUNET: pre-download cached publish failed model=%s", model
            )
            return True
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
        "NNUNET: published nifti-send %s HTTP %s",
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
        "NNUNET: published dicom-send %s (target.actor=ID) HTTP %s",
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
            "NNUNET: skipping non-%s cache/publish artifacts: %s",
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


def _require_job_routing(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    label: str,
) -> Optional[str]:
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip()
    LOGGER.info(
        "NNUNET: received %s id=%s topic=%s",
        label,
        message.get("id", ""),
        topic,
    )
    ctx.write_directory_manifest(input_dir)
    if not topic:
        LOGGER.warning("NNUNET: inbound %s missing hub.topic", label)
        return None
    if not str(message.get("subscriber.name") or "").strip():
        LOGGER.warning(
            "NNUNET: inbound %s missing subscriber.name; "
            "cannot send status-update",
            label,
        )
        return None
    return topic


def _run_nnunet(
    nifti_path: Path,
    output_dir: Path,
    *,
    model: str,
    job_dir: Optional[Path] = None,
    on_status: Optional[Any] = None,
) -> Optional[Path]:
    """Inference hook — replaced by ``nnunet_docker.py`` for Docker runs."""
    del nifti_path, output_dir, model, job_dir, on_status
    raise RuntimeError(
        "Host-native nnU-Net is not supported. "
        "Use nnunet/nnunet_docker.py after building "
        "websub/nnunet:cu128."
    )


def write_structures_tsv(model: str, dest: Path) -> Path:
    meta = validate_model(model)
    rows = meta.get("labels") or []
    lines = ["index\tname"]
    for row in rows:
        index = int(row.get("index") or 0)
        name = str(row.get("name") or "").strip()
        if index <= 0 or not name:
            continue
        lines.append(f"{index}\t{name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def _structures_tsv_for_model(job_dir: Path, model: str) -> Optional[Path]:
    docker_tsv = model_docker_out(job_dir, model) / "structures.tsv"
    if docker_tsv.is_file():
        return docker_tsv
    copied = job_dir / "output" / f"{model}_structures.tsv"
    if copied.is_file():
        return copied
    generated = job_dir / "output" / f"{model}_structures.tsv"
    try:
        return write_structures_tsv(model, generated)
    except Exception:
        LOGGER.exception("NNUNET: failed to generate structures.tsv for %s", model)
        return None


def _convert_seg(
    result_path: Path,
    ref_dicom_dir: Path,
    job_dir: Path,
    output_dir: Path,
    model: str,
    on_status: Callable[[str], None],
) -> Path:
    structures_tsv = _structures_tsv_for_model(job_dir, model)
    if structures_tsv is None:
        LOGGER.warning(
            "NNUNET: structures.tsv missing for %s; "
            "SEG SegmentLabels will fall back to label_N",
            model,
        )
    produced = run_nifti_to_dicom_seg(
        result_path,
        ref_dicom_dir,
        job_dir,
        structures_tsv=structures_tsv,
        algorithm_name="nnU-Net",
        on_status=on_status,
        log_path=job_dir / "docker_tools.log",
    )
    dest = output_dir / f"{model}.seg.dcm"
    if produced.resolve() != dest.resolve():
        shutil.copy2(produced, dest)
    return dest.resolve()


def _handle_one_model(
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    *,
    topic: str,
    model: str,
    nifti_path: Path,
    input_dir: Path,
    series_key: Any,
    dicom_out: bool,
    ref_dicom_dir: Optional[Path],
) -> None:
    target_subscriber = str(message.get("subscriber.name") or "").strip() or None
    job_dir = input_dir.parent
    output_dir = job_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    options = _inference_options(model, dicom_out=dicom_out)
    LOGGER.info(
        "NNUNET: cache key kind=%s value=%s model=%s options=%s",
        series_key.kind,
        series_key.value,
        model,
        options,
    )

    hit = lookup_complete(PRODUCT_NAME, series_key, model, options)
    if hit is not None:
        _publish_to_requester(ctx, message, f"Using cached result ({model})")
        LOGGER.info("NNUNET: cache hit %s model=%s", hit.root, model)
        _publish_outputs_sync(
            ctx,
            topic,
            hit.output_files,
            hit.publish_as,
            target_subscriber_name=target_subscriber,
        )
        return

    def _status(text: str) -> None:
        _publish_to_requester(ctx, message, text[:180])

    result_path = _run_nnunet(
        nifti_path,
        output_dir,
        model=model,
        job_dir=job_dir,
        on_status=_status,
    )
    if result_path is None or not Path(result_path).is_file():
        _publish_to_requester(
            ctx, message, f"Job completed with no output ({model})"
        )
        LOGGER.warning("NNUNET: no labelmap for model=%s", model)
        return

    publish_as = "dicom-send" if dicom_out else "nifti-send"
    output_files: List[Path] = [] if dicom_out else [Path(result_path)]

    if dicom_out:
        ref = ref_dicom_dir or input_dir
        try:
            seg_dcm = _convert_seg(
                Path(result_path),
                ref,
                job_dir,
                output_dir,
                model,
                _status,
            )
            output_files.append(seg_dcm)
        except Exception as exc:
            _publish_to_requester(
                ctx, message, f"ERROR: DICOM SEG conversion failed: {exc}"
            )
            LOGGER.exception("NNUNET: nifti-to-dicom-seg failed model=%s", model)
            raise

    if not output_files:
        _publish_to_requester(
            ctx, message, f"Job completed with no output ({model})"
        )
        return

    try:
        store_complete(
            PRODUCT_NAME,
            series_key,
            model,
            options,
            output_files=output_files,
            publish_as=publish_as,
        )
    except Exception:
        LOGGER.exception("NNUNET: failed to store result cache model=%s", model)

    _publish_to_requester(ctx, message, f"Publishing result ({model})…")
    _publish_outputs_sync(
        ctx,
        topic,
        output_files,
        publish_as,
        target_subscriber_name=target_subscriber,
    )
    LOGGER.info(
        "NNUNET: model complete model=%s files=%s",
        model,
        [p.name for p in output_files],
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
    """Shared multi-model inference / cache / publish path."""
    dicom_out = inbound_label == "dicom-send"
    try:
        models = _parse_models_list(message)
    except ValueError as exc:
        _publish_to_requester(ctx, message, f"ERROR: {exc}")
        LOGGER.warning("NNUNET: bad job options: %s", exc)
        return

    series_key = resolve_series_key(
        input_dir, message, primary_nifti=nifti_path
    )
    LOGGER.info(
        "NNUNET: models=%s series=%s/%s inbound=%s",
        models,
        series_key.kind,
        series_key.value,
        inbound_label,
    )

    for model in models:
        try:
            _handle_one_model(
                ctx,
                message,
                topic=topic,
                model=model,
                nifti_path=nifti_path,
                input_dir=input_dir,
                series_key=series_key,
                dicom_out=dicom_out,
                ref_dicom_dir=ref_dicom_dir,
            )
        except Exception as exc:
            _publish_to_requester(
                ctx, message, f"ERROR: {model}: {exc}"
            )
            LOGGER.exception("NNUNET: model failed model=%s", model)
            return

    _publish_to_requester(ctx, message, FINAL_STATUS_LINE)
    LOGGER.info("NNUNET: job complete models=%s", models)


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

    LOGGER.info("NNUNET: input NIfTI %s", nifti_path)
    try:
        require_3d_nifti(nifti_path)
    except ValueError as exc:
        _publish_to_requester(ctx, message, f"ERROR: {exc}")
        return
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
        LOGGER.exception("NNUNET: dicom-to-nifti failed")
        return

    LOGGER.info("NNUNET: converted DICOM → NIfTI %s", nifti_path)
    try:
        require_3d_nifti(nifti_path)
    except ValueError as exc:
        _publish_to_requester(ctx, message, f"ERROR: {exc}")
        return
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
