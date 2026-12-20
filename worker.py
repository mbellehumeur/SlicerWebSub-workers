#!/usr/bin/env python3
"""Reusable standalone Hub worker framework (no 3D Slicer UI).

Connects to SLICER-HUB-CLOUD by default (``--local`` uses ``http://127.0.0.1:2018``).
Dispatches dicom-send / nifti-send / status-request, downloads inbound files
(HTTP URL first, hub payloadIds fallback), and exposes publish helpers on
``ServiceProviderContext``.

Product scripts (e.g. ``eucaim/eucaim_docker.py``) supply handlers and call ``run_sync()``.

Dependencies (stdlib + aiohttp): ``pip install aiohttp`` or use
``hub/requirements.txt``. Install ``pip install -e python_client`` first.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import socket
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from hub_presets import HUBS

LOGGER = logging.getLogger("HubServiceProvider")

_DICOM_SEND_EVENT = "dicom-send"
_NIFTI_SEND_EVENT = "nifti-send"

# Multi-instance / multi-server identity (see docs/multi-instance.md).
_ENV_SUBSCRIBER_NAME = "WEBSUB_SUBSCRIBER_NAME"
_ENV_INSTANCE_ID = "WEBSUB_INSTANCE_ID"
_ENV_INSTANCE_PRIORITY = "WEBSUB_INSTANCE_PRIORITY"
_ENV_INSTANCE_ROLE = "WEBSUB_INSTANCE_ROLE"
_ENV_INSTANCE_LABEL = "WEBSUB_INSTANCE_LABEL"
_ENV_INSTANCE_LOCATION = "WEBSUB_INSTANCE_LOCATION"
_ENV_REQUIRE_INSTANCE_TARGET = "WEBSUB_REQUIRE_INSTANCE_TARGET"
_DEFAULT_INSTANCE_PRIORITY = 100


def format_connect_failure(exc: BaseException) -> str:
    """Short, user-facing reason for a failed hub connect (no aiohttp stack dump)."""
    if isinstance(exc, RuntimeError):
        return str(exc).strip() or exc.__class__.__name__

    text = str(exc).strip()
    lowered = text.lower()
    root: BaseException = exc
    cause = exc.__cause__ or exc.__context__
    while cause is not None and cause is not root:
        root = cause
        cause = getattr(cause, "__cause__", None) or getattr(cause, "__context__", None)

    root_name = root.__class__.__name__
    root_text = str(root).strip()
    root_lower = root_text.lower()

    if "refused" in lowered or "refused" in root_lower:
        return "connection refused (hub not reachable)"
    if (
        "timed out" in lowered
        or "timeout" in lowered
        or "timed out" in root_lower
        or root_name.endswith("TimeoutError")
    ):
        return "connection timed out"
    if (
        "name or service not known" in lowered
        or "getaddrinfo failed" in lowered
        or "nodename nor servname" in lowered
    ):
        return "DNS lookup failed"
    if "ssl" in lowered and ("certificate" in lowered or "handshake" in lowered):
        return f"TLS/SSL error: {root_text or text}"
    if "Cannot connect to host" in text:
        return text
    if root_text and root_text != text:
        return f"{root_name}: {root_text}"
    if text:
        return f"{exc.__class__.__name__}: {text}"
    return exc.__class__.__name__


def _ensure_hub_imports() -> None:
    """Add workers root, runtime, and in-repo Hub python_client (no Slicer)."""
    workers_root = Path(__file__).resolve().parent
    candidates = [
        workers_root,
        workers_root / "runtime",
        workers_root / "python_client" / "src",
    ]
    env = __import__("os").environ.get("HUB_PYTHON_CLIENT_ROOT", "").strip()
    if env:
        candidates.append(Path(env) / "src")
        candidates.append(Path(env))
    for extra in candidates:
        extra_str = str(extra)
        if extra.is_dir() and extra_str not in sys.path:
            sys.path.insert(0, extra_str)


_ensure_hub_imports()

from hub_client import (  # noqa: E402
    HubClientOptions,
    HubConfig,
    SessionConfig,
    SlicerHubClient,
    data_type_from_event_name,
    ensure_hub_subscribe_events,
    hub_event_name,
    is_own_message,
    is_request_event,
    message_subscriber_actor,
    normalize_data_type,
    request_context,
)
from provider_runtime import (  # noqa: E402
    TARGET_ACTOR_IMAGE_DISPLAY,
    build_dicom_send_publish_message,
    build_nifti_send_publish_message,
    build_status_update_publish_message,
    extract_all_dicom_send_files_to_dir,
    extract_all_nifti_send_files_to_dir,
    register_connection,
    unregister_connection,
)
import job_stats  # noqa: E402


@dataclass
class ServiceProviderConfig:
    product_name: str
    topic: str = "*"
    actors: List[str] = field(default_factory=lambda: ["EC"])
    events: List[str] = field(
        default_factory=lambda: ["dicom-send", "nifti-send", "status-request"]
    )
    user_name: str = "3dslicer-server"
    product_version: str = "1.0"
    auto_reconnect: bool = True
    use_local_hub: bool = False
    # Multi-instance: stable hub subscriber name (empty → client generates random).
    subscriber_name: str = ""
    instance_id: str = ""
    instance_priority: int = _DEFAULT_INSTANCE_PRIORITY
    instance_role: str = ""
    instance_label: str = ""
    instance_location: str = ""
    # When True, ignore dicom/nifti-send without target.subscriber.name matching self.
    require_instance_target: bool = False


def resolve_hub_preset(use_local_hub: bool = False) -> Dict[str, Any]:
    """Return hub OAuth/endpoints for cloud (default) or local Slicer hub."""
    name = "SLICER-HUB" if use_local_hub else "SLICER-HUB-CLOUD"
    hub = dict(HUBS[name])
    hub["name"] = name
    return hub


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _sanitize_subscriber_token(value: str) -> str:
    text = "".join(
        c if c.isalnum() else "-" for c in (value or "").strip()
    ).strip("-")
    while "--" in text:
        text = text.replace("--", "-")
    return text


def resolve_subscriber_name(product_name: str) -> Tuple[str, str]:
    """Return ``(subscriber_name, instance_id)`` from env (either may be empty).

    Precedence: ``WEBSUB_SUBSCRIBER_NAME``, else ``{PRODUCT}-{WEBSUB_INSTANCE_ID}``,
    else empty (``SlicerHubClient`` generates a random ``PRODUCT-XXXXXX``).
    """
    full = os.environ.get(_ENV_SUBSCRIBER_NAME, "").strip()
    instance_id = _sanitize_subscriber_token(
        os.environ.get(_ENV_INSTANCE_ID, "").strip()
    )
    if full:
        return full, instance_id
    if instance_id:
        product = _sanitize_subscriber_token(product_name) or "HUB"
        return f"{product}-{instance_id}", instance_id
    return "", instance_id


def resolve_instance_priority() -> int:
    raw = os.environ.get(_ENV_INSTANCE_PRIORITY, "").strip()
    if not raw:
        return _DEFAULT_INSTANCE_PRIORITY
    try:
        value = int(raw)
    except ValueError:
        LOGGER.warning(
            "invalid %s=%r; using default %s",
            _ENV_INSTANCE_PRIORITY,
            raw,
            _DEFAULT_INSTANCE_PRIORITY,
        )
        return _DEFAULT_INSTANCE_PRIORITY
    if value < 0:
        LOGGER.warning(
            "%s=%s is negative; clamping to 0", _ENV_INSTANCE_PRIORITY, value
        )
        return 0
    return value


def apply_instance_env(config: ServiceProviderConfig) -> ServiceProviderConfig:
    """Fill multi-instance fields from environment (does not change product_name)."""
    subscriber_name, instance_id = resolve_subscriber_name(config.product_name)
    label = os.environ.get(_ENV_INSTANCE_LABEL, "").strip()
    location = os.environ.get(_ENV_INSTANCE_LOCATION, "").strip()
    role = os.environ.get(_ENV_INSTANCE_ROLE, "").strip()
    if not label:
        label = instance_id or socket.gethostname() or ""
    return replace(
        config,
        subscriber_name=subscriber_name or config.subscriber_name,
        instance_id=instance_id or config.instance_id,
        instance_priority=resolve_instance_priority(),
        instance_role=role or config.instance_role,
        instance_label=label or config.instance_label,
        instance_location=location or config.instance_location,
        require_instance_target=(
            config.require_instance_target or _env_truthy(_ENV_REQUIRE_INSTANCE_TARGET)
        ),
    )


def parse_service_provider_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Shared CLI flags for standalone product entry scripts."""
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Connect to the local Slicer hub at http://127.0.0.1:2018 (default: cloud hub).",
    )
    return parser.parse_args(argv)


@dataclass
class ServiceProviderHandlers:
    on_dicom_send: Optional[
        Callable[["ServiceProviderContext", Dict[str, Any], Path, int, int], None]
    ] = None
    on_nifti_send: Optional[
        Callable[["ServiceProviderContext", Dict[str, Any], Path, int, int], None]
    ] = None
    on_send_download_start: Optional[
        Callable[["ServiceProviderContext", Dict[str, Any], str], None]
    ] = None
    # Return True to skip download + on_*_send (e.g. SeriesInstanceUID cache hit).
    on_try_cache_before_download: Optional[
        Callable[["ServiceProviderContext", Dict[str, Any], str], bool]
    ] = None
    build_status_response: Optional[
        Callable[["ServiceProviderContext"], Dict[str, Any]]
    ] = None


class _StandaloneHubConnection:
    """Minimal hub connection object for ``provider_runtime.register_connection``."""

    def __init__(self, client: SlicerHubClient, loop: asyncio.AbstractEventLoop) -> None:
        self._client = client
        self._loop = loop

    def schedule_publish(self, hub_message: Dict[str, Any]) -> None:
        if not self._client or not self._loop:
            LOGGER.warning("schedule_publish: hub not connected")
            return
        future = asyncio.run_coroutine_threadsafe(
            self._client.publish(hub_message), self._loop
        )

        def _log_result(done: "asyncio.Future[Any]") -> None:
            try:
                status = done.result()
                LOGGER.info("Hub publish finished HTTP %s", status)
            except Exception as exc:
                LOGGER.exception("Hub publish failed: %s", exc)

        future.add_done_callback(_log_result)


class ServiceProviderContext:
    def __init__(
        self,
        client: SlicerHubClient,
        config: ServiceProviderConfig,
        loop: asyncio.AbstractEventLoop,
        hub_connection: _StandaloneHubConnection,
    ) -> None:
        self.client = client
        self.config = config
        self.loop = loop
        self._hub_connection = hub_connection

    async def publish_status_update(
        self,
        topic: str,
        target_subscriber_name: str,
        message: str,
        level: str = "info",
    ) -> Optional[int]:
        hub_message = build_status_update_publish_message(
            topic, target_subscriber_name, message, level
        )
        return await self.client.publish(hub_message)

    def publish_status_update_sync(
        self,
        topic: str,
        target_subscriber_name: str,
        message: str,
        level: str = "info",
        timeout: float = 60.0,
    ) -> Optional[int]:
        future = asyncio.run_coroutine_threadsafe(
            self.publish_status_update(
                topic, target_subscriber_name, message, level
            ),
            self.loop,
        )
        return future.result(timeout=timeout)

    async def publish_dicom_send(
        self,
        topic: str,
        file_path: str,
        *,
        target_subscriber_name: Optional[str] = None,
        target_actor: Optional[str] = None,
    ) -> Optional[int]:
        hub_message = build_dicom_send_publish_message(
            topic,
            file_path,
            target_subscriber_name=target_subscriber_name,
            target_actor=target_actor,
        )
        job_stats.add_bytes_out_for_product(
            self.config.product_name,
            job_stats.bytes_out_from_publish_message(hub_message),
        )
        return await self.client.publish(hub_message)

    async def publish_seg_dicom_send(
        self,
        topic: str,
        file_path: str,
    ) -> Optional[int]:
        """Publish SEG ``dicom-send`` to all Image Display (``ID``) actors."""
        return await self.publish_dicom_send(
            topic,
            file_path,
            target_actor=TARGET_ACTOR_IMAGE_DISPLAY,
        )

    async def publish_nifti_send(
        self,
        topic: str,
        file_path: str,
        *,
        target_subscriber_name: Optional[str] = None,
    ) -> Optional[int]:
        hub_message = build_nifti_send_publish_message(
            topic,
            file_path,
            target_subscriber_name=target_subscriber_name,
        )
        job_stats.add_bytes_out_for_product(
            self.config.product_name,
            job_stats.bytes_out_from_publish_message(hub_message),
        )
        return await self.client.publish(hub_message)

    def write_directory_manifest(
        self, input_dir: Path, manifest_path: Optional[Path] = None
    ) -> Path:
        input_path = Path(input_dir)
        if manifest_path is None:
            manifest_path = input_path.parent / "downloaded-files.txt"

        lines: List[str] = []
        if input_path.is_dir():
            for path in sorted(input_path.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(input_path)
                    size = path.stat().st_size
                    line = f"{rel}\t{size}"
                    lines.append(line)
                    LOGGER.info(
                        "%s: file %s (%d bytes)",
                        self.config.product_name,
                        rel,
                        size,
                    )
        else:
            LOGGER.warning(
                "%s: input directory missing: %s",
                self.config.product_name,
                input_path,
            )

        manifest_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        LOGGER.info(
            "%s: wrote directory manifest (%d files) to %s",
            self.config.product_name,
            len(lines),
            manifest_path,
        )
        return manifest_path


def _allocate_job_input_dir(product_name: str, topic: str) -> Path:
    from result_cache import job_scratch_dir

    job_dir = job_scratch_dir(product_name, topic)
    job_input = job_dir / "input"
    job_input.mkdir(parents=True, exist_ok=True)
    return job_input


def _download_send_files(
    message: Dict[str, Any],
    hub_event: str,
    product_name: str,
) -> Tuple[Path, int, int]:
    event = message.get("event") or {}
    topic = (event.get("hub.topic") or "").strip() or "topic"
    job_input = _allocate_job_input_dir(product_name, topic)

    if hub_event == _DICOM_SEND_EVENT:
        file_count, total_bytes = extract_all_dicom_send_files_to_dir(
            message, job_input, product_name
        )
    elif hub_event == _NIFTI_SEND_EVENT:
        file_count, total_bytes = extract_all_nifti_send_files_to_dir(
            message, job_input, product_name
        )
    else:
        raise ValueError(f"unsupported hub event for download: {hub_event}")

    return job_input, file_count, total_bytes


def _status_items_as_list(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = payload.get("items")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _status_item_map(items: List[Dict[str, Any]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        key = str(item.get("key") or "").strip()
        if not key:
            continue
        out[key] = str(item.get("value") if item.get("value") is not None else "")
    return out


def instance_status_items(
    ctx: ServiceProviderContext, *, availability: str = "online"
) -> List[Dict[str, str]]:
    """Identity / priority fields for status-response ``items``."""
    config = ctx.config
    subscriber = (ctx.client.subscriber_name or config.subscriber_name or "").strip()
    items: List[Dict[str, str]] = [
        {"key": "availability", "value": availability},
        {"key": "subscriber_name", "value": subscriber},
        {"key": "priority", "value": str(int(config.instance_priority))},
    ]
    if config.instance_label:
        items.append({"key": "display_name", "value": config.instance_label})
    if config.instance_location:
        items.append({"key": "location", "value": config.instance_location})
    if config.instance_role:
        items.append({"key": "role", "value": config.instance_role})
    if config.instance_id:
        items.append({"key": "instance_id", "value": config.instance_id})
    return items


def enrich_status_with_instance(
    ctx: ServiceProviderContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Merge multi-instance identity into a product status payload.

    Product-provided keys win for ``availability`` / ``job`` / custom fields;
    identity keys (``subscriber_name``, ``priority``, …) are always refreshed
    from this worker's config.
    """
    out = dict(payload) if isinstance(payload, dict) else {}
    if not out.get("source"):
        out["source"] = "status"
    if not out.get("product"):
        out["product"] = ctx.config.product_name

    existing = _status_items_as_list(out)
    by_key = _status_item_map(existing)
    availability = by_key.get("availability") or "online"
    identity = {
        item["key"]: item["value"]
        for item in instance_status_items(ctx, availability=availability)
    }
    # Keep product extras; overlay authoritative identity fields.
    merged_keys = {**by_key, **identity}
    # Preserve relative order: identity first, then remaining product keys.
    ordered: List[Dict[str, str]] = []
    seen: set[str] = set()
    for key in (
        "availability",
        "subscriber_name",
        "display_name",
        "location",
        "priority",
        "role",
        "instance_id",
    ):
        if key in merged_keys:
            ordered.append({"key": key, "value": merged_keys[key]})
            seen.add(key)
    for item in existing:
        key = str(item.get("key") or "").strip()
        if not key or key in seen:
            continue
        ordered.append(
            {
                "key": key,
                "value": str(item.get("value") if item.get("value") is not None else ""),
            }
        )
        seen.add(key)
    out["items"] = ordered
    return out


def _default_status_response(config: ServiceProviderConfig) -> Dict[str, Any]:
    return {
        "source": "status",
        "product": config.product_name,
        "items": [{"key": "availability", "value": "online"}],
    }


def _build_client(config: ServiceProviderConfig) -> SlicerHubClient:
    from hub_presets import resolve_sp_oauth_credentials

    hub_def = resolve_hub_preset(config.use_local_hub)
    client_id, client_secret = resolve_sp_oauth_credentials(hub_def)
    hub = HubConfig(
        hub_endpoint=hub_def["hub_endpoint"],
        authorization_endpoint=hub_def["authorization_endpoint"],
        token_endpoint=hub_def["token_endpoint"],
        client_id=client_id,
        client_secret=client_secret,
    )
    session = SessionConfig(
        topic=config.topic,
        subscriber_name=(config.subscriber_name or "").strip(),
        product_name=config.product_name,
        product_version=config.product_version,
        actors=list(config.actors),
        events=ensure_hub_subscribe_events(list(config.events)),
        lease=int(hub_def["lease"]),
        user_name=config.user_name,
        default_target_actor="",
    )
    options = HubClientOptions(
        auto_reconnect=config.auto_reconnect,
        use_client_credentials=True,
    )
    return SlicerHubClient(hub, session, options)


def _message_targets_this_subscriber(
    message: Dict[str, Any], subscriber_name: str
) -> bool:
    """True when message has no subscriber target, or targets ``subscriber_name``."""
    target = str(message.get("target.subscriber.name") or "").strip()
    if not target or target == "*":
        return True
    own = (subscriber_name or "").strip()
    if not own:
        return True
    return target.casefold() == own.casefold()


async def _connect(client: SlicerHubClient, config: ServiceProviderConfig) -> None:
    hub_def = resolve_hub_preset(config.use_local_hub)
    hub_name = hub_def["name"]
    await client.connect()
    LOGGER.info(
        "%s: authenticated user_name=%s",
        config.product_name,
        client.user_name,
    )
    LOGGER.info(
        "%s: subscribed hub=%s topic=%s subscriber=%s events=%s endpoint=%s",
        config.product_name,
        hub_name,
        client.topic,
        client.subscriber_name,
        ",".join(ensure_hub_subscribe_events(list(config.events))),
        client.hub_endpoint or hub_def["hub_endpoint"],
    )


def _invoke_handler(
    handler: Optional[Callable[..., None]],
    ctx: ServiceProviderContext,
    message: Dict[str, Any],
    input_dir: Path,
    file_count: int,
    total_bytes: int,
) -> None:
    if handler is None:
        return
    handler(ctx, message, input_dir, file_count, total_bytes)


async def _resubscribe_after_job(
    ctx: ServiceProviderContext, subscriber_name: str
) -> None:
    """Resubscribe with the same name after a job; retry until HTTP 202."""
    if subscriber_name and ctx.client.subscriber_name != subscriber_name:
        ctx.client.set_subscriber_name(subscriber_name)
    backoff_s = 1.0
    while True:
        status = await ctx.client.subscribe()
        if status == 202:
            LOGGER.info(
                "%s: resubscribed after job (subscriber=%s)",
                ctx.config.product_name,
                ctx.client.subscriber_name,
            )
            return
        LOGGER.warning(
            "%s: resubscribe after job failed status=%s subscriber=%s; "
            "retrying in %.1fs",
            ctx.config.product_name,
            status,
            ctx.client.subscriber_name,
            backoff_s,
        )
        await asyncio.sleep(backoff_s)
        backoff_s = min(backoff_s * 2.0, 30.0)


async def _handle_send_event(
    ctx: ServiceProviderContext,
    handlers: ServiceProviderHandlers,
    message: Dict[str, Any],
    hub_event: str,
) -> None:
    event = message.get("event") or {}
    LOGGER.info(
        "%s: received %s id=%s topic=%s",
        ctx.config.product_name,
        hub_event,
        message.get("id", ""),
        event.get("hub.topic", ""),
    )

    def _work() -> None:
        t0 = time.monotonic()
        job_id = job_stats.begin_job(
            ctx.config.product_name,
            hub_event=hub_event,
            bytes_in=0,
        )
        success = False
        try:
            if handlers.on_try_cache_before_download is not None:
                try:
                    cache_hit = bool(
                        handlers.on_try_cache_before_download(
                            ctx, message, hub_event
                        )
                    )
                except Exception:
                    LOGGER.exception(
                        "%s: on_try_cache_before_download failed for %s id=%s",
                        ctx.config.product_name,
                        hub_event,
                        message.get("id", ""),
                    )
                    cache_hit = False
                if cache_hit:
                    LOGGER.info(
                        "%s: cache hit before download for %s id=%s",
                        ctx.config.product_name,
                        hub_event,
                        message.get("id", ""),
                    )
                    success = True
                    return

            if handlers.on_send_download_start is not None:
                handlers.on_send_download_start(ctx, message, hub_event)
            input_dir, file_count, total_bytes = _download_send_files(
                message, hub_event, ctx.config.product_name
            )
            job_stats.set_bytes_in(job_id, total_bytes)
            LOGGER.info(
                "%s: downloaded %s files=%d bytes=%d dir=%s",
                ctx.config.product_name,
                hub_event,
                file_count,
                total_bytes,
                input_dir,
            )
            if hub_event == _DICOM_SEND_EVENT:
                _invoke_handler(
                    handlers.on_dicom_send,
                    ctx,
                    message,
                    input_dir,
                    file_count,
                    total_bytes,
                )
            elif hub_event == _NIFTI_SEND_EVENT:
                _invoke_handler(
                    handlers.on_nifti_send,
                    ctx,
                    message,
                    input_dir,
                    file_count,
                    total_bytes,
                )
            success = True
        except Exception:
            LOGGER.exception(
                "%s: handler failed for %s id=%s",
                ctx.config.product_name,
                hub_event,
                message.get("id", ""),
            )
        finally:
            job_stats.end_job(
                job_id,
                wall_seconds=time.monotonic() - t0,
                success=success,
            )

    # Pause hub delivery for this subscriber while the job runs so new
    # send events do not queue up mid-processing; then resume with the
    # same subscriber.name.
    subscriber = ctx.client.subscriber_name
    LOGGER.info(
        "%s: unsubscribing for job (subscriber=%s id=%s)",
        ctx.config.product_name,
        subscriber,
        message.get("id", ""),
    )
    await ctx.client.unsubscribe()
    try:
        await asyncio.to_thread(_work)
    finally:
        await _resubscribe_after_job(ctx, subscriber)


async def _handle_status_request(
    ctx: ServiceProviderContext,
    handlers: ServiceProviderHandlers,
    message: Dict[str, Any],
) -> None:
    event_name = hub_event_name(message)
    if not is_request_event(event_name):
        return

    req_ctx = request_context(message)
    data_type = req_ctx.get("dataType") or data_type_from_event_name(event_name)
    if normalize_data_type(data_type) != "status":
        return

    correlation_id = req_ctx.get("id")
    if not isinstance(correlation_id, str) or not correlation_id.strip():
        return

    if handlers.build_status_response is not None:
        payload = handlers.build_status_response(ctx)
    else:
        payload = _default_status_response(ctx.config)
    payload = enrich_status_with_instance(ctx, payload)

    event = message.get("event") or {}
    ctx.client.send_hub_request_response(
        correlation_id.strip(),
        "status",
        payload,
        event.get("hub.topic"),
    )
    LOGGER.info(
        "%s: received status-request id=%s -> sent status-response "
        "subscriber=%s priority=%s",
        ctx.config.product_name,
        correlation_id.strip(),
        ctx.client.subscriber_name,
        ctx.config.instance_priority,
    )


async def run(config: ServiceProviderConfig, handlers: ServiceProviderHandlers) -> int:
    """Run until cancelled. Returns ``0`` on clean stop, ``1`` if hub connect failed."""
    config = apply_instance_env(config)
    client = _build_client(config)
    hub_def = resolve_hub_preset(config.use_local_hub)

    def on_state(state: str, _detail: Optional[Dict[str, Any]] = None) -> None:
        LOGGER.info("%s: connection state: %s", config.product_name, state)

    client.on_connection_state_change(on_state)

    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(
                sig,
                lambda t=main_task: t.cancel() if t is not None and not t.done() else None,
            )
        except (NotImplementedError, RuntimeError):
            # Windows / restricted event loops: rely on KeyboardInterrupt.
            pass

    hub_connection = _StandaloneHubConnection(client, loop)
    register_connection(config.product_name, hub_connection)
    ctx = ServiceProviderContext(client, config, loop, hub_connection)
    connected = False
    exit_code = 0

    try:
        await _connect(client, config)
        connected = True
        LOGGER.info(
            "%s: instance id=%s label=%s role=%s priority=%s "
            "require_instance_target=%s",
            config.product_name,
            config.instance_id or "-",
            config.instance_label or "-",
            config.instance_role or "-",
            config.instance_priority,
            config.require_instance_target,
        )
        while True:
            message = await client.message_queue.get()
            if is_own_message(message, client.subscriber_name):
                continue
            hub_event = hub_event_name(message)

            if hub_event in (_DICOM_SEND_EVENT, _NIFTI_SEND_EVENT):
                # Workers publish as actor EC; ignore peer workers' result
                # publishes so they are not treated as new inbound jobs.
                sender_actor = message_subscriber_actor(message)
                if sender_actor.upper() == "EC":
                    LOGGER.info(
                        "%s: ignoring %s from worker actor=%s id=%s "
                        "subscriber=%s",
                        config.product_name,
                        hub_event,
                        sender_actor,
                        message.get("id", ""),
                        message.get("subscriber.name", ""),
                    )
                    continue
                target = str(message.get("target.subscriber.name") or "").strip()
                if not _message_targets_this_subscriber(
                    message, client.subscriber_name
                ):
                    LOGGER.info(
                        "%s: ignoring %s id=%s target.subscriber.name=%s "
                        "(not this instance %s)",
                        config.product_name,
                        hub_event,
                        message.get("id", ""),
                        target,
                        client.subscriber_name,
                    )
                    continue
                if config.require_instance_target and (
                    not target or target == "*"
                ):
                    LOGGER.warning(
                        "%s: ignoring %s id=%s (WEBSUB_REQUIRE_INSTANCE_TARGET "
                        "requires target.subscriber.name)",
                        config.product_name,
                        hub_event,
                        message.get("id", ""),
                    )
                    continue
                await _handle_send_event(ctx, handlers, message, hub_event)
                continue

            if is_request_event(hub_event):
                await _handle_status_request(ctx, handlers, message)
                continue

            LOGGER.info(
                "%s: received event=%s id=%s (ignored)",
                config.product_name,
                hub_event,
                message.get("id", ""),
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if connected:
            raise
        exit_code = 1
        reason = format_connect_failure(exc)
        LOGGER.error(
            "%s: could not connect to hub %s at %s: %s",
            config.product_name,
            hub_def["name"],
            hub_def["hub_endpoint"],
            reason,
        )
        if config.use_local_hub:
            LOGGER.error(
                "%s: is the local Slicer hub running? "
                "Start it with: python hub/hub.py --port 2018",
                config.product_name,
            )
        else:
            LOGGER.error(
                "%s: check network access to the cloud hub, or pass --local "
                "for http://127.0.0.1:2018",
                config.product_name,
            )
    finally:
        unregister_connection(config.product_name)
        if connected:
            LOGGER.info(
                "%s: shutting down (unsubscribe)", config.product_name
            )
            await client.close()
        else:
            # Avoid noisy Hub close/unsubscribe stacks when auth never succeeded.
            http = getattr(client, "_http", None)
            if http is not None and getattr(client, "_owns_http", False):
                await http.close()
                client._http = None
    return exit_code


def run_sync(
    config: ServiceProviderConfig,
    handlers: ServiceProviderHandlers,
    argv: Optional[List[str]] = None,
) -> None:
    """Blocking entry for product scripts (parses ``--local`` from ``argv`` / ``sys.argv``)."""
    args = parse_service_provider_args(argv)
    config = ServiceProviderConfig(
        product_name=config.product_name,
        topic=config.topic,
        actors=list(config.actors),
        events=list(config.events),
        user_name=config.user_name,
        product_version=config.product_version,
        auto_reconnect=config.auto_reconnect,
        use_local_hub=args.local,
        subscriber_name=config.subscriber_name,
        instance_id=config.instance_id,
        instance_priority=config.instance_priority,
        instance_role=config.instance_role,
        instance_label=config.instance_label,
        instance_location=config.instance_location,
        require_instance_target=config.require_instance_target,
    )
    config = apply_instance_env(config)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    hub_def = resolve_hub_preset(config.use_local_hub)
    LOGGER.info(
        "%s: starting (hub=%s, endpoint=%s, subscriber=%s, priority=%s)",
        config.product_name,
        hub_def["name"],
        hub_def["hub_endpoint"],
        config.subscriber_name or "(random)",
        config.instance_priority,
    )
    try:
        exit_code = asyncio.run(run(config, handlers))
    except (KeyboardInterrupt, asyncio.CancelledError):
        # SIGTERM/SIGINT cancel run(); finally already unsubscribed.
        LOGGER.info("%s: stopped", config.product_name)
        return
    if exit_code:
        raise SystemExit(exit_code)
