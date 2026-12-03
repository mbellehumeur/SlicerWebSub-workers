"""Slicer hub client library (async, aiohttp).

OAuth, subscribe, WebSocket bind, publish, and typed request/response.
Hub URLs are supplied by the caller.

Per-dataType hub.event names: ``<dataType.lower()>-request`` /
``<dataType.lower()>-response``. Keep helpers and fixed-event constants in
sync with ``@slicer-hub/client`` ``eventNames.js`` (SlicerWebSub-js).
"""

from __future__ import annotations

import asyncio
import copy
import http.client
import threading
import json
import logging
import os
import platform
import random
import socket
import string
import sys
import time
import traceback
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlparse, urlunparse

REQUEST_SUFFIX = "-request"
RESPONSE_SUFFIX = "-response"

# Fixed hub.event names — always lowercase on the wire.
IMAGINGSTUDY_OPEN = "imagingstudy-open"
IMAGINGSTUDY_CLOSE = "imagingstudy-close"
STATUS_UPDATE = "status-update"
SCENE_UPDATE = "scene-update"
ANNOTATION_UPDATE = "annotation-update"
ANNOTATION_DELETE = "annotation-delete"
DICOM_SEND = "dicom-send"
NIFTI_SEND = "nifti-send"
PNG_SEND = "png-send"
IDC_CLAUDE_SEND = "idc-claude-send"
CONFERENCE_CHAT = "conference-chat"
CONFERENCE_START = "conference-start"
CONFERENCE_END = "conference-end"
DICOMSR_UPDATE = "dicomsr-update"
SUBSCRIPTION_REMOVED = "subscription-removed"
HEARTBEAT = "heartbeat"


def normalize_data_type(data_type: Optional[str]) -> str:
    """Return the lowercased / trimmed dataType, or empty string if missing."""
    if not isinstance(data_type, str):
        return ""
    return data_type.strip().lower()


def request_event_for(data_type: Optional[str]) -> str:
    """Return ``<datatype>-request``, or empty string if dataType is missing."""
    base = normalize_data_type(data_type)
    if not base:
        return ""
    return f"{base}{REQUEST_SUFFIX}"


def response_event_for(data_type: Optional[str]) -> str:
    """Return ``<datatype>-response``, or empty string if dataType is missing."""
    base = normalize_data_type(data_type)
    if not base:
        return ""
    return f"{base}{RESPONSE_SUFFIX}"


def is_request_event(name: Optional[str]) -> bool:
    if not isinstance(name, str):
        return False
    return name.endswith(REQUEST_SUFFIX)


def is_response_event(name: Optional[str]) -> bool:
    if not isinstance(name, str):
        return False
    return name.endswith(RESPONSE_SUFFIX)


def data_type_from_event_name(name: Optional[str]) -> str:
    """Strip ``-request`` / ``-response`` and return the lowercased base."""
    if not isinstance(name, str):
        return ""
    if name.endswith(REQUEST_SUFFIX):
        return name[: -len(REQUEST_SUFFIX)]
    if name.endswith(RESPONSE_SUFFIX):
        return name[: -len(RESPONSE_SUFFIX)]
    return ""


def ensure_hub_subscribe_events(events: Optional[List[str]]) -> List[str]:
    """Ensure STATUS request/update are subscribed when listing events explicitly.

    Mirrors ``@slicer-hub/client`` ``ensureHubSubscribeEvents``.
    """
    if not events:
        return ["*"]
    if any(str(entry).strip() == "*" for entry in events):
        return ["*"]
    status_request = request_event_for("status")
    normalized = {
        str(entry).strip().lower()
        for entry in events
        if str(entry).strip()
    }
    extras: List[str] = []
    if status_request and status_request.lower() not in normalized:
        extras.append(status_request)
        normalized.add(status_request.lower())
    if STATUS_UPDATE not in normalized:
        extras.append(STATUS_UPDATE)
    return list(events) + extras if extras else list(events)


def is_own_message(
    message: Dict[str, Any], subscriber_name: Optional[str]
) -> bool:
    """True when ``message['subscriber.name']`` matches ``subscriber_name``."""
    own = str(subscriber_name or "").strip()
    if not own:
        return False
    from_sub = str(message.get("subscriber.name") or "").strip()
    return bool(from_sub) and from_sub == own


def message_subscriber_actor(message: Mapping[str, Any]) -> str:
    """Return sender actor from ``subscriber.actor`` or ``actor`` (else empty)."""
    for key in ("subscriber.actor", "actor"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def build_hub_request_event(
    *,
    data_type: Optional[str] = None,
    topic: Optional[str] = None,
    hub_event: Optional[str] = None,
    extra_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the ``event`` object for a hub ``*-request`` (``POST /api/hub``)."""
    dt = normalize_data_type(data_type)
    he = (hub_event or "").strip().lower() or request_event_for(dt)
    if not he or not is_request_event(he):
        raise ValueError(
            "request: non-empty data_type or hub_event (*-request) required"
        )
    event: Dict[str, Any] = {"hub.event": he}
    resolved_topic = (topic or "").strip()
    if resolved_topic:
        event["hub.topic"] = resolved_topic
    ctx: Dict[str, Any] = dict(extra_context) if extra_context else {}
    if dt and "dataType" not in ctx:
        ctx["dataType"] = dt
    elif "dataType" in ctx:
        ctx["dataType"] = normalize_data_type(ctx.get("dataType")) or ctx["dataType"]
    if ctx:
        event["context"] = ctx
    return event


import aiohttp

LOGGER = logging.getLogger(__name__)


def _short_caller_stack(skip: int = 2, depth: int = 6) -> str:
    """Compact, one-line-per-frame stack of recent Python callers (newest last)."""
    frames = traceback.extract_stack()[:-skip]
    frames = frames[-depth:]
    lines = []
    for frame in frames:
        path = frame.filename.replace("\\", "/").rsplit("/", 2)
        short = "/".join(path[-2:]) if len(path) > 1 else frame.filename
        lines.append(f"  {short}:{frame.lineno} {frame.name}")
    return "\n".join(lines) if lines else "  (no caller frames)"


DEFAULT_MESSAGE_ID_PREFIX = "HUB-"
RECONNECT_INTERVAL_SEC = 10.0
RECONNECT_ERROR_THRESHOLD = 3
# aiohttp defaults to 4 MiB; hub dicom-send uses a follow-on binary frame.
DICOM_WS_MAX_MSG_SIZE = 0
_SUBSCRIBER_SUFFIX_ALPHABET = string.ascii_uppercase + string.digits


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Windows defaults SO_RCVBUF / SO_SNDBUF to ~64 KB which throttles large WS
# binary receive throughput. Lift to 4 MiB by default; set <=0 to skip tuning.
HUB_CLIENT_WS_SOCKET_RCVBUF_BYTES = _env_int(
    "HUB_CLIENT_WS_SOCKET_RCVBUF_BYTES", 4 * 1024 * 1024
)
HUB_CLIENT_WS_SOCKET_SNDBUF_BYTES = _env_int(
    "HUB_CLIENT_WS_SOCKET_SNDBUF_BYTES", 4 * 1024 * 1024
)
# Parallel GET /api/hub/payloads/{id} (binary batch publishes); <=0 means unlimited.
HUB_CLIENT_HTTP_PAYLOAD_MAX_CONCURRENT = _env_int(
    "HUB_CLIENT_HTTP_PAYLOAD_MAX_CONCURRENT", 25
)
# Log batch progress every N completed GETs (<=0 logs start and done only).
HUB_CLIENT_HTTP_PAYLOAD_PROGRESS_INTERVAL = _env_int(
    "HUB_CLIENT_HTTP_PAYLOAD_PROGRESS_INTERVAL", 25
)


def _normalize_loopback_url(url: str) -> str:
    """Use IPv4 loopback on Windows (``localhost`` can stall ~3s per connection)."""
    if not url:
        return url
    try:
        parsed = urlparse(url)
    except Exception:
        return url
    if (parsed.hostname or "").lower() != "localhost":
        return url
    port = parsed.port
    netloc = f"127.0.0.1:{port}" if port is not None else "127.0.0.1"
    return urlunparse(parsed._replace(netloc=netloc))


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    return raw if raw else default


def _websocket_transport_socket(
    ws: "aiohttp.ClientWebSocketResponse",
) -> Optional[socket.socket]:
    """Return the underlying TCP socket for an aiohttp WebSocket, if any."""
    try:
        writer = getattr(ws, "_writer", None)
        transport = writer.transport if writer is not None else None
        sock = transport.get_extra_info("socket") if transport is not None else None
        return sock if isinstance(sock, socket.socket) else None
    except Exception:
        return None


def _tune_websocket_socket(
    ws: "aiohttp.ClientWebSocketResponse",
    *,
    tcp_keepalive: bool = True,
) -> None:
    """Lift TCP buffer sizes and optionally enable keepalive on the WS socket.

    Called right after ``ws_connect``. Failures are non-fatal.
    """
    rcv = HUB_CLIENT_WS_SOCKET_RCVBUF_BYTES
    snd = HUB_CLIENT_WS_SOCKET_SNDBUF_BYTES
    sock = _websocket_transport_socket(ws)
    if sock is None:
        LOGGER.debug("Hub websocket socket tuning skipped (no socket)")
        return
    try:
        if rcv > 0:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcv)
        if snd > 0:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, snd)
        applied_rcv = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        applied_snd = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
        LOGGER.debug(
            "Hub websocket socket buffers requested rcv=%d snd=%d "
            "applied rcv=%d snd=%d",
            rcv,
            snd,
            applied_rcv,
            applied_snd,
        )
    except Exception as exc:
        LOGGER.warning("Hub websocket socket buffer tuning failed: %r", exc)

    if not tcp_keepalive:
        return
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        # Linux TCP keepalive knobs (idle before first probe / interval / count).
        if hasattr(socket, "TCP_KEEPIDLE"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
        if hasattr(socket, "TCP_KEEPINTVL"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
        if hasattr(socket, "TCP_KEEPCNT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
        LOGGER.debug("Hub websocket TCP keepalive enabled")
    except Exception as exc:
        LOGGER.warning("Hub websocket TCP keepalive tuning failed: %r", exc)

ConnectionStateCallback = Callable[[str, Optional[Dict[str, Any]]], None]
MessageCallback = Callable[[Dict[str, Any]], None]


@dataclass
class HubConfig:
    hub_endpoint: str
    authorization_endpoint: str
    token_endpoint: str
    client_id: str
    client_secret: str


@dataclass
class SessionConfig:
    topic: str = ""
    subscriber_name: str = ""
    product_name: str = ""
    product_version: str = "1.0"
    actors: List[str] = field(default_factory=list)
    events: List[str] = field(default_factory=list)
    lease: int = 999
    user_name: str = ""
    # Optional overrides merged into subscribe ``subscriber.client_info`` JSON.
    client_info: Dict[str, str] = field(default_factory=dict)
    default_target_actor: str = ""


@dataclass
class HubClientOptions:
    auto_reconnect: bool = False
    auto_start: bool = False
    preserve_session_topic_from_token: bool = False
    message_id_prefix: str = DEFAULT_MESSAGE_ID_PREFIX
    # When hub auth mode is oidc, open the system browser for login.
    oidc_open_browser: bool = True
    # Seconds to wait for the OIDC loopback callback.
    oidc_timeout_s: float = 300.0
    # Service providers: oidc client_credentials (no browser) against hub /oauth/token.
    use_client_credentials: bool = False
    # Force resubscribe when no inbound WS frame arrives for this long (Hub
    # keepalives ~20s). 0 disables. See idle watchdog in SlicerHubClient.
    ws_idle_timeout_s: float = 90.0
    # Client-originated WS PING interval. When idle watchdog is enabled this is
    # done manually (autoping=False so Hub PINGs count as liveness). When idle
    # is disabled, passed to aiohttp ws_connect(heartbeat=...). 0 disables.
    ws_heartbeat_s: float = 20.0
    # Enable SO_KEEPALIVE (+ Linux keepidle/intvl/cnt) on the WS TCP socket.
    tcp_keepalive: bool = True


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def generate_message_id(prefix: str = DEFAULT_MESSAGE_ID_PREFIX) -> str:
    return prefix + uuid.uuid4().hex[:16]


def resolve_target_actor_for_wire(value: Optional[str]) -> Optional[str]:
    """Return wire ``target.actor`` value, or None when empty (``*`` is sent as ``*``)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def _apply_default_target_actor(
    msg: Dict[str, Any], default_target_actor: Optional[str]
) -> None:
    """Add session default ``target.actor`` unless destination is subscriber-specific."""
    if msg.get("target.actor") is not None:
        return
    if str(msg.get("target.subscriber.name") or "").strip():
        return
    if not default_target_actor:
        return
    wire_target = resolve_target_actor_for_wire(default_target_actor)
    if wire_target:
        msg["target.actor"] = wire_target


def resolve_target_product_name_for_wire(value: Optional[str]) -> Optional[str]:
    """Return wire ``target.product.name``, or None when empty (``*`` is sent as ``*``)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def generate_subscriber_name(product_name: str = "HUB") -> str:
    base = "".join(
        c if c.isalnum() else "-"
        for c in (product_name or "HUB").strip()
    ).strip("-") or "HUB"
    suffix = "".join(
        random.choice(_SUBSCRIBER_SUFFIX_ALPHABET) for _ in range(6)
    )
    return f"{base}-{suffix}"


def normalize_websocket_url(hub_endpoint: str, websocket_url: str) -> str:
    """Rebase WS URL host/scheme to match the hub HTTP endpoint."""
    try:
        hub_parsed = urlparse(hub_endpoint)
        ws_parsed = urlparse(websocket_url)
        ws_scheme = "wss" if hub_parsed.scheme == "https" else "ws"
        rebased = urlunparse(
            (
                ws_scheme,
                hub_parsed.netloc,
                ws_parsed.path,
                ws_parsed.params,
                ws_parsed.query,
                ws_parsed.fragment,
            )
        )
        return rebased
    except Exception:
        return websocket_url


def _dicom_send_context_items(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    context = event.get("context")
    if isinstance(context, list):
        return [item for item in context if isinstance(item, dict)]
    if isinstance(context, dict):
        return [context]
    return []


def _context_files_from_event(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    context = event.get("context")
    if not isinstance(context, dict):
        return []
    files = context.get("files")
    if not isinstance(files, list):
        return []
    return [entry for entry in files if isinstance(entry, dict)]


PayloadChunkSlot = Tuple[str, int, int, str, Optional[int]]


def _payload_chunk_plan(entry: Dict[str, Any]) -> Tuple[List[str], List[int]]:
    """Resolve ``payloadIds`` / ``chunkByteLengths`` (legacy ``payloadId`` fallback)."""
    if not isinstance(entry, dict) or entry.get("data") is not None:
        return [], []
    payload_ids_raw = entry.get("payloadIds")
    if isinstance(payload_ids_raw, list) and payload_ids_raw:
        payload_ids = [
            pid.strip()
            for pid in payload_ids_raw
            if isinstance(pid, str) and pid.strip()
        ]
        chunk_lengths: List[int] = []
        raw_lengths = entry.get("chunkByteLengths")
        if isinstance(raw_lengths, list):
            chunk_lengths = [
                int(n) for n in raw_lengths if isinstance(n, int) and n >= 0
            ]
        if len(chunk_lengths) == len(payload_ids):
            return payload_ids, chunk_lengths
        if len(payload_ids) == 1:
            bl = entry.get("byteLength")
            if isinstance(bl, int) and bl >= 0:
                return payload_ids, [bl]
            return payload_ids, []
    legacy_id = entry.get("payloadId")
    if isinstance(legacy_id, str) and legacy_id.strip() and entry.get("data") is None:
        bl = entry.get("byteLength")
        if isinstance(bl, int) and bl >= 0:
            return [legacy_id.strip()], [bl]
        return [legacy_id.strip()], []
    return [], []


def _clear_payload_refs(entry: Dict[str, Any]) -> None:
    entry.pop("binaryTransfer", None)
    entry.pop("url", None)
    entry.pop("payloadId", None)
    entry.pop("payloadIds", None)
    entry.pop("chunkByteLengths", None)
    entry.pop("expiresAt", None)


def _reassemble_file_chunks(
    chunks: List[bytes], expected_total: Optional[int]
) -> bytes:
    total = sum(len(chunk) for chunk in chunks)
    if expected_total is not None and expected_total >= 0 and total != expected_total:
        raise HubPayloadTruncatedError(
            f"Hub payload reassembly size mismatch: "
            f"expected={expected_total} received={total}"
        )
    return b"".join(chunks)


def _first_pending_payload_slot(
    event: Dict[str, Any],
) -> Optional[PayloadChunkSlot]:
    """Return the first unfetched chunk slot on ``context.files[]``."""
    for idx, entry in enumerate(_context_files_from_event(event)):
        payload_ids, chunk_lengths = _payload_chunk_plan(entry)
        if payload_ids:
            expected = chunk_lengths[0] if chunk_lengths else None
            return ("files", idx, 0, payload_ids[0], expected)
    return None


def _list_pending_payload_slots(
    event: Dict[str, Any],
) -> List[PayloadChunkSlot]:
    """Every unfetched chunk ``payloadId`` on ``context.files[]``."""
    slots: List[PayloadChunkSlot] = []
    for idx, entry in enumerate(_context_files_from_event(event)):
        payload_ids, chunk_lengths = _payload_chunk_plan(entry)
        for chunk_idx, payload_id in enumerate(payload_ids):
            expected = (
                chunk_lengths[chunk_idx]
                if chunk_idx < len(chunk_lengths)
                else None
            )
            slots.append(("files", idx, chunk_idx, payload_id, expected))
    return slots


def _pending_file_indices(event: Dict[str, Any]) -> List[int]:
    indices: List[int] = []
    for idx, entry in enumerate(_context_files_from_event(event)):
        payload_ids, _chunk_lengths = _payload_chunk_plan(entry)
        if payload_ids:
            indices.append(idx)
    return indices


def binary_batch_files_pending_stats(
    files: List[Any],
) -> Tuple[int, int, int]:
    """Return ``(url_count, files_with_payload, pending_chunk_count)`` for ``context.files[]``."""
    url_count = 0
    files_with_payload = 0
    chunk_count = 0
    for entry in files:
        if not isinstance(entry, dict) or entry.get("data") is not None:
            continue
        url = entry.get("url")
        if isinstance(url, str) and url.strip().startswith(("http://", "https://")):
            url_count += 1
            continue
        payload_ids, _chunk_lengths = _payload_chunk_plan(entry)
        if payload_ids:
            files_with_payload += 1
            chunk_count += len(payload_ids)
    return url_count, files_with_payload, chunk_count


def _entry_file_byte_length(entry: Dict[str, Any]) -> Optional[int]:
    bl = entry.get("byteLength")
    if isinstance(bl, int) and bl >= 0:
        return bl
    return None


def _default_binary_batch_file_name(hub_event: str, index: int) -> str:
    name = (hub_event or "").strip().lower()
    if name.startswith("nifti"):
        return "nifti-send.nii.gz" if index == 0 else f"nifti-send-{index + 1}.nii.gz"
    return "dicom-send.dcm" if index == 0 else f"dicom-send-{index + 1}.dcm"


def _default_binary_batch_mime_type(hub_event: str) -> str:
    name = (hub_event or "").strip().lower()
    if name.startswith("nifti"):
        return "application/octet-stream"
    return "application/dicom"


def coerce_binary_publish_to_files(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Convert legacy ``context[].resource.data`` publishes to ``context.files[]``."""
    event = msg.get("event")
    if not isinstance(event, dict) or not is_hub_binary_event(event.get("hub.event")):
        return msg
    if _context_files_from_event(event):
        return msg
    hub_event = str(event.get("hub.event") or "")
    files: List[Dict[str, Any]] = []
    for index, item in enumerate(_dicom_send_context_items(event)):
        resource = item.get("resource")
        if not isinstance(resource, dict) or resource.get("data") is None:
            continue
        entry = copy.deepcopy(resource)
        file_name = entry.get("fileName")
        if not isinstance(file_name, str) or not file_name.strip():
            entry["fileName"] = _default_binary_batch_file_name(hub_event, index)
        mime_type = entry.get("mimeType")
        if not isinstance(mime_type, str) or not mime_type.strip():
            entry["mimeType"] = _default_binary_batch_mime_type(hub_event)
        files.append(entry)
    if not files:
        return msg
    out = copy.deepcopy(msg)
    out["event"] = {**event, "context": {"files": files}}
    return out


# Hub binary-family events: any ``hub.event`` whose name matches one of these
# prefixes (exact or followed by ``-`` / ``_``) is considered binary-bearing
# for transport purposes. Keep in sync with ``@slicer-hub/client`` sendNormalize.js.
_HUB_BINARY_EVENT_PREFIXES = (
    "dicom",
    "nifti",
    "jpg",
    "png",
    "nrrd",
    "imagingstudy",
    "scene",  # scene-update (LiveSync HubBlobs multipart)
)


def is_hub_binary_event(event_name: Any) -> bool:
    if not isinstance(event_name, str):
        return False
    name = event_name.strip().lower()
    if not name:
        return False
    for prefix in _HUB_BINARY_EVENT_PREFIXES:
        if name == prefix or name.startswith(prefix + "-") or name.startswith(prefix + "_"):
            return True
    return False


def _event_dict_for_payload(message_or_event: Dict[str, Any]) -> Dict[str, Any]:
    """Accept a full hub message or an ``event`` object for payload helpers."""
    if not isinstance(message_or_event, dict):
        return {}
    nested = message_or_event.get("event")
    if isinstance(nested, dict) and (
        "context" in nested or "hub.event" in nested or "hub.topic" in nested
    ):
        return nested
    return message_or_event


def hub_payload_id(message_or_event: Dict[str, Any]) -> str:
    """Return the first pending chunk ``payloadId`` on ``context.files[]``.

    Accepts a full hub message or an ``event`` object.
    """
    event = _event_dict_for_payload(message_or_event)
    slot = _first_pending_payload_slot(event)
    return slot[3] if slot else ""


def has_pending_payload(message_or_event: Dict[str, Any]) -> bool:
    """True when ``context.files[]`` carries unfetched ``payloadId`` value(s).

    Accepts a full hub message or an ``event`` object.
    """
    event = _event_dict_for_payload(message_or_event)
    return _first_pending_payload_slot(event) is not None


def message_needs_binary_batch_publish(msg: Dict[str, Any]) -> bool:
    event = msg.get("event")
    if not isinstance(event, dict) or not is_hub_binary_event(event.get("hub.event")):
        return False
    files = _context_files_from_event(event)
    if not files:
        return False
    return any(
        isinstance(entry.get("data"), (bytes, bytearray, memoryview))
        for entry in files
    )


def extract_binary_batch_file_bytes(msg: Dict[str, Any]) -> List[bytes]:
    event = msg.get("event")
    if not isinstance(event, dict):
        raise ValueError("HubClient: binary batch publish publish message missing event")
    blobs: List[bytes] = []
    for entry in _context_files_from_event(event):
        data = entry.get("data")
        if data is not None:
            blobs.append(_read_binary_strict(data))
    return blobs


def normalize_binary_batch_file_entry(
    entry: Dict[str, Any], hub_event: str = "", index: int = 0
) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError("HubClient: binary batch publish files[] entries must be objects")
    byte_length: Optional[int] = None
    if isinstance(entry.get("byteLength"), int) and entry["byteLength"] >= 0:
        byte_length = entry["byteLength"]
    if "data" in entry and entry.get("data") is not None:
        if isinstance(entry.get("data"), str):
            raise ValueError(
                "HubClient: binary batch publish string payloads are not supported; "
                "pass binary input instead"
            )
        byte_length = len(_read_binary_strict(entry["data"]))
    if byte_length is None:
        raise ValueError(
            "HubClient: binary batch publish requires files[].data or files[].byteLength"
        )
    normalized = copy.deepcopy(entry)
    file_name = normalized.get("fileName")
    normalized["fileName"] = (
        file_name.strip()
        if isinstance(file_name, str) and file_name.strip()
        else _default_binary_batch_file_name(hub_event, index)
    )
    mime_type = normalized.get("mimeType")
    normalized["mimeType"] = (
        mime_type.strip()
        if isinstance(mime_type, str) and mime_type.strip()
        else _default_binary_batch_mime_type(hub_event)
    )
    normalized.pop("data", None)
    normalized.pop("binaryTransfer", None)
    normalized.pop("url", None)
    normalized.pop("payloadId", None)
    normalized.pop("payloadIds", None)
    normalized.pop("chunkByteLengths", None)
    normalized.pop("expiresAt", None)
    normalized["byteLength"] = byte_length
    return normalized


def normalize_binary_batch_message_metadata_only(msg: Dict[str, Any]) -> Dict[str, Any]:
    event = msg.get("event")
    if not isinstance(event, dict):
        raise ValueError("HubClient: binary batch publish requires event object")
    if not is_hub_binary_event(event.get("hub.event")):
        return msg
    context = event.get("context")
    if not isinstance(context, dict):
        raise ValueError("HubClient: binary batch publish requires event.context object")
    files = context.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("HubClient: binary batch publish requires non-empty event.context.files[]")
    hub_event = str(event.get("hub.event") or "")
    normalized_files = [
        normalize_binary_batch_file_entry(entry, hub_event, idx)
        for idx, entry in enumerate(files)
    ]
    out = copy.deepcopy(msg)
    out["event"] = {
        **event,
        "context": {**context, "files": normalized_files},
    }
    return out


def _build_binary_batch_related_body(
    boundary: str, json_text: str, file_parts: List[Tuple[bytes, str]]
) -> bytes:
    parts: List[bytes] = []
    parts.append(
        f"--{boundary}\r\nContent-Type: application/dicom+json\r\n\r\n".encode(
            "utf-8"
        )
    )
    parts.append(json_text.encode("utf-8"))
    parts.append(b"\r\n")
    for blob, part_mime in file_parts:
        mime = (part_mime or "application/octet-stream").strip() or "application/octet-stream"
        parts.append(
            f"--{boundary}\r\nContent-Type: {mime}\r\n\r\n".encode("utf-8")
        )
        parts.append(blob)
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts)


_HTTP_PAYLOAD_READ_CHUNK_BYTES = 4 * 1024 * 1024


class HubPayloadTruncatedError(OSError):
    """Payload GET ended before all bytes declared by Content-Length / byteLength."""


def _response_content_length(resp: http.client.HTTPResponse) -> Optional[int]:
    raw = resp.getheader("Content-Length")
    if raw is None:
        return None
    try:
        length = int(raw)
    except (TypeError, ValueError):
        return None
    return length if length >= 0 else None


def _read_http_payload_body(
    resp: http.client.HTTPResponse,
    url: str,
    *,
    expected_length: Optional[int] = None,
) -> bytes:
    """Read a payload GET body and verify size against Content-Length / byteLength."""
    content_length = _response_content_length(resp)
    if content_length is not None:
        body = resp.read(content_length)
        if len(body) != content_length:
            raise HubPayloadTruncatedError(
                f"Hub payload GET truncated url={url}: "
                f"Content-Length={content_length} received={len(body)}"
            )
    else:
        parts: List[bytes] = []
        while True:
            chunk = resp.read(_HTTP_PAYLOAD_READ_CHUNK_BYTES)
            if not chunk:
                break
            parts.append(chunk)
        body = b"".join(parts)

    if expected_length is not None and expected_length >= 0 and len(body) != expected_length:
        raise HubPayloadTruncatedError(
            f"Hub payload GET size mismatch url={url}: "
            f"expected={expected_length} received={len(body)}"
        )
    return body


def _tune_http_client_socket(sock: Optional[socket.socket]) -> None:
    """Lift SO_RCVBUF on blocking HTTP payload downloads (Windows default ~64KB)."""
    if sock is None:
        return
    rcv = HUB_CLIENT_WS_SOCKET_RCVBUF_BYTES
    if rcv <= 0:
        return
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcv)
    except OSError:
        pass


@dataclass
class _ThreadPayloadHttp:
    """Per-thread keep-alive ``http.client`` connection for payload GETs."""

    key: Optional[Tuple[str, int, bool]] = None
    conn: Optional[http.client.HTTPConnection] = None


class _PayloadHttpConnectionPool:
    """Thread-local ``http.client`` connections (one fresh GET per download)."""

    def __init__(self) -> None:
        self._tls = threading.local()

    def _close_tls_connection(self) -> None:
        holder = getattr(self._tls, "payload_http", None)
        if holder is None or holder.conn is None:
            return
        try:
            holder.conn.close()
        except OSError:
            pass
        holder.conn = None

    def _open_connection(
        self, host: str, port: int, https: bool
    ) -> http.client.HTTPConnection:
        if https:
            return http.client.HTTPSConnection(host, port, timeout=600)
        return http.client.HTTPConnection(host, port, timeout=600)

    def download(
        self,
        url: str,
        bearer_token: str,
        expected_length: Optional[int] = None,
    ) -> bytes:
        url = _normalize_loopback_url(url)
        current = url
        # GitHub release assets (and similar CDNs) answer with 302; http.client
        # does not follow redirects on its own.
        max_redirects = 10
        for redirect_count in range(max_redirects + 1):
            parsed = urlparse(current)
            host = parsed.hostname
            if not host:
                raise ValueError(f"Hub http payload url missing host: {current!r}")
            default_port = 443 if parsed.scheme == "https" else 80
            port = parsed.port if parsed.port is not None else default_port
            https = parsed.scheme == "https"
            key = (host, port, https)
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"

            holder = getattr(self._tls, "payload_http", None)
            if holder is None or holder.key != key or holder.conn is None:
                if holder is not None and holder.conn is not None:
                    try:
                        holder.conn.close()
                    except OSError:
                        pass
                holder = _ThreadPayloadHttp(
                    key=key, conn=self._open_connection(host, port, https)
                )
                self._tls.payload_http = holder

            headers: Dict[str, str] = {}
            # Only send Hub bearer on the original URL; never to redirect targets
            # (e.g. objects.githubusercontent.com after a GitHub release 302).
            if bearer_token and current == url:
                headers["Authorization"] = f"Bearer {bearer_token}"

            conn = holder.conn
            assert conn is not None
            try:
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308):
                    location = resp.getheader("Location") or ""
                    try:
                        resp.read()
                    except OSError:
                        pass
                    self._close_tls_connection()
                    if not location:
                        raise urllib.error.HTTPError(
                            current,
                            resp.status,
                            f"{resp.reason} (missing Location)",
                            resp.headers,
                            None,
                        )
                    next_url = urljoin(current, location)
                    LOGGER.info(
                        "Hub payload GET redirect %s -> %s",
                        current,
                        next_url,
                    )
                    current = next_url
                    if redirect_count >= max_redirects:
                        break
                    continue
                if resp.status != 200:
                    body = resp.read()
                    LOGGER.error(
                        "Hub payload GET HTTP %s %s url=%s host=%s path=%s",
                        resp.status,
                        resp.reason,
                        current,
                        host,
                        path,
                    )
                    raise urllib.error.HTTPError(
                        current, resp.status, resp.reason, resp.headers, body
                    )
                _tune_http_client_socket(conn.sock)
                return _read_http_payload_body(
                    resp, current, expected_length=expected_length
                )
            except (ConnectionError, OSError, urllib.error.HTTPError):
                self._close_tls_connection()
                raise
            finally:
                # Do not reuse sockets; idle closes cause WinError 10053 on large batches.
                self._close_tls_connection()

        raise urllib.error.HTTPError(
            current,
            310,
            f"too many redirects (>{max_redirects}) from {url}",
            None,
            None,
        )

    def download_with_retry(
        self,
        url: str,
        bearer_token: str,
        expected_length: Optional[int] = None,
    ) -> bytes:
        try:
            return self.download(url, bearer_token, expected_length)
        except (ConnectionError, OSError) as exc:
            # urllib.error.HTTPError subclasses OSError — do not retry 4xx/3xx.
            if isinstance(exc, urllib.error.HTTPError):
                raise
            LOGGER.warning(
                "Hub payload GET retry url=%s after %s: %s",
                url,
                type(exc).__name__,
                exc,
            )
            return self.download(url, bearer_token, expected_length)


def _download_http_payload_sync(url: str, bearer_token: str) -> bytes:
    """Legacy one-shot GET (no keep-alive). Prefer ``_PayloadHttpConnectionPool``."""
    pool = _PayloadHttpConnectionPool()
    return pool.download(url, bearer_token)


def dicom_send_byte_length(message: Dict[str, Any]) -> int:
    """Return total DICOM payload bytes from an assembled dicom-send notification."""
    event = message.get("event") or {}
    total = 0
    for entry in _context_files_from_event(event):
        byte_length = entry.get("byteLength")
        if isinstance(byte_length, int) and byte_length >= 0:
            total += byte_length
            continue
        data = entry.get("data")
        if isinstance(data, (bytes, bytearray)):
            total += len(data)
        elif isinstance(data, str) and data:
            total += len(data)
    return total


def dicom_send_file_name(message: Dict[str, Any]) -> str:
    event = message.get("event") or {}
    files = _context_files_from_event(event)
    if not files:
        return "dicom-send.dcm"
    name = files[0].get("fileName")
    if isinstance(name, str) and name.strip():
        suffix = f" (+{len(files) - 1} more)" if len(files) > 1 else ""
        return f"{name.strip()}{suffix}"
    return "dicom-send.dcm"


def get_client_info_payload(
    product_name: str = "",
    product_version: str = "",
    extra: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, str]]:
    """Build ``subscriber.client_info`` for hub subscribe (vtk-js ``getClientInfoPayload``)."""
    info: Dict[str, str] = {}
    pn = (product_name or "").strip()
    pv = (product_version or "").strip()
    if pn:
        info["productName"] = pn
    if pv:
        info["version"] = pv
    info["platform"] = platform.platform()
    info["userAgent"] = f"Python/{sys.version.split()[0]}"
    try:
        import locale

        lang = locale.getdefaultlocale()[0]
        if lang and str(lang).strip():
            info["language"] = str(lang).strip()
    except Exception:
        pass
    try:
        tz = datetime.now(timezone.utc).astimezone().tzname()
        if tz and str(tz).strip():
            info["timezone"] = str(tz).strip()
    except Exception:
        pass
    if extra:
        for key, value in extra.items():
            if value is not None and str(value).strip():
                info[str(key)] = str(value).strip()
    return info or None


def _read_binary_strict(data: Any) -> bytes:
    if isinstance(data, memoryview):
        return data.tobytes()
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, bytes):
        return data
    raise TypeError(
        "HubClient: dicom-send resource.data must be bytes, bytearray, or "
        "memoryview (string payloads are not supported; pass binary input)"
    )


def normalize_dicom_send_context_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata-only dicom-send context item for multipart publish."""
    if not isinstance(item, dict):
        raise ValueError("HubClient: dicom-send context items must be objects")
    resource = item.get("resource")
    if not isinstance(resource, dict):
        raise ValueError("HubClient: dicom-send context item missing resource object")

    byte_length: Optional[int] = None
    if isinstance(resource.get("byteLength"), int) and resource["byteLength"] >= 0:
        byte_length = resource["byteLength"]

    if "data" in resource and resource.get("data") is not None:
        if isinstance(resource.get("data"), str):
            raise ValueError(
                "HubClient: dicom-send string payloads are not supported; "
                "pass binary input instead"
            )
        byte_length = len(_read_binary_strict(resource["data"]))

    if byte_length is None:
        raise ValueError(
            "HubClient: dicom-send multipart requires resource.data or "
            "resource.byteLength"
        )

    normalized_resource = copy.deepcopy(resource)
    file_name = normalized_resource.get("fileName")
    normalized_resource["fileName"] = (
        file_name.strip() if isinstance(file_name, str) and file_name.strip() else "dicom-send.dcm"
    )
    mime_type = normalized_resource.get("mimeType")
    normalized_resource["mimeType"] = (
        mime_type.strip()
        if isinstance(mime_type, str) and mime_type.strip()
        else "application/dicom"
    )
    normalized_resource.pop("data", None)
    normalized_resource.pop("binaryTransfer", None)
    normalized_resource.pop("url", None)
    normalized_resource.pop("payloadId", None)
    normalized_resource.pop("expiresAt", None)
    normalized_resource["byteLength"] = byte_length
    return {**item, "resource": normalized_resource}


def normalize_dicom_send_message_strict(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize dicom-send publish metadata (multipart ``message`` part)."""
    event = msg.get("event")
    if not isinstance(event, dict):
        raise ValueError("HubClient: dicom-send requires event object")
    if event.get("hub.event") != "dicom-send":
        return msg

    items = _dicom_send_context_items(event)
    if not items:
        raise ValueError("HubClient: dicom-send requires non-empty event.context")

    normalized_context = [
        normalize_dicom_send_context_item(item) for item in items
    ]
    out = copy.deepcopy(msg)
    out["event"] = {**event, "context": normalized_context}
    return out


def normalize_nifti_send_context_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata-only nifti-send context item for multipart publish."""
    return normalize_nifti_send_context_item_metadata_only(item)


def _default_nifti_resource_fields(normalized_resource: Dict[str, Any]) -> Dict[str, Any]:
    file_name = normalized_resource.get("fileName")
    normalized_resource["fileName"] = (
        file_name.strip()
        if isinstance(file_name, str) and file_name.strip()
        else "nifti-send.nii.gz"
    )
    mime_type = normalized_resource.get("mimeType")
    normalized_resource["mimeType"] = (
        mime_type.strip()
        if isinstance(mime_type, str) and mime_type.strip()
        else "application/vnd.unknown.nifti-1"
    )
    return normalized_resource


def normalize_nifti_send_context_item_metadata_only(
    item: Dict[str, Any],
) -> Dict[str, Any]:
    """Metadata-only nifti-send item (vtk-js ``normalizeNiftiSendContextItemMetadataOnly``)."""
    if not isinstance(item, dict):
        raise ValueError("HubClient: nifti-send context items must be objects")
    resource = item.get("resource")
    if not isinstance(resource, dict):
        raise ValueError("HubClient: nifti-send context item missing resource object")

    byte_length: Optional[int] = None
    if isinstance(resource.get("byteLength"), int) and resource["byteLength"] >= 0:
        byte_length = resource["byteLength"]

    if "data" in resource and resource.get("data") is not None:
        if isinstance(resource.get("data"), str):
            raise ValueError(
                "HubClient: nifti-send string payloads are not supported; "
                "pass binary input instead"
            )
        byte_length = len(_read_binary_strict(resource["data"]))

    if byte_length is None:
        raise ValueError(
            "HubClient: nifti-send multipart requires resource.data or "
            "resource.byteLength"
        )

    normalized_resource = _default_nifti_resource_fields(copy.deepcopy(resource))
    normalized_resource.pop("data", None)
    normalized_resource.pop("binaryTransfer", None)
    normalized_resource.pop("url", None)
    normalized_resource.pop("payloadId", None)
    normalized_resource.pop("expiresAt", None)
    normalized_resource["byteLength"] = byte_length
    return {**item, "resource": normalized_resource}


def normalize_nifti_send_message_metadata_only(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata-only nifti-send publish (vtk-js ``normalizeNiftiSendMessageMetadataOnly``)."""
    event = msg.get("event")
    if not isinstance(event, dict):
        raise ValueError("HubClient: nifti-send requires event object")
    if event.get("hub.event") != "nifti-send":
        return msg

    items = _dicom_send_context_items(event)
    if not items:
        raise ValueError("HubClient: nifti-send requires non-empty event.context")

    normalized_context = [
        normalize_nifti_send_context_item_metadata_only(item) for item in items
    ]
    out = copy.deepcopy(msg)
    out["event"] = {**event, "context": normalized_context}
    return out


def normalize_nifti_send_message_strict(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Alias for metadata-only nifti-send normalize (multipart publish)."""
    return normalize_nifti_send_message_metadata_only(msg)


class HubClient(ABC):
    @abstractmethod
    async def authenticate(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    async def get_token(self, code: str) -> bool:
        ...

    @abstractmethod
    async def subscribe(self) -> int:
        ...

    @abstractmethod
    async def connect(self) -> int:
        """Authenticate, exchange token, and subscribe. Return subscribe HTTP status."""
        ...

    @abstractmethod
    async def unsubscribe(self) -> None:
        ...

    @abstractmethod
    async def publish(self, hub_message: Dict[str, Any]) -> Optional[int]:
        ...

    @abstractmethod
    async def request(
        self,
        *,
        subscriber: str,
        topic: Optional[str] = None,
        data_type: Optional[str] = None,
        actor: Optional[str] = None,
        target_actor: Optional[str] = None,
        product_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        ...

    @abstractmethod
    def send_hub_request_response(
        self,
        correlation_id: str,
        data_type: str,
        data: Any,
        topic: Optional[str] = None,
    ) -> None:
        ...

    @abstractmethod
    def on_message(self, callback: MessageCallback) -> None:
        ...

    @abstractmethod
    def on_connection_state_change(
        self, callback: ConnectionStateCallback
    ) -> None:
        ...

    @abstractmethod
    async def close(self, *, hub_unsubscribe: bool = True) -> None:
        ...


class SlicerHubClient(HubClient):
    """Async Slicer hub client using aiohttp."""

    def __init__(
        self,
        hub: HubConfig,
        session: SessionConfig,
        options: Optional[HubClientOptions] = None,
        *,
        session_http: Optional[aiohttp.ClientSession] = None,
    ) -> None:
        self._hub = HubConfig(
            hub_endpoint=_normalize_loopback_url(hub.hub_endpoint),
            authorization_endpoint=_normalize_loopback_url(hub.authorization_endpoint),
            token_endpoint=_normalize_loopback_url(hub.token_endpoint),
            client_id=hub.client_id,
            client_secret=hub.client_secret,
        )
        self._session_cfg = session
        self._options = options or HubClientOptions()
        self._http = session_http
        self._owns_http = session_http is None

        if not self._session_cfg.subscriber_name.strip():
            self._session_cfg.subscriber_name = generate_subscriber_name(
                self._session_cfg.product_name or "HUB"
            )

        self._token = ""
        self._last_id_token = ""
        self._last_published_message_id = ""
        self._subscribed = False
        self._resubscribe_requested = False
        self._oidc_session = False
        self._auth_mode = ""
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._ws_task: Optional[asyncio.Task[None]] = None
        self._ws_watchdog_task: Optional[asyncio.Task[None]] = None
        self._reconnect_task: Optional[asyncio.Task[None]] = None
        self._reconnect_fail_streak = 0
        self._closed = False
        self._last_ws_recv_monotonic: float = 0.0
        self._last_ws_ping_monotonic: float = 0.0

        self._on_message: Optional[MessageCallback] = None
        self._on_connection_state: Optional[ConnectionStateCallback] = None
        self._message_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        self._hub_channel_endpoint: str = ""
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        self._payload_http_pool = _PayloadHttpConnectionPool()

    def _note_ws_recv(self) -> None:
        self._last_ws_recv_monotonic = time.monotonic()

    def _request_ws_resubscribe(self, *, reason: str) -> None:
        """Mark the channel for reconnect; safe to call from send/watchdog paths."""
        if self._closed:
            return
        self._resubscribe_requested = True
        LOGGER.warning("Hub websocket resubscribe requested reason=%s", reason)

    def _ensure_reconnect_task(self) -> None:
        """Start the reconnect loop once a running event loop is available."""
        if not self._options.auto_reconnect or self._closed:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self._reconnect_task = asyncio.create_task(self._reconnect_loop())

    def _ensure_ws_watchdog_task(self) -> None:
        """Start idle / client-ping watchdog when reconnect + idle/heartbeat enabled."""
        if self._closed or not self._options.auto_reconnect:
            return
        idle = float(self._options.ws_idle_timeout_s or 0.0)
        heartbeat = float(self._options.ws_heartbeat_s or 0.0)
        # When idle watchdog is off, aiohttp heartbeat= handles client probes.
        if idle <= 0:
            return
        if self._ws_watchdog_task is not None and not self._ws_watchdog_task.done():
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self._ws_watchdog_task = asyncio.create_task(self._ws_watchdog_loop())
        LOGGER.debug(
            "Hub websocket watchdog started idle=%.1fs heartbeat=%.1fs",
            idle,
            heartbeat,
        )

    def _emit_connection_state(
        self, state: str, detail: Optional[Dict[str, Any]] = None
    ) -> None:
        if self._on_connection_state:
            self._on_connection_state(state, detail)

    async def _get_http(self) -> aiohttp.ClientSession:
        if self._http is None:
            max_concurrent = max(1, HUB_CLIENT_HTTP_PAYLOAD_MAX_CONCURRENT)
            self._http = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, connect=10, sock_read=600),
                trust_env=False,
                connector=aiohttp.TCPConnector(
                    limit=0,
                    limit_per_host=max(16, max_concurrent * 2),
                ),
            )
        return self._http

    def _login_url(self, auth_config: Optional[Dict[str, Any]] = None) -> str:
        cfg = auth_config or {}
        from_config = str(cfg.get("login_url") or "").strip()
        if from_config:
            return from_config
        origin = self._hub_origin()
        return f"{origin}/oauth/login" if origin else ""

    def _hub_origin(self) -> str:
        for raw in (
            self._hub.hub_endpoint,
            self._hub.token_endpoint,
            self._hub.authorization_endpoint,
        ):
            text = (raw or "").strip()
            if not text:
                continue
            try:
                parsed = urlparse(text)
                if parsed.scheme and parsed.netloc:
                    return f"{parsed.scheme}://{parsed.netloc}"
            except Exception:
                continue
        return ""

    def _product_name_for_oauth(self) -> str:
        return (self._session_cfg.product_name or "HUB").strip() or "HUB"

    def _apply_session_tokens(
        self,
        *,
        access_token: str,
        id_token: str = "",
        topic: str = "",
        user_name: str = "",
        oidc_session: bool = False,
    ) -> None:
        self._token = (access_token or "").strip()
        if id_token:
            self._last_id_token = id_token.strip()
        self._oidc_session = bool(oidc_session)
        if user_name:
            self._session_cfg.user_name = user_name.strip()
        if topic and not self._options.preserve_session_topic_from_token:
            self.set_topic(topic.strip())

    async def _fetch_auth_config(self) -> Dict[str, Any]:
        origin = self._hub_origin()
        if not origin:
            return {"mode": "mock"}
        http = await self._get_http()
        try:
            async with http.get(
                f"{origin}/api/hub/auth/config",
                headers={"Accept": "application/json"},
            ) as response:
                if response.status != 200:
                    LOGGER.debug(
                        "auth/config HTTP %s; assuming mock", response.status
                    )
                    return {"mode": "mock"}
                data = await response.json()
                if not isinstance(data, dict):
                    return {"mode": "mock"}
                return data
        except Exception as exc:
            LOGGER.debug("auth/config unavailable (%s); assuming mock", exc)
            return {"mode": "mock"}

    async def _authenticate_client_credentials(self) -> Dict[str, Any]:
        """OIDC M2M: POST hub /oauth/token with client_credentials (no browser)."""
        token_endpoint = (self._hub.token_endpoint or "").strip()
        if not token_endpoint:
            raise RuntimeError(
                "SlicerHubClient: use_client_credentials requires token_endpoint"
            )
        client_id = (self._hub.client_id or "").strip()
        client_secret = (self._hub.client_secret or "").strip()
        if not client_id or not client_secret:
            raise RuntimeError(
                "SlicerHubClient: use_client_credentials requires client_id and "
                "client_secret (env HUB_SP_CLIENT_* / QSettings / hub presets)"
            )
        self._emit_connection_state(
            "connecting",
            {
                "phase": "client_credentials",
                "detail": "Requesting hub M2M session token",
            },
        )
        LOGGER.info("Hub OIDC client_credentials for client_id=%s…", client_id)
        form = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
        http = await self._get_http()
        async with http.post(
            token_endpoint,
            data=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        ) as response:
            text = await response.text()
            if response.status != 200:
                raise RuntimeError(
                    f"client_credentials failed HTTP {response.status}: {text}"
                )
            try:
                data = json.loads(text) if text else {}
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"client_credentials: invalid JSON response: {text[:200]}"
                ) from exc
        if not isinstance(data, dict):
            raise RuntimeError("client_credentials: response was not an object")
        access = data.get("access_token")
        if not isinstance(access, str) or not access.strip():
            raise RuntimeError("client_credentials: missing access_token")
        topic = data.get("topic") if isinstance(data.get("topic"), str) else "*"
        user_name = (
            data.get("user_name")
            if isinstance(data.get("user_name"), str)
            else client_id
        )
        id_token = data.get("id_token") if isinstance(data.get("id_token"), str) else ""
        self._apply_session_tokens(
            access_token=access.strip(),
            id_token=id_token or "",
            topic=(topic or "*").strip() or "*",
            user_name=(user_name or client_id).strip(),
            oidc_session=True,
        )
        LOGGER.info(
            "Hub OIDC M2M login complete user_name=%s topic=%s",
            self._session_cfg.user_name,
            self._session_cfg.topic,
        )
        return {
            "user_name": self._session_cfg.user_name or "",
            "code": "",
            "mode": "oidc",
            "tokens_ready": True,
        }

    async def _authenticate_oidc(self, auth_config: Dict[str, Any]) -> Dict[str, Any]:
        if self._options.use_client_credentials:
            return await self._authenticate_client_credentials()

        from hub_client.oidc_browser import (
            apply_oidc_session_tokens,
            capture_hub_oidc_tokens,
        )

        origin = self._hub_origin()
        login_url = str(auth_config.get("login_url") or "").strip() or (
            f"{origin}/oauth/login" if origin else ""
        )
        if not login_url:
            raise RuntimeError(
                "SlicerHubClient: OIDC mode but login_url / hub origin missing"
            )
        self._emit_connection_state(
            "connecting",
            {"phase": "oidc_browser", "detail": "Opening browser for hub login"},
        )
        LOGGER.info("Opening browser for hub OIDC login…")
        raw = await capture_hub_oidc_tokens(
            login_url=login_url,
            timeout_s=float(self._options.oidc_timeout_s or 300.0),
            open_browser=bool(self._options.oidc_open_browser),
        )
        tokens = apply_oidc_session_tokens(raw)
        self._apply_session_tokens(
            access_token=tokens["access_token"],
            id_token=tokens.get("id_token") or "",
            topic=tokens.get("topic") or "",
            user_name=tokens.get("user_name") or "",
            oidc_session=True,
        )
        LOGGER.info(
            "Hub OIDC login complete user_name=%s topic=%s",
            self._session_cfg.user_name,
            self._session_cfg.topic,
        )
        return {
            "user_name": self._session_cfg.user_name or "",
            "code": "",
            "mode": "oidc",
            "tokens_ready": True,
        }

    def _events_form_value(self) -> str:
        events = self._session_cfg.events
        if not events:
            return ""
        if len(events) == 1 and events[0] == "*":
            return "*"
        return ",".join(events)

    def _subscribe_form_data(self, hub_mode: str) -> Dict[str, str]:
        data: Dict[str, str] = {
            "hub.mode": hub_mode,
            "hub.channel.type": "websocket",
            "hub.events": self._events_form_value(),
            "hub.topic": self._session_cfg.topic,
            "hub.lease": str(self._session_cfg.lease),
            "subscriber.name": self._session_cfg.subscriber_name,
            "subscriber.product.name": self._session_cfg.product_name,
            "subscriber.product.version": self._session_cfg.product_version,
        }
        if hub_mode == "unsubscribe" and self._hub_channel_endpoint:
            data["hub.channel.endpoint"] = self._hub_channel_endpoint
        actors = [a.strip() for a in self._session_cfg.actors if a.strip()]
        if actors:
            data["subscriber.actors"] = json.dumps(actors)
        client_info = get_client_info_payload(
            self._session_cfg.product_name,
            self._session_cfg.product_version,
            self._session_cfg.client_info or None,
        )
        if client_info:
            data["subscriber.client_info"] = json.dumps(client_info)
        return data

    def set_topic(self, topic: str) -> None:
        self._session_cfg.topic = topic

    def set_token(self, token: str) -> None:
        self._token = token or ""

    def set_subscriber_name(self, subscriber_name: str) -> None:
        self._session_cfg.subscriber_name = subscriber_name

    def set_user_name(self, user_name: str) -> None:
        self._session_cfg.user_name = user_name or ""

    @property
    def subscriber_name(self) -> str:
        return (self._session_cfg.subscriber_name or "").strip()

    @property
    def topic(self) -> str:
        return (self._session_cfg.topic or "").strip()

    @property
    def product_name(self) -> str:
        return (self._session_cfg.product_name or "").strip()

    @property
    def product_version(self) -> str:
        return (self._session_cfg.product_version or "").strip()

    @property
    def user_name(self) -> str:
        return (self._session_cfg.user_name or "").strip()

    @property
    def is_subscribed(self) -> bool:
        return bool(self._subscribed)

    @property
    def has_token(self) -> bool:
        return bool((self._token or "").strip())

    @property
    def hub_endpoint(self) -> str:
        return (self._hub.hub_endpoint or "").strip()

    @property
    def message_queue(self) -> asyncio.Queue[Dict[str, Any]]:
        return self._message_queue

    def on_message(self, callback: MessageCallback) -> None:
        self._on_message = callback

    def on_connection_state_change(
        self, callback: ConnectionStateCallback
    ) -> None:
        self._on_connection_state = callback

    async def connect(self) -> int:
        """Authenticate, exchange token, and subscribe. Return subscribe HTTP status."""
        auth = await self.authenticate()
        if auth.get("tokens_ready") and self._token:
            pass
        else:
            code = str(auth.get("code") or "").strip()
            if not code:
                raise RuntimeError("authenticate did not return a code")
            if not await self.get_token(code):
                raise RuntimeError("token exchange failed")
        status = await self.subscribe()
        if status != 202:
            raise RuntimeError(f"subscribe failed with HTTP {status}")
        return status

    async def authenticate(self) -> Dict[str, Any]:
        if self._oidc_session and self._token:
            return {
                "user_name": self._session_cfg.user_name or "",
                "code": "",
                "mode": self._auth_mode or "mock",
                "tokens_ready": True,
            }

        auth_config = await self._fetch_auth_config()
        mode = str(auth_config.get("mode") or "mock").strip().lower()
        self._auth_mode = mode
        if mode == "oidc":
            return await self._authenticate_oidc(auth_config)

        login_url = self._login_url(auth_config)
        if not login_url:
            raise ValueError(
                "SlicerHubClient.authenticate: no login_url or hub origin"
            )

        params: Dict[str, str] = {
            "client_product_name": self._product_name_for_oauth(),
        }
        if self._last_id_token:
            params["id_token"] = self._last_id_token
        elif self._session_cfg.user_name:
            params["user_name"] = self._session_cfg.user_name
        if self._session_cfg.topic:
            params["topic"] = self._session_cfg.topic

        http = await self._get_http()
        async with http.get(
            login_url,
            params=params,
            headers={"Accept": "application/json"},
        ) as response:
            if response.status != 200:
                text = await response.text()
                raise RuntimeError(
                    f"authenticate failed HTTP {response.status}: {text}"
                )
            data = await response.json()
        if not isinstance(data, dict):
            raise RuntimeError("authenticate: mock login response was not an object")
        access = data.get("access_token")
        if not isinstance(access, str) or not access.strip():
            raise RuntimeError("authenticate: mock login missing access_token")
        topic = data.get("topic") if isinstance(data.get("topic"), str) else ""
        user_name = (
            data.get("user_name") if isinstance(data.get("user_name"), str) else ""
        )
        id_token = data.get("id_token") if isinstance(data.get("id_token"), str) else ""
        self._apply_session_tokens(
            access_token=access.strip(),
            id_token=id_token or "",
            topic=topic or "",
            user_name=user_name or "",
            oidc_session=True,
        )
        return {
            "user_name": self._session_cfg.user_name or "",
            "code": "",
            "expires_in": data.get("expires_in"),
            "mode": "mock",
            "tokens_ready": True,
        }

    async def get_token(self, code: str) -> bool:
        if self._oidc_session and self._token:
            if self._options.auto_start:
                await self.subscribe()
            return True

        if not code:
            LOGGER.error("get_token: code is required")
            return False

        form = {
            "grant_type": "authorization_code",
            "code": code,
            "client_id": self._hub.client_id,
            "client_secret": self._hub.client_secret,
            "client_product_name": self._product_name_for_oauth(),
        }
        http = await self._get_http()
        async with http.post(
            self._hub.token_endpoint,
            data=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        ) as response:
            if response.status != 200:
                LOGGER.error("get_token failed HTTP %s", response.status)
                return False
            config = await response.json()

        access = config.get("access_token")
        id_token = config.get("id_token")
        topic = config.get("topic") if isinstance(config.get("topic"), str) else ""
        self._apply_session_tokens(
            access_token=access if isinstance(access, str) else "",
            id_token=id_token if isinstance(id_token, str) else "",
            topic=topic or "",
            oidc_session=False,
        )
        if topic and self._options.auto_start:
            await self.subscribe()
        return bool(self._token)

    async def _start_websocket(self, websocket_url: str) -> None:
        await self._stop_websocket()
        normalized = normalize_websocket_url(
            self._hub.hub_endpoint, websocket_url
        )
        http = await self._get_http()
        self._hub_channel_endpoint = normalized
        idle = float(self._options.ws_idle_timeout_s or 0.0)
        heartbeat = float(self._options.ws_heartbeat_s or 0.0)
        # Idle watchdog must observe Hub protocol PINGs, so disable aiohttp
        # autoping and handle PING/PONG in _websocket_reader. aiohttp's
        # heartbeat= requires autoping=True, so use it only when idle is off.
        use_aiohttp_heartbeat = idle <= 0 and heartbeat > 0
        connect_kwargs: Dict[str, Any] = {
            "max_msg_size": DICOM_WS_MAX_MSG_SIZE,
            "autoping": use_aiohttp_heartbeat,
        }
        if use_aiohttp_heartbeat:
            connect_kwargs["heartbeat"] = heartbeat
        self._ws = await http.ws_connect(normalized, **connect_kwargs)
        _tune_websocket_socket(
            self._ws, tcp_keepalive=bool(self._options.tcp_keepalive)
        )
        self._async_loop = asyncio.get_running_loop()
        self._note_ws_recv()
        self._last_ws_ping_monotonic = 0.0
        await self._safe_send_str(
            json.dumps({"hub.channel.endpoint": normalized}),
            reason="bind",
        )
        self._ws_task = asyncio.create_task(self._websocket_reader())
        self._ensure_ws_watchdog_task()
        LOGGER.debug("Hub websocket reader started (non-blocking hub I/O)")
        self._reconnect_fail_streak = 0
        self._emit_connection_state("connected")

    async def _stop_websocket(self, *, cancel_watchdog: bool = True) -> None:
        LOGGER.debug(
            "Hub _stop_websocket called closed=%s subscribed=%s "
            "ws_open=%s caller=\n%s",
            self._closed,
            self._subscribed,
            bool(self._ws and not self._ws.closed),
            _short_caller_stack(),
        )
        if cancel_watchdog and self._ws_watchdog_task:
            task = self._ws_watchdog_task
            self._ws_watchdog_task = None
            # Avoid deadlock when the watchdog itself requests a stop.
            if task is not asyncio.current_task():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        if self._ws_task:
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass
            self._ws_task = None
        if self._ws and not self._ws.closed:
            await self._ws.close()
        self._ws = None
        self._async_loop = None

    @staticmethod
    def _ws_outbound_label(payload: str) -> str:
        try:
            msg = json.loads(payload)
        except json.JSONDecodeError:
            return "non-json"
        if msg.get("type") == "pong":
            return "pong"
        if msg.get("hub.channel.endpoint"):
            return "bind"
        event = msg.get("event")
        if isinstance(event, dict):
            hub_event = event.get("hub.event")
            if isinstance(hub_event, str) and hub_event.strip():
                return hub_event.strip()
        msg_type = msg.get("type")
        if isinstance(msg_type, str) and msg_type.strip():
            return msg_type.strip()
        return "json"

    def _log_ws_send_task_result(self, task: "asyncio.Task[None]") -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            LOGGER.warning("Hub websocket outbound task failed: %s", exc)
            self._request_ws_resubscribe(reason="ws_send_task_failed")

    async def _safe_send_str(self, payload: str, *, reason: str = "") -> None:
        label = reason or self._ws_outbound_label(payload)
        ws = self._ws
        if ws is None or ws.closed:
            LOGGER.debug("Hub websocket outbound skipped (%s): socket closed", label)
            return
        try:
            await ws.send_str(payload)
        except aiohttp.ClientConnectionResetError as exc:
            LOGGER.warning(
                "Hub websocket outbound failed (%s): connection reset (%s)",
                label,
                exc,
            )
            self._request_ws_resubscribe(reason=f"ws_send_reset:{label}")
        except (ConnectionError, OSError) as exc:
            LOGGER.warning(
                "Hub websocket outbound failed (%s): %s",
                label,
                exc,
            )
            self._request_ws_resubscribe(reason=f"ws_send_error:{label}")

    def _schedule_ws_send_str(self, payload: str, *, reason: str = "") -> None:
        loop = self._async_loop
        if loop is None:
            return
        label = reason or self._ws_outbound_label(payload)

        def start_send() -> None:
            task = asyncio.create_task(
                self._safe_send_str(payload, reason=label),
                name=f"HubWsSend-{label}",
            )
            task.add_done_callback(self._log_ws_send_task_result)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            start_send()
        else:
            loop.call_soon_threadsafe(start_send)

    def _enqueue_message(self, hub_message: Dict[str, Any]) -> None:
        try:
            self._message_queue.put_nowait(hub_message)
        except asyncio.QueueFull:
            pass

    def _schedule_enqueue_message(self, hub_message: Dict[str, Any]) -> None:
        loop = self._async_loop
        if loop is None:
            self._enqueue_message(hub_message)
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._enqueue_message(hub_message)
        else:
            loop.call_soon_threadsafe(self._enqueue_message, hub_message)

    def _resolve_payload_url(self, payload_id: str) -> str:
        if not payload_id:
            return ""
        path = f"/api/hub/payloads/{payload_id}"
        try:
            return _normalize_loopback_url(
                urljoin(self._hub.hub_endpoint, path)
            )
        except Exception as exc:
            LOGGER.warning(
                "Hub payload url resolution failed payloadId=%r err=%r",
                payload_id,
                exc,
            )
            return ""

    async def _download_payload_bytes(
        self, url: str, expected_length: Optional[int] = None
    ) -> bytes:
        """Blocking GET on a worker thread (fresh connection per file)."""
        return await asyncio.to_thread(
            self._payload_http_pool.download_with_retry,
            url,
            self._token or "",
            expected_length,
        )

    def _attach_file_payload_inplace(
        self,
        hub_message: Dict[str, Any],
        file_index: int,
        data: bytes,
    ) -> None:
        event = hub_message.get("event")
        if not isinstance(event, dict):
            raise ValueError("HubClient.fetch_payload: missing event object")
        context = event.get("context")
        if not isinstance(context, dict):
            raise ValueError("HubClient.fetch_payload: missing context.files[]")
        files = context.get("files")
        if not isinstance(files, list) or file_index >= len(files):
            raise ValueError("HubClient.fetch_payload: invalid files[] index")
        entry = files[file_index]
        if not isinstance(entry, dict):
            raise ValueError("HubClient.fetch_payload: invalid files[] entry")
        _clear_payload_refs(entry)
        entry["data"] = data
        entry["byteLength"] = len(data)

    def _attach_payload_bytes_inplace(
        self,
        hub_message: Dict[str, Any],
        data: bytes,
        slot: PayloadChunkSlot,
    ) -> None:
        """Mutate ``hub_message`` in place (no ``deepcopy``)."""
        kind, file_index, _chunk_index, _payload_id, _expected = slot
        if kind != "files":
            raise ValueError("HubClient.fetch_payload: expected files[] payload slot")
        self._attach_file_payload_inplace(hub_message, file_index, data)

    def _attach_payload_bytes(
        self,
        hub_message: Dict[str, Any],
        data: bytes,
        slot: Optional[PayloadChunkSlot] = None,
    ) -> Dict[str, Any]:
        enriched = copy.deepcopy(hub_message)
        event = enriched.get("event") or {}
        if slot is None:
            slot = _first_pending_payload_slot(event)
        if slot is None:
            raise ValueError("HubClient.fetch_payload: no payload slot on message")
        kind, file_index, _chunk_index, _payload_id, _expected = slot
        if kind != "files":
            raise ValueError("HubClient.fetch_payload: expected files[] payload slot")
        context = event.get("context")
        if not isinstance(context, dict):
            raise ValueError("HubClient.fetch_payload: missing context.files[]")
        files = context.get("files")
        if not isinstance(files, list) or file_index >= len(files):
            raise ValueError("HubClient.fetch_payload: invalid files[] index")
        entry = dict(files[file_index])
        _clear_payload_refs(entry)
        entry["data"] = data
        entry["byteLength"] = len(data)
        files[file_index] = entry
        enriched["event"] = event
        return enriched

    async def _download_file_payload_chunks(self, entry: Dict[str, Any]) -> bytes:
        payload_ids, chunk_lengths = _payload_chunk_plan(entry)
        if not payload_ids:
            raise ValueError("HubClient.fetch_payload: no payloadIds on file entry")
        chunks: List[bytes] = []
        for chunk_idx, payload_id in enumerate(payload_ids):
            url = self._resolve_payload_url(payload_id)
            if not url:
                raise ValueError(
                    f"HubClient.fetch_payload: invalid payloadId {payload_id!r}"
                )
            expected = (
                chunk_lengths[chunk_idx]
                if chunk_idx < len(chunk_lengths)
                else None
            )
            chunks.append(
                await self._download_payload_bytes(url, expected)
            )
        expected_total = entry.get("byteLength")
        if not isinstance(expected_total, int) or expected_total < 0:
            expected_total = None
        return _reassemble_file_chunks(chunks, expected_total)

    async def fetch_payload(self, hub_message: Dict[str, Any]) -> Dict[str, Any]:
        """App-initiated GET for the next pending file; returns message with ``data``."""
        event = hub_message.get("event") or {}
        slot = _first_pending_payload_slot(event)
        if slot is None:
            return hub_message
        file_index = slot[1]
        files = (event.get("context") or {}).get("files") or []
        if not isinstance(files, list) or file_index >= len(files):
            raise ValueError("HubClient.fetch_payload: invalid files[] index")
        entry = files[file_index]
        if not isinstance(entry, dict):
            raise ValueError("HubClient.fetch_payload: invalid files[] entry")
        started_at = time.monotonic()
        data = await self._download_file_payload_chunks(entry)
        elapsed = max(time.monotonic() - started_at, 0.0)
        LOGGER.info(
            "Hub payload fetched id=%s event=%s fileIndex=%d bytes=%d elapsed=%.2fs",
            hub_message.get("id", ""),
            event.get("hub.event", ""),
            file_index,
            len(data),
            elapsed,
        )
        self._attach_file_payload_inplace(hub_message, file_index, data)
        return hub_message

    async def fetch_all_payloads(
        self, hub_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Download every pending payload (parallel pooled ``http.client`` GETs)."""
        event = hub_message.get("event") or {}
        slots = _list_pending_payload_slots(event)
        if not slots:
            return hub_message

        max_concurrent = HUB_CLIENT_HTTP_PAYLOAD_MAX_CONCURRENT
        if max_concurrent <= 0:
            max_concurrent = len(slots)
        else:
            max_concurrent = max(1, max_concurrent)
        sem = asyncio.Semaphore(max_concurrent)
        started_batch = time.monotonic()
        sample_url = self._resolve_payload_url(slots[0][3])
        total_slots = len(slots)
        progress_interval = HUB_CLIENT_HTTP_PAYLOAD_PROGRESS_INTERVAL
        completed_count = 0
        completed_bytes = 0
        progress_lock = asyncio.Lock()
        msg_id = hub_message.get("id", "")
        hub_event = event.get("hub.event", "")
        LOGGER.info(
            "Hub payload batch start id=%s event=%s chunks=%d concurrent=%d "
            "hub_endpoint=%s url_sample=%s",
            msg_id,
            hub_event,
            total_slots,
            max_concurrent,
            self._hub.hub_endpoint,
            sample_url,
        )

        async def _maybe_log_progress() -> None:
            nonlocal completed_count, completed_bytes
            if progress_interval <= 0:
                return
            if completed_count != total_slots and (
                completed_count % progress_interval != 0
            ):
                return
            elapsed = max(time.monotonic() - started_batch, 0.0)
            LOGGER.info(
                "Download id=%s event=%s completed=%d/%d "
                "bytes=%d elapsed=%.2fs",
                msg_id,
                hub_event,
                completed_count,
                total_slots,
                completed_bytes,
                elapsed,
            )

        async def fetch_one(
            slot: PayloadChunkSlot,
        ) -> Tuple[PayloadChunkSlot, bytes, float]:
            nonlocal completed_count, completed_bytes
            async with sem:
                _kind, file_index, chunk_index, payload_id, expected_length = slot
                url = self._resolve_payload_url(payload_id)
                if not url:
                    raise ValueError(
                        f"HubClient.fetch_payload: invalid payloadId {payload_id!r}"
                    )
                LOGGER.info(
                    "Hub payload GET start id=%s fileIndex=%s chunkIndex=%s "
                    "payloadId=%s url=%s",
                    msg_id,
                    file_index,
                    chunk_index,
                    payload_id[:16],
                    url,
                )
                slot_started = time.monotonic()
                try:
                    data = await self._download_payload_bytes(url, expected_length)
                except Exception as exc:
                    LOGGER.error(
                        "Hub payload GET failed id=%s fileIndex=%s chunkIndex=%s "
                        "payloadId=%s url=%s: %s",
                        msg_id,
                        file_index,
                        chunk_index,
                        payload_id[:16],
                        url,
                        exc,
                    )
                    raise
                elapsed = max(time.monotonic() - slot_started, 0.0)
                async with progress_lock:
                    completed_count += 1
                    completed_bytes += len(data)
                    await _maybe_log_progress()
                return slot, data, elapsed

        results = await asyncio.gather(
            *(fetch_one(slot) for slot in slots),
            return_exceptions=True,
        )
        failures: List[Tuple[str, BaseException]] = []
        for slot, result in zip(slots, results):
            if isinstance(result, BaseException):
                failures.append((slot[3], result))
        if failures:
            pid, first_exc = failures[0]
            first_url = self._resolve_payload_url(pid)
            LOGGER.error(
                "Hub payload batch failed id=%s event=%s hub_endpoint=%s "
                "failed=%d/%d first_payloadId=%s first_url=%s: %s",
                msg_id,
                hub_event,
                self._hub.hub_endpoint,
                len(failures),
                total_slots,
                pid[:16],
                first_url,
                first_exc,
            )
            raise first_exc

        chunks_by_file: Dict[int, List[Tuple[int, bytes]]] = {}
        max_slot_elapsed = 0.0
        for slot, data, elapsed in results:
            max_slot_elapsed = max(max_slot_elapsed, elapsed)
            file_index = slot[1]
            chunk_index = slot[2]
            chunks_by_file.setdefault(file_index, []).append((chunk_index, data))

        msg = hub_message
        total_bytes = 0
        files = (event.get("context") or {}).get("files") or []
        for file_index in sorted(chunks_by_file.keys()):
            chunk_pairs = sorted(chunks_by_file[file_index], key=lambda item: item[0])
            assembled = _reassemble_file_chunks(
                [data for _idx, data in chunk_pairs],
                _entry_file_byte_length(files[file_index])
                if isinstance(files, list)
                and file_index < len(files)
                and isinstance(files[file_index], dict)
                else None,
            )
            total_bytes += len(assembled)
            self._attach_file_payload_inplace(msg, file_index, assembled)
        batch_elapsed = max(time.monotonic() - started_batch, 0.0)
        LOGGER.info(
            "Hub payload batch done id=%s event=%s files=%d bytes=%d "
            "elapsed=%.2fs max_slot=%.2fs concurrent=%d",
            hub_message.get("id", ""),
            event.get("hub.event", ""),
            len(chunks_by_file),
            total_bytes,
            batch_elapsed,
            max_slot_elapsed,
            max_concurrent,
        )
        return msg

    async def _websocket_reader(self) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                self._note_ws_recv()
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await self._handle_websocket_text(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    LOGGER.warning(
                        "unexpected binary WebSocket message (%d bytes); "
                        "hub uses text JSON + payloadId",
                        len(msg.data or b""),
                    )
                elif msg.type == aiohttp.WSMsgType.PING:
                    # autoping=False when idle watchdog is on; reply ourselves.
                    try:
                        await self._ws.pong(msg.data)
                    except Exception as exc:
                        LOGGER.warning("Hub websocket pong failed: %s", exc)
                        self._request_ws_resubscribe(reason="ws_pong_failed")
                        break
                elif msg.type == aiohttp.WSMsgType.PONG:
                    continue
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    LOGGER.warning(
                        "Hub websocket protocol error close_code=%s exc=%r",
                        self._ws.close_code if self._ws else None,
                        self._ws.exception() if self._ws else None,
                    )
                    break
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.warning("websocket reader error: %s", exc)
        finally:
            if not self._closed:
                self._resubscribe_requested = True
                self._emit_connection_state("disconnected")

    async def _ws_watchdog_loop(self) -> None:
        """Detect silent Hub channel death and optionally probe with WS ping.

        Hub already sends protocol PINGs (~20s). If none arrive for
        ``ws_idle_timeout_s``, close the socket so ``_reconnect_loop``
        resubscribes. Between idle checks, send a client PING every
        ``ws_heartbeat_s`` when the channel has been quiet that long.
        """
        idle = float(self._options.ws_idle_timeout_s or 0.0)
        heartbeat = float(self._options.ws_heartbeat_s or 0.0)
        if idle <= 0:
            return
        poll = max(1.0, min(10.0, idle / 3.0))
        try:
            while not self._closed:
                await asyncio.sleep(poll)
                if self._closed:
                    break
                ws = self._ws
                if ws is None or ws.closed:
                    continue
                if self._last_ws_recv_monotonic <= 0:
                    continue
                now = time.monotonic()
                quiet = now - self._last_ws_recv_monotonic
                if quiet > idle:
                    LOGGER.warning(
                        "Hub websocket idle timeout quiet=%.1fs limit=%.1fs",
                        quiet,
                        idle,
                    )
                    self._resubscribe_requested = True
                    self._emit_connection_state(
                        "disconnected",
                        {"reason": "ws_idle_timeout", "quiet_s": quiet},
                    )
                    await self._stop_websocket(cancel_watchdog=False)
                    self._ws_watchdog_task = None
                    return
                if heartbeat > 0 and quiet >= heartbeat:
                    since_ping = now - self._last_ws_ping_monotonic
                    if since_ping >= heartbeat:
                        try:
                            await ws.ping()
                            self._last_ws_ping_monotonic = now
                        except Exception as exc:
                            LOGGER.warning(
                                "Hub websocket client ping failed: %s", exc
                            )
                            self._resubscribe_requested = True
                            self._emit_connection_state(
                                "disconnected",
                                {"reason": "ws_ping_failed"},
                            )
                            await self._stop_websocket(cancel_watchdog=False)
                            self._ws_watchdog_task = None
                            return
        except asyncio.CancelledError:
            raise

    async def _handle_websocket_text(self, event_data: str) -> None:
        try:
            hub_message = json.loads(event_data)
        except json.JSONDecodeError:
            LOGGER.warning("invalid JSON on websocket")
            return

        if hub_message.get("type") == "ping":
            await self._safe_send_str(
                json.dumps({"type": "pong", "timestamp": _utc_timestamp()}),
                reason="pong",
            )
            return

        self._process_parsed_text_message(hub_message)

    def _process_parsed_text_message(self, hub_message: Dict[str, Any]) -> None:
        if hub_message.get("hub.mode"):
            return

        event = hub_message.get("event")
        if not event:
            return
        if event.get("hub.event") == HEARTBEAT:
            return

        if hub_message.get("id") == self._last_published_message_id:
            return

        self._deliver_message(hub_message)

    def _deliver_message(self, hub_message: Dict[str, Any]) -> None:
        if self._on_message:
            self._on_message(hub_message)
        self._schedule_enqueue_message(hub_message)

    async def subscribe(self, *, emit_connecting: bool = True) -> int:
        topic = (self._session_cfg.topic or "").strip()
        if not topic:
            LOGGER.warning("subscribe: no topic defined")
            return 0
        if not self._token:
            LOGGER.warning("subscribe: no token available")
            return 0

        if emit_connecting:
            self._emit_connection_state("connecting")
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": f"Bearer {self._token}",
        }
        http = await self._get_http()
        try:
            async with http.post(
                self._hub.hub_endpoint,
                data=self._subscribe_form_data("subscribe"),
                headers=headers,
            ) as response:
                status = response.status
                if status == 202:
                    body = await response.json()
                    endpoint = body.get("hub.channel.endpoint")
                    if not endpoint:
                        LOGGER.error("subscribe: missing hub.channel.endpoint")
                        return status
                    self._subscribed = True
                    self._resubscribe_requested = False
                    await self._start_websocket(str(endpoint))
                    self._ensure_reconnect_task()
                    return status

                if status == 401:
                    LOGGER.warning("subscribe 401: refreshing token")
                    await self._refresh_access_token_after_401()
                else:
                    LOGGER.error("subscribe rejected HTTP %s", status)
                return status
        except Exception as exc:
            LOGGER.error("subscribe exception: %s", exc)
            return 0

    async def _refresh_access_token_after_401(self) -> bool:
        """Force re-auth after Hub HTTP 401. Returns True if a new token is set.

        Service providers use ``use_client_credentials`` (no browser). Interactive
        OIDC may open the browser again, matching subscribe's 401 path.
        """
        try:
            self._oidc_session = False
            self._token = ""
            auth = await self.authenticate()
            if auth.get("tokens_ready") and self._token:
                return True
            code = str(auth.get("code") or "").strip()
            if code:
                ok = await self.get_token(code)
                return bool(ok and self._token.strip())
            return bool(self._token.strip())
        except Exception as exc:
            LOGGER.error("token refresh after 401 failed: %s", exc)
            return False

    async def unsubscribe(self) -> None:
        LOGGER.info(
            "Hub unsubscribe called closed=%s subscribed=%s caller=\n%s",
            self._closed,
            self._subscribed,
            _short_caller_stack(),
        )
        self._subscribed = False
        self._resubscribe_requested = False
        if self._token:
            headers = {
                "Content-Type": "application/x-www-form-urlencoded",
                "Authorization": f"Bearer {self._token}",
            }
            http = await self._get_http()
            try:
                async with http.post(
                    self._hub.hub_endpoint,
                    data=self._subscribe_form_data("unsubscribe"),
                    headers=headers,
                ) as response:
                    if response.status == 202:
                        LOGGER.debug("unsubscribed from hub")
            except Exception as exc:
                LOGGER.warning("unsubscribe error: %s", exc)
        await self._stop_websocket()
        self._hub_channel_endpoint = ""
        self._emit_connection_state("disconnected")

    async def publish_binary_batch(
        self, hub_message: Dict[str, Any], file_bytes_list: List[bytes]
    ) -> Optional[int]:
        msg = coerce_binary_publish_to_files(dict(hub_message))
        msg["timestamp"] = msg.get("timestamp") or _utc_timestamp()
        msg["id"] = msg.get("id") or generate_message_id(
            self._options.message_id_prefix
        )
        self._last_published_message_id = msg["id"]

        if msg.get("subscriber.name") is None and self._session_cfg.subscriber_name:
            msg["subscriber.name"] = self._session_cfg.subscriber_name
        if msg.get("subscriber.product.name") is None and self._session_cfg.product_name:
            msg["subscriber.product.name"] = self._session_cfg.product_name
        if msg.get("subscriber.actor") is None and self._session_cfg.actors:
            msg["subscriber.actor"] = self._session_cfg.actors[0]

        event = msg.get("event")
        if isinstance(event, dict) and not event.get("hub.topic"):
            event["hub.topic"] = self._session_cfg.topic

        _apply_default_target_actor(msg, self._session_cfg.default_target_actor)

        msg = normalize_binary_batch_message_metadata_only(msg)
        event = msg.get("event") or {}
        files_meta = _context_files_from_event(event)
        file_parts: List[Tuple[bytes, str]] = []
        for idx, blob in enumerate(file_bytes_list):
            entry = files_meta[idx] if idx < len(files_meta) else {}
            mime = str(entry.get("mimeType") or "application/octet-stream").strip()
            file_parts.append((blob, mime or "application/octet-stream"))
        boundary = f"hub-batch-{generate_message_id(self._options.message_id_prefix)}"
        body = _build_binary_batch_related_body(boundary, json.dumps(msg), file_parts)
        content_type = (
            f'multipart/related; boundary="{boundary}"; type="application/dicom"'
        )

        http = await self._get_http()
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": content_type,
        }
        try:
            async with http.post(
                self._hub.hub_endpoint,
                data=body,
                headers=headers,
            ) as response:
                status = response.status
            if status == 401:
                LOGGER.warning("publish 401: refreshing token")
                if await self._refresh_access_token_after_401():
                    headers["Authorization"] = f"Bearer {self._token}"
                    async with http.post(
                        self._hub.hub_endpoint,
                        data=body,
                        headers=headers,
                    ) as response:
                        return response.status
            return status
        except Exception as exc:
            LOGGER.debug("publish_binary_batch error: %s", exc)
            return None

    async def publish(self, hub_message: Dict[str, Any]) -> Optional[int]:
        msg = dict(hub_message)
        msg["timestamp"] = msg.get("timestamp") or _utc_timestamp()
        msg["id"] = msg.get("id") or generate_message_id(
            self._options.message_id_prefix
        )
        self._last_published_message_id = msg["id"]

        if msg.get("subscriber.name") is None and self._session_cfg.subscriber_name:
            msg["subscriber.name"] = self._session_cfg.subscriber_name
        if msg.get("subscriber.product.name") is None and self._session_cfg.product_name:
            msg["subscriber.product.name"] = self._session_cfg.product_name
        if msg.get("subscriber.actor") is None and self._session_cfg.actors:
            msg["subscriber.actor"] = self._session_cfg.actors[0]

        event = msg.get("event")
        if isinstance(event, dict) and not event.get("hub.topic"):
            event["hub.topic"] = self._session_cfg.topic

        _apply_default_target_actor(msg, self._session_cfg.default_target_actor)

        msg = coerce_binary_publish_to_files(msg)
        if message_needs_binary_batch_publish(msg):
            file_bytes_list = extract_binary_batch_file_bytes(msg)
            return await self.publish_binary_batch(msg, file_bytes_list)

        http = await self._get_http()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._token}",
        }
        try:
            async with http.post(
                self._hub.hub_endpoint,
                json=msg,
                headers=headers,
            ) as response:
                status = response.status
            if status == 401:
                LOGGER.warning("publish 401: refreshing token")
                if await self._refresh_access_token_after_401():
                    headers["Authorization"] = f"Bearer {self._token}"
                    async with http.post(
                        self._hub.hub_endpoint,
                        json=msg,
                        headers=headers,
                    ) as response:
                        return response.status
            return status
        except Exception as exc:
            LOGGER.debug("publish error: %s", exc)
            return None

    async def request(
        self,
        *,
        subscriber: str,
        topic: Optional[str] = None,
        data_type: Optional[str] = None,
        actor: Optional[str] = None,
        target_actor: Optional[str] = None,
        product_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        subscriber = (subscriber or "").strip()
        if not subscriber:
            raise ValueError('request: "subscriber.name" is required')
        if not self._token.strip():
            raise ValueError(
                "request: token required (authenticate and get_token first)"
            )

        hub_endpoint = self._hub.hub_endpoint.rstrip("/")
        url = hub_endpoint
        body: Dict[str, Any] = {
            "subscriber.name": subscriber,
            "id": generate_message_id(self._options.message_id_prefix),
            "timestamp": _utc_timestamp(),
        }
        resolved_topic = (topic or self._session_cfg.topic or "").strip()
        body["event"] = build_hub_request_event(
            data_type=data_type,
            topic=resolved_topic or None,
        )
        if actor and str(actor).strip():
            body["subscriber.actor"] = str(actor).strip()
        wire_target = resolve_target_actor_for_wire(target_actor)
        if wire_target is None and self._session_cfg.default_target_actor:
            wire_target = resolve_target_actor_for_wire(
                self._session_cfg.default_target_actor
            )
        if wire_target:
            body["target.actor"] = wire_target
        wire_product = resolve_target_product_name_for_wire(product_name)
        if wire_product:
            body["target.product.name"] = wire_product

        http = await self._get_http()
        async with http.post(
            url,
            json=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._token}",
            },
        ) as response:
            content_type = response.headers.get("Content-Type", "")
            if "application/json" in content_type:
                try:
                    data = await response.json()
                except Exception:
                    data = ""
            else:
                data = await response.text()
            return {
                "ok": 200 <= response.status < 300,
                "status": response.status,
                "data": data,
            }

    def send_hub_request_response(
        self,
        correlation_id: str,
        data_type: str,
        data: Any,
        topic: Optional[str] = None,
    ) -> None:
        if not self._ws or self._ws.closed:
            LOGGER.warning("send_hub_request_response: websocket not open")
            return
        dt = normalize_data_type(data_type)
        if not dt:
            LOGGER.error(
                "send_hub_request_response requires a non-empty dataType"
            )
            return

        event_name = response_event_for(dt)
        response: Dict[str, Any] = {
            "timestamp": _utc_timestamp(),
            "id": generate_message_id(self._options.message_id_prefix),
            "subscriber.name": self._session_cfg.subscriber_name or None,
            "subscriber.product.name": self._session_cfg.product_name or None,
            "event": {
                "hub.topic": topic or self._session_cfg.topic,
                "hub.event": event_name,
                "context": {
                    "id": correlation_id,
                    "dataType": dt,
                    "data": data,
                },
            },
        }
        if self._session_cfg.actors:
            response["actor"] = self._session_cfg.actors[0]
        self._schedule_ws_send_str(
            json.dumps(response), reason=event_name or "hub-response"
        )

    async def _reconnect_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(RECONNECT_INTERVAL_SEC)
            if (
                self._resubscribe_requested
                and self._subscribed
                and self._options.auto_reconnect
            ):
                LOGGER.debug("attempting resubscribe")
                self._emit_connection_state("reconnecting")
                self._resubscribe_requested = False
                status = await self.subscribe(emit_connecting=False)
                if status == 202:
                    self._reconnect_fail_streak = 0
                else:
                    self._resubscribe_requested = True
                    self._reconnect_fail_streak += 1
                    if self._reconnect_fail_streak >= RECONNECT_ERROR_THRESHOLD:
                        self._emit_connection_state(
                            "error",
                            {
                                "reason": "reconnect_failed",
                                "status": status,
                                "attempts": self._reconnect_fail_streak,
                            },
                        )

    async def close(self, *, hub_unsubscribe: bool = True) -> None:
        """Release WebSocket and HTTP. Hub unsubscribe is optional (Slicer stays subscribed)."""
        LOGGER.info(
            "Hub close called closed=%s hub_unsubscribe=%s caller=\n%s",
            self._closed,
            hub_unsubscribe,
            _short_caller_stack(),
        )
        self._closed = True
        if self._ws_watchdog_task:
            self._ws_watchdog_task.cancel()
            try:
                await self._ws_watchdog_task
            except asyncio.CancelledError:
                pass
            self._ws_watchdog_task = None
        if self._reconnect_task:
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass
            self._reconnect_task = None
        if hub_unsubscribe:
            await self.unsubscribe()
        else:
            await self._stop_websocket()
            self._emit_connection_state("disconnected")
        if self._owns_http and self._http:
            await self._http.close()
            self._http = None


def hub_event_name(message: Dict[str, Any]) -> str:
    event = message.get("event") or {}
    name = event.get("hub.event")
    return name.lower() if isinstance(name, str) else ""


def request_context(message: Dict[str, Any]) -> Dict[str, Any]:
    event = message.get("event") or {}
    context = event.get("context")
    if isinstance(context, dict):
        return context
    return {}
