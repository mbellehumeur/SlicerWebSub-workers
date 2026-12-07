"""Build and publish LiveSync ``scene-update`` Hub messages (HubBlobs + Snapshot).

Wire format matches WebXR Image Display consumers. Binary HubBlobs ride
``SlicerHubClient.publish`` → ``publish_binary_batch`` via the ``scene``
event-name prefix already registered in ``hub_client``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

LOGGER = logging.getLogger("livesync")

SCENE_UPDATE = "scene-update"


def hash_blob(raw: bytes) -> str:
    return "sha256-" + hashlib.sha256(raw).hexdigest()


def blob_bin_filename(key: str) -> str:
    if key.endswith(".bin"):
        return key
    return f"{key}.bin"


def build_hub_blobs_scene_update(
    topic: str,
    blob_parts: Sequence[Tuple[str, bytes]],
) -> Dict[str, Any]:
    """Message 1 — multipart binary geometry (``livesync.event = HubBlobs``)."""
    files: List[Dict[str, Any]] = []
    for key_or_name, raw in blob_parts:
        raw_bytes = bytes(raw)
        key = key_or_name
        if key.endswith(".bin"):
            file_name = key
        elif key.startswith("sha256-"):
            file_name = blob_bin_filename(key)
        else:
            file_name = key if key.endswith(".bin") else f"{key}.bin"
        files.append(
            {
                "fileName": file_name,
                "mimeType": "application/octet-stream",
                "role": "blob",
                "label": "livescene-blob",
                "byteLength": len(raw_bytes),
                "data": raw_bytes,
            }
        )
    return {
        "event": {
            "hub.topic": topic,
            "hub.event": SCENE_UPDATE,
            "context": {
                "files": files,
                "livesync": {"event": "HubBlobs"},
            },
        }
    }


def build_snapshot_scene_update(
    topic: str,
    scene_doc: Mapping[str, Any],
) -> Dict[str, Any]:
    """Message 2 — JSON scene graph (``livesync.event = Snapshot``)."""
    scene = dict(scene_doc)
    scene.setdefault("mrson", 0)
    scene.setdefault("blobBase", "blobs/")
    if "nodes" not in scene or not isinstance(scene["nodes"], dict):
        scene["nodes"] = {}
    return {
        "event": {
            "hub.topic": topic,
            "hub.event": SCENE_UPDATE,
            "context": [
                {
                    "key": "livesync",
                    "resource": {
                        "event": "Snapshot",
                        "scene": scene,
                    },
                }
            ],
        }
    }


def load_scene_and_blobs(
    scene_dir: Path,
) -> Tuple[Dict[str, Any], List[Tuple[str, bytes]]]:
    """Load ``scene.json`` + ``blobs/sha256-*.bin`` from a tools output dir."""
    import json

    scene_dir = Path(scene_dir)
    scene_path = scene_dir / "scene.json"
    if not scene_path.is_file():
        raise FileNotFoundError(f"scene.json not found: {scene_path}")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    if not isinstance(scene, dict):
        raise RuntimeError("scene.json must be an object")

    blobs_dir = scene_dir / "blobs"
    parts: List[Tuple[str, bytes]] = []
    if blobs_dir.is_dir():
        for path in sorted(blobs_dir.glob("sha256-*.bin")):
            raw = path.read_bytes()
            key = path.name[: -len(".bin")] if path.name.endswith(".bin") else path.name
            # Verify content hash matches filename stem
            expected = hash_blob(raw)
            if key != expected:
                LOGGER.warning(
                    "blob filename %s does not match content hash %s",
                    path.name,
                    expected,
                )
            parts.append((key, raw))
    return scene, parts


def count_mesh_nodes(scene_doc: Mapping[str, Any]) -> int:
    nodes = scene_doc.get("nodes")
    if not isinstance(nodes, dict):
        return 0
    return sum(
        1
        for node in nodes.values()
        if isinstance(node, dict) and node.get("type") == "mesh"
    )


async def publish_scene_update(
    client: Any,
    hub_message: Mapping[str, Any],
) -> Optional[int]:
    """Publish one scene-update (JSON Snapshot or binary HubBlobs)."""
    return await client.publish(dict(hub_message))


async def publish_hub_blobs_then_snapshot(
    client: Any,
    topic: str,
    scene_doc: Mapping[str, Any],
    blob_parts: Sequence[Tuple[str, bytes]],
) -> Tuple[Optional[int], Optional[int]]:
    """Publish HubBlobs first, then Snapshot (required order)."""
    blobs_msg = build_hub_blobs_scene_update(topic, blob_parts)
    snap_msg = build_snapshot_scene_update(topic, scene_doc)
    status_blobs = await publish_scene_update(client, blobs_msg)
    status_snap = await publish_scene_update(client, snap_msg)
    return status_blobs, status_snap


def publish_hub_blobs_then_snapshot_sync(
    *,
    client: Any,
    loop: asyncio.AbstractEventLoop,
    topic: str,
    scene_doc: Mapping[str, Any],
    blob_parts: Sequence[Tuple[str, bytes]],
    timeout: float = 300.0,
) -> Tuple[Optional[int], Optional[int]]:
    """Thread-safe wrapper for product ``on_dicom_send`` handlers."""
    future = asyncio.run_coroutine_threadsafe(
        publish_hub_blobs_then_snapshot(
            client, topic, scene_doc, blob_parts
        ),
        loop,
    )
    return future.result(timeout=timeout)


def publish_scene_dir_sync(
    *,
    client: Any,
    loop: asyncio.AbstractEventLoop,
    topic: str,
    scene_dir: Union[str, Path],
    timeout: float = 300.0,
) -> Tuple[Optional[int], Optional[int], int]:
    """Load tools output dir and publish HubBlobs + Snapshot.

    Returns ``(blobs_http, snapshot_http, mesh_count)``.
    """
    scene, parts = load_scene_and_blobs(Path(scene_dir))
    mesh_count = count_mesh_nodes(scene)
    if mesh_count == 0:
        raise RuntimeError("scene.json has no mesh nodes")
    if not parts:
        raise RuntimeError("no sha256-*.bin blobs next to scene.json")
    status_blobs, status_snap = publish_hub_blobs_then_snapshot_sync(
        client=client,
        loop=loop,
        topic=topic,
        scene_doc=scene,
        blob_parts=parts,
        timeout=timeout,
    )
    return status_blobs, status_snap, mesh_count
