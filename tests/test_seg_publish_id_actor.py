"""SEG result dicom-send targets Image Display actors (``target.actor=ID``)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
CLIENT_SRC = ROOT / "python_client" / "src"
for path in (str(RUNTIME), str(CLIENT_SRC), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from provider_runtime import (  # noqa: E402
    TARGET_ACTOR_IMAGE_DISPLAY,
    build_dicom_send_publish_message,
    build_seg_dicom_send_publish_message,
)


def test_target_actor_image_display_constant() -> None:
    assert TARGET_ACTOR_IMAGE_DISPLAY == "ID"


def test_build_seg_dicom_send_targets_id_actor(tmp_path: Path) -> None:
    seg = tmp_path / "segmentation.seg.dcm"
    seg.write_bytes(b"DICM" + b"\x00" * 128)
    msg = build_seg_dicom_send_publish_message("USER-1", str(seg))
    assert msg["event"]["hub.event"] == "dicom-send"
    assert msg["event"]["hub.topic"] == "USER-1"
    assert msg.get("target.actor") == "ID"
    assert "target.subscriber.name" not in msg
    files = msg["event"]["context"]["files"]
    assert len(files) == 1
    assert files[0]["fileName"] == "segmentation.seg.dcm"
    assert files[0]["byteLength"] == seg.stat().st_size


def test_subscriber_pin_suppresses_target_actor(tmp_path: Path) -> None:
    seg = tmp_path / "seg.dcm"
    seg.write_bytes(b"DICM")
    msg = build_dicom_send_publish_message(
        "USER-1",
        str(seg),
        target_subscriber_name="OHIF-abc",
        target_actor="ID",
    )
    assert msg.get("target.subscriber.name") == "OHIF-abc"
    assert "target.actor" not in msg
