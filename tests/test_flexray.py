"""Unit tests for FleXray option parsing and RESULT formatting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FLEXRAY_DIR = ROOT / "flexray"
for path in (str(FLEXRAY_DIR), str(ROOT), str(ROOT / "runtime")):
    if path not in sys.path:
        sys.path.insert(0, path)

import flexray as fxr  # noqa: E402
import docker_runner as runner  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_flexray_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "FLEXRAY_QUALITY",
        "FLEXRAY_THRESHOLD",
        "FLEXRAY_DEVICE",
        "FLEXRAY_GPUS",
        "FLEXRAY_DOCKER_IMAGE",
        "FLEXRAY_MODEL_ROOT",
        "FLEXRAY_MEMBER",
    ):
        monkeypatch.delenv(name, raising=False)


def test_inference_options_defaults() -> None:
    options = fxr._inference_options()
    assert options["model"] == "flux0375"
    assert options["quality"] == "low"
    assert options["threshold"] == 0.5
    assert options["preprocess"] == fxr.PREPROCESS_VERSION
    assert options["weights_revision"] == fxr.WEIGHTS_REVISION


def test_quality_from_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLEXRAY_QUALITY", "normal")
    message = {"event": {"context": {"quality": "high"}}}
    assert fxr._quality_from_message(message) == "high"
    options = fxr._inference_options(message)
    assert options["quality"] == "high"
    assert options["model"] == "ensemble"


def test_quality_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLEXRAY_QUALITY", "xhigh")
    assert fxr._quality_from_message() == "xhigh"
    assert fxr._inference_options()["model"] == "ensemble"


def test_invalid_quality_falls_back() -> None:
    message = {"event": {"context": {"quality": "ultra"}}}
    assert fxr._quality_from_message(message) == "low"


def test_threshold_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLEXRAY_THRESHOLD", "0.7")
    assert fxr._threshold() == 0.7
    assert fxr._inference_options()["threshold"] == 0.7


def test_final_status_line() -> None:
    assert fxr.FINAL_STATUS_LINE == "Segmentation complete"
    assert fxr.PRODUCT_NAME == "FLEXRAY"


def test_result_status_line(tmp_path: Path) -> None:
    seg = tmp_path / "segmentation.seg.dcm"
    seg.write_bytes(b"DICM")
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "model": "flux0375",
                "quality": "low",
                "segment_count": 4,
                "threshold": 0.5,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    line = fxr._result_status_line(meta, seg)
    assert line.startswith("RESULT: ")
    data = json.loads(line[len("RESULT: ") :])
    assert data["seg"] == "segmentation.seg.dcm"
    assert data["model"] == "flux0375"
    assert data["quality"] == "low"
    assert data["segment_count"] == 4


def test_resolve_input_image(tmp_path: Path) -> None:
    assert fxr._resolve_input_image(tmp_path) is None
    nested = tmp_path / "sub"
    nested.mkdir()
    dicom = nested / "image.dcm"
    dicom.write_bytes(b"DICM")
    assert fxr._resolve_input_image(tmp_path) == dicom


def test_docker_runner_quality_and_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    assert runner.quality_value() == "low"
    assert runner.quality_value("normal") == "normal"
    assert runner.quality_value("nope") == "low"
    monkeypatch.setenv("FLEXRAY_THRESHOLD", "0.25")
    assert runner.threshold_value() == 0.25
