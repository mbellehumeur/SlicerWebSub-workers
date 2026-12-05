"""Unit tests for IMPACTSeg option parsing and RESULT formatting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IMPACTSEG_DIR = ROOT / "impactseg"
for path in (str(IMPACTSEG_DIR), str(ROOT), str(ROOT / "runtime")):
    if path not in sys.path:
        sys.path.insert(0, path)

import impactseg as ims  # noqa: E402
import docker_runner as runner  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_impactseg_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "IMPACTSEG_MODEL",
        "IMPACTSEG_ENSEMBLE",
        "IMPACTSEG_DEVICE",
        "IMPACTSEG_GPUS",
        "IMPACTSEG_DOCKER_IMAGE",
        "IMPACTSEG_DOCKER_SHM_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)


def test_inference_options_defaults() -> None:
    options = ims._inference_options()
    assert options["impactseg_model"] == "fine-3d"
    assert options["ensemble"] == 5
    assert options["model"] == "fine-3d-e5"
    assert options["preprocess"] == ims.PREPROCESS_VERSION
    assert options["weights_revision"] == ims.WEIGHTS_REVISION


def test_model_from_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPACTSEG_MODEL", "fine-2.5d")
    message = {"event": {"context": {"model": "coarse"}}}
    assert ims._model_from_message(message) == "coarse-3d"
    options = ims._inference_options(message)
    assert options["impactseg_model"] == "coarse-3d"
    assert options["ensemble"] == 1
    assert options["model"] == "coarse-3d-e1"


def test_model_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPACTSEG_MODEL", "fine-2.5d")
    assert ims._model_from_message() == "fine-2.5d"
    assert ims._inference_options()["model"] == "fine-2.5d-e5"


def test_coarse_alias() -> None:
    message = {"event": {"context": {"model": "coarse"}}}
    assert ims._model_from_message(message) == "coarse-3d"
    message = {"event": {"context": {"model": "coarse-3d"}}}
    assert ims._model_from_message(message) == "coarse-3d"


def test_invalid_model_falls_back() -> None:
    message = {"event": {"context": {"model": "ultra"}}}
    assert ims._model_from_message(message) == "fine-3d"


def test_ensemble_from_context_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPACTSEG_ENSEMBLE", "5")
    assert ims._ensemble_from_message() == 5
    message = {"event": {"context": {"ensemble": "1", "model": "fine-3d"}}}
    assert ims._ensemble_from_message(message) == 1
    options = ims._inference_options(message)
    assert options["model"] == "fine-3d-e1"


def test_coarse_forces_ensemble_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPACTSEG_ENSEMBLE", "5")
    message = {"event": {"context": {"model": "coarse", "ensemble": "5"}}}
    assert ims._ensemble_from_message(message) == 1
    assert ims._inference_options(message)["model"] == "coarse-3d-e1"


def test_final_status_line() -> None:
    assert ims.FINAL_STATUS_LINE == "Segmentation complete"
    assert ims.PRODUCT_NAME == "IMPACTSEG"


def test_result_status_line(tmp_path: Path) -> None:
    seg = tmp_path / "segmentation.seg.dcm"
    seg.write_bytes(b"DICM")
    options = {
        "model": "fine-3d-e1",
        "impactseg_model": "fine-3d",
        "ensemble": 1,
    }
    line = ims._result_status_line(options, [seg])
    assert line.startswith("RESULT: ")
    data = json.loads(line[len("RESULT: ") :])
    assert data["seg"] == "segmentation.seg.dcm"
    assert data["model"] == "fine-3d"
    assert data["ensemble"] == 1
    assert data["cache_model"] == "fine-3d-e1"


def test_structures_tsv_paths() -> None:
    fine = ims._structures_tsv_for_model("fine-3d")
    coarse = ims._structures_tsv_for_model("coarse-3d")
    assert fine.name == "structures_fine.tsv"
    assert coarse.name == "structures_coarse.tsv"
    assert fine.is_file()
    assert coarse.is_file()
    fine_text = fine.read_text(encoding="utf-8")
    assert "index\tname" in fine_text
    assert "liver" in fine_text
    assert "cochlea_left" not in fine_text
    coarse_text = coarse.read_text(encoding="utf-8")
    assert "spinal_cord" in coarse_text


def test_resolve_input_nifti(tmp_path: Path) -> None:
    assert ims._resolve_input_nifti(tmp_path) is None
    nifti = tmp_path / "volume.nii.gz"
    nifti.write_bytes(b"NIFTI")
    assert ims._resolve_input_nifti(tmp_path) == nifti


def test_docker_runner_model_and_ensemble(monkeypatch: pytest.MonkeyPatch) -> None:
    assert runner.model_value() == "fine-3d"
    assert runner.model_value("fine-2.5d") == "fine-2.5d"
    assert runner.model_value("coarse") == "coarse-3d"
    assert runner.model_value("coarse-3d") == "coarse-3d"
    assert runner.model_value("nope") == "fine-3d"
    assert runner.ensemble_value(5, model="fine-3d") == 5
    assert runner.ensemble_value(5, model="coarse-3d") == 1
    assert runner.ensemble_value(None, model="fine-3d") == 5
    assert runner.ensemble_value(1, model="fine-3d") == 1
