"""Unit tests for TANGERINE option parsing and RESULT formatting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TANGERINE_DIR = ROOT / "tangerine"
for path in (str(TANGERINE_DIR), str(ROOT), str(ROOT / "runtime")):
    if path not in sys.path:
        sys.path.insert(0, path)

import tangerine as tg  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_tangerine_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "TANGERINE_EMBEDDING_TYPE",
        "TANGERINE_INPUT_SIZE",
        "TANGERINE_WEIGHTS",
        "TANGERINE_DEVICE",
        "TANGERINE_GPUS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_inference_options_defaults() -> None:
    options = tg._inference_options()
    assert options["model"] == "tangerine"
    assert options["embedding_type"] == "pre_logits"
    assert options["input_size"] == 256
    assert options["preprocess"] == tg.PREPROCESS_VERSION


def test_embedding_type_from_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TANGERINE_EMBEDDING_TYPE", "pooled")
    message = {
        "event": {
            "context": {"embeddingType": "class"},
        }
    }
    assert tg._embedding_type_from_message(message) == "class"
    assert tg._inference_options(message)["embedding_type"] == "class"


def test_embedding_type_normalized_concat_alias() -> None:
    message = {"event": {"context": {"embedding_type": "normalized_concat"}}}
    assert tg._embedding_type_from_message(message) == "pre_logits"


def test_result_status_line_compact(tmp_path: Path) -> None:
    payload = {
        "model": "tangerine",
        "embedding_type": "pre_logits",
        "dim": 3,
        "embedding": [3.0, 4.0, 0.0],
        "norm": 5.0,
        "input": "volume.nii.gz",
    }
    path = tmp_path / "embeddings.json"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    line = tg._result_status_line(path)
    assert line.startswith("RESULT: ")
    data = json.loads(line[len("RESULT: ") :])
    assert data["model"] == "tangerine"
    assert data["embedding_type"] == "pre_logits"
    assert data["dim"] == 3
    assert data["embedding"] == [3.0, 4.0, 0.0]
    assert data["norm"] == 5.0


def test_result_status_line_computes_norm(tmp_path: Path) -> None:
    payload = {
        "model": "tangerine",
        "embedding_type": "class",
        "embedding": [3.0, 4.0],
    }
    path = tmp_path / "embeddings.json"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    data = json.loads(tg._result_status_line(path)[len("RESULT: ") :])
    assert data["dim"] == 2
    assert data["norm"] == 5.0


def test_resolve_input_nifti(tmp_path: Path) -> None:
    assert tg._resolve_input_nifti(tmp_path) is None
    nested = tmp_path / "sub"
    nested.mkdir()
    nifti = nested / "volume.nii.gz"
    nifti.write_bytes(b"niitest")
    assert tg._resolve_input_nifti(tmp_path) == nifti
