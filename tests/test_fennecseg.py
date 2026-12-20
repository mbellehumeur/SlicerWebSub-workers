"""Unit tests for FennecSeg model parsing, catalog, TSV paths, and Hub contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FENNECSEG_DIR = ROOT / "fennecseg"
for path in (str(FENNECSEG_DIR), str(ROOT), str(ROOT / "runtime"), str(ROOT / "control")):
    if path not in sys.path:
        sys.path.insert(0, path)

# Other product tests import a sibling docker_runner under the same module name.
_saved_docker_runner = sys.modules.pop("docker_runner", None)

import fennecseg as fs  # noqa: E402
import docker_runner as runner  # noqa: E402
from control.registry import get_product  # noqa: E402

if _saved_docker_runner is not None:
    sys.modules["docker_runner"] = _saved_docker_runner
else:
    sys.modules.pop("docker_runner", None)

EXPECTED_MODELS = (
    "abdomen14",
    "thorax7",
    "vessels14",
    "spine26",
    "ribs26",
    "skeleton11",
    "muscles10",
    "organs9",
    "limbs28",
)
EXPECTED_BODY_PARTS = {
    "abdomen14": ["Abdomen"],
    "thorax7": ["Chest"],
    "vessels14": ["Chest", "Abdomen"],
    "spine26": ["Spine"],
    "ribs26": ["Chest"],
    "skeleton11": ["WHOLEBODY"],
    "muscles10": ["Pelvis"],
    "organs9": ["WHOLEBODY"],
    "limbs28": ["Extremity"],
}


@pytest.fixture(autouse=True)
def _clear_fennecseg_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "FENNECSEG_MODEL",
        "FENNECSEG_MODELS",
        "FENNECSEG_DEVICE",
        "FENNECSEG_GPUS",
        "FENNECSEG_DOCKER_IMAGE",
        "FENNECSEG_DOCKER_SHM_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)
    runner.load_models_catalog.cache_clear()


def test_parse_models_array() -> None:
    message = {"event": {"context": {"models": ["abdomen14", "thorax7"]}}}
    assert fs._parse_models_list(message) == ["abdomen14", "thorax7"]


def test_parse_singular_model_aliases() -> None:
    for key in ("model", "Model", "modelId", "model_id"):
        message = {"event": {"context": {key: "thorax7"}}}
        assert fs._parse_models_list(message) == ["thorax7"]


def test_parse_models_merges_singular_and_dedupes() -> None:
    message = {
        "event": {
            "context": {
                "models": ["abdomen14", {"id": "thorax7"}, "abdomen14"],
                "model": "ribs26",
            }
        }
    }
    assert fs._parse_models_list(message) == ["abdomen14", "thorax7", "ribs26"]


def test_parse_models_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FENNECSEG_MODELS", "spine26,muscles10")
    assert fs._parse_models_list({"event": {"context": {}}}) == [
        "spine26",
        "muscles10",
    ]


def test_missing_models_raises() -> None:
    with pytest.raises(ValueError, match="missing event.context.models"):
        fs._parse_models_list({"event": {"context": {}}})


def test_unknown_model_raises() -> None:
    message = {"event": {"context": {"models": ["dental39"]}}}
    with pytest.raises(ValueError, match="unknown FennecSeg model"):
        fs._parse_models_list(message)


def test_inference_options_dicom_includes_seg_meta() -> None:
    options = fs._inference_options("abdomen14", dicom_out=True)
    assert options["model"] == "abdomen14"
    assert options["preprocess"] == fs.PREPROCESS_VERSION
    assert options["weights_revision"] == fs.WEIGHTS_REVISION
    assert options["library_commit"] == fs.LIBRARY_COMMIT
    assert options["dicom_out"] is True
    assert options["seg_meta"] == "structures-tsv-v2"


def test_inference_options_nifti_omits_seg_meta() -> None:
    options = fs._inference_options("thorax7", dicom_out=False)
    assert options["dicom_out"] is False
    assert "seg_meta" not in options


def test_final_status_and_product() -> None:
    assert fs.FINAL_STATUS_LINE == "Job complete"
    assert fs.PRODUCT_NAME == "FENNECSEG"
    assert fs.HANDLERS.on_dicom_send is fs.on_dicom_send
    assert fs.HANDLERS.on_nifti_send is fs.on_nifti_send
    assert fs.HANDLERS.on_try_cache_before_download is fs.on_try_cache_before_download


def test_publish_filter_dicom_drops_nifti() -> None:
    files = [
        Path("abdomen14.seg.dcm"),
        Path("abdomen14_seg.nii.gz"),
        Path("structures.tsv"),
    ]
    kept = fs._files_for_publish_as(files, "dicom-send")
    assert [p.name for p in kept] == ["abdomen14.seg.dcm"]
    kept_nifti = fs._files_for_publish_as(files, "nifti-send")
    assert [p.name for p in kept_nifti] == ["abdomen14_seg.nii.gz"]


def test_catalog_completeness() -> None:
    catalog = runner.load_models_catalog()
    assert tuple(sorted(catalog)) == tuple(sorted(EXPECTED_MODELS))
    data = json.loads((FENNECSEG_DIR / "models.json").read_text(encoding="utf-8"))
    assert data["hubRevision"] == fs.WEIGHTS_REVISION
    assert data["libraryCommit"] == fs.LIBRARY_COMMIT
    for model_id in EXPECTED_MODELS:
        entry = catalog[model_id]
        assert entry["name"] == model_id
        assert entry["modalities"] == ["CT"]
        assert entry["category"] == "Segmentation"
        assert entry["bodyParts"] == EXPECTED_BODY_PARTS[model_id]
        assert entry["label"]
        assert entry["description"]
        segments = entry["segments"]
        assert isinstance(segments, list) and segments
        assert len(segments) == len(set(segments))
        assert runner.canonicalize_model_id(model_id) == model_id


def test_structures_tsv_paths_and_labels() -> None:
    catalog = runner.load_models_catalog()
    for model_id, entry in catalog.items():
        tsv = FENNECSEG_DIR / "docker" / f"structures_{model_id}.tsv"
        assert tsv.is_file(), tsv
        text = tsv.read_text(encoding="utf-8")
        assert text.startswith("index\tname\n")
        rows = [
            line.split("\t")
            for line in text.strip().splitlines()[1:]
            if line.strip()
        ]
        assert [int(index) for index, _name in rows] == list(
            range(1, len(entry["segments"]) + 1)
        )
        assert [name for _index, name in rows] == entry["segments"]
        fallback = fs._structures_tsv_for_model(Path("/tmp/missing-job"), model_id)
        assert fallback == tsv


def test_structures_tsv_prefers_docker_out(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    docker_tsv = runner.model_docker_out(job_dir, "abdomen14")
    docker_tsv.mkdir(parents=True)
    written = docker_tsv / "structures.tsv"
    written.write_text("index\tname\n1\tliver\n", encoding="utf-8")
    found = fs._structures_tsv_for_model(job_dir, "abdomen14")
    assert found == written


def test_info_json_contract() -> None:
    info = json.loads(
        (FENNECSEG_DIR / "fennecseg.info.json").read_text(encoding="utf-8")
    )
    assert info["id"] == "fennecseg"
    assert info["product"] == "FENNECSEG"
    assert info["title"] == "FennecSeg"
    assert info["license"] == "Apache-2.0"
    assert info["hubEvent"] == "dicom-send"
    assert info["localCapable"] is True
    assert "Research use only" in info["licenseRestriction"]
    assert "arXiv:2611.38223" in info["cite"]


def test_control_panel_lists_fennecseg_startable() -> None:
    product = get_product("fennecseg")
    assert product is not None
    assert product.product == "FENNECSEG"
    assert product.startable is True
    assert product.entry_script is not None
    assert product.entry_script.name == "fennecseg_docker.py"
