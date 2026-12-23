"""Unit tests for nnU-Net hub catalog parsing and Hub contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NNUNET_DIR = ROOT / "nnunet"
for path in (str(NNUNET_DIR), str(ROOT), str(ROOT / "runtime"), str(ROOT / "control")):
    if path not in sys.path:
        sys.path.insert(0, path)

_saved_docker_runner = sys.modules.pop("docker_runner", None)

import nnunet as nnunet_worker  # noqa: E402
import docker_runner as runner  # noqa: E402
from control.registry import get_product  # noqa: E402

if _saved_docker_runner is not None:
    sys.modules["docker_runner"] = _saved_docker_runner
else:
    sys.modules.pop("docker_runner", None)


@pytest.fixture(autouse=True)
def _clear_nnunet_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "NNUNET_MODEL",
        "NNUNET_MODELS",
        "NNUNET_DEVICE",
        "NNUNET_GPUS",
        "NNUNET_DOCKER_IMAGE",
        "NNUNET_DOCKER_SHM_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)
    runner.load_models_catalog.cache_clear()
    runner.load_catalog_file.cache_clear()
    runner.deferred_multi_channel_ids.cache_clear()


def test_parse_models_array() -> None:
    message = {"event": {"context": {"models": ["msd-spleen", "kits2019"]}}}
    assert nnunet_worker._parse_models_list(message) == ["msd-spleen", "kits2019"]


def test_parse_singular_model_aliases() -> None:
    for key in ("model", "Model", "modelId", "model_id"):
        message = {"event": {"context": {key: "kits2019"}}}
        assert nnunet_worker._parse_models_list(message) == ["kits2019"]


def test_parse_models_merges_singular_and_dedupes() -> None:
    message = {
        "event": {
            "context": {
                "models": ["msd-spleen", {"id": "kits2019"}, "msd-spleen"],
                "model": "segthor",
            }
        }
    }
    assert nnunet_worker._parse_models_list(message) == [
        "msd-spleen",
        "kits2019",
        "segthor",
    ]


def test_underscore_alias_canonicalizes() -> None:
    assert runner.canonicalize_model_id("msd_spleen") == "msd-spleen"


def test_missing_models_raises() -> None:
    with pytest.raises(ValueError, match="missing event.context.models"):
        nnunet_worker._parse_models_list({"event": {"context": {}}})


def test_unknown_model_raises() -> None:
    message = {"event": {"context": {"models": ["not-a-model"]}}}
    with pytest.raises(ValueError, match="unknown nnU-Net model"):
        nnunet_worker._parse_models_list(message)


def test_multi_channel_model_rejected() -> None:
    with pytest.raises(ValueError, match="not in the v1 catalog"):
        runner.validate_model("brats2021")


def test_inference_options_dicom_includes_seg_meta() -> None:
    options = nnunet_worker._inference_options("msd-spleen", dicom_out=True)
    catalog = runner.load_models_catalog()
    assert options["model"] == "msd-spleen"
    assert options["preprocess"] == nnunet_worker.PREPROCESS_VERSION
    assert options["nnunetv2"] == nnunet_worker.NNUNETV2_VERSION
    assert options["weights_revision"] == catalog["msd-spleen"]["revision"]
    assert options["dicom_out"] is True
    assert options["tta"] is False
    assert options["seg_meta"] == "structures-tsv-v2"


def test_inference_options_nifti_omits_seg_meta() -> None:
    options = nnunet_worker._inference_options("kits2019", dicom_out=False)
    assert options["dicom_out"] is False
    assert "seg_meta" not in options


def test_final_status_and_product() -> None:
    assert nnunet_worker.FINAL_STATUS_LINE == "Job complete"
    assert nnunet_worker.PRODUCT_NAME == "NNUNET"
    assert nnunet_worker.HANDLERS.on_dicom_send is nnunet_worker.on_dicom_send
    assert nnunet_worker.HANDLERS.on_nifti_send is nnunet_worker.on_nifti_send
    assert (
        nnunet_worker.HANDLERS.on_try_cache_before_download
        is nnunet_worker.on_try_cache_before_download
    )


def test_publish_filter_dicom_drops_nifti() -> None:
    files = [
        Path("msd-spleen.seg.dcm"),
        Path("msd-spleen_seg.nii.gz"),
        Path("structures.tsv"),
    ]
    kept = nnunet_worker._files_for_publish_as(files, "dicom-send")
    assert [p.name for p in kept] == ["msd-spleen.seg.dcm"]
    kept_nifti = nnunet_worker._files_for_publish_as(files, "nifti-send")
    assert [p.name for p in kept_nifti] == ["msd-spleen_seg.nii.gz"]


def test_catalog_completeness() -> None:
    catalog = runner.load_models_catalog()
    data = json.loads((NNUNET_DIR / "models.json").read_text(encoding="utf-8"))
    assert data["nnunetv2"] == nnunet_worker.NNUNETV2_VERSION
    assert data["hubIndexGenerated"]
    assert len(catalog) == 66
    assert len(data["deferredMultiChannel"]) == 16
    assert "brats2021" in data["deferredMultiChannel"]
    assert "kits2019" in catalog
    assert "amos2022" in catalog
    assert catalog["amos2022"]["modalities"] == ["CT", "MR"]
    max_label = 0
    for model_id, entry in catalog.items():
        assert entry["name"] == model_id
        assert entry["modalities"]
        assert entry["segments"]
        assert entry["revision"]
        assert entry["repoId"].startswith("MIC-DKFZ/")
        assert entry["weightsLicense"]
        assert runner.canonicalize_model_id(model_id) == model_id
        for row in entry["labels"]:
            max_label = max(max_label, int(row["index"]))
    assert max_label == 127
    assert max_label <= 255


def test_structures_tsv_generated_from_catalog(tmp_path: Path) -> None:
    dest = tmp_path / "structures.tsv"
    nnunet_worker.write_structures_tsv("msd-spleen", dest)
    text = dest.read_text(encoding="utf-8")
    assert text.startswith("index\tname\n")
    rows = [line.split("\t") for line in text.strip().splitlines()[1:] if line.strip()]
    catalog = runner.load_models_catalog()["msd-spleen"]
    assert [name for _index, name in rows] == catalog["segments"]


def test_info_json_contract() -> None:
    info = json.loads((NNUNET_DIR / "nnunet.info.json").read_text(encoding="utf-8"))
    assert info["id"] == "nnunet"
    assert info["product"] == "NNUNET"
    assert info["title"] == "nnU-Net"
    assert info["license"] == "Apache-2.0"
    assert info["hubEvent"] == "dicom-send"
    assert info["localCapable"] is True
    assert "Research use only" in info["licenseRestriction"]
    assert "Nature Methods" in info["cite"]


def test_control_panel_lists_nnunet_startable() -> None:
    product = get_product("nnunet")
    assert product is not None
    assert product.product == "NNUNET"
    assert product.startable is True
    assert product.entry_script is not None
    assert product.entry_script.name == "nnunet_docker.py"
