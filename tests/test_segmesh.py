"""Unit tests for SEGMESH LiveSync helpers and mesh blob format (no Docker)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DOCKER = ROOT / "tools" / "docker"
RUNTIME = ROOT / "runtime"
SEGMESH_DIR = ROOT / "segmesh"
for path in (str(TOOLS_DOCKER), str(RUNTIME), str(SEGMESH_DIR), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import livesync_publish as ls  # noqa: E402
import seg_mesh_lib as mesh  # noqa: E402
import segmesh as sm  # noqa: E402


def test_hash_blob_and_bin_filename() -> None:
    raw = b"\x00\x01\x02\x03"
    key = mesh.hash_blob(raw)
    assert key.startswith("sha256-")
    assert len(key) == len("sha256-") + 64
    assert mesh.blob_bin_filename(key) == f"{key}.bin"
    assert ls.hash_blob(raw) == key
    assert ls.blob_bin_filename(key) == f"{key}.bin"


def test_labelmap_to_scene_dtypes_and_nodes(tmp_path: Path) -> None:
    pytest.importorskip("skimage")
    # Small cube of label 1 in a 16^3 volume
    labelmap = np.zeros((16, 16, 16), dtype=np.int32)
    labelmap[4:12, 4:12, 4:12] = 1
    labelmap[6:10, 6:10, 6:10] = 2
    blobs_dir = tmp_path / "blobs"
    affine_lps = mesh._affine_array_to_lps(
        (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), np.eye(3)
    )
    scene = mesh.labelmap_to_scene(
        labelmap,
        affine_lps=affine_lps,
        label_meta={
            1: {"name": "CubeA", "color": (1.0, 0.0, 0.0)},
            2: {"name": "CubeB", "color": (0.0, 1.0, 0.0)},
        },
        blobs_dir=blobs_dir,
    )
    assert scene["mrson"] == 0
    assert scene["blobBase"] == "blobs/"
    nodes = scene["nodes"]
    meshes = [n for n in nodes.values() if n.get("type") == "mesh"]
    displays = [n for n in nodes.values() if n.get("type") == "modelDisplay"]
    assert len(meshes) == 2
    assert len(displays) == 2
    for mnode in meshes:
        assert mnode["frame"] == "RAS"
        assert mnode["points"].startswith("sha256-")
        assert mnode["triangles"].startswith("sha256-")
        assert mnode["pointCount"] > 0
        assert mnode["triangleCount"] > 0
        points_path = blobs_dir / mesh.blob_bin_filename(mnode["points"])
        tris_path = blobs_dir / mesh.blob_bin_filename(mnode["triangles"])
        assert points_path.is_file()
        assert tris_path.is_file()
        pts = np.frombuffer(points_path.read_bytes(), dtype="<f4")
        tris = np.frombuffer(tris_path.read_bytes(), dtype="<u4")
        assert pts.size == mnode["pointCount"] * 3
        assert tris.size == mnode["triangleCount"] * 3
        assert mesh.hash_blob(points_path.read_bytes()) == mnode["points"]
        assert mesh.hash_blob(tris_path.read_bytes()) == mnode["triangles"]


def test_labelmap_to_scene_anisotropic_extents(tmp_path: Path) -> None:
    """Array-axis spacing must map through-plane extent correctly (no pancake)."""
    pytest.importorskip("skimage")
    # shape (Nz, Ny, Nx); fill a slab spanning many slices
    nz, ny, nx = 40, 20, 20
    labelmap = np.zeros((nz, ny, nx), dtype=np.int32)
    labelmap[2:38, 4:16, 4:16] = 1
    # highdicom-style spacing: (slice, row, column) = (5.0, 0.7, 0.7)
    slice_sp, row_sp, col_sp = 5.0, 0.7, 0.7
    affine_lps = mesh._affine_array_to_lps(
        (slice_sp, row_sp, col_sp), (0.0, 0.0, 0.0), np.eye(3)
    )
    blobs_dir = tmp_path / "blobs"
    scene = mesh.labelmap_to_scene(
        labelmap,
        affine_lps=affine_lps,
        label_meta={1: {"name": "Slab", "color": (1.0, 0.0, 0.0)}},
        blobs_dir=blobs_dir,
    )
    mnode = next(n for n in scene["nodes"].values() if n.get("type") == "mesh")
    pts = np.frombuffer(
        (blobs_dir / mesh.blob_bin_filename(mnode["points"])).read_bytes(),
        dtype="<f4",
    ).reshape(-1, 3)
    extents = pts.max(axis=0) - pts.min(axis=0)
    # Identity LPS direction + spacing (slice,row,col): array-z → LPS/RAS X.
    # Filled indices z≈2..37 (span ~36), y/x≈4..15 (span ~12).
    # Correct: RAS extents ≈ (36*5, 12*0.7, 12*0.7) ≈ (180, 8.4, 8.4).
    # Old bug remapped verts then treated spacing as (x,y,z) → ~ (60, 8.4, 25).
    assert extents[0] > 30.0 * slice_sp * 0.85
    assert extents[0] < 40.0 * slice_sp
    assert extents[1] < 20.0 * row_sp
    assert extents[2] < 20.0 * col_sp
    assert float(extents.max()) > 100.0
    assert float(extents.min()) < 50.0


def test_build_hub_blobs_scene_update_shape() -> None:
    raw_a = np.zeros(9, dtype="<f4").tobytes()
    raw_b = np.zeros(6, dtype="<u4").tobytes()
    key_a = ls.hash_blob(raw_a)
    key_b = ls.hash_blob(raw_b)
    msg = ls.build_hub_blobs_scene_update(
        "user-topic",
        [(key_a, raw_a), (key_b, raw_b)],
    )
    event = msg["event"]
    assert event["hub.topic"] == "user-topic"
    assert event["hub.event"] == "scene-update"
    ctx = event["context"]
    assert isinstance(ctx, dict)
    assert ctx["livesync"]["event"] == "HubBlobs"
    files = ctx["files"]
    assert len(files) == 2
    assert files[0]["fileName"] == f"{key_a}.bin"
    assert files[0]["role"] == "blob"
    assert files[0]["mimeType"] == "application/octet-stream"
    assert files[0]["byteLength"] == len(raw_a)
    assert files[0]["data"] == raw_a
    assert files[0]["label"] == "livescene-blob"


def test_build_snapshot_scene_update_shape() -> None:
    scene = {
        "mrson": 0,
        "blobBase": "blobs/",
        "nodes": {
            "mesh-1": {
                "id": "mesh-1",
                "type": "mesh",
                "name": "A",
                "frame": "RAS",
                "points": "sha256-aaa",
                "triangles": "sha256-bbb",
                "pointCount": 3,
                "triangleCount": 1,
                "refs": {"display": ["display-1"]},
            },
            "display-1": {
                "id": "display-1",
                "type": "modelDisplay",
                "name": "A display",
                "frame": "RAS",
                "visible": True,
                "color": [1.0, 0.0, 0.0, 1.0],
                "opacity": 1.0,
            },
        },
    }
    msg = ls.build_snapshot_scene_update("user-topic", scene)
    event = msg["event"]
    assert event["hub.topic"] == "user-topic"
    assert event["hub.event"] == "scene-update"
    ctx = event["context"]
    assert isinstance(ctx, list)
    assert len(ctx) == 1
    assert ctx[0]["key"] == "livesync"
    resource = ctx[0]["resource"]
    assert resource["event"] == "Snapshot"
    assert resource["scene"]["nodes"]["mesh-1"]["type"] == "mesh"
    assert resource["scene"]["nodes"]["display-1"]["type"] == "modelDisplay"


def test_load_scene_and_blobs(tmp_path: Path) -> None:
    raw = b"abcdef"
    key = ls.hash_blob(raw)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / f"{key}.bin").write_bytes(raw)
    scene = {
        "mrson": 0,
        "blobBase": "blobs/",
        "nodes": {
            "mesh-1": {
                "id": "mesh-1",
                "type": "mesh",
                "points": key,
                "triangles": key,
                "pointCount": 1,
                "triangleCount": 1,
            }
        },
    }
    (tmp_path / "scene.json").write_text(
        json.dumps(scene), encoding="utf-8"
    )
    loaded, parts = ls.load_scene_and_blobs(tmp_path)
    assert loaded["nodes"]["mesh-1"]["type"] == "mesh"
    assert parts == [(key, raw)]
    assert ls.count_mesh_nodes(loaded) == 1


def test_cielab_and_palette() -> None:
    rgb = mesh.cielab_to_rgb((50.0, 0.0, 0.0))
    assert all(0.0 <= c <= 1.0 for c in rgb)
    c0 = mesh.palette_color(0)
    c8 = mesh.palette_color(8)
    assert c0 == mesh.palette_color(0)
    assert len(c8) == 3


def test_filter_seg_by_modality() -> None:
    files = [
        {"fileName": "ct.dcm", "modality": "CT", "url": "https://ex/a.dcm"},
        {"fileName": "seg.dcm", "modality": "SEG", "url": "https://ex/b.dcm"},
        {"fileName": "mr.dcm", "Modality": "MR", "url": "https://ex/c.dcm"},
    ]
    out, mode = sm._filter_seg_candidate_files(files)
    assert mode == "filtered"
    assert len(out) == 1
    assert out[0]["modality"] == "SEG"


def test_filter_seg_by_sop_class() -> None:
    files = [
        {
            "fileName": "x.dcm",
            "sopClassUID": "1.2.840.10008.5.1.4.1.1.2",
            "url": "https://ex/ct.dcm",
        },
        {
            "fileName": "y.dcm",
            "SOPClassUID": sm.SEG_SOP_CLASSES[0],
            "url": "https://ex/seg.dcm",
        },
    ]
    out, mode = sm._filter_seg_candidate_files(files)
    assert mode == "filtered"
    assert out[0]["SOPClassUID"] == sm.SEG_SOP_CLASSES[0]


def test_filter_seg_by_filename_heuristic() -> None:
    files = [
        {"fileName": "series.dcm", "url": "https://ex/a.dcm"},
        {"name": "liver.seg.dcm", "url": "https://ex/b.dcm"},
        {"fileName": "segmentation_out.dcm", "url": "https://ex/c.dcm"},
    ]
    out, mode = sm._filter_seg_candidate_files(files)
    assert mode == "filtered"
    assert len(out) == 2


def test_filter_drops_trailing_slash_urls() -> None:
    files = [
        {
            "fileName": "prefix",
            "modality": "SEG",
            "url": "https://idc-open-data.s3.amazonaws.com/abc/",
        },
        {
            "fileName": "ok.dcm",
            "modality": "SEG",
            "url": "https://idc-open-data.s3.amazonaws.com/abc/inst.dcm",
        },
    ]
    out, mode = sm._filter_seg_candidate_files(files)
    assert mode == "filtered"
    assert len(out) == 1
    assert out[0]["fileName"] == "ok.dcm"


def test_filter_fallback_when_no_seg_metadata() -> None:
    files = [
        {"fileName": "a.dcm", "url": "https://ex/a.dcm"},
        {"fileName": "b.dcm", "url": "https://ex/b.dcm"},
        {"fileName": "bad", "url": "https://ex/prefix/"},
    ]
    out, mode = sm._filter_seg_candidate_files(files)
    assert mode == "fallback"
    assert len(out) == 2
    assert all(not e["url"].endswith("/") for e in out)


def test_filter_empty_when_only_prefix_urls() -> None:
    files = [
        {
            "modality": "SEG",
            "url": "https://idc-open-data.s3.amazonaws.com/uuid/",
        },
    ]
    out, mode = sm._filter_seg_candidate_files(files)
    assert mode == "empty"
    assert out == []


def test_apply_seg_file_filter_mutates_message() -> None:
    message = {
        "event": {
            "hub.topic": "USER-1",
            "hub.event": "dicom-send",
            "context": {
                "files": [
                    {"fileName": "ct.dcm", "modality": "CT", "url": "https://ex/ct.dcm"},
                    {
                        "fileName": "seg.dcm",
                        "modality": "SEG",
                        "url": "https://ex/seg.dcm",
                    },
                ]
            },
        },
        "subscriber.name": "WEBXR-1",
    }
    count, mode = sm._apply_seg_file_filter(message)
    assert mode == "filtered"
    assert count == 1
    files = message["event"]["context"]["files"]
    assert len(files) == 1
    assert files[0]["modality"] == "SEG"
