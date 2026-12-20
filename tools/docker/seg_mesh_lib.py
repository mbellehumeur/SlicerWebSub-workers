"""SEG / labelmap → LiveSync scene.json + sha256 blob files.

Used by ``websub/tools:cpu`` ``dicom-seg-to-mesh`` and by host unit tests
(import via ``tools/docker`` on ``sys.path``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SEG_SOP_CLASSES = (
    "1.2.840.10008.5.1.4.1.1.66.4",  # Segmentation Storage
    "1.2.840.10008.5.1.4.1.1.66.7",  # Surface Segmentation Storage (if present)
)

# Stable fallback palette (sRGB 0..1) when CIELab is missing.
_PALETTE: Tuple[Tuple[float, float, float], ...] = (
    (0.90, 0.25, 0.25),
    (0.25, 0.70, 0.35),
    (0.25, 0.45, 0.90),
    (0.95, 0.70, 0.20),
    (0.70, 0.30, 0.80),
    (0.20, 0.80, 0.80),
    (0.85, 0.45, 0.15),
    (0.55, 0.55, 0.55),
)


def hash_blob(raw: bytes) -> str:
    """Content-addressed blob key: ``sha256-`` + hex digest."""
    return "sha256-" + hashlib.sha256(raw).hexdigest()


def blob_bin_filename(key: str) -> str:
    """Transfer filename for a bare ``sha256-…`` key."""
    if key.endswith(".bin"):
        return key
    return f"{key}.bin"


def cielab_to_rgb(cielab: Sequence[float]) -> Tuple[float, float, float]:
    """Convert DICOM CIELab (L 0..100, a/b roughly -128..127) to sRGB 0..1."""
    if len(cielab) < 3:
        return _PALETTE[0]
    L = float(cielab[0])
    a = float(cielab[1])
    b = float(cielab[2])
    # DICOM often stores CIELab as 16-bit scaled; if values look scaled, unscale.
    if L > 100.0 or abs(a) > 128.0 or abs(b) > 128.0:
        L = L * 100.0 / 65535.0
        a = (a * 255.0 / 65535.0) - 128.0
        b = (b * 255.0 / 65535.0) - 128.0

    fy = (L + 16.0) / 116.0
    fx = fy + (a / 500.0)
    fz = fy - (b / 200.0)

    def _f_inv(t: float) -> float:
        t3 = t * t * t
        if t3 > 0.008856:
            return t3
        return (t - 16.0 / 116.0) / 7.787

    xr = _f_inv(fx)
    yr = _f_inv(fy)
    zr = _f_inv(fz)
    # D65 reference white
    X = xr * 0.95047
    Y = yr * 1.00000
    Z = zr * 1.08883

    r = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    bl = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z

    def _gamma(u: float) -> float:
        u = max(0.0, u)
        if u <= 0.0031308:
            return 12.92 * u
        return 1.055 * (u ** (1.0 / 2.4)) - 0.055

    return (
        float(min(1.0, max(0.0, _gamma(r)))),
        float(min(1.0, max(0.0, _gamma(g)))),
        float(min(1.0, max(0.0, _gamma(bl)))),
    )


def palette_color(index: int) -> Tuple[float, float, float]:
    return _PALETTE[int(index) % len(_PALETTE)]


def _affine_array_to_lps(
    spacing_zyx: Sequence[float],
    origin_lps: Sequence[float],
    direction_lps_zyx: np.ndarray,
) -> np.ndarray:
    """4x4 array-index → LPS affine.

    Array axes are ``(slice/z, row/y, column/x)``. ``spacing_zyx`` and the
    columns of ``direction_lps_zyx`` follow that same order (highdicom Volume
    convention), not SimpleITK ``(x, y, z)``.
    """
    spacing_arr = np.asarray(spacing_zyx, dtype=np.float64).reshape(3)
    origin = np.asarray(origin_lps, dtype=np.float64).reshape(3)
    direction = np.asarray(direction_lps_zyx, dtype=np.float64).reshape(3, 3)
    # Column i of direction * spacing_i maps a unit step on array axis i to LPS mm
    lps_from_ijk = direction * spacing_arr.reshape(1, 3)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = lps_from_ijk
    mat[:3, 3] = origin
    return mat


def _lps_affine_to_ras(affine_lps: np.ndarray) -> np.ndarray:
    """Convert array-index → LPS affine to array-index → RAS (diag(-1,-1,1))."""
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ np.asarray(affine_lps, dtype=np.float64).reshape(4, 4)


def _apply_affine(mat: np.ndarray, verts: np.ndarray) -> np.ndarray:
    ones = np.ones((verts.shape[0], 1), dtype=np.float64)
    homo = np.concatenate([verts.astype(np.float64), ones], axis=1)
    return (homo @ mat.T)[:, :3]


def labelmap_to_scene(
    labelmap: np.ndarray,
    *,
    affine_lps: np.ndarray,
    label_meta: Optional[Dict[int, Dict[str, Any]]] = None,
    blobs_dir: Path,
) -> Dict[str, Any]:
    """Marching-cubes each positive label; write blobs; return scene document.

    ``labelmap`` is a 3D integer array in array-index order
    ``(slice/z, row/y, column/x)``. ``affine_lps`` maps those indices to LPS mm
    (highdicom ``Volume.affine``). Marching-cubes vertices stay in native
    array-index order; points are published in RAS.
    """
    from skimage import measure

    if labelmap.ndim != 3:
        raise RuntimeError(f"expected 3D labelmap, got shape {labelmap.shape}")

    blobs_dir = Path(blobs_dir)
    blobs_dir.mkdir(parents=True, exist_ok=True)
    mat = _lps_affine_to_ras(affine_lps)
    label_meta = label_meta or {}

    labels = sorted(int(v) for v in np.unique(labelmap) if int(v) > 0)
    nodes: Dict[str, Any] = {}
    mesh_count = 0

    for lab in labels:
        mask = labelmap == lab
        if not np.any(mask):
            continue
        try:
            # skimage expects (z, y, x); verts are in that index space.
            verts, faces, _normals, _values = measure.marching_cubes(
                mask.astype(np.float32),
                level=0.5,
                spacing=(1.0, 1.0, 1.0),
                allow_degenerate=False,
            )
        except (ValueError, RuntimeError):
            continue
        if verts.size == 0 or faces.size == 0:
            continue

        # Keep native (z,y,x) indices; affine columns match those axes.
        points_ras = _apply_affine(mat, verts).astype("<f4", copy=False)
        tris = np.ascontiguousarray(faces, dtype="<u4")

        points_raw = points_ras.tobytes(order="C")
        tris_raw = tris.tobytes(order="C")
        points_key = hash_blob(points_raw)
        tris_key = hash_blob(tris_raw)
        (blobs_dir / blob_bin_filename(points_key)).write_bytes(points_raw)
        (blobs_dir / blob_bin_filename(tris_key)).write_bytes(tris_raw)

        meta = label_meta.get(lab) or {}
        name = str(meta.get("name") or f"Segment_{lab}")
        color = meta.get("color")
        if (
            not isinstance(color, (list, tuple))
            or len(color) < 3
        ):
            color = palette_color(lab - 1)
        else:
            color = (
                float(color[0]),
                float(color[1]),
                float(color[2]),
            )

        mesh_id = f"mesh-{lab}"
        disp_id = f"display-{lab}"
        nodes[mesh_id] = {
            "id": mesh_id,
            "type": "mesh",
            "name": name,
            "frame": "RAS",
            "points": points_key,
            "triangles": tris_key,
            "pointCount": int(points_ras.shape[0]),
            "triangleCount": int(tris.shape[0]),
            "refs": {"display": [disp_id]},
        }
        nodes[disp_id] = {
            "id": disp_id,
            "type": "modelDisplay",
            "name": f"{name} display",
            "frame": "RAS",
            "visible": True,
            "color": [color[0], color[1], color[2], 1.0],
            "opacity": 1.0,
        }
        mesh_count += 1

    if mesh_count == 0:
        raise RuntimeError("no meshes produced from SEG labelmap")

    return {
        "mrson": 0,
        "blobBase": "blobs/",
        "nodes": nodes,
    }


def write_scene(scene: Dict[str, Any], output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "scene.json"
    path.write_text(
        json.dumps(scene, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _seg_files_under(input_dir: Path) -> List[Path]:
    import pydicom

    found: List[Path] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception:
            continue
        sop = str(getattr(ds, "SOPClassUID", "") or "")
        if sop in SEG_SOP_CLASSES:
            found.append(path)
    return found


def decode_seg_to_labelmap(
    seg_path: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, Dict[str, Any]]]:
    """Decode a DICOM SEG to a 3D labelmap + array-index→LPS affine + label meta.

    Uses highdicom ``get_volume(combine_segments=True)`` when the SEG is a
    regular volume; falls back to ``iter_segments`` + functional-group geometry.
    """
    import highdicom as hd
    import pydicom

    seg_path = Path(seg_path)
    ds = pydicom.dcmread(str(seg_path), force=True)
    sop = str(getattr(ds, "SOPClassUID", "") or "")
    if sop not in SEG_SOP_CLASSES:
        raise RuntimeError(f"not a Segmentation SOP: {sop} ({seg_path.name})")

    label_meta: Dict[int, Dict[str, Any]] = {}
    for item in getattr(ds, "SegmentSequence", []) or []:
        try:
            num = int(item.SegmentNumber)
        except Exception:
            continue
        name = str(
            getattr(item, "SegmentLabel", None)
            or getattr(item, "SegmentDescription", None)
            or f"Segment_{num}"
        )
        color = None
        cielab = getattr(item, "RecommendedDisplayCIELabValue", None)
        if cielab is not None and len(cielab) >= 3:
            color = cielab_to_rgb([float(x) for x in cielab[:3]])
        label_meta[num] = {"name": name, "color": color}

    seg = hd.seg.Segmentation.from_dataset(ds)

    # Preferred path: regularly spaced 3D volume with segment numbers preserved.
    try:
        vol = seg.get_volume(
            combine_segments=True,
            relabel=False,
            skip_overlap_checks=True,
        )
        arr = np.asarray(vol.array)
        while arr.ndim > 3:
            arr = arr[..., 0]
        if arr.ndim != 3:
            raise RuntimeError(f"unexpected volume ndim {arr.ndim}")
        # highdicom Volume.affine maps (slice, row, column) indices → LPS.
        affine = np.asarray(vol.affine, dtype=np.float64).reshape(4, 4)
        return arr.astype(np.int32, copy=False), affine, label_meta
    except Exception:
        pass

    # Fallback: stack segment frames from iter_segments.
    volumes: List[Tuple[int, np.ndarray]] = []
    for pix, _frames, seg_item in seg.iter_segments():
        try:
            num = int(seg_item.SegmentNumber)
        except Exception:
            continue
        arr = np.asarray(pix)
        while arr.ndim > 3:
            arr = arr[..., 0]
        if arr.ndim != 3:
            continue
        volumes.append((num, arr.astype(bool, copy=False)))
    if not volumes:
        raise RuntimeError(f"failed to decode segments from {seg_path.name}")

    shape = volumes[0][1].shape
    labelmap = np.zeros(shape, dtype=np.int32)
    for num, vol_arr in volumes:
        if vol_arr.shape != shape:
            continue
        labelmap[vol_arr] = num

    affine = _affine_from_seg_dataset(ds, shape)
    return labelmap, affine, label_meta


def _affine_from_seg_dataset(ds: Any, shape: Tuple[int, ...]) -> np.ndarray:
    """Best-effort array-index → LPS affine from SEG functional groups.

    Array axes are ``(frames/slice, rows, columns)``. Direction columns and
    spacing follow that order (not SimpleITK ``(x, y, z)``).
    """
    origin = (0.0, 0.0, 0.0)
    # Columns: slice-axis, row-axis, column-axis in LPS.
    direction = np.eye(3, dtype=np.float64)

    def _pixel_spacing(seq: Any) -> Optional[Tuple[float, float]]:
        try:
            ps = seq.PixelMeasuresSequence[0].PixelSpacing
            return float(ps[0]), float(ps[1])
        except Exception:
            return None

    def _orientation(seq: Any) -> Optional[np.ndarray]:
        try:
            iop = seq.PlaneOrientationSequence[0].ImageOrientationPatient
            row = np.array([float(iop[0]), float(iop[1]), float(iop[2])])
            col = np.array([float(iop[3]), float(iop[4]), float(iop[5])])
            normal = np.cross(row, col)
            # Array-axis columns: (slice/normal, row, column)
            return np.column_stack([normal, row, col])
        except Exception:
            return None

    def _position(seq: Any) -> Optional[Tuple[float, float, float]]:
        try:
            ipp = seq.PlanePositionSequence[0].ImagePositionPatient
            return float(ipp[0]), float(ipp[1]), float(ipp[2])
        except Exception:
            return None

    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    row_sp = col_sp = slice_sp = 1.0
    if shared:
        ps = _pixel_spacing(shared[0])
        if ps:
            row_sp, col_sp = ps[0], ps[1]
        try:
            st = float(shared[0].PixelMeasuresSequence[0].SliceThickness)
            slice_sp = st
        except Exception:
            pass
        orient = _orientation(shared[0])
        if orient is not None:
            direction = orient
        pos = _position(shared[0])
        if pos is not None:
            origin = pos

    if per_frame and len(per_frame) >= 2:
        p0 = _position(per_frame[0])
        p1 = _position(per_frame[1])
        orient = _orientation(per_frame[0])
        if orient is not None:
            direction = orient
        if p0 is not None and p1 is not None:
            origin = p0
            delta_vec = np.asarray(p1, dtype=np.float64) - np.asarray(
                p0, dtype=np.float64
            )
            delta = float(np.linalg.norm(delta_vec))
            if delta > 1e-6:
                slice_sp = delta
                # Prefer measured through-plane direction over IOP cross-product.
                direction = direction.copy()
                direction[:, 0] = delta_vec / delta
        ps = _pixel_spacing(per_frame[0])
        if ps:
            row_sp, col_sp = ps

    # Array-axis spacing: (slice, row, column)
    spacing_zyx = (float(slice_sp), float(row_sp), float(col_sp))
    del shape
    return _affine_array_to_lps(spacing_zyx, origin, direction)


def convert_seg_dir_to_scene(input_dir: Path, output_dir: Path) -> Dict[str, Any]:
    """Find SEG under ``input_dir``, write ``scene.json`` + ``blobs/`` under output."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    segs = _seg_files_under(input_dir)
    if not segs:
        raise RuntimeError(
            f"no DICOM Segmentation SOP under {input_dir} "
            f"(expected SOP Class {SEG_SOP_CLASSES[0]} or {SEG_SOP_CLASSES[1]})"
        )

    # Merge multiple SEG files into one labelmap when possible (offset labels).
    combined: Optional[np.ndarray] = None
    affine: Optional[np.ndarray] = None
    label_meta: Dict[int, Dict[str, Any]] = {}
    label_offset = 0

    for seg_path in segs:
        lm, aff, meta = decode_seg_to_labelmap(seg_path)
        if combined is None:
            combined = np.zeros_like(lm, dtype=np.int32)
            affine = aff
        if lm.shape != combined.shape:
            # Use first SEG only if shapes diverge
            if int(np.max(combined)) == 0:
                combined = lm.astype(np.int32, copy=False)
                affine = aff
                label_meta = dict(meta)
                label_offset = int(np.max(combined)) if np.any(combined) else 0
            continue
        for lab, info in meta.items():
            new_lab = lab + label_offset
            # Avoid clobbering existing labels
            mask = lm == lab
            if not np.any(mask):
                continue
            # If conflict, bump
            while new_lab > 0 and np.any(combined == new_lab):
                new_lab += 1
            combined[mask] = new_lab
            label_meta[new_lab] = info
        label_offset = max(label_offset, int(np.max(combined)))

    assert combined is not None and affine is not None

    blobs_dir = output_dir / "blobs"
    scene = labelmap_to_scene(
        combined,
        affine_lps=affine,
        label_meta=label_meta,
        blobs_dir=blobs_dir,
    )
    write_scene(scene, output_dir)
    return scene
