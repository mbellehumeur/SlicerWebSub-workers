# SEGMESH — WebXR Image Display backend

Converts inbound Hub **`dicom-send`** DICOM Segmentation SOP(s) into RAS
triangle meshes and publishes LiveSync **`scene-update`** messages
(**HubBlobs** then **Snapshot**) on the job topic for the WebXR Image Display
client.

This is **not** an Evidence Creator / inference product. It does not re-publish
SEG via `dicom-send`.

## WebXR → SEGMESH contract

WebXR may `dicom-send` the **full ImagingStudy** instance list it already holds
(all series). SEGMESH:

1. **Pre-download:** keeps SEG candidates only when metadata is present
   (`modality`/`Modality`/`seriesModality` = `SEG`, or Segmentation
   `sopClassUID` / `SOPClassUID`, or filename heuristics). Drops http(s) URLs
   that end with `/` (IDC directory prefixes → 404).
2. **Post-download:** keeps SOP Class `1.2.840.10008.5.1.4.1.1.66.4` /
   `…66.7` only, then meshes.

Each `context.files[]` entry should use a **concrete object URL** that GETs
DICOM bytes (200), plus `fileName`, optional `byteLength` / `mimeType`, and SEG
metadata when known so CT volumes are not downloaded.

## Prerequisites

Rebuild the shared tools image after mesh-geometry changes (copies
`tools/docker/seg_mesh_lib.py` into `websub/tools:cpu`):

```bash
docker build -t websub/tools:cpu \
  -f tools/docker/Dockerfile \
  tools/docker
```

## Start

Control panel → Start **SEG → Mesh (WebXR)**, or:

```bash
python segmesh/segmesh.py --local
```

| Field | Value |
|-------|--------|
| Product | `SEGMESH` |
| Info JSON | `segmesh/segmesh.info.json` (`id: segmesh`) |
| onMessage script | `segmesh/segmesh.py` |
| Hub events | `dicom-send`, `status-request` |

## Job flow

1. Inbound `dicom-send` (full ImagingStudy OK) → pre-filter SEG candidates →
   download → keep Segmentation SOP Class `…66.4` / `…66.7` only.
2. `websub/tools:cpu` runs `dicom-seg-to-mesh` → `scene.json` + `blobs/sha256-*.bin`.
3. Publish `scene-update` HubBlobs (binary), then Snapshot (JSON scene graph).
4. Status ends with `Job complete` (and a compact `RESULT: {"meshes":N}` line).

Consumer: WebXR Hub client on the **same topic** (implemented in
SlicerWebSub-js; not in this repo).

## Manual tools smoke

```bash
docker run --rm \
  -v /path/to/seg_dicom:/data/input:ro \
  -v /path/to/out:/data/output \
  websub/tools:cpu \
  dicom-seg-to-mesh
# expect /data/output/scene.json and /data/output/blobs/sha256-*.bin
```
