Implement SEGMESH in SlicerWebSub-workers

Copy this whole brief into the Cursor agent for SlicerWebSub-workers and implement it there. Do not edit SlicerWebSub-js, Viewers/OHIF, or Cast. Scope is this repo only.

Repo

Working directory: SlicerWebSub-workers (root has worker.py, runtime/, tools/, control/, product folders).

What to build

A new Evidence Creator product SEGMESH (id: segmesh):





Receives Hub dicom-send containing DICOM Segmentation SOP(s).



Converts each segment to triangle meshes in RAS (CPU Docker sidecar websub/tools:cpu).



Publishes exactly two Hub scene-update messages per job:





HubBlobs (multipart binary geometry)



Snapshot (JSON scene graph referencing blob hashes)



WebXR clients already consume that wire format; no JS changes in this task.

flowchart LR
  inbound[dicom-send SEG] --> SEGMESH
  SEGMESH --> tools[websub_tools_cpu dicom-seg-to-mesh]
  tools --> blobs[sha256 bin blobs + scene.json]
  SEGMESH -->|scene-update HubBlobs| Hub
  SEGMESH -->|scene-update Snapshot| Hub

Locked decisions





Product: folder segmesh/, PRODUCT_NAME = "SEGMESH", control id segmesh.



Input: Segmentation SOP Class UIDs 1.2.840.10008.5.1.4.1.1.66.4 and/or 1.2.840.10008.5.1.4.1.1.66.7. If inbound folder has SEG + other DICOM, use SEG only.



Output: LiveSync scene-update only — do not re-publish SEG via dicom-send.



Cadence: once per dicom-send job (HubBlobs then Snapshot). Not a continuous LiveSync stream. Later SEG on same topic = new job = new full Snapshot.



Conversion: extend tools/docker (add scikit-image); host calls it via runtime/tools_runner.py like existing nifti↔seg helpers.



Scaffold pattern: follow a simple product such as eucaim/eucaim_docker.py / flexray/ (ServiceProviderConfig + ServiceProviderHandlers + run_sync), but CPU-only (no GPU product image).

Wire format (must match exactly)

Blob bytes





Points: little-endian Float32 xyz (dtype <f4), content-addressed.



Triangles: little-endian Uint32 indices (dtype <u4).



Hash key: "sha256-" + sha256(raw_bytes).hexdigest() (no algorithm mismatch).



Transfer filename: if key is bare sha256-…, publish as sha256-….bin (hub allowlist).

Message 1 — HubBlobs (scene-update, binary)

Shape (same idea as Image Display build_livescene_hub_blobs_scene_update_message):

{
  "event": {
    "hub.topic": topic,
    "hub.event": "scene-update",
    "context": {
      "files": [
        {
          "fileName": "sha256-<hex>.bin",
          "mimeType": "application/octet-stream",
          "role": "blob",
          "label": "livescene-blob",
          "byteLength": len(raw),
          "data": raw,  # bytes — client.publish routes to publish_binary_batch
        },
        # ... all point and triangle blobs
      ],
      "livesync": {"event": "HubBlobs"},
    },
  }
}

Publish with existing SlicerHubClient.publish / publish_binary_batch (workers python_client already treats "scene" as a binary event prefix). There is no publish_scene_update helper yet — add one.

Message 2 — Snapshot (scene-update, JSON)

{
  "event": {
    "hub.topic": topic,
    "hub.event": "scene-update",
    "context": [
      {
        "key": "livesync",
        "resource": {
          "event": "Snapshot",
          "scene": {
            "mrson": 0,
            "blobBase": "blobs/",
            "nodes": {
              "<meshId>": {
                "id": "<meshId>",
                "type": "mesh",
                "name": "...",
                "frame": "RAS",
                "points": "sha256-<pointsHex>",
                "triangles": "sha256-<trisHex>",
                "pointCount": N,
                "triangleCount": M,
                "refs": {"display": ["<dispId>"]},
              },
              "<dispId>": {
                "id": "<dispId>",
                "type": "modelDisplay",
                "name": "...",
                "frame": "RAS",
                "visible": True,
                "color": [r, g, b, 1.0],  # 0..1 floats
                "opacity": 1.0,
              },
            },
          },
        },
      }
    ],
  }
}

Order: HubBlobs first, then Snapshot. Topic = inbound job topic.

Implementation steps

1. Tools CLI dicom-seg-to-mesh

Files:





tools/docker/Dockerfile — add scikit-image (keep numpy, nibabel, pydicom, highdicom, SimpleITK).



tools/docker/entrypoint.py — new subcommand dicom-seg-to-mesh.



runtime/tools_runner.py — run_dicom_seg_to_mesh(input_dir, output_dir, on_status=...) wrapping Docker like run_nifti_to_dicom_seg.

CLI contract:





Input mount: /data/input (SEG files).



Output: /data/output/scene.json and /data/output/blobs/sha256-*.bin.



Decode SEG → 3D labelmap; transform marching-cubes vertices to RAS using spacing/origin/direction from SEG (or referenced geometry in the SEG).



Per positive label: skimage.measure.marching_cubes → Float32 points + Uint32 faces; write blobs; add mesh + modelDisplay nodes.



Colors: SegmentSequence CIELab→RGB when present; else a stable palette. Opacity default 1.0, visible: true.



Skip empty labels. If no mesh produced, fail with a clear error.

2. LiveSync publish helpers

Add runtime/livesync_publish.py (preferred) with:





hash_blob(raw: bytes) -> str → sha256-…



build_hub_blobs_scene_update(topic, blob_parts: list[tuple[str, bytes]]) -> dict



build_snapshot_scene_update(topic, scene_doc: dict) -> dict



async or sync publish helpers usable from product code via ctx.client.publish(...) / asyncio.run_coroutine_threadsafe like other products.

Optional thin wrappers on ServiceProviderContext only if that stays consistent with worker.py; otherwise call from segmesh.py through the connection/client already on ctx.

3. Product segmesh/

Create:







Path



Role





segmesh/segmesh.py



Worker entry: handlers + job pipeline





segmesh/segmesh.info.json



Control panel card





Update control/registry.py



"segmesh": "segmesh/segmesh.py" in ENTRYPOINTS

segmesh.info.json fields (match siblings): id, product, title, summary, hubEvent: "dicom-send", enabled: true.

Handler flow (on_dicom_send):





Use framework-downloaded input_dir.



Locate SEG instance(s); status-error and return if none.



Status updates while converting (Converting SEG to meshes…).



run_dicom_seg_to_mesh → load scene.json + blob files.



Publish HubBlobs, then Snapshot, to the message topic.



Final status e.g. Job complete including mesh count.

Also implement the usual hooks siblings use if required by framework (build_status_response, download-start / cache hooks as no-ops or thin wrappers — copy pattern from a small product).

4. Tests

Under tests/ (no Docker required for unit tests):





Blob hash + .bin naming.



Synthetic tiny labelmap → mrson nodes reference existing hashes; point/triangle dtypes.



build_hub_blobs_scene_update / build_snapshot_scene_update shape assertions (hub.event, HubBlobs vs Snapshot, context shape).

5. Docs

segmesh/README.md:





Build tools image: docker build -t websub/tools:cpu -f tools/docker/Dockerfile tools/docker



Start SEGMESH from worker control panel.



Consumer: WebXR Hub client on same topic after a SEG dicom-send (consumer lives in another repo; do not implement it here).

Acceptance criteria





segmesh appears in control panel and starts with python segmesh/segmesh.py (via registry entrypoint).



dicom-seg-to-mesh exists in tools entrypoint; image builds with scikit-image.



One completed dicom-send SEG job publishes HubBlobs then Snapshot on the job topic.



Snapshot nodes only use mesh / modelDisplay with sha256- point/triangle refs; blob bytes are Float32 / Uint32 LE.



Unit tests pass without Docker.



No changes outside SlicerWebSub-workers.

Out of scope





WebXR / OHIF / HandsHover / worklist UI



Continuous LiveSync (NodeAdded, camera follow)



Volume rendering



GPU inference



Re-publishing SEG to PACS/viewers

Reference (read-only outside this repo)

If sibling checkouts exist, these are the authoritative wire examples — copy the message shape, do not depend on importing them:





../SlicerWebSub/WebSubInterface/image_display/lib/live_scene_export.py — build_livescene_hub_blobs_scene_update_message



../SlicerWebSub/WebSubInterface/image_display/lib/image_display_livesync_bridge.py — Snapshot context [{key:"livesync", resource:{event:"Snapshot", scene}}]



../SlicerWebSub-js/packages/webxr/livesync.ts + scene-mesh.ts — consumer expectations

Workers client already supports binary scene-update: python_client/src/hub_client/client.py (SCENE_UPDATE, "scene" in binary prefixes).