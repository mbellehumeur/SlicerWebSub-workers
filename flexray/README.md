# FleXray Hub service provider

Upstream: [FleXray](https://flexray.csail.mit.edu/) —
universal clinical X-ray anatomy segmentation (60 structures). Paper:
[arXiv:2609.26756](https://arxiv.org/abs/2609.26756).

**Research / non-commercial (CC-BY-NC-4.0 weights). Not for diagnostic or clinical decision making.**

## Docker image (required)

```bash
docker build -t websub/flexray:cu128 \
  -f flexray/docker/Dockerfile flexray/docker
```

Weights are **not** baked in (flagship member by default):

```bash
mkdir -p /var/lib/websub-workers/models/flexray
huggingface-cli download VictorButoi/flexray \
  --revision 6b63ddf09cfdff99aea494e3738cf243a4e22cdb \
  --local-dir /var/lib/websub-workers/models/flexray/hf \
  --include "members/flux0375/*" "ensemble.json" \
  --exclude "*.onnx"
```

For `quality=high|xhigh`, download the full ensemble (omit the `--include` filter; keep `--exclude "*.onnx"`). See [`docker/README.md`](docker/README.md).

```bash
python flexray/flexray_docker.py --local
```

| Env | Meaning |
|-----|---------|
| `FLEXRAY_DOCKER_IMAGE` | Image tag (default `websub/flexray:cu128`) |
| `FLEXRAY_DEVICE` | `cuda` or `cpu` |
| `FLEXRAY_GPUS` | Docker `--gpus` value (`all`, or `none`/`cpu` to omit) |
| `FLEXRAY_QUALITY` | `low` (default), `normal`, `high`, `xhigh` |
| `FLEXRAY_THRESHOLD` | Mask threshold (default `0.5`) |

Optional EC option: `event.context.quality` (same values as the env var).

## Control panel

| Field | Value |
|-------|--------|
| Product | `FLEXRAY` |
| Info JSON | `flexray/flexray.info.json` (`id: flexray`) |
| onMessage script | `flexray/flexray_docker.py` |

Hub events: `dicom-send`, `nifti-send` (rejected), `status-request`.

## Job flow

1. Inbound `dicom-send` → download → pick one CR/DX (or PNG/JPEG) radiograph.
2. GPU container runs FleXray (`flexray[dicom]`), un-resizes masks to source Rows×Columns, writes **FRACTIONAL** DICOM SEG (8-bit; avoids dcmjs BINARY odd-byte pad issues).
3. Publish SEG via `dicom-send` to the requester, a compact `RESULT: {…}` status line, then **`Segmentation complete`**.
4. Cache under `/var/lib/websub-workers/results/FLEXRAY/…`.

Quality mapping (upstream CLI):

| quality | Flags |
|---------|--------|
| `low` | flagship, 1 pass |
| `normal` | flagship, `--tta-samples 8` |
| `high` | `--ensemble` |
| `xhigh` | `--ensemble --tta-samples 8` |

## Evidence Creator dialog — SlicerWebSub-js handoff

Implement in [SlicerWebSub-js](https://github.com/mbellehumeur/SlicerWebSub-js)
on the client machine. Closest analogues: TorchXRayVision (CR/DX) + dental/EUCAIM (SEG overlay).

### 1. Sync product card

```bash
node packages/client/tools/sync_inference_info.js
```

(Ensure `flexray.info.json` is listed in the sync script if not already.)

### 2. Catalog / protocol wiring

| File | Change |
|------|--------|
| `inferenceServers.js` / status protocol | Treat `FLEXRAY` as an inference product; optional `quality` in run context |
| modality helpers | CR/DX eligibility for `flexray` |
| Evidence Creators dialog | Quality select (default Low); gate non-radiograph modalities |
| OHIF / SEG viewer | Load published DICOM SEG; treat **`Segmentation complete`** like other SEG products |

Multi-instance: reuse existing picker (`target.product.name=FLEXRAY` +
`target.subscriber.name`). See workers `docs/multi-instance.md`.

### 3. RESULT contract

```text
RESULT: {"model":"flux0375","quality":"low","seg":"segmentation.seg.dcm","segment_count":12,"threshold":0.5}
Segmentation complete
```

Plus a `dicom-send` of `segmentation.seg.dcm` targeted at the requester.

### 4. Worklist

The Integrated Worklist org filter **FleXray** (`flexray`) lists 20 public IDC
CR/DX radiographs (`worklist/flexray-manifest.json` in SlicerWebSub-js).

## Citation

Victor Ion Butoi, Vivek Gopalakrishnan, John V. Guttag, Adrian V. Dalca, and Neel Dey (2026).
FleXray: Universal Clinical X-ray Segmentation. arXiv:2609.26756.
https://arxiv.org/abs/2609.26756
