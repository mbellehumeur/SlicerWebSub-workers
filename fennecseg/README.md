# FennecSeg Hub service provider

Product **`FENNECSEG`**: compact **CT** anatomical segmentation via
[pycadd/FennecSeg](https://github.com/pycadd/FennecSeg) (Apache-2.0, research only).
Nine free models, one network per structure group. The Evidence Creator contract
matches mHub: checkbox catalog, `context.models`, one SEG per selected model,
final status **`Job complete`**.

Inference runs in Docker (`websub/fennecseg:cu128`, PyTorch **cu128** for
Blackwell / RTX 50). Weights are **not** in the image; they download into
`/var/lib/websub-workers/models/fennecseg`.

DICOM conversion follows Vox2SegLAM and uses the shared CPU sidecar
`websub/tools:cpu` ([`tools/`](../tools/),
[`runtime/tools_runner.py`](../runtime/tools_runner.py)).

Out of scope: FennecLens estimates, `dental39`, the tumour model, and
`--label-ids totalsegmentator`.

## Build images

From the workers repo root:

```bash
docker build -t websub/fennecseg:cu128 \
  -f fennecseg/docker/Dockerfile \
  fennecseg/docker

docker build -t websub/tools:cpu \
  -f tools/docker/Dockerfile \
  tools/docker
```

See [`docker/README.md`](docker/README.md) and
[`tools/docker/README.md`](../tools/docker/README.md).

Weights (Hugging Face [`amine0110/fennecseg`](https://huggingface.co/amine0110/fennecseg),
revision pinned by the worker):

```bash
mkdir -p /var/lib/websub-workers/models/fennecseg
HF_HOME=/var/lib/websub-workers/models/fennecseg \
  hf download amine0110/fennecseg \
  --revision 2176e59e34cf913309130e83bce01d5a26ae2233
```

## Run (Hub worker)

```bash
python fennecseg/fennecseg_docker.py --local
```

Omit `--local` for the default cloud hub. Host-native inference is not
supported; `fennecseg/fennecseg.py` is the Hub handler module.

## Control panel

| Field | Value |
|-------|--------|
| Product | `FENNECSEG` |
| Info JSON | `fennecseg/fennecseg.info.json` (`id: fennecseg`) |
| onMessage script | `fennecseg/fennecseg_docker.py` |

Hub events: `dicom-send`, `nifti-send`, `status-request`.

## Input / output

| Inbound | Convert | Infer | Publish |
|---------|---------|-------|---------|
| `dicom-send` (CT series) | `websub/tools:cpu` → NIfTI | `websub/fennecseg:cu128` | `dicom-send` SEG only (one per model) |
| `nifti-send` (CT NIfTI) | — | same | `nifti-send` (`{model}_seg.nii.gz`) only |

- When `event.context.seriesInstanceUID` matches a complete results-cache entry
  for **every** requested model, `dicom-send` republishes without downloading
  the series.
- GPU inference only sees NIfTI. On DICOM jobs the host then calls
  `run_nifti_to_dicom_seg` with the original series as reference and
  `structures.tsv` (`index` → `name`) so SegmentLabels are `liver`, not
  `label_1`.
- Each FennecSeg model numbers labels from 1, and `skeleton11` overlaps
  `limbs28` on humeri/scapulae/femurs. Publishing one SEG per selected model
  keeps overlapping anatomy as separate overlay objects.
- SEG `dicom-send` uses `target.actor=ID`. Status-update lines stay
  requester-only.
- Final status line: **`Job complete`**. Empty model output:
  `Job completed with no output ({model})`, then the job continues.

Catalog: [`models.json`](models.json). Titles follow SlicerFennecSeg:

| id | label | bodyParts |
|----|-------|-----------|
| `abdomen14` | Abdomen | Abdomen |
| `thorax7` | Lungs and heart | Chest |
| `vessels14` | Vessels | Chest, Abdomen |
| `spine26` | Spine | Spine |
| `ribs26` | Ribs | Chest |
| `skeleton11` | Large bones | WHOLEBODY |
| `muscles10` | Muscles | Pelvis |
| `organs9` | Brain, spinal cord, gut and pelvis | WHOLEBODY |
| `limbs28` | Arms, hands, legs and feet | Extremity |

## JS / hub context contract

Inbound `dicom-send` / `nifti-send` `event.context`:

| Field | Required | Meaning |
|-------|----------|---------|
| `files` | yes | Study / series payload (framework downloads these) |
| `models` | yes* | Array of catalog ids (e.g. `["abdomen14"]`); each is run in order |
| `model` | yes* | Single catalog id (legacy/alternate); merged with `models` if both set |
| `seriesInstanceUID` | no | Preferred series key; enables pre-download cache skip |

\* Require **`models` and/or `model`**. Unknown ids → `ERROR`.  
Aliases for singular model: `Model`, `modelId`, `model_id`.

Cache key: product `FENNECSEG` + series/content + model + options hash
(`preprocess`, HF revision, library commit, and `seg_meta=structures-tsv-v2`
on DICOM jobs).

## Env

| Env | Meaning |
|-----|---------|
| `FENNECSEG_DOCKER_IMAGE` | Image tag (default `websub/fennecseg:cu128`) |
| `FENNECSEG_DEVICE` | `cuda` or `cpu` |
| `FENNECSEG_GPUS` | Docker `--gpus` (default `all`; `none`/`cpu` to omit) |
| `FENNECSEG_DOCKER_SHM_SIZE` | Docker `--shm-size` (default `8g`) |
| `FENNECSEG_MODEL` / `FENNECSEG_MODELS` | Default catalog id(s) if context omits models |
| `WEBSUB_TOOLS_DOCKER_IMAGE` | Tools sidecar tag (default `websub/tools:cpu`) |

Requires both images built on the host: `websub/fennecseg:cu128` **and**
`websub/tools:cpu`.

## Evidence Creator dialog — SlicerWebSub-js handoff

Implement in [SlicerWebSub-js](https://github.com/mbellehumeur/SlicerWebSub-js).
Reuse the **shared mHub/EUCAIM picker** (`createPicker` in
[`packages/websub-worker-clients/src/evidenceCreatorsDialog.js`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/websub-worker-clients/src/evidenceCreatorsDialog.js)
and the OHIF twin). SlicerFennecSeg contributes the **catalog contents**
(nine tickable models with titles + structure blurbs); mHub contributes the
**dialog chrome** (Body part, Find anatomy, checkbox list, “Select at least
one model”, `context.models`).

### 1. Sync product card

Add to `packages/client/tools/sync_inference_info.js`:

```js
{ name: 'fennecseg.info.json', srcRel: path.join('fennecseg', 'fennecseg.info.json') },
```

```bash
node packages/client/tools/sync_inference_info.js
```

### 2. Catalog / protocol wiring

- `packages/client/src/inferenceServers.js` — import info JSON; append to
  `HUB_INFERENCE_SERVERS`; in `buildInferenceRunContextExtras`, if
  `id === 'fennecseg'` return `{ models }` like mhub/eucaim
- `packages/client/src/statusProtocol.js` —
  `FENNECSEG_PRODUCT_ALIASES = ['FENNECSEG']`; include in `isInferenceProduct`
- `packages/websub-worker-clients/src/fennecseg-models.ts` — slim catalog
  derived from workers `fennecseg/models.json`; reuse mHub filter helpers the
  way `eucaim-models.ts` does
- `packages/websub-worker-clients/src/modality.js` — CT-only gate (`Needs CT`)
- `evidenceCreatorsDialog.js` + OHIF `EvidenceCreatorsDialog.tsx` — register
  `fennecseg` in `pickers` / `activeModelPicker`; Run requires ≥1 selected
  model; publish `{ models }`; treat **`Job complete`** as done and load every
  published SEG
- Multi-instance: existing picker (`target.product.name=FENNECSEG` +
  `target.subscriber.name`)

Dialog UX:

- Title **FennecSeg**
- Blurb: Compact CT segmentation models — tick one or more structure groups
  (abdomen, lungs, vessels, spine, ribs, bones, muscles, organs, limbs).
  Research use only.
- CT enables Run; other modalities gated
- Default: no model pre-checked (mHub), unless the open-study body part
  auto-filter leaves a small set; Slicer’s default of `abdomen14` is not
  required
- On success: load each published DICOM SEG; keep dialog open

## Citation

Mokhtari, Mohammed El Amine; Mokhtari, Nour Islam (2026). FennecSeg: Compact
CT Segmentation Models that Match TotalSegmentator at a Fraction of the
Compute. arXiv:2611.38223. https://arxiv.org/abs/2611.38223
