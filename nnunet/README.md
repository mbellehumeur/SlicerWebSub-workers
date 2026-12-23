# nnU-Net Hub service provider

Product **`NNUNET`**: official [nnU-Net Model Hub](https://github.com/MIC-DKFZ/nnUNet)
inference (v2.9.0). The Evidence Creator contract matches mHub / FennecSeg:
checkbox catalog, `context.models`, one SEG per selected model, final status
**`Job complete`**.

v1 is **single-channel only** (one CT or one MRI series). 66 official hub
models. Multi-channel ids such as `brats2021` are rejected.

Inference runs in Docker (`websub/nnunet:cu128`, PyTorch **cu128** for
Blackwell / RTX 50). Weights are **not** in the image; the first job for a
model downloads into `/var/lib/websub-workers/models/nnunet`.

DICOM conversion uses the shared CPU sidecar `websub/tools:cpu`.

## Build images

From the workers repo root:

```bash
docker build -t websub/nnunet:cu128 \
  -f nnunet/docker/Dockerfile \
  nnunet/docker

docker build -t websub/tools:cpu \
  -f tools/docker/Dockerfile \
  tools/docker
```

See [`docker/README.md`](docker/README.md). The first job needs outbound
Hugging Face access. Later jobs reuse the host cache.

Optional catalog refresh:

```bash
python nnunet/tools/sync_hub_catalog.py
```

## Run (Hub worker)

```bash
python nnunet/nnunet_docker.py --local
```

Host-native inference is not supported; `nnunet/nnunet.py` is the Hub handler
module.

## Control panel

| Field | Value |
|-------|--------|
| Product | `NNUNET` |
| Info JSON | `nnunet/nnunet.info.json` (`id: nnunet`) |
| onMessage script | `nnunet/nnunet_docker.py` |

Hub events: `dicom-send`, `nifti-send`, `status-request`.

## Input / output

| Inbound | Convert | Infer | Publish |
|---------|---------|-------|---------|
| `dicom-send` | `websub/tools:cpu` → NIfTI | `websub/nnunet:cu128` | `dicom-send` SEG only (one per model) |
| `nifti-send` | — | same | `nifti-send` (`{model}_seg.nii.gz`) only |

- 4D NIfTI (cine) fails with a clear status. v1 expects one 3D volume.
- When `event.context.seriesInstanceUID` matches a complete results-cache entry
  for **every** requested model, `dicom-send` republishes without downloading
  the series.
- GPU inference only sees NIfTI. On DICOM jobs the host then calls
  `run_nifti_to_dicom_seg` with `structures.tsv` from the catalog labels.
- SEG `dicom-send` uses `target.actor=ID`. Status-update lines stay
  requester-only.
- Final status line: **`Job complete`**. Empty model output:
  `Job completed with no output ({model})`.

Catalog: [`models.json`](models.json). Ids are hub short names (`kits2019`,
`msd-spleen`). Each entry carries `weightsLicense`.

## JS / hub context contract

Inbound `dicom-send` / `nifti-send` `event.context`:

| Field | Required | Meaning |
|-------|----------|---------|
| `files` | yes | Study / series payload |
| `models` | yes* | Array of catalog ids |
| `model` | yes* | Single catalog id |
| `seriesInstanceUID` | no | Preferred series key; enables pre-download cache skip |

\* Require **`models` and/or `model`**. Unknown ids → `ERROR`. Multi-channel
hub ids → `ERROR` (`not in the v1 catalog`).  
Aliases: `Model`, `modelId`, `model_id`.

Cache key: product `NNUNET` + series/content + model + options hash
(`preprocess`, `nnunetv2`, hub revision, `tta=false`, and
`seg_meta=structures-tsv-v2` on DICOM jobs).

## Env

| Env | Meaning |
|-----|---------|
| `NNUNET_DOCKER_IMAGE` | Image tag (default `websub/nnunet:cu128`) |
| `NNUNET_DEVICE` | `cuda` or `cpu` |
| `NNUNET_GPUS` | Docker `--gpus` (default `all`) |
| `NNUNET_DOCKER_SHM_SIZE` | Docker `--shm-size` (default `8g`) |
| `NNUNET_MODEL` / `NNUNET_MODELS` | Default catalog id(s) if context omits models |
| `WEBSUB_TOOLS_DOCKER_IMAGE` | Tools sidecar tag (default `websub/tools:cpu`) |

## Evidence Creator dialog — SlicerWebSub-js handoff

Full client brief (OHIF, worklist, IRA): [`SlicerWebSub-js-handoff.md`](SlicerWebSub-js-handoff.md).

Implement in [SlicerWebSub-js](https://github.com/mbellehumeur/SlicerWebSub-js).
Reuse the **shared mHub/EUCAIM picker**. Catalog from workers
`nnunet/models.json`. CT/MR gate per selected model. Run requires ≥1 model.
Treat **`Job complete`** as done and load every published SEG.

### 1. Sync product card

```js
{ name: 'nnunet.info.json', srcRel: path.join('nnunet', 'nnunet.info.json') },
```

### 2. Catalog / protocol wiring

- `packages/client/src/inferenceServers.js` — if `id === 'nnunet'` return `{ models }`
- `packages/client/src/statusProtocol.js` — `NNUNET_PRODUCT_ALIASES = ['NNUNET']`
- slim catalog derived from workers `nnunet/models.json`
- modality gate from each selected model's `modalities`
- Run requires ≥1 selected model; publish `{ models }`
- Multi-instance: `target.product.name=NNUNET`

Dialog UX:

- Title **nnU-Net**
- Blurb: Official nnU-Net Model Hub — tick one or more single-channel models.
  Research use only; weight licenses vary.
- Default: no model pre-checked
- On success: load each published DICOM SEG

## Citation

Isensee, F., et al. (2021). nnU-Net: a self-configuring method for deep
learning-based biomedical image segmentation. Nature Methods.
https://doi.org/10.1038/s41592-020-01008-z
