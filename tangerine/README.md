# TANGERINE Hub service provider

Upstream: [niccolo246/3D-MAE-MedImaging](https://github.com/niccolo246/3D-MAE-MedImaging) —
**TANGERINE**, a chest-CT 3D MAE / ViT-Large foundation model (Commun Med 2026).

This worker extracts **encoder embeddings** (not disease classification). Weights
are the public Zenodo pretrained checkpoint used for transfer learning.

**Research / non-commercial (CC-BY-NC). Not for diagnostic or clinical decision making.**

## Docker image (required)

```bash
docker build -t websub/tangerine:cu128 \
  -f tangerine/docker/Dockerfile tangerine/docker
docker build -t websub/tools:cpu \
  -f tools/docker/Dockerfile tools/docker
```

Weights are **not** baked in:

```bash
mkdir -p /var/lib/websub-workers/models/tangerine
# Download tangerine.pth from https://zenodo.org/records/18835750
```

```bash
python tangerine/tangerine_docker.py --local
```

| Env | Meaning |
|-----|---------|
| `TANGERINE_DOCKER_IMAGE` | Image tag (default `websub/tangerine:cu128`) |
| `TANGERINE_DEVICE` | `cuda` or `cpu` |
| `TANGERINE_GPUS` | Docker `--gpus` value (`all`, or `none`/`cpu` to omit) |
| `TANGERINE_EMBEDDING_TYPE` | `pre_logits` (default), `class`, `pooled`, `concat` |
| `TANGERINE_INPUT_SIZE` | Cubic resample size (default `256`) |
| `TANGERINE_WEIGHTS` | Filename under `models/tangerine/` (default `tangerine.pth`) |

## Control panel

| Field | Value |
|-------|--------|
| Product | `TANGERINE` |
| Info JSON | `tangerine/tangerine.info.json` (`id: tangerine`) |
| onMessage script | `tangerine/tangerine_docker.py` |

Hub events: `dicom-send`, `nifti-send`, `status-request`.

## Job flow

1. Inbound `dicom-send` → download → `websub/tools:cpu` DICOM→NIfTI  
   (or `nifti-send` with a volume already present).
2. GPU container resamples to 256³, HU-windows, extracts encoder embedding.
3. Publish `RESULT: {model,embedding_type,dim,embedding,norm}` via `status-update`,
   then **`Embeddings complete`**.
4. Cache under `/var/lib/websub-workers/results/TANGERINE/…`.

Optional EC option: `event.context.embeddingType` (same values as the env var).

## Evidence Creator dialog — SlicerWebSub-js handoff

Implement in [SlicerWebSub-js](https://github.com/mbellehumeur/SlicerWebSub-js)
on the client machine. Closest analogue: TorchXRayVision (RESULT status-update,
keep dialog open) + CT modality gate.

### 1. Sync product card

Add to `packages/client/tools/sync_inference_info.js`:

```js
{ name: 'tangerine.info.json', srcRel: path.join('tangerine', 'tangerine.info.json') },
```

```bash
node packages/client/tools/sync_inference_info.js
```

### 2. Catalog / protocol wiring

| File | Change |
|------|--------|
| `packages/client/src/inferenceServers.js` | Import `tangerine.info.json`; append to `HUB_INFERENCE_SERVERS`; in `buildInferenceRunContextExtras`, if `id === 'tangerine'` return `{ embeddingType }` |
| `packages/client/src/statusProtocol.js` | `TANGERINE_PRODUCT_ALIASES = ['TANGERINE']`; `isTangerineProduct`; include in `isInferenceProduct` |
| `packages/websub-worker-clients/src/modality.js` | CT-only eligibility; `modalityEligibilityForServer` branch for `tangerine` |
| `packages/websub-worker-clients/src/evidenceCreatorsDialog.js` | `MODALITY_BLOCK_LABELS.tangerine = 'Needs CT'`; optional embedding-type `<select>`; put `embeddingType` on Run `contextExtras` |
| `packages/ohif-extension/src/components/EvidenceCreatorsDialog.tsx` | Pretty-print RESULT metadata (`model` / `dim` / `norm`) — do **not** dump the full vector like TXRV preds; treat **`Embeddings complete`** like **`Classification complete`** (keep dialog open) |
| `packages/websub-worker-clients/src/index.js` | Re-export new modality helper if needed |

Multi-instance: reuse existing picker (`target.product.name=TANGERINE` +
`target.subscriber.name`). See workers `docs/multi-instance.md`.

### 3. RESULT contract

```text
RESULT: {"model":"tangerine","embedding_type":"pre_logits","dim":2048,"embedding":[...],"norm":12.34}
Embeddings complete
```

### 4. Dialog UX

- Title: **TANGERINE**
- Blurb: chest CT → encoder embeddings (research)
- Option: **Embedding type** (default Pre-logits)
- CT study enables Run; CR/DX/MR gated
- On success: summary log line; dialog stays open

Out of scope for JS (for now): worklist org/manifest, SEG overlay, classification scores.

## Citation

McConnell, N., Vasudev, P., Yamada, D. et al. A computationally frugal, open-source
chest CT foundation model for thoracic disease detection in lung cancer screening
programmes. *Commun Med* **6**, 83 (2026).
https://doi.org/10.1038/s43856-025-01328-1
