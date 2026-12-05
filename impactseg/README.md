# IMPACTSeg Hub service provider

Upstream: [IMPACT-Seg](https://github.com/HEMONCedric/IMPACTSeg) —
consistent anatomical segmentation across **CT, CBCT and MRI** (126 fine
structures, or 11 coarse classes). Paper:
[arXiv:2611.32903](https://arxiv.org/abs/2611.32903).

**Research use only. Not a clinically validated device.** Model weights are
Apache-2.0; the training dataset combines public sources with their own
licenses (several non-commercial) — see the
[dataset card](https://huggingface.co/datasets/HCedric/IMPACTSeg).

## Docker image (required)

```bash
docker build -t websub/impactseg:cu128 \
  -f impactseg/docker/Dockerfile impactseg/docker
docker build -t websub/tools:cpu \
  -f tools/docker/Dockerfile tools/docker
```

Weights are **not** baked in (KonfAI apps from Hugging Face):

```bash
mkdir -p /var/lib/websub-workers/models/impactseg
HF_HOME=/var/lib/websub-workers/models/impactseg \
  hf download HCedric/IMPACTSeg \
  --revision 21c630b7987c70fac1bd5dd4613f5b3bab56a3d8
```

Default `ensemble=1` only needs one fold for the chosen fine app; set
`ensemble=5` only after all five folds are present.

```bash
python impactseg/impactseg_docker.py --local
```

| Env | Meaning |
|-----|---------|
| `IMPACTSEG_DOCKER_IMAGE` | Image tag (default `websub/impactseg:cu128`) |
| `IMPACTSEG_DEVICE` | `cuda` or `cpu` |
| `IMPACTSEG_GPUS` | Docker `--gpus` value (`all`, or `none`/`cpu` to omit) |
| `IMPACTSEG_MODEL` | `fine-3d` (default), `fine-2.5d`, `coarse-3d` (alias `coarse`) |
| `IMPACTSEG_ENSEMBLE` | `1` (default) or `5` (`coarse-*` always 1) |
| `WEBSUB_TOOLS_DOCKER_IMAGE` | Tools sidecar tag (default `websub/tools:cpu`) |

Optional Hub overrides: `event.context.model`, `event.context.ensemble`.

## Control panel

| Field | Value |
|-------|--------|
| Product | `IMPACTSEG` |
| Info JSON | `impactseg/impactseg.info.json` (`id: impactseg`) |
| onMessage script | `impactseg/impactseg_docker.py` |

Hub events: `dicom-send`, `nifti-send`, `status-request`.

## Job flow

1. Inbound `dicom-send` → download → `websub/tools:cpu` DICOM→NIfTI.
2. GPU container runs `impact-seg-konfai segment <model> … --ensemble N`.
3. Tools sidecar converts the label NIfTI to DICOM SEG using
   `docker/structures_fine.tsv` or `structures_coarse.tsv`.
4. Publish SEG via `dicom-send`, a compact `RESULT: {…}` status line, then
   **`Segmentation complete`**.
5. Cache under `/var/lib/websub-workers/results/IMPACTSEG/…`
   (`{model}-e{ensemble}`).

Inbound `nifti-send` skips DICOM conversion and publishes the NIfTI labelmap
only (no reference series → no SEG).

## Precompute worklist cache (fine-3d × 5 folds)

Warm `/var/lib/websub-workers/results/IMPACTSEG/…` from the Hub worklist
SegRoulette catalog so EC/OHIF requests hit the cache. Settings are fixed to
**`fine-3d` / `ensemble=5`**. Complete `fine-3d-e5` hits are skipped (including
series already run from IDC · ABDOMEN · CT).

```bash
# Dry-run: probe SeriesInstanceUID, report skip vs would_run
python impactseg/tools/precompute_worklist.py --idc-category ABDOMEN:CT --dry-run

# Smoke one series (--limit ignores cache skips)
python impactseg/tools/precompute_worklist.py --idc-category ABDOMEN:CT --limit 1

# Finish ABDOMEN:CT (resume-safe; skips complete fine-3d-e5 hits)
python impactseg/tools/precompute_worklist.py --idc-category ABDOMEN:CT

# All CT/MR rows in the catalog (multi-day)
python impactseg/tools/precompute_worklist.py --all
```

Optional: `--manifest /path/to/segroulette-worklist.json` (otherwise downloads
from SlicerWebSub-js), `--progress PATH`, `--keep-jobs`. Progress JSONL defaults
to `/var/lib/websub-workers/jobs/IMPACTSEG/precompute-progress.jsonl`.
`--limit N` stops after N non-skip rows so smoke still runs after existing cache hits.

Requires local `websub/impactseg:cu128`, `websub/tools:cpu`, and HF weights with
all five `fine-3d` folds.

## Evidence Creator dialog — SlicerWebSub-js handoff

Implement in [SlicerWebSub-js](https://github.com/mbellehumeur/SlicerWebSub-js)
on the client machine. Closest analogues: EUCAIM / TotalSegmentator / dental
(DICOM in → SEG overlay) + multi-option dialog like TANGERINE (`model` /
`ensemble` in run context).

### 1. Sync product card

Add to `packages/client/tools/sync_inference_info.js`:

```js
{ name: 'impactseg.info.json', srcRel: path.join('impactseg', 'impactseg.info.json') },
```

```bash
node packages/client/tools/sync_inference_info.js
```

### 2. Catalog / protocol wiring

| File | Change |
|------|--------|
| `packages/client/src/inferenceServers.js` | Import `impactseg.info.json`; append to `HUB_INFERENCE_SERVERS`; in `buildInferenceRunContextExtras`, if `id === 'impactseg'` return `{ model, ensemble }` |
| `packages/client/src/statusProtocol.js` | `IMPACTSEG_PRODUCT_ALIASES = ['IMPACTSEG']`; include in `isInferenceProduct` / SEG-complete handling |
| `packages/websub-worker-clients/src/modality.js` | CT / CBCT / MR eligibility for `impactseg` |
| `packages/websub-worker-clients/src/evidenceCreatorsDialog.js` | Model + Ensemble selects; `MODALITY_BLOCK_LABELS.impactseg = 'Needs CT / CBCT / MR'`; put `model` / `ensemble` on Run `contextExtras` |
| `packages/ohif-extension/src/components/EvidenceCreatorsDialog.tsx` | Pretty-print RESULT (`model` / `ensemble` / `seg`); treat **`Segmentation complete`** like other SEG products (load overlay; keep dialog open) |
| `packages/websub-worker-clients/src/index.js` | Re-export new modality helper if needed |

Multi-instance: reuse existing picker (`target.product.name=IMPACTSEG` +
`target.subscriber.name`). See workers `docs/multi-instance.md`.

### 3. RESULT contract

```text
RESULT: {"seg":"segmentation.seg.dcm","model":"fine-3d","ensemble":1,"cache_model":"fine-3d-e1"}
Segmentation complete
```

Plus a `dicom-send` of `segmentation.seg.dcm` targeted at the requester.

### 4. Dialog UX

- Title: **IMPACT-Seg**
- Blurb: One model for CT, CBCT and MRI — 126 whole-body structures (or 11 coarse tissue/region classes) for radiotherapy imaging. Research use only.
- Options:
  - **Model** (default Fine 3D): `fine-3d` | `fine-2.5d` | `coarse` (maps to HF app `coarse-3d`)
  - **Ensemble** (default 1 fold): `1` | `5` — disable / force `1` when model is coarse
- CT / CBCT / MR enables Run; other modalities gated (“Needs CT / CBCT / MR”)
- On success: load published DICOM SEG; summary log line; dialog stays open

Out of scope for JS (for now): dedicated worklist org/manifest.

## Citation

Hémon, Cédric; Boussot, Valentin; McCormick, Matthew; Zimmermann, Lukas;
Kurz, Christopher; Landry, Guillaume (2026). IMPACT-Seg: Consistent Anatomical
Segmentation and Representation Learning Across CT, CBCT, and MRI.
arXiv:2611.32903. https://arxiv.org/abs/2611.32903
