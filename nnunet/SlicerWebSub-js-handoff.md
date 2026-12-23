# nnU-Net Evidence Creator — client handover

Implement in [SlicerWebSub-js](https://github.com/mbellehumeur/SlicerWebSub-js)
and, for IRA, in the SlicerLive host the hub builds. This workers repo is
the source of truth for the product card and catalog.

Copy the FennecSeg JS wiring already on SlicerWebSub-js `main`
(commit `22a06c6`, doc [`docs/fenseg.md`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/docs/fenseg.md)).
nnU-Net uses the same Evidence Creator contract: checkbox catalog,
`context.models`, one SEG per selected model, final status **`Job complete`**.

Worker docs: [`README.md`](README.md). Catalog: [`models.json`](models.json).
Product card: [`nnunet.info.json`](nnunet.info.json).

## Product

| Field | Value |
|-------|--------|
| Hub product | `NNUNET` |
| Catalog id | `nnunet` |
| Title | nnU-Net |
| Hub event | `dicom-send` (NIfTI jobs use `nifti-send`) |
| Runtime | Docker `websub/nnunet:cu128` + sidecar `websub/tools:cpu` |
| v1 input | one CT or one MRI series (single-channel, one 3D volume) |
| Output | one DICOM SEG per selected model (`target.actor=ID`) |
| Final status | `Job complete` |
| Empty model | `Job completed with no output ({model})` |

v1 catalog has **66** official hub ids. Multi-channel ids in
`models.json` → `deferredMultiChannel` are out of the picker and the worker
rejects them (`not in the v1 catalog`).

4D / cine NIfTI fails on the worker. The dialog does not special-case cine
series (`acdc`, `mnms`).

## JS / hub context contract

Inbound `dicom-send` / `nifti-send` `event.context`:

| Field | Required | Meaning |
|-------|----------|---------|
| `files` | yes | Study / series payload |
| `models` | yes* | Array of catalog ids |
| `model` | yes* | Single catalog id |
| `seriesInstanceUID` | no | Preferred series key; enables pre-download cache skip |

\* Require **`models` and/or `model`**. Unknown ids → `ERROR`.
Aliases: `Model`, `modelId`, `model_id`.

Publish `{ models: ["kits2019", "msd-spleen"] }` from the Run path.
Multi-instance pin: `target.product.name=NNUNET` plus
`target.subscriber.name`. Status-update lines stay requester-only.

## Dialog UX (OHIF, worklist, IRA)

Reuse the shared mHub / EUCAIM / FennecSeg picker (`createPicker` in
[`packages/websub-worker-clients/src/evidenceCreatorsDialog.js`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/websub-worker-clients/src/evidenceCreatorsDialog.js)
and the OHIF twin). Catalog supplies the 66 tickable models. mHub supplies
the chrome: Body part, Find anatomy, checkbox list, “Select at least one
model”, `context.models`.

- Title **nnU-Net**
- Blurb: Official nnU-Net Model Hub — tick one or more single-channel models.
  Research use only; weight licenses vary.
- Default: no model pre-checked
- Product gate: **CT / MR** (`Needs CT/MR`)
- Per-model filter: keep models whose catalog `modalities` include the open
  study. Mixed ids `amos2022`, `care2025-whs`, `topcow2024` list CT and MR.
- CBCT studies stay gated. `normalizeStudyModality` keeps `CBCT`. v1 is CT or
  MRI. `toothfairy2` / `toothfairy3` are catalogued as `modalities: ["CT"]`
  (`toothfairy3` channel is CBCT) and appear for CT studies.
- Run requires ≥1 selected model
- On success: load each published DICOM SEG. OHIF keeps the dialog open on
  `Job complete` the same way FennecSeg does, so the multi-SEG log stays
  visible.

## Surfaces

| Host | Where the dialog lives | What to change |
|------|------------------------|----------------|
| Worklist | Shared vanilla dialog via [`packages/worklist/inference-info-dialog.ts`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/worklist/inference-info-dialog.ts) (`createEvidenceCreatorsDialog`) | Register `nnunet` in the shared catalog + picker. No dedicated worklist org. `packages/worklist/inference-servers.ts` falls back to `open${server.id}Btn`. |
| OHIF | React twin [`EvidenceCreatorsDialog.tsx`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/ohif-extension/src/components/EvidenceCreatorsDialog.tsx) + [`HubModelPickerPanel.tsx`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/ohif-extension/src/components/HubModelPickerPanel.tsx) + [`HubService.ts`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/ohif-extension/src/services/HubService/HubService.ts) | Mirror every FennecSeg branch. |
| IRA | SlicerLive, built by the hub from `render/demos/ira/ira-browser.ts` (`./build_clients.sh ira`). Served as `/ira/ira.html`. | See **IRA** below. SlicerWebSub-js alone does not update IRA. |

`@slicer-hub/websub-worker-clients` is the shared Evidence Creator package
for OHIF and IRA. Worklist already mounts it.

## SlicerWebSub-js file checklist

Clone SlicerWebSub-js next to SlicerWebSub-workers so
`packages/client/tools/sync_inference_info.js` can see
`../SlicerWebSub-workers`.

### 1. Sync product card

Add to `packages/client/tools/sync_inference_info.js`:

```js
{ name: 'nnunet.info.json', srcRel: path.join('nnunet', 'nnunet.info.json') },
```

Strip `localCapable` after copy, same as FennecSeg. The worker card sets
`"localCapable": true`; there is no browser runtime.

```bash
node packages/client/tools/sync_inference_info.js
```

Synced card must omit `localCapable`. Keep `id`, `product`, `title`,
`summary`, license, cite, `hubEvent`, `enabled`.

### 2. Client catalog / protocol

Match product name **`NNUNET` exactly**. EUCAIM already uses
`NNUNET_EUCAIM` / `NNUNET-EUCAIM`. A `startsWith('NNUNET')` matcher would
classify EUCAIM as nnU-Net.

| File | Change |
|------|--------|
| `packages/client/src/inferenceServers.js` | Import `nnunet.info.json`; append to `HUB_INFERENCE_SERVERS`. In `normalizeInfo`, skip `localCapable` for `id === 'nnunet'`. In `buildInferenceRunContextExtras`, if `id === 'nnunet'` return `{ models }` like mhub / eucaim / fennecseg. |
| `packages/client/src/statusProtocol.js` | `NNUNET_PRODUCT_ALIASES = ['NNUNET']`; `isNnunetProduct`; include in `isInferenceProduct`; `nnunetAvailableFromStatusResponses`. |
| `packages/client/src/statusProbe.js` | `productMatchesInferenceServer`: `if (server.id === 'nnunet') return isNnunetProduct(productName);` |
| `packages/client/src/hubProducts.js` | Exact `NNUNET` matcher. |
| `packages/client/src/index.d.ts` | Export the new aliases and helpers. |

### 3. Slim catalog

Add `packages/websub-worker-clients/src/nnunet-models.ts`, modeled on
`fennecseg-models.ts`. Source: workers `nnunet/models.json` → `models[]`
only (skip `deferredMultiChannel`).

Each slim row (`MhubModelDef`):

- `name`: catalog `id` (picker checkbox value and published model id)
- `label`, `description`, `modalities`, `category`, `segments`
- `githubUrl`: `https://github.com/MIC-DKFZ/nnUNet` (or the Hugging Face
  `repoId` if you prefer a per-model link)
- `cite` / `citeUrl`: Isensee 2021, or leave empty and rely on the product card
- `bodyParts`: catalog has no `bodyParts`. Infer at slim-catalog build time
  from `description` + `segments` + `id` with `inferMhubBodyPartFromText`.
  Remap `Lung` → `Chest`, `Kidney` / `Liver` → `Abdomen`, `Prostate` →
  `Pelvis` (same as FennecSeg). Whole-body ids such as
  `totalsegmentator-ct` and `enhance-pet-1-6k-ct` should land on
  `WHOLEBODY` when the text supports it. Models with no hit stay visible
  under All body parts.

Reuse mHub helpers: `listMhubModelsForModality` (or a local copy that
normalizes MRI→MR), `listMhubBodyPartsForModels`,
`listMhubModelsForBodyPart`, `findMhubModelsForAnatomy`,
`mhubContextHintsFromImagingStudy`.

Export from `packages/websub-worker-clients/src/index.js` and `index.d.ts`:
`NNUNET_MODELS`, `listNnunetModelsForModality`, body-part / anatomy /
infer / context-hint helpers.

Find anatomy matches catalog `segments` strings (`liver`, `spleen`, …).

### 4. Modality gate

`packages/websub-worker-clients/src/modality.js`:

- `isNnunetEligibleModality`: `CT` or `MR` after `normalizeStudyModality`
- `modalityEligibilityForServer`: branch for `nnunet`. Unknown ids currently
  return `{ ok: true }`, so a missing branch would allow CR / DX / PT / CBCT.

### 5. Shared dialog (worklist)

`packages/websub-worker-clients/src/evidenceCreatorsDialog.js`:

- `MODALITY_BLOCK_LABELS.nnunet = 'Needs CT/MR'`
- `createPicker` id `'nnunet'`, brand `nnU-Net`, `modalitySummary: 'CT/MR'`
- Add to `pickers`; append the panel; `nnunet.reset()` on open
- Existing picker Run path already requires ≥1 model and publishes
  `buildInferenceRunContextExtras(server, { models })`

### 6. OHIF twin

[`EvidenceCreatorsDialog.tsx`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/ohif-extension/src/components/EvidenceCreatorsDialog.tsx):

- Import the nnU-Net list / infer helpers
- State: selected models + picker state; reset on open
- `isNnunet = selectedServer?.id === 'nnunet'`
- `activeModelPicker` brand `nnU-Net`
- Run publishes `{ models: modelIds }`
- Row label `Needs CT/MR`
- Render `HubModelPickerPanel` with `brandLabel="nnU-Net"`,
  `idPrefix="ec-nnunet"`, `modalitySummary="CT/MR"`
- `keepOpenAfterJobRef.current = isImpactseg \|\| isFennecseg \|\| isNnunet`
- `Job complete` is already a success terminal

[`HubService.ts`](https://github.com/mbellehumeur/SlicerWebSub-js/blob/main/packages/ohif-extension/src/services/HubService/HubService.ts)
`publishInferenceServerSend`: pass `{ models }` when
`server.id === 'nnunet'`. Status-update lines already broadcast to the
dialog. SEG `dicom-send` already hydrates overlays.

### 7. Docs and rebuild

Add `docs/nnunet.md` in SlicerWebSub-js (same shape as `docs/fenseg.md`).

Rebuild worklist, OHIF, and any packages that embed the catalog.
FennecSeg commit `22a06c6` also rebuilt `packages/ihe-aira/aira.js` and
`packages/webxr/webxr.js`.

Hub SPA install lives in SlicerWebSub (`WebSubInterface/hub`,
`./build_clients.sh worklist ohif ira`).

## IRA

Hub builds IRA from SlicerLive
`render/demos/ira/ira-browser.ts`. Public tree
`mbellehumeur/SlicerLive` branch `pw46-conferencing` still uses the
duplicate Medical Inference window in
`render/demos/ira/ira-inference.ts` + `ira.html` (Oct 2026). That host
special-cases mHub, TotalSegmentator, and FleXray. It does not import
`createEvidenceCreatorsDialog`. EUCAIM, FennecSeg, IMPACTSeg, TANGERINE,
and nnU-Net therefore need host work even after SlicerWebSub-js is updated.

Preferred: switch IRA to `createEvidenceCreatorsDialog`, same mount as
worklist (session, imaging-study context, `publishCastUrlSend`). Then
rebuild IRA so `HUB_INFERENCE_SERVERS` includes `nnunet`. That also
restores products added since October and the multi-instance pin.

If that host is still the duplicate dialog and a full migrate is deferred:
add an nnU-Net picker in `ira-inference.ts` + `ira.html` (copy the mHub
block) and publish `{ models }` on Run. Listing `NNUNET` from a rebuilt
client catalog without sending `models` makes the worker return `ERROR`.

Confirm the SlicerLive clone the hub actually builds before choosing.

## v1 catalog ids (66)

Use these ids as slim-catalog `name` values. Omit every
`deferredMultiChannel` id.

```
acdc, adrenal-acc-ki67, aeropath, aiib2023, amos2022, aortaseg2024,
atlas2022-stroke, atlas2023-liver, atm2022, atriaseg2018, brats2024-men-rt,
btcv, care2025-whs, cc-tumor-heterogeneity, chaos-mri, cirrmri600,
covid-19-20, crossmoda2022-cet1, ctspine1k, curvas, duke-liver, emidec,
enhance-pet-1-6k-ct, fedbca, flare2022, hanseg-ct, imagecas, kipa2022,
kits2019, kits2021, kits2023, lidc-idri, lld-mmri, mnms, mouse-tumor-ct,
mre-bowel, msd-colon, msd-heart, msd-hepaticvessel, msd-hippocampus,
msd-liver, msd-lung, msd-pancreas, msd-spleen, nci-isbi2013,
nih-pancreas-ct, nsclc-radiomics, panorama, parse2022, pddca, promise12,
ribfrac, segrap2023, segthor, soft-tissue-sarcoma, spider, tom500,
toothfairy2, toothfairy3, topcow2024, totalsegmentator-ct,
trials2025-task3, veela, verse2019, verse2020, word
```

Deferred (reject / hide): `autopet2023`, `brain-mets-lung-mri`, `brats2021`,
`brats2024-africa`, `brats2024-gli`, `brats2024-goat`, `brats2024-met`,
`brats2024-ped`, `hecktor2022`, `isles2022`, `mama-mia`, `mrbrains2018`,
`msd-braintumour`, `msd-prostate`, `upenn-gbm`, `wmh2017`.

## Verify

- CT study: nnU-Net enabled; CT and CT+MR models listed. MR study: MR and
  CT+MR models. CR / DX / PT / CBCT: gated `Needs CT/MR`.
- Run with zero models blocked. Run with one or more publishes
  `context.models`.
- Worker `Job complete` loads each SEG overlay in OHIF, worklist-opened
  viewers, and IRA.
- Status probe matches product `NNUNET`. EUCAIM product `NNUNET_EUCAIM`
  stays EUCAIM.
- Product card in the dialog is hub-online only (`localCapable` stripped).

## Citation

Isensee, F., et al. (2021). nnU-Net: a self-configuring method for deep
learning-based biomedical image segmentation. Nature Methods.
https://doi.org/10.1038/s41592-020-01008-z
