# IMPACTSeg Docker image (`websub/impactseg:cu128`)

Runs [impact-seg-konfai](https://pypi.org/project/impact-seg-konfai/) 1.9.0
against Hugging Face apps [`HCedric/IMPACTSeg`](https://huggingface.co/HCedric/IMPACTSeg).

Weights are **not** baked in. Mount a host `HF_HOME` at `/models`.

## Build

```bash
docker build -t websub/impactseg:cu128 \
  -f impactseg/docker/Dockerfile impactseg/docker
```

## Weights

Populate the Hub cache under the runtime models tree (revision pinned by the worker):

```bash
mkdir -p /var/lib/websub-workers/models/impactseg
HF_HOME=/var/lib/websub-workers/models/impactseg \
  hf download HCedric/IMPACTSeg \
  --revision 21c630b7987c70fac1bd5dd4613f5b3bab56a3d8
```

Default `ensemble=5` needs all five folds under `fine-3d/` / `fine-2.5d/`;
`ensemble=1` only needs one fold of the chosen fine app.

## Manual smoke

```bash
docker run --rm --gpus all \
  -e IMPACTSEG_MODEL=fine-3d \
  -e IMPACTSEG_ENSEMBLE=5 \
  -e HF_HOME=/models \
  -v /var/lib/websub-workers/models/impactseg:/models \
  -v "$PWD/in:/data/input:ro" \
  -v "$PWD/out:/data/output" \
  websub/impactseg:cu128
```

Expect `/data/output/segmentation.nii.gz` and `meta.json`. KonfAI writes
`Output.mha` under the scratch tree; the entrypoint converts it to NIfTI.

Do **not** set `HF_HUB_OFFLINE=1`: KonfAI lists app folders via the Hub API
even when weights are already cached under `HF_HOME`.

## Env

| Env | Meaning |
|-----|---------|
| `IMPACTSEG_MODEL` | `fine-3d` (default), `fine-2.5d`, `coarse-3d` (alias `coarse`) |
| `IMPACTSEG_ENSEMBLE` | `5` (default) or `1` (`coarse-*` forced to 1) |
| `IMPACTSEG_DEVICE` | `cuda` or `cpu` |
| `HF_HOME` | Hugging Face home (default `/models`) |
