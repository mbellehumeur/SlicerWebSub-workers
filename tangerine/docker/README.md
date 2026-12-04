# TANGERINE Docker image

GPU inference image for chest-CT encoder embeddings from
[3D-MAE-MedImaging](https://github.com/niccolo246/3D-MAE-MedImaging) (TANGERINE).

**Research / non-commercial (CC-BY-NC). Not for clinical use.**

## Build

From the workers repo root:

```bash
docker build -t websub/tangerine:cu128 \
  -f tangerine/docker/Dockerfile tangerine/docker
```

Also build the shared DICOM conversion sidecar (for `dicom-send`):

```bash
docker build -t websub/tools:cpu \
  -f tools/docker/Dockerfile tools/docker
```

## Weights (host mount, not baked in)

```bash
mkdir -p /var/lib/websub-workers/models/tangerine
# Download tangerine.pth (~1.3 GB) from https://zenodo.org/records/18835750
# into that directory.
```

Mounted read-only at `/models` inside the container.

## Manual smoke

```bash
docker run --rm --gpus all \
  -e TANGERINE_DEVICE=cuda \
  -e TANGERINE_EMBEDDING_TYPE=pre_logits \
  -v /path/to/dir/with/volume.nii.gz:/data/input:ro \
  -v /tmp/tangerine-out:/data/output \
  -v /var/lib/websub-workers/models/tangerine:/models:ro \
  websub/tangerine:cu128
```

Outputs: `embeddings.json`, `embeddings.npy`.

| Env | Meaning |
|-----|---------|
| `TANGERINE_DEVICE` | `cuda` or `cpu` |
| `TANGERINE_EMBEDDING_TYPE` | `pre_logits` (default), `class`, `pooled`, `concat` |
| `TANGERINE_INPUT_SIZE` | cubic resample size (default `256`) |
| `TANGERINE_WEIGHTS` | filename under `/models` (default `tangerine.pth`) |
| `TANGERINE_AMP` | `1` to enable CUDA autocast |
