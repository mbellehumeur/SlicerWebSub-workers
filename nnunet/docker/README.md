# nnU-Net Docker image (`websub/nnunet:cu128`)

Runs official nnU-Net v2.9.0 Model Hub inference. Weights are **not** baked in.
Mount the host hub cache at `/models` (`nnUNet_hub_cache=/models`).

## Build

```bash
docker build -t websub/nnunet:cu128 \
  -f nnunet/docker/Dockerfile nnunet/docker
```

## Cache

```bash
mkdir -p /var/lib/websub-workers/models/nnunet
```

The first container run for a model downloads only the files needed for the
default fold-all variant. Later runs reuse `/models`.

## Manual smoke

```bash
docker run --rm --gpus all \
  -e NNUNET_MODEL=msd-spleen \
  -e NNUNET_REVISION=<pinned-revision-from-models.json> \
  -e NNUNET_DEVICE=cuda \
  -e nnUNet_hub_cache=/models \
  -v /var/lib/websub-workers/models/nnunet:/models \
  -v "$PWD/in:/data/input:ro" \
  -v "$PWD/out:/data/output" \
  websub/nnunet:cu128
```

Expect `/data/output/msd-spleen_seg.nii.gz` and `meta.json`.

## Env

| Env | Meaning |
|-----|---------|
| `NNUNET_MODEL` | Hub short name (`kits2019`, `msd-spleen`, …) |
| `NNUNET_REVISION` | Pinned Hugging Face commit from `models.json` |
| `NNUNET_FILE_ENDING` | Model file ending (default `.nii.gz`) |
| `NNUNET_DEVICE` | `cuda` or `cpu` |
| `nnUNet_hub_cache` | Hub cache (default `/models`) |
