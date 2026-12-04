# FleXray Docker image (`websub/flexray:cu128`)

PyTorch cu128 + `flexray[dicom]` + `highdicom` + `pylibjpeg` (JPEG Lossless
DICOM decode). Model weights are **not** baked in.

## Build

From the repo root:

```bash
docker build -t websub/flexray:cu128 \
  -f flexray/docker/Dockerfile flexray/docker
```

## Weights (host)

Default flagship member (`flux0375`):

```bash
mkdir -p /var/lib/websub-workers/models/flexray
huggingface-cli download VictorButoi/flexray \
  --revision 6b63ddf09cfdff99aea494e3738cf243a4e22cdb \
  --local-dir /var/lib/websub-workers/models/flexray/hf \
  --include "members/flux0375/*" "ensemble.json" \
  --exclude "*.onnx"
```

For `quality=high|xhigh` (full ensemble), download all members (omit `--include` except optionally excluding ONNX):

```bash
huggingface-cli download VictorButoi/flexray \
  --revision 6b63ddf09cfdff99aea494e3738cf243a4e22cdb \
  --local-dir /var/lib/websub-workers/models/flexray/hf \
  --exclude "*.onnx"
```

## Manual smoke run

```bash
docker run --rm --gpus all \
  -e FLEXRAY_DEVICE=cuda \
  -e FLEXRAY_QUALITY=low \
  -e HF_HUB_OFFLINE=1 \
  -v /path/to/dicom_dir:/data/input:ro \
  -v /path/to/out:/data/output \
  -v /var/lib/websub-workers/models/flexray:/models:ro \
  websub/flexray:cu128
```

Outputs: `segmentation.seg.dcm`, `meta.json`.
