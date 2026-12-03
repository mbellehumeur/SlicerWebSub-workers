# MHub cu128 images (local only)

Blackwell / RTX 50-friendly rebuilds of [MHub](https://mhub.ai) models.
Tags are **`websub/mhub-<model>:cu128`** and stay on this machine.

**Do not** `docker push` these images (or `websub/mhub-base:cu128`) to Docker
Hub or any other registry.

## Why

Published `mhubai/*:latest` images ship older PyTorch without sm_120 kernels.
The MHUB worker falls back to CPU on those hosts unless a local cu128 image
exists for the model.

## Build base (once)

From the workers repo root:

```bash
docker build -t websub/mhub-base:cu128 \
  -f mhub/docker/base/Dockerfile \
  mhub/docker/base
```

Smoke:

```bash
docker run --rm --gpus all --entrypoint python websub/mhub-base:cu128 \
  -c "import torch; print(torch.__version__, torch.cuda.get_arch_list()); print(torch.randn(1).cuda())"
```

Base uses **Ubuntu 24.04** (CUDA 12.8) so `plastimatch` is available via apt.

## Catalog coverage

**Still skipped:** `totalsegmentator` — use dedicated
`websub/totalsegmentator:cu128` (TotalSeg product).

### Wave 1 (8 GB-friendly)

Organ / patch nnU-Net, lungmask, prostate/cardiac limited FOV, light Grand
Challenge baselines — see `WAVE1` in [`build_all_cu128.sh`](build_all_cu128.sh).

### Wave 2 (previously skipped)

| Model | Notes |
|-------|-------|
| `mrsegmentator` | Whole-body multi-organ — may OOM on 8 GB at inference |
| `gc_spider_baseline` | High class-count spine — may OOM on 8 GB |
| `gc_autopet_fpr` | Whole-body PET/CT — may OOM on 8 GB |
| `fmcib_radiomics` | Foundation model — may OOM on 8 GB |
| `msk_smit_lung_gtv` | Nested venv; torch rewritten to cu128 |
| `gc_tiger_lb2` | Nested ASAP `.venv38`; torch/vision from **cu118** (no py3.8 cu128 wheels) |
| `gc_wsi_bgseg` | ASAP + TF 2.11 from PyPI (**best-effort**; NGC tensorrt dropped) |
| `pyradiomics` | CPU-only; cu128 tag for consistency (no GPU benefit) |

Building images does not require 8 GB VRAM. **Inference** on heavy wave-2 models
may still OOM on an RTX 5060 Ti until a larger GPU is available.

Disk: wave 1 ~200–280 GB shared; wave 2 adds roughly **~60–100 GB**.

## Start / stop / status / resume

```bash
./mhub/docker/build_all_cu128.sh start      # background; skips already-ok / local images
./mhub/docker/build_all_cu128.sh status     # ok / building / pending / failed
./mhub/docker/build_all_cu128.sh stop       # finish current model, then exit
./mhub/docker/build_all_cu128.sh stop --kill  # abort active docker build now
./mhub/docker/build_all_cu128.sh resume     # same as start
./mhub/docker/build_all_cu128.sh reset-failed  # requeue failures; keep successes
```

Tracking files (gitignored under `mhub/docker/build/`):

| Path | Role |
|------|------|
| `state.json` | Per-model status + timestamps + errors |
| `batch.pid` | Running worker PID |
| `batch.log` | Runner log |
| `logs/<model>.log` | Per-model build + smoke |
| `report.txt` | Last `status` summary |

## Single model

```bash
./mhub/docker/build_model_cu128.sh <model_id>
```

Each build:

1. Sparse-checkouts the model from [MHubAI/models](https://github.com/MHubAI/models)
2. Rewrites `FROM mhubai/base:latest` → `FROM websub/mhub-base:cu128`
3. **COPY**s the model tree into `/app/models/<id>` (avoids broken `import_mhub_model.sh` git merge against base `/app/.gitignore`)
4. Drops / retargets old `torch` / `torchvision` / `torchaudio` pins; nested `.venv38` (ASAP) uses **cu118** wheels (no cp38 cu128); main venv forced back to cu128
5. Tags **`websub/mhub-<id>:cu128`** locally only

If an older image is missing `/app/models/<id>`, patch with:

```bash
./mhub/docker/inject_model_trees.sh [model_id ...]
```

## Worker behaviour

[`../docker_runner.py`](../docker_runner.py) prefers a local
`websub/mhub-<model>:cu128` when present; otherwise pulls `mhubai/<model>:latest`.
Blackwell CPU fallback applies only to official images, not to `:cu128` tags.

Env:

| Env | Meaning |
|-----|---------|
| `MHUB_CU128_IMAGE_TEMPLATE` | default `websub/mhub-{model}:cu128` |
| `MHUB_FORCE_GPU=1` | keep `--gpus` even for official images on Blackwell |
