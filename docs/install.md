# Host install (workers + mHub Docker)

Commands for you to run on the worker machine. Keep **code** in the git tree; keep **heavy data** and **Docker layers** outside it.

## Directory map

| Role | Path |
|------|------|
| Source (git + Cursor Open Folder) | `/home/mbellehumeur/src/SlicerWebSub-workers` |
| Runtime root | `/var/lib/websub-workers/` |
| Model weights / caches | `/var/lib/websub-workers/models/` |
| Per-run input/output scratch | `/var/lib/websub-workers/jobs/` |
| Durable inference results | `/var/lib/websub-workers/results/` |
| Results mirror (USB, optional) | `/run/media/mbellehumeur/Backup Plus/websub-results/` |
| Docker images/layers | `/var/lib/docker` (default; move later only if `/` is too small) |

**Rule:** repo = code; `/var/lib/websub-workers` = heavy data; Docker graph ≠ git tree.

Override the runtime root if needed:

```bash
export WEBSUB_WORKERS_RUNTIME_ROOT=/var/lib/websub-workers
```

### Results cache layout

Key = **product + SeriesInstanceUID (or content hash) + model + options_hash**:

```text
/var/lib/websub-workers/results/
  {product}/                         # e.g. DENTAL_SEG, MHUB, EUCAIM
    series/{SeriesInstanceUID}/      # DICOM series, or:
    content/{sha256}/                # NIfTI without series UID
      {model}/
        {options_hash}/
          meta.json
          output/                    # published artifact(s)
```

On a complete hit (`meta.json` `status=complete` and listed files present), workers republish cached outputs and skip inference.

### Results mirror (USB)

When the drive is mounted, new stores are also copied under the mirror root (same relative tree). Lookup uses local first, then the mirror; a USB hit is hydrated into `/var/lib/websub-workers/results/` so publish paths stay local.

```bash
# default (create once; first store also mkdir's)
mkdir -p "/run/media/mbellehumeur/Backup Plus/websub-results"

# override or disable (empty = off)
export WEBSUB_RESULTS_MIRROR="/run/media/mbellehumeur/Backup Plus/websub-results"
# export WEBSUB_RESULTS_MIRROR=
```

Mirror failures (unplugged, NTFS errors, disk full) are logged and do not fail the job. Existing local caches are not bulk-copied; optional one-shot `rsync` is a manual ops step.

## 1. Runtime directories

From the repo root:

```bash
./scripts/setup_runtime_dirs.sh
```

Creates `/var/lib/websub-workers/{models,jobs,results}` (idempotent) and chowns them to your user. Requires `sudo`.

Check:

```bash
ls -la /var/lib/websub-workers
```

## 2. Docker Engine

On Ubuntu, install the distro packages (example for this host):

```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

Log out and back in (or `newgrp docker` / install `util-linux-extra` if needed) so the `docker` group applies.

Check:

```bash
docker --version
docker run --rm hello-world
```

Leave the Docker data root at `/var/lib/docker` unless disk space on `/` becomes a problem.

## 3. NVIDIA Container Toolkit (GPU in containers)

Confirm the **host** driver first:

```bash
nvidia-smi
```

Install the toolkit so containers can use the GPU. Requires `curl`. `nvidia-container-toolkit` is usually **not** in Ubuntu repos; use NVIDIA’s apt repository ([install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

```bash
sudo apt-get install -y curl

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Check GPU access inside a container (adjust the CUDA image tag if the pull fails):

```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu24.04 nvidia-smi
```

**RTX 50-series / Blackwell:** published `mhubai/*` images (older CUDA) do not
include kernels for these GPUs. The MHUB worker falls back to CPU unless you
build local `*:cu128` tags or set `MHUB_FORCE_GPU=1`. EUCAIM uses local-only
`websub/eucaim-*:cu128` builds (PyTorch cu128) and keeps `--gpus` on Blackwell.
See [`mhub/README.md`](../mhub/README.md) and [`eucaim/README.md`](../eucaim/README.md).

For Dental Segmentator / TotalSegmentator / Vox2SegLAM on this GPU, build the
cu128 images and use the Docker workers
(`dental_segmentator/dental_segmentator_docker.py`,
`total_segmentator/total_segmentator_docker.py`,
`vox2seglam/vox2seglam_docker.py`). Weights stay under
`/var/lib/websub-workers/models/{dental_segmentator,totalsegmentator,vox2seglam}`
(downloaded on first run). See
[`dental_segmentator/docker/README.md`](../dental_segmentator/docker/README.md),
[`total_segmentator/docker/README.md`](../total_segmentator/docker/README.md),
and [`vox2seglam/docker/README.md`](../vox2seglam/docker/README.md).

For **DICOM ↔ NIfTI / DICOM SEG** conversion shared across workers, build the
CPU tools sidecar once:

```bash
docker build -t websub/tools:cpu \
  -f tools/docker/Dockerfile tools/docker
```

Override with `WEBSUB_TOOLS_DOCKER_IMAGE`. Host helpers live in
[`runtime/tools_runner.py`](../runtime/tools_runner.py); see
[`tools/docker/README.md`](../tools/docker/README.md). Vox2SegLAM uses this
image for `dicom-send` in and SEG out.

For **MHub** models on Blackwell, optionally build **local-only**
`websub/mhub-base:cu128` and `websub/mhub-<model>:cu128` (do **not** push to a
registry). The MHUB worker prefers those tags when present; otherwise it pulls
`mhubai/<model>:latest` and falls back to CPU. See
[`mhub/docker/README.md`](../mhub/docker/README.md).

For **EUCAIM** models, build local cu128 images (no Harbor) via
[`eucaim/docker/build_cu128.sh`](../eucaim/docker/build_cu128.sh). Layers stay
under `/var/lib/docker`. See [`eucaim/docker/README.md`](../eucaim/docker/README.md).

For **FleXray** (CR/DX anatomy SEG), build the cu128 image and download HF
weights (flagship `flux0375` by default):

```bash
docker build -t websub/flexray:cu128 \
  -f flexray/docker/Dockerfile flexray/docker
mkdir -p /var/lib/websub-workers/models/flexray
huggingface-cli download VictorButoi/flexray \
  --revision 6b63ddf09cfdff99aea494e3738cf243a4e22cdb \
  --local-dir /var/lib/websub-workers/models/flexray/hf \
  --include "members/flux0375/*" "ensemble.json" \
  --exclude "*.onnx"
```

See [`flexray/docker/README.md`](../flexray/docker/README.md) and
[`flexray/README.md`](../flexray/README.md).

### IMPACTSeg (optional)

```bash
docker build -t websub/impactseg:cu128 \
  -f impactseg/docker/Dockerfile impactseg/docker
mkdir -p /var/lib/websub-workers/models/impactseg
HF_HOME=/var/lib/websub-workers/models/impactseg \
  hf download HCedric/IMPACTSeg \
  --revision 21c630b7987c70fac1bd5dd4613f5b3bab56a3d8
```

Default `ensemble=5` needs all five folds of the chosen fine app; `ensemble=1`
only needs one fold. See [`impactseg/docker/README.md`](../impactseg/docker/README.md)
and [`impactseg/README.md`](../impactseg/README.md).

### nnU-Net Model Hub (optional)

```bash
docker build -t websub/nnunet:cu128 \
  -f nnunet/docker/Dockerfile nnunet/docker
mkdir -p /var/lib/websub-workers/models/nnunet
```

Weights download on first use into `/var/lib/websub-workers/models/nnunet`
(`nnUNet_hub_cache`). v1 catalog is the 66 single-channel official hub models
in [`nnunet/models.json`](../nnunet/models.json). See
[`nnunet/docker/README.md`](../nnunet/docker/README.md) and
[`nnunet/README.md`](../nnunet/README.md).

## 4. Smoke checks (no large mHub / EUCAIM builds)

```bash
docker --version
python3 mhub/MHubSkill/scripts/mhub_helper.py info
python3 -c "import sys; sys.path.insert(0,'eucaim'); from docker_runner import load_models_catalog, validate_model; print(sorted(load_models_catalog())); validate_model('liver_tumour')"
```

Do **not** pull large `mhubai/<model>:latest` or build all EUCAIM cu128 images
until you intentionally cache a model. Those layers land under `/var/lib/docker`;
model weight caches for workers should use `/var/lib/websub-workers/models/`.

## 5. Python deps (workers)

Ubuntu system Python is PEP 668 managed — use a venv:

```bash
sudo apt-get install -y python3-venv python3-full
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This installs the in-repo Hub client (`./python_client`) and `pydicom` (series UID reads for the results cache).

See the root [README](../README.md) for running the hub and workers.
