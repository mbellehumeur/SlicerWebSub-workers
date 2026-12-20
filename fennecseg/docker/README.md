# FennecSeg Docker image (`websub/fennecseg:cu128`)

Runs [FennecSeg](https://github.com/pycadd/FennecSeg) 0.4.0 against Hugging Face
weights [`amine0110/fennecseg`](https://huggingface.co/amine0110/fennecseg).

Weights are **not** baked in. Mount a host `HF_HOME` at `/models`.

## Build

```bash
docker build -t websub/fennecseg:cu128 \
  -f fennecseg/docker/Dockerfile fennecseg/docker
```

## Weights

Populate the Hub cache under the runtime models tree (revision pinned by the worker):

```bash
mkdir -p /var/lib/websub-workers/models/fennecseg
HF_HOME=/var/lib/websub-workers/models/fennecseg \
  hf download amine0110/fennecseg \
  --revision 2176e59e34cf913309130e83bce01d5a26ae2233
```

A flat layout also works (`…/fennecseg/abdomen14/weights.safetensors` + `model.json`).
The entrypoint loads a local package or the pinned Hub snapshot before calling
`fennecseg.load`, so inference uses the worker revision rather than `main`.

## Manual smoke

```bash
docker run --rm --gpus all \
  -e FENNECSEG_MODEL=abdomen14 \
  -e FENNECSEG_DEVICE=cuda \
  -e HF_HOME=/models \
  -v /var/lib/websub-workers/models/fennecseg:/models \
  -v "$PWD/in:/data/input:ro" \
  -v "$PWD/out:/data/output" \
  websub/fennecseg:cu128
```

Expect `/data/output/abdomen14_seg.nii.gz`, `structures.tsv` (`index` → `name`),
and `meta.json`. On Hub `dicom-send` jobs, `websub/tools:cpu` turns those into a
named DICOM SEG against the original series.

Do **not** set `HF_HUB_OFFLINE=1` unless a smoke test shows the cached snapshot
loads without a Hub lookup.

## Env

| Env | Meaning |
|-----|---------|
| `FENNECSEG_MODEL` | Catalog id (`abdomen14` default, `thorax7`, `vessels14`, `spine26`, `ribs26`, `skeleton11`, `muscles10`, `organs9`, `limbs28`) |
| `FENNECSEG_DEVICE` | `cuda` or `cpu` |
| `HF_HOME` | Hugging Face home (default `/models`) |
