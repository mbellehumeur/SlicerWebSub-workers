#!/usr/bin/env bash
# Build a local websub/mhub-<model>:cu128 image from MHubAI/models.
# Images stay on this machine — do not docker push.
#
# Usage (from workers repo root):
#   ./mhub/docker/build_model_cu128.sh nnunet_liver
#   ./mhub/docker/build_model_cu128.sh lungmask
#
# Requires: websub/mhub-base:cu128 already built.

set -euo pipefail

MODEL_ID="${1:-}"
if [[ -z "${MODEL_ID}" ]]; then
  echo "Usage: $0 <mhub_model_id>" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BASE_TAG="${MHUB_BASE_IMAGE:-websub/mhub-base:cu128}"
OUT_TAG="${MHUB_CU128_IMAGE_PREFIX:-websub/mhub-}${MODEL_ID}:cu128"
BUILD_ROOT="${MHUB_CU128_BUILD_DIR:-$ROOT/mhub/docker/build}"
CTX="${BUILD_ROOT}/${MODEL_ID}"
REPO_URL="${MHUB_MODELS_REPO_URL:-https://github.com/MHubAI/models.git}"
REPO_BRANCH="${MHUB_MODELS_REPO_BRANCH:-main}"

if ! docker image inspect "${BASE_TAG}" >/dev/null 2>&1; then
  echo "Missing base image ${BASE_TAG}." >&2
  echo "Build it first:" >&2
  echo "  docker build -t ${BASE_TAG} -f mhub/docker/base/Dockerfile mhub/docker/base" >&2
  exit 1
fi

echo "=== Local-only build (do not push) ==="
echo "model:  ${MODEL_ID}"
echo "base:   ${BASE_TAG}"
echo "tag:    ${OUT_TAG}"
echo "ctx:    ${CTX}"

rm -rf "${CTX}"
mkdir -p "${CTX}"

# Sparse-checkout only this model's tree
TMP_GIT="${CTX}/.src"
mkdir -p "${TMP_GIT}"
git -C "${TMP_GIT}" init -q
git -C "${TMP_GIT}" remote add origin "${REPO_URL}"
git -C "${TMP_GIT}" sparse-checkout set "models/${MODEL_ID}"
git -C "${TMP_GIT}" fetch -q --depth 1 origin "${REPO_BRANCH}"
git -C "${TMP_GIT}" checkout -q FETCH_HEAD

MODEL_DIR="${TMP_GIT}/models/${MODEL_ID}"
if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "Model path not found in repo: models/${MODEL_ID}" >&2
  exit 1
fi

UPSTREAM_DF="${MODEL_DIR}/dockerfiles/Dockerfile"
if [[ ! -f "${UPSTREAM_DF}" ]]; then
  echo "No Dockerfile at models/${MODEL_ID}/dockerfiles/Dockerfile" >&2
  exit 1
fi

# Put model definition in build context so we can COPY it (avoids broken
# import_mhub_model.sh git merge against /app/.gitignore in the base image).
mkdir -p "${CTX}/models"
rm -rf "${CTX}/models/${MODEL_ID}"
cp -a "${MODEL_DIR}" "${CTX}/models/${MODEL_ID}"

cp "${UPSTREAM_DF}" "${CTX}/Dockerfile.orig"
python3 - "${CTX}/Dockerfile.orig" "${CTX}/Dockerfile" "${BASE_TAG}" "${MODEL_ID}" <<'PY'
import re
import sys

src, dst, base, model_id = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
text = open(src, encoding="utf-8").read()
text = re.sub(
    r"^FROM\s+mhubai/base(?::\S+)?\s*$",
    f"FROM {base}",
    text,
    flags=re.M,
)

CU128 = "https://download.pytorch.org/whl/cu128"
CU118 = "https://download.pytorch.org/whl/cu118"
TORCH_NAME = re.compile(r"^(torch|torchvision|torchaudio)(==\S+)?$")

# Replace import_mhub_model.sh with COPY from build context.
text = re.sub(
    r"^ARG\s+MHUB_MODELS_REPO\s*$",
    "# [websub cu128] MHUB_MODELS_REPO unused — model tree is COPY'd",
    text,
    flags=re.M,
)
text = re.sub(
    r"^RUN\s+buildutils/import_mhub_model\.sh\s+\S+\s+\$\{?MHUB_MODELS_REPO\}?\s*$",
    f"COPY models/{model_id} /app/models/{model_id}",
    text,
    flags=re.M,
)

# ASAP / Ubuntu 20.04 py3.8 bits fail on our Ubuntu 24.04 base.
text = text.replace("libpython3.8-dev", "python3-dev")
text = re.sub(
    r"\brm\s+ASAP-2\.1-py38-Ubuntu2004\.deb\b",
    "rm -f ASAP-2.1-py38-Ubuntu2004.deb",
    text,
)
# curl must fail the layer if the deb is missing
text = text.replace(
    'curl --remote-name --location "https://github.com/computationalpathologygroup/ASAP/releases/download/ASAP-2.1/ASAP-2.1-py38-Ubuntu2004.deb"',
    'curl -fsSL --remote-name --location "https://github.com/computationalpathologygroup/ASAP/releases/download/ASAP-2.1/ASAP-2.1-py38-Ubuntu2004.deb"',
)
# WSI TF stack: NGC tensorrt pin is gone; replace the whole GPU-TF RUN with PyPI TF.
text = re.sub(
    r"RUN uv pip install -n -p \.venv38 pip\s*\\\s*"
    r"&& uv run -p \.venv38 pip install --no-cache-dir\s*\\"
    r".*?--extra-index-url https://pypi\.ngc\.nvidia\.com\s*",
    (
        "# [websub cu128] TF without NGC tensorrt (unavailable); best-effort CPU/partial GPU\n"
        "RUN uv pip install -n -p .venv38 pip \\\n"
        " && uv run -p .venv38 pip install --no-cache-dir tensorflow==2.11.0\n"
    ),
    text,
    flags=re.S,
)
# Tiger ASAP venv: pin SimpleITK wheel before requirements (avoids source build on py3.8).
text = text.replace(
    "uv pip install -n -p .venv38 -r /vuno/requirements.txt",
    "uv pip install -n -p .venv38 simpleitk==2.2.1 "
    "&& uv pip install -n -p .venv38 -r /vuno/requirements.txt",
)


def flatten_run(block_lines: list[str]) -> str:
    parts = []
    for bl in block_lines:
        raw = bl.rstrip()
        if raw.endswith("\\"):
            raw = raw[:-1].rstrip()
        parts.append(raw)
    return " ".join(parts)


def split_and_cmds(flat: str) -> list[str]:
    return [p.strip() for p in re.split(r"\s&&\s", flat) if p.strip()]


def looks_like_old_torch_install(cmd: str) -> bool:
    if "cu128" in cmd and "cu118" not in cmd and "cu116" not in cmd:
        return False
    return bool(
        re.search(r"\btorch(vision|audio)?==", cmd)
        or "torch_stable.html" in cmd
        or "whl/cu116" in cmd
        or "whl/cu118" in cmd
        or re.search(r"\btorch==\S*\+cu11", cmd)
    )


def rewrite_install_cmd(cmd: str) -> list[str]:
    if not looks_like_old_torch_install(cmd):
        return [cmd]

    is_pip = bool(re.search(r"\bpip3?\s+install\b", cmd))
    is_uv = bool(re.search(r"\buv\s+pip\s+install\b", cmd))
    if not (is_pip or is_uv):
        return [cmd]

    m = re.match(r"^(.*?\b(?:pip3?|uv\s+pip)\s+install)\s+(.*)$", cmd)
    if not m:
        return [cmd]
    head, rest = m.group(1), m.group(2)
    tokens = rest.split()

    flags: list[str] = []
    pkgs: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in ("-f", "--find-links", "--extra-index-url", "--index-url", "-i", "-p"):
            if i + 1 < len(tokens):
                flags.extend([t, tokens[i + 1]])
                i += 2
                continue
        if t.startswith("-"):
            flags.append(t)
            i += 1
            continue
        pkgs.append(t)
        i += 1

    kept_flags: list[str] = []
    i = 0
    while i < len(flags):
        t = flags[i]
        if t in ("-f", "--find-links", "--extra-index-url", "--index-url", "-i"):
            val = flags[i + 1] if i + 1 < len(flags) else ""
            if "pytorch.org" in val or "cu116" in val or "cu118" in val:
                i += 2
                continue
            kept_flags.extend([t, val])
            i += 2
            continue
        kept_flags.append(t)
        i += 1

    torch_pkgs = [p for p in pkgs if TORCH_NAME.match(p.split("[", 1)[0])]
    other = [p for p in pkgs if not TORCH_NAME.match(p.split("[", 1)[0])]
    nested = bool(re.search(r"(?:-p\s+\S*\.venv|\.venv\d*)", cmd))
    flag_s = (" " + " ".join(kept_flags)) if kept_flags else ""

    if is_uv and nested and torch_pkgs:
        names: list[str] = []
        for p in torch_pkgs:
            n = p.split("==", 1)[0].split("[", 1)[0]
            if n not in names:
                names.append(n)
        # cu128 has no cp38 wheels — ASAP/.venv38 stacks stay on cu118.
        py38 = bool(re.search(r"(python\s+3\.8|\.venv38|-p\s+3\.8)", cmd))
        index = CU118 if py38 else CU128
        # Skip torchaudio in nested envs: old pins fight modern cu128 indexes
        # and SMIT/WSI paths do not need it.
        order = [n for n in ("torch", "torchvision") if n in names]
        out: list[str] = []
        if order:
            out.append(f"{head}{flag_s} --index-url {index} " + " ".join(order))
        elif "torchaudio" in names and not order:
            out.append(
                "# [websub cu128] skipped nested torchaudio — not required / no wheel"
            )
        if other:
            out.append(f"{head}{flag_s} " + " ".join(other))
        return out or ["# [websub cu128] skipped empty nested torch rewrite"]

    if torch_pkgs and not other:
        return ["__COMMENT_SKIP_TORCH__"]
    if torch_pkgs and other:
        return [f"{head}{flag_s} " + " ".join(other)]
    return [cmd]


def rewrite_run_block(block_lines: list[str]) -> list[str]:
    flat = flatten_run(block_lines)
    if not looks_like_old_torch_install(flat):
        return block_lines

    run_prefix = "RUN "
    body = flat
    if flat.startswith("RUN "):
        body = flat[4:]
    elif not flat.startswith("RUN"):
        return block_lines

    cmds = split_and_cmds(body)
    new_cmds: list[str] = []
    comments: list[str] = []
    for c in cmds:
        for piece in rewrite_install_cmd(c):
            if piece == "__COMMENT_SKIP_TORCH__":
                comments.append(
                    "# [websub cu128] skipped torch/vision/audio install — base has cu128"
                )
            elif piece.lstrip().startswith("#"):
                comments.append(piece)
            else:
                new_cmds.append(piece)

    out: list[str] = list(comments)
    if not new_cmds:
        return out or block_lines
    if len(new_cmds) == 1:
        out.append(run_prefix + new_cmds[0])
        return out
    out.append(run_prefix + new_cmds[0] + " \\")
    for j, c in enumerate(new_cmds[1:]):
        suf = " \\" if j < len(new_cmds) - 2 else ""
        out.append(f" && {c}{suf}")
    return out


lines = text.splitlines()
out: list[str] = []
# After FROM, clear base .gitignore that breaks git-based imports (belt + suspenders)
injected = False
i = 0
while i < len(lines):
    line = lines[i]
    if line.startswith("FROM ") and not injected:
        out.append(line)
        out.append(
            "# [websub cu128] base ships /app/.gitignore which breaks git merge imports"
        )
        out.append("RUN rm -f /app/.gitignore")
        injected = True
        i += 1
        continue
    if line.startswith("RUN "):
        block = [line]
        while block[-1].rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
            block.append(lines[i])
        out.extend(rewrite_run_block(block))
        i += 1
        continue
    out.append(line)
    i += 1

out.append("")
out.append(
    "# [websub cu128] ensure main venv keeps Blackwell-capable torch"
)
out.append(f"RUN uv pip install --index-url {CU128} --reinstall torch")

open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"Wrote {dst}")
PY

echo "Building ${OUT_TAG} (local only)…"
docker build \
  --build-arg "MHUB_MODELS_REPO=${REPO_URL}::${REPO_BRANCH}" \
  -t "${OUT_TAG}" \
  -f "${CTX}/Dockerfile" \
  "${CTX}"

echo
echo "Built ${OUT_TAG}"
echo "Do NOT run: docker push ${OUT_TAG}"
echo "Smoke GPU:"
echo "  docker run --rm --gpus all --entrypoint python ${OUT_TAG} \\"
echo "    -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""
