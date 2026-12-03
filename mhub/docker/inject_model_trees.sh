#!/usr/bin/env bash
# Patch existing websub/mhub-*:cu128 images to include /app/models/<id>
# (older builds used import_mhub_model.sh which silently failed on .gitignore).
# Local-only — do not push.
#
# Usage: ./mhub/docker/inject_model_trees.sh [model_id ...]
# Default: all local websub/mhub-*:cu128 except base.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_ROOT="${MHUB_CU128_BUILD_DIR:-$ROOT/mhub/docker/build}"
REPO_URL="${MHUB_MODELS_REPO_URL:-https://github.com/MHubAI/models.git}"
REPO_BRANCH="${MHUB_MODELS_REPO_BRANCH:-main}"
PREFIX="${MHUB_CU128_IMAGE_PREFIX:-websub/mhub-}"

models=("$@")
if [[ ${#models[@]} -eq 0 ]]; then
  mapfile -t models < <(
    docker images --format '{{.Repository}}:{{.Tag}}' \
      | sed -n "s|^${PREFIX}\\(.*\\):cu128\$|\\1|p" \
      | grep -v '^base$' \
      | sort -u
  )
fi

mkdir -p "${BUILD_ROOT}/inject"
for MODEL_ID in "${models[@]}"; do
  TAG="${PREFIX}${MODEL_ID}:cu128"
  if ! docker image inspect "${TAG}" >/dev/null 2>&1; then
    echo "skip missing ${TAG}"
    continue
  fi
  # Skip if tree already present
  if docker run --rm --entrypoint bash "${TAG}" -c \
      "test -d /app/models/${MODEL_ID}" >/dev/null 2>&1; then
    echo "ok already has tree: ${TAG}"
    continue
  fi

  echo "=== inject ${TAG} ==="
  CTX="${BUILD_ROOT}/inject/${MODEL_ID}"
  rm -rf "${CTX}"
  mkdir -p "${CTX}/models"
  TMP_GIT="${CTX}/.src"
  mkdir -p "${TMP_GIT}"
  git -C "${TMP_GIT}" init -q
  git -C "${TMP_GIT}" remote add origin "${REPO_URL}"
  git -C "${TMP_GIT}" sparse-checkout set "models/${MODEL_ID}"
  git -C "${TMP_GIT}" fetch -q --depth 1 origin "${REPO_BRANCH}"
  git -C "${TMP_GIT}" checkout -q FETCH_HEAD
  cp -a "${TMP_GIT}/models/${MODEL_ID}" "${CTX}/models/${MODEL_ID}"
  cat >"${CTX}/Dockerfile" <<EOF
FROM ${TAG}
COPY models/${MODEL_ID} /app/models/${MODEL_ID}
EOF
  docker build -t "${TAG}" -f "${CTX}/Dockerfile" "${CTX}"
  echo "injected ${TAG}"
done
