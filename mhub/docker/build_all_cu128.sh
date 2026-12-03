#!/usr/bin/env bash
# Resumable batch builder for local websub/mhub-*:cu128 images.
# Wave 1 = 8GB-friendly; wave 2 = previously skipped (may OOM at inference on 8GB).
# Do NOT docker push.
#
# Usage (from workers repo root, or any cwd):
#   ./mhub/docker/build_all_cu128.sh start
#   ./mhub/docker/build_all_cu128.sh status
#   ./mhub/docker/build_all_cu128.sh stop          # finish current model, then exit
#   ./mhub/docker/build_all_cu128.sh stop --kill   # abort active docker build now
#   ./mhub/docker/build_all_cu128.sh resume        # alias of start
#   ./mhub/docker/build_all_cu128.sh reset-failed  # failed → pending (keep ok)
#
# State/logs: mhub/docker/build/{state.json,batch.pid,batch.log,logs/}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_ROOT="${MHUB_CU128_BUILD_DIR:-$ROOT/mhub/docker/build}"
STATE_FILE="${BUILD_ROOT}/state.json"
PID_FILE="${BUILD_ROOT}/batch.pid"
DOCKER_PID_FILE="${BUILD_ROOT}/current_docker.pid"
STOP_FLAG="${BUILD_ROOT}/STOP"
BATCH_LOG="${BUILD_ROOT}/batch.log"
REPORT_FILE="${BUILD_ROOT}/report.txt"
LOG_DIR="${BUILD_ROOT}/logs"
BASE_TAG="${MHUB_BASE_IMAGE:-websub/mhub-base:cu128}"
IMAGE_PREFIX="${MHUB_CU128_IMAGE_PREFIX:-websub/mhub-}"
BUILD_ONE="${SCRIPT_DIR}/build_model_cu128.sh"

# Wave 1: 8GB-safe organ / 2D / light models (see mhub/docker/README.md)
WAVE1=(
  bamf_nnunet_ct_kidney
  bamf_nnunet_ct_liver
  bamf_nnunet_mr_liver
  bamf_nnunet_mr_prostate
  bamf_pet_ct_breast_tumor
  bamf_pet_ct_lung_tumor
  casust
  gc_grt123_lung_cancer
  gc_lunglobes
  gc_nnunet_pancreas
  gc_node21_baseline
  gc_picai_baseline
  gc_stoic_baseline
  lungmask
  monai_prostate158
  nnunet_liver
  nnunet_pancreas
  nnunet_prostate_task24
  nnunet_prostate_zonal_task05
  nnunet_segthor
  platipy
)

# Wave 2: previously skipped (heavy / nested CUDA / CPU / TF best-effort).
# Still skip totalsegmentator (dedicated websub/totalsegmentator:cu128).
WAVE2=(
  mrsegmentator
  gc_spider_baseline
  gc_autopet_fpr
  fmcib_radiomics
  msk_smit_lung_gtv
  gc_tiger_lb2
  gc_wsi_bgseg
  pyradiomics
)

ALLOWLIST=("${WAVE1[@]}" "${WAVE2[@]}")

# Models where torch GPU smoke is skipped (CPU-only or TF nested stack).
NO_TORCH_SMOKE=(
  pyradiomics
  gc_wsi_bgseg
)

mkdir -p "${BUILD_ROOT}" "${LOG_DIR}"

log() {
  local msg="[$(date -Iseconds)] $*"
  echo "${msg}" | tee -a "${BATCH_LOG}"
}

image_tag_for() {
  echo "${IMAGE_PREFIX}${1}:cu128"
}

image_exists() {
  docker image inspect "$(image_tag_for "$1")" >/dev/null 2>&1
}

pid_alive() {
  local pid="${1:-}"
  [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

batch_running_pid() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if pid_alive "${pid}"; then
      echo "${pid}"
      return 0
    fi
  fi
  return 1
}

iso_now() {
  date -Iseconds
}

# --- state helpers (python for reliable JSON) ---

ensure_state() {
  python3 - "${STATE_FILE}" "${BASE_TAG}" "${ALLOWLIST[@]}" <<'PY'
import json, os, sys
from datetime import datetime, timezone

path, base = sys.argv[1], sys.argv[2]
allow = sys.argv[3:]

def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

if os.path.exists(path):
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
else:
    state = {"models": {}}

state.setdefault("models", {})
state["base_image"] = base
state["updated_at"] = now()

for mid in allow:
    entry = state["models"].setdefault(mid, {"status": "pending"})
    entry.setdefault("status", "pending")
    entry["tag"] = f"websub/mhub-{mid}:cu128"

# Drop models no longer in allowlist
for mid in list(state["models"]):
    if mid not in allow:
        del state["models"][mid]

with open(path, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2)
    f.write("\n")
PY
}

mark_existing_ok() {
  python3 - "${STATE_FILE}" <<'PY'
import json, subprocess, sys
from datetime import datetime, timezone

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    state = json.load(f)

def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

changed = False
for mid, entry in state["models"].items():
    if entry.get("status") == "ok":
        continue
    tag = entry.get("tag") or f"websub/mhub-{mid}:cu128"
    rc = subprocess.call(
        ["docker", "image", "inspect", tag],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if rc == 0:
        entry["status"] = "ok"
        entry["tag"] = tag
        entry.setdefault("finished_at", now())
        entry["note"] = entry.get("note") or "already present locally"
        changed = True

if changed:
    state["updated_at"] = now()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")
PY
}

set_model_status() {
  local mid="$1" status="$2"
  local extra="${3:-}"
  python3 - "${STATE_FILE}" "${mid}" "${status}" "${extra}" <<'PY'
import json, sys
from datetime import datetime, timezone

path, mid, status, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

with open(path, encoding="utf-8") as f:
    state = json.load(f)
entry = state["models"].setdefault(mid, {})
entry["status"] = status
entry["tag"] = entry.get("tag") or f"websub/mhub-{mid}:cu128"
if status == "building":
    entry["started_at"] = now()
    entry.pop("error", None)
elif status in ("ok", "failed"):
    entry["finished_at"] = now()
    if extra:
        entry["error"] = extra
    elif status == "ok":
        entry.pop("error", None)
    entry["log"] = f"build/logs/{mid}.log"
state["updated_at"] = now()
state["current"] = mid if status == "building" else None
with open(path, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2)
    f.write("\n")
PY
}

next_pending() {
  python3 - "${STATE_FILE}" "${ALLOWLIST[@]}" <<'PY'
import json, sys
path = sys.argv[1]
allow = sys.argv[2:]
with open(path, encoding="utf-8") as f:
    state = json.load(f)
for mid in allow:
    entry = state["models"].get(mid) or {}
    if entry.get("status") == "pending":
        print(mid)
        break
PY
}

reset_failed() {
  ensure_state
  python3 - "${STATE_FILE}" <<'PY'
import json, sys
from datetime import datetime, timezone
path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    state = json.load(f)
n = 0
for entry in state["models"].values():
    if entry.get("status") == "failed":
        entry["status"] = "pending"
        entry.pop("error", None)
        entry.pop("finished_at", None)
        n += 1
state["updated_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
with open(path, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2)
    f.write("\n")
print(n)
PY
}

write_report() {
  python3 - "${STATE_FILE}" "${REPORT_FILE}" "${PID_FILE}" <<'PY'
import json, os, sys
from collections import Counter

state_path, report_path, pid_path = sys.argv[1], sys.argv[2], sys.argv[3]
with open(state_path, encoding="utf-8") as f:
    state = json.load(f)

counts = Counter(e.get("status", "?") for e in state["models"].values())
running = False
pid = None
if os.path.exists(pid_path):
    try:
        pid = int(open(pid_path).read().strip())
        os.kill(pid, 0)
        running = True
    except Exception:
        running = False

lines = []
lines.append(f"updated_at: {state.get('updated_at', '')}")
lines.append(f"base_image: {state.get('base_image', '')}")
lines.append(f"runner: {'RUNNING pid='+str(pid) if running else 'idle'}")
lines.append(f"current: {state.get('current') or '-'}")
lines.append(
    "counts: "
    + ", ".join(f"{k}={counts.get(k, 0)}" for k in ("ok", "building", "pending", "failed", "skipped"))
)
lines.append("")
for mid, entry in state["models"].items():
    st = entry.get("status", "?")
    err = entry.get("error") or ""
    extra = f"  error={err}" if err else ""
    lines.append(f"  {st:10} {mid}{extra}")

text = "\n".join(lines) + "\n"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(text)
print(text, end="")
PY
}

cmd_status() {
  ensure_state
  mark_existing_ok
  write_report
}

smoke_model() {
  local mid="$1"
  local tag
  tag="$(image_tag_for "${mid}")"
  local skip
  for skip in "${NO_TORCH_SMOKE[@]}"; do
    if [[ "${mid}" == "${skip}" ]]; then
      docker image inspect "${tag}" >/dev/null
      echo "SMOKE skip torch for ${mid}; image present: ${tag}"
      return 0
    fi
  done
  docker run --rm --gpus all --entrypoint python "${tag}" \
    -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
}

run_one() {
  local mid="$1"
  local logf="${LOG_DIR}/${mid}.log"
  set_model_status "${mid}" "building"
  log "BUILD start ${mid}"
  : >"${logf}"

  # Run build in a subshell we can track / kill
  (
    set +e
    "${BUILD_ONE}" "${mid}" >>"${logf}" 2>&1
    echo $? >"${BUILD_ROOT}/${mid}.exit"
  ) &
  local build_pid=$!
  echo "${build_pid}" >"${DOCKER_PID_FILE}"

  wait "${build_pid}" || true
  rm -f "${DOCKER_PID_FILE}"
  local rc
  rc="$(cat "${BUILD_ROOT}/${mid}.exit" 2>/dev/null || echo 1)"
  rm -f "${BUILD_ROOT}/${mid}.exit"

  if [[ "${rc}" != "0" ]]; then
    local err
    err="$(tail -n 5 "${logf}" | tr '\n' ' ' | cut -c1-240)"
    set_model_status "${mid}" "failed" "build exit ${rc}: ${err}"
    log "BUILD fail ${mid} (exit ${rc})"
    return 1
  fi

  if ! smoke_model "${mid}" >>"${logf}" 2>&1; then
    set_model_status "${mid}" "failed" "GPU smoke failed — see logs/${mid}.log"
    log "SMOKE fail ${mid}"
    return 1
  fi

  set_model_status "${mid}" "ok"
  log "BUILD ok ${mid}"
  return 0
}

loop_worker() {
  ensure_state
  mark_existing_ok
  rm -f "${STOP_FLAG}"

  if ! docker image inspect "${BASE_TAG}" >/dev/null 2>&1; then
    log "ERROR missing base image ${BASE_TAG}"
    echo "Build base first:" >&2
    echo "  docker build -t ${BASE_TAG} -f mhub/docker/base/Dockerfile mhub/docker/base" >&2
    exit 1
  fi

  log "BATCH worker start pid=$$"
  echo $$ >"${PID_FILE}"
  trap 'rm -f "${PID_FILE}" "${DOCKER_PID_FILE}"; log "BATCH worker exit"' EXIT

  while true; do
    if [[ -f "${STOP_FLAG}" ]]; then
      log "STOP flag seen — exiting after current (none in progress)"
      rm -f "${STOP_FLAG}"
      break
    fi

    local mid
    mid="$(next_pending || true)"
    if [[ -z "${mid}" ]]; then
      log "BATCH complete — no pending models"
      break
    fi

    run_one "${mid}" || true
    write_report >/dev/null || true

    if [[ -f "${STOP_FLAG}" ]]; then
      log "STOP flag seen — exiting after ${mid}"
      rm -f "${STOP_FLAG}"
      break
    fi
  done
}

cmd_start() {
  ensure_state
  mark_existing_ok

  if pid="$(batch_running_pid)"; then
    echo "Batch already running (pid ${pid}). Use: $0 status" >&2
    exit 1
  fi

  if ! docker image inspect "${BASE_TAG}" >/dev/null 2>&1; then
    echo "Missing base image ${BASE_TAG}." >&2
    echo "  docker build -t ${BASE_TAG} -f mhub/docker/base/Dockerfile mhub/docker/base" >&2
    exit 1
  fi

  local pending
  pending="$(python3 -c 'import json; s=json.load(open("'"${STATE_FILE}"'")); print(sum(1 for e in s["models"].values() if e.get("status")=="pending"))')"
  if [[ "${pending}" == "0" ]]; then
    log "Nothing pending — all allowlist models already ok"
    cmd_status
    return 0
  fi

  log "Starting batch in background (${pending} pending)"
  nohup bash "$0" _worker >>"${BATCH_LOG}" 2>&1 &
  local wpid=$!
  # Wait until worker writes PID_FILE (or fails quickly)
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if [[ -f "${PID_FILE}" ]] && pid_alive "$(cat "${PID_FILE}")"; then
      break
    fi
    sleep 0.2
  done
  echo "Started batch worker pid ${wpid} (see ${BATCH_LOG})"
  echo "  $0 status"
  echo "  $0 stop"
}

cmd_stop() {
  local kill_now=0
  if [[ "${1:-}" == "--kill" ]]; then
    kill_now=1
  fi

  touch "${STOP_FLAG}"
  log "STOP requested (kill=${kill_now})"

  if [[ "${kill_now}" == "1" ]]; then
    if [[ -f "${DOCKER_PID_FILE}" ]]; then
      local dpid
      dpid="$(cat "${DOCKER_PID_FILE}" 2>/dev/null || true)"
      if pid_alive "${dpid}"; then
        log "Killing build process tree pid=${dpid}"
        # Kill docker build child processes
        pkill -P "${dpid}" 2>/dev/null || true
        kill "${dpid}" 2>/dev/null || true
      fi
    fi
    # Also try to stop active docker build containers/builders for this user
    if pid="$(batch_running_pid)"; then
      # find docker build children
      pkill -P "${pid}" 2>/dev/null || true
    fi
  fi

  if pid="$(batch_running_pid)"; then
    echo "Stop signaled to pid ${pid}. Default stop waits for current model; --kill aborts build."
  else
    echo "No running batch (STOP flag set for next start clear)."
    rm -f "${STOP_FLAG}"
  fi
}

CMD="${1:-}"
case "${CMD}" in
  start|resume)
    cmd_start
    ;;
  stop)
    shift || true
    cmd_stop "${1:-}"
    ;;
  status)
    cmd_status
    ;;
  reset-failed)
    n="$(reset_failed)"
    log "reset-failed: ${n} model(s) requeued"
    cmd_status
    ;;
  _worker)
    loop_worker
    ;;
  *)
    echo "Usage: $0 {start|resume|stop [--kill]|status|reset-failed}" >&2
    exit 2
    ;;
esac
