#!/usr/bin/env bash
# Experiment 4 supervisor for a RunPod GPU pod. Every stage is resumable, and the pod stops itself on exit.
#
#   cd /workspace/brbench && nohup setsid bash rl/pod_run.sh smoke > /workspace/brbench_rl/pod_run_smoke.out 2>&1 &
#   cd /workspace/brbench && nohup setsid bash rl/pod_run.sh full  > /workspace/brbench_rl/pod_run_full.out 2>&1 &
#
# Options: --lr 5e-6 (the declared fallback; starts a fresh run), --micro-batch N and --vllm-mem X (memory knobs),
# --gpus N (train data-parallel on the first N GPUs; default all), --force (take over a lock left by another pod).
# KEEP_POD=1 skips the stop on a normal or failed exit, never on the wall-clock limit, which is
# supervisor.wall_limit_usd divided by the pod's hourly price. restarts.jsonl is the spend ledger across pods: past
# budget_usd.soft it logs a warning row; no attempt starts that could cross budget_usd.hard. Training resumes from the latest checkpoint at any GPU count that keeps 256
# completions per step, and refuses otherwise. Stops before building data if the tuned level misses
# tuning.accept_range (data/tuning_guard.json). The smoke run ends with smoke_summary.json: launch_ok and
# switch_gpu_to_a100.
set -Eeuo pipefail

MODE=${1:-}
[[ $MODE == smoke || $MODE == full ]] || { echo "usage: bash rl/pod_run.sh smoke|full [--lr X] [--micro-batch N] [--vllm-mem X] [--gpus N] [--force]"; exit 2; }
shift
FORCE=0
GPUS_ARG=
TRAIN_ARGS=()
while (($#)); do
  case $1 in
    --lr | --micro-batch | --vllm-mem) TRAIN_ARGS+=("$1" "$2"); shift 2 ;;
    --gpus) GPUS_ARG=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
BASE=/workspace/brbench_rl
POD=${RUNPOD_POD_ID:-local-$(hostname)}
LOCK=
WALL_FLAG=
SERVER_PID=
WATCHDOG_PID=
TRAIN_PID=
TEE_PID=
SPEND_READY=0

log() { echo "[$(date -u +%FT%TZ)] $*"; }
die() { log "FATAL: $*"; exit 1; }

stop_pod() {
  if [[ -z ${RUNPOD_POD_ID:-} ]]; then
    log "RUNPOD_POD_ID is unset: this pod cannot stop itself; stop it from outside"
  elif runpodctl pod stop "$RUNPOD_POD_ID"; then
    log "pod stopped with: runpodctl pod stop"
  elif runpodctl stop pod "$RUNPOD_POD_ID"; then
    log "pod stopped with: runpodctl stop pod (old syntax)"
  else
    log "ERROR: runpodctl could not stop the pod; stop it from outside"
  fi
}

cleanup() {
  local code=$?
  set +e
  [[ -n $SERVER_PID ]] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null
  [[ -n $TRAIN_PID ]] && kill -TERM -- "-$TRAIN_PID" 2>/dev/null
  ((SPEND_READY)) && spend record --kind exit --field exit_code "$code"
  [[ -n $LOCK && -f $LOCK && $(head -n1 "$LOCK") == "$POD" ]] && rm -f "$LOCK"
  log "pod_run $MODE exiting with code $code"
  # The watchdog ignores TERM. After a wall-limit hit it stays alive as the fallback that stops the pod.
  if [[ -n $WATCHDOG_PID && ! ( -n $WALL_FLAG && -f $WALL_FLAG ) ]]; then
    pkill -KILL -P "$WATCHDOG_PID" 2>/dev/null
    kill -KILL "$WATCHDOG_PID" 2>/dev/null
  fi
  if [[ ${KEEP_POD:-0} == 1 && ! ( -n $WALL_FLAG && -f $WALL_FLAG ) ]]; then
    log "KEEP_POD=1: pod left running"
  else
    stop_pod
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP

# Stopping a pod wipes the container disk; only the network volume at /workspace survives.
export UV_PROJECT_ENVIRONMENT=$BASE/.venv UV_CACHE_DIR=$BASE/cache/uv UV_PYTHON_INSTALL_DIR=$BASE/python
export HF_HOME=$BASE/hf VLLM_CACHE_ROOT=$BASE/cache/vllm TRITON_CACHE_DIR=$BASE/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$BASE/cache/inductor PATH=$BASE/bin:$PATH
mkdir -p "$BASE/bin"

if ! command -v uv >/dev/null; then
  log "installing uv 0.11.29 into $BASE/bin"
  curl -LsSf https://astral.sh/uv/0.11.29/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh
fi
cfg() {
  uv run --quiet --no-project --with pyyaml python -c '
import sys, yaml
v = yaml.safe_load(open("configs/rl.yaml"))
for k in sys.argv[1].split("."):
    v = v[k]
print(v)' "$1"
}

RUN_ID=$(cfg run_id)
ROOT=$BASE/$RUN_ID
LOGS=$ROOT/logs
mkdir -p "$LOGS"
exec > >(tee -a "$LOGS/pod_run_${MODE}_$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
TEE_PID=$!
# If tee dies, a write must fail with EPIPE rather than kill this shell before cleanup can stop the pod.
trap '' PIPE
log "pod_run $MODE: repo $REPO, outputs $ROOT, pod ${RUNPOD_POD_ID:-<unset>}"
[[ $REPO == /workspace/* ]] || log "WARNING: the repo is not on /workspace, so a pod stop loses it"
WALL_FLAG=$ROOT/.wall_limit_hit
rm -f "$WALL_FLAG"

# --- lock: one pod per volume ---------------------------------------------------------------------------------------
LOCK=$ROOT/RUNNING
if [[ -f $LOCK ]]; then
  other=$(head -n1 "$LOCK")
  if [[ $other != "$POD" ]]; then
    status=unknown
    if pods=$(runpodctl pod list 2>/dev/null); then
      if grep -F "$other" <<<"$pods" | grep -qi running; then
        die "lock $ROOT/RUNNING is held by pod $other, which is still running"
      fi
      status="not listed as running"
    fi
    if [[ $FORCE != 1 ]]; then
      die "lock $ROOT/RUNNING names pod $other (status: $status). If it is not writing to this volume, rerun with --force"
    fi
    log "WARNING: taking over the lock from pod $other (--force; status: $status)"
  fi
fi
printf '%s\n%s\n%s\n' "$POD" "$(date -u +%FT%TZ)" "$MODE" >"$LOCK"

# --- GPUs and wall-clock limit -------------------------------------------------------------------------------------
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no GPU visible"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
POD_GPUS=$(nvidia-smi -L | grep -c '^GPU ' || true)
((POD_GPUS >= 1)) || die "nvidia-smi lists no GPU"
NGPU=${GPUS_ARG:-$POD_GPUS}
[[ $NGPU =~ ^[1-9][0-9]*$ ]] && ((NGPU <= POD_GPUS)) || die "--gpus $NGPU: the pod has $POD_GPUS GPUs"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
(($(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u | wc -l) == 1)) || die "the pod mixes GPU models"
# Exact names: a glob such as *A40* would also match an RTX A4000.
case $GPU_NAME in
  "NVIDIA A40") GPU=A40 ;;
  *L40S*) GPU=L40S ;;
  *A100*80GB*) GPU=A100 ;;
  *H100*HBM3*) GPU=H100 ;;
  *) die "GPU '$GPU_NAME' has no price in supervisor.gpus" ;;
esac
TRAIN_GPUS=$(seq 0 $((NGPU - 1)) | paste -sd, -)
USD_PER_HOUR=$(cfg "supervisor.gpus.$GPU.usd_per_hour")
RUN_LIMIT_USD=$(cfg "supervisor.wall_limit_usd.$MODE")
# Billing is for every GPU on the pod, including any that --gpus leaves idle.
WALL_HOURS=$(python3 -c "print(round($RUN_LIMIT_USD / ($USD_PER_HOUR * $POD_GPUS), 3))")
log "GPUs: $POD_GPUS x $GPU_NAME at \$$USD_PER_HOUR/h each; training on $NGPU ($TRAIN_GPUS)"
log "\$$RUN_LIMIT_USD limit for this $MODE run: wall-clock limit $WALL_HOURS h"
RUN_START=$(date +%s)
MAIN_PID=$$
(
  set +e
  trap '' TERM
  sleep "$(python3 -c "print(int($WALL_HOURS * 3600))")"
  touch "$WALL_FLAG"
  log "wall-clock limit of $WALL_HOURS h reached: stopping"
  # Bash runs main's TERM trap only after its foreground child exits, so the children are signalled first. The
  # watchdog itself and tee are spared.
  for child in $(pgrep -P "$MAIN_PID"); do
    [[ $child == "$BASHPID" || $child == "$TEE_PID" ]] || kill -TERM "$child" 2>/dev/null
  done
  [[ -n $TRAIN_PID ]] && kill -TERM -- "-$TRAIN_PID" 2>/dev/null
  kill -TERM "$MAIN_PID" 2>/dev/null
  sleep 180
  stop_pod
) &
WATCHDOG_PID=$!

# --- environment ----------------------------------------------------------------------------------------------------
DRIVER_CUDA=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')
log "driver supports CUDA up to $DRIVER_CUDA"
[[ -n ${RUNPOD_POD_ID:-} ]] || log "WARNING: RUNPOD_POD_ID unset; the pod will not stop itself"
if [[ -n ${RUNPOD_POD_ID:-} ]]; then
  if runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1 || runpodctl get pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
    log "runpodctl can reach this pod: it can stop itself"
  else
    log "WARNING: runpodctl cannot read this pod; the self-stop may fail, so watch it from outside"
  fi
fi
mountpoint -q /workspace || log "WARNING: /workspace is not a mount; nothing survives a pod stop"
FREE_GB=$(df -BG --output=avail /workspace | tail -n1 | tr -dc 0-9)
log "free on /workspace: ${FREE_GB} GB"
df -h /workspace
MIN_FREE=$(cfg supervisor.min_free_disk_gb)
if [[ ! -d $UV_PROJECT_ENVIRONMENT ]] && ((FREE_GB < MIN_FREE)); then
  die "${FREE_GB} GB free on /workspace; the first install needs ${MIN_FREE} GB"
fi
((FREE_GB >= 5)) || die "only ${FREE_GB} GB free on /workspace"

uv sync --extra rl --locked
PY=("$UV_PROJECT_ENVIRONMENT/bin/python")
# vLLM and torch compile kernels at start-up and look for ninja and a C compiler on PATH.
export PATH=$UV_PROJECT_ENVIRONMENT/bin:$PATH
command -v ninja >/dev/null || die "ninja not on PATH; vLLM cannot compile its kernels"
command -v gcc >/dev/null || command -v cc >/dev/null || die "no C compiler on PATH; torch cannot compile kernels"
spend() {
  "${PY[@]}" -m rl.spend "$@" --ledger "$ROOT/restarts.jsonl" --mode "$MODE" --pod "$POD" --gpu "$GPU_NAME" \
    --ngpu "$NGPU" --pod-gpus "$POD_GPUS" --usd-per-hour "$USD_PER_HOUR" --run-seconds $(($(date +%s) - RUN_START))
}
budget_gate() {
  local code=0
  spend check || code=$?
  ((code == 0)) || die "budget: $1 refused (see $ROOT/restarts.jsonl)"
}
SPEND_READY=1
spend record --kind start
budget_gate "pod_run $MODE"
"${PY[@]}" - "$DRIVER_CUDA" <<'PYEOF'
import sys

import torch

driver = sys.argv[1]
built = torch.version.cuda or "none"
print(f"torch {torch.__version__}, built for CUDA {built}; the driver supports CUDA {driver}")
if built == "none" or int(built.split(".")[0]) > int(driver.split(".")[0]):
    sys.exit(
        f"FATAL: torch needs CUDA {built} but the host driver supports only {driver}. Redeploy on a host whose "
        f"driver supports CUDA {built} or later (RunPod deploy filter: allowed CUDA versions)."
    )
torch.zeros(1, device="cuda")
print("CUDA works on", torch.cuda.get_device_name(0))
PYEOF
"${PY[@]}" -c 'import vllm, trl, peft; print("vllm", vllm.__version__, "| trl", trl.__version__, "| peft", peft.__version__)'

HF_ID=$(cfg model.hf_id)
REVISION=$(cfg model.revision)
PORT=$(cfg supervisor.vllm_port)

# Weights come only from Hugging Face, at the pinned commit; everything after this runs offline from that snapshot.
export VLLM_USE_MODELSCOPE=False HF_HUB_DISABLE_TELEMETRY=1
unset HF_ENDPOINT
MODEL_DIR=$("${PY[@]}" -c '
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))' "$HF_ID" "$REVISION") || die "could not download $HF_ID@$REVISION"
[[ -f "$MODEL_DIR/config.json" && "$(basename "$MODEL_DIR")" == "$REVISION" ]] \
  || die "model snapshot $MODEL_DIR is not revision $REVISION"
export BRBENCH_MODEL_DIR="$MODEL_DIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
log "model $HF_ID@$REVISION at $MODEL_DIR (offline from here)"
hours() { python3 -c "print(int(float('$1') * 3600))"; }
json_field() { "${PY[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

# --- stage 1: difficulty tuning, frozen turn-1 answers, episodes ----------------------------------------------------
data_ready() {
  "${PY[@]}" -c '
import json, sys
m = json.load(open(sys.argv[1]))
sys.exit(0 if m.get("render_token_match") and not m.get("fake") else 1)' "$ROOT/data/manifest.json" 2>/dev/null
}
# Share of episodes whose rendered prompt has the server's own token count, per split: below 0.9 the trained prompts
# are not the benchmark's prompts, so stop; below 1.0, warn.
render_check() {
  "${PY[@]}" -c '
import json, sys
match = json.load(open(sys.argv[1]))["render_token_match"]
print("render token match per split:", match)
if any(v < 0.9 for v in match.values()):
    sys.exit("rendered prompts differ from the server prompts on more than 10% of a split")
if any(v < 1.0 for v in match.values()):
    print("WARNING: some rendered prompts differ from the server prompts in token count")' "$ROOT/data/manifest.json"
}
if data_ready; then
  log "stage 1: episodes already built"
else
  log "stage 1: starting the vLLM server"
  VLLM_ENDPOINT_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
  export VLLM_ENDPOINT_KEY
  CUDA_VISIBLE_DEVICES=0 "$UV_PROJECT_ENVIRONMENT/bin/vllm" serve "$MODEL_DIR" --served-model-name "$HF_ID" --host 127.0.0.1 --port "$PORT" \
    --api-key "$VLLM_ENDPOINT_KEY" --gpu-memory-utilization "$(cfg supervisor.server_gpu_memory_utilization)" \
    --max-model-len 4096 --enable-auto-tool-choice --tool-call-parser hermes --seed 0 \
    >"$LOGS/vllm_server.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 240); do
    curl -sf -H "Authorization: Bearer $VLLM_ENDPOINT_KEY" "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
    kill -0 "$SERVER_PID" 2>/dev/null || die "vLLM server exited; see $LOGS/vllm_server.log"
    sleep 5
  done
  curl -sf -H "Authorization: Bearer $VLLM_ENDPOINT_KEY" "http://127.0.0.1:$PORT/v1/models" >/dev/null \
    || die "vLLM server not up after 20 minutes"
  log "stage 1: building episodes"
  set +e
  timeout --signal=TERM --kill-after=120 "$(hours "$(cfg supervisor.data_timeout_hours)")" \
    env CUDA_VISIBLE_DEVICES=0 "${PY[@]}" -m rl.build_data --out "$ROOT" --render --port "$PORT"
  code=$?
  set -e
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=
  # A lingering vLLM engine process would leave rank 0 short of memory.
  for _ in $(seq 60); do
    [[ -z $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]] && break
    sleep 5
  done
  [[ -z $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]] || die "GPU 0 still busy after the vLLM server stopped"
  if ((code == 3)); then
    die "tuning guard: $(json_field "$ROOT/data/tuning_guard.json" reason); no data built ($ROOT/data/tuning_guard.json)"
  fi
  ((code == 0)) || die "build_data failed with exit code $code"
  data_ready || die "episodes were built without rendered prompts"
fi
render_check || die "prompt rendering check failed (see above)"
log "tuning: $(json_field "$ROOT/data/tuning_guard.json" reason)"
log "greedy turn-1 accuracy b per split: $("${PY[@]}" -c '
import json, sys
m = json.load(open(sys.argv[1]))
print(", ".join("%s %.3f" % (s, v["b"]) for s, v in m["splits"].items()))' "$ROOT/data/manifest.json")"
"${PY[@]}" -m rl.show_episodes --out "$ROOT" --n 1 >"$LOGS/episodes_preview.txt"
log "rendered examples per split and cell: $LOGS/episodes_preview.txt"

# --- stage 2: GRPO, resumed from the latest checkpoint after a crash or a stall -------------------------------------
TRAIN_DIR=$("${PY[@]}" -m rl.train_grpo --out "$ROOT" --mode "$MODE" "${TRAIN_ARGS[@]}" --print-dir)
MAX_RESUMES=$(cfg supervisor.max_auto_resumes)
STALL_SECONDS=$(($(cfg supervisor.stall_minutes) * 60))
log "stage 2: training into $TRAIN_DIR on $NGPU GPU(s)"
if ((NGPU > 1)); then
  TRAIN_CMD=("$UV_PROJECT_ENVIRONMENT/bin/accelerate" launch --multi_gpu --num_processes "$NGPU" --num_machines 1
    --mixed_precision bf16 --dynamo_backend no --module rl.train_grpo)
else
  TRAIN_CMD=("${PY[@]}" -m rl.train_grpo)
fi
TRAIN_CMD+=(--out "$ROOT" --mode "$MODE" "${TRAIN_ARGS[@]}")
log "training command: CUDA_VISIBLE_DEVICES=$TRAIN_GPUS ${TRAIN_CMD[*]}"
"${PY[@]}" -m rl.train_grpo --out "$ROOT" --mode "$MODE" "${TRAIN_ARGS[@]}" --check-resume "$NGPU" \
  || die "refusing to resume on $NGPU GPU(s); rerun with --gpus matching the checkpoint, or on a pod with enough GPUs"

training_failed() {
  [[ $MODE == smoke ]] && "${PY[@]}" -m rl.smoke_summary --run "$TRAIN_DIR"
  die "$1"
}

# One attempt in its own process group, so a kill reaches every rank; killed if neither a rollout log nor the step
# log changes for STALL_SECONDS. All ranks tag their rollouts with the same BRBENCH_ATTEMPT.
attempt() {
  BRBENCH_ATTEMPT=$(date +%s) CUDA_VISIBLE_DEVICES=$TRAIN_GPUS setsid "${TRAIN_CMD[@]}" >"$1" 2>&1 &
  TRAIN_PID=$!
  local started now newest
  started=$(date +%s)
  while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 60
    now=$(date +%s)
    newest=$(stat -c %Y "$TRAIN_DIR"/rollouts.rank*.jsonl "$TRAIN_DIR/train_log.jsonl" 2>/dev/null | sort -n | tail -n1)
    newest=$((${newest:-0} > started ? ${newest:-0} : started))
    if ((now - newest > STALL_SECONDS)); then
      log "no training progress for $(((now - newest) / 60)) min: killing the attempt" | tee -a "$1"
      kill -TERM -- "-$TRAIN_PID"
      sleep 120
      kill -KILL -- "-$TRAIN_PID" 2>/dev/null
      break
    fi
  done
  wait "$TRAIN_PID"
}

restarts=0
errors=()
while true; do
  alog=$LOGS/train_${MODE}_$(date -u +%Y%m%dT%H%M%SZ).log
  budget_gate "a new training attempt"
  log "training attempt, log: $alog"
  set +e
  attempt "$alog"
  code=$?
  set -e
  TRAIN_PID=
  tail -n 20 "$alog"
  ((code == 0)) && break
  [[ -f $WALL_FLAG ]] && die "wall-clock limit during training"
  restarts=$((restarts + 1))
  last_error=$(grep -E 'Error|Exception|Killed|out of memory|no training progress' "$alog" | tail -n1 || true)
  errors+=("$last_error")
  step=$("${PY[@]}" -c '
import sys
from pathlib import Path
from rl.train_grpo import latest_checkpoint
c = latest_checkpoint(Path(sys.argv[1]))
print(c.name.rsplit("-", 1)[1] if c else 0)' "$TRAIN_DIR/checkpoints")
  spend record --kind restart --field restart "$restarts" --field exit_code "$code" --field resume_from_step "$step" \
    --field error "$last_error"
  log "training exited with code $code (restart $restarts of $MAX_RESUMES): ${last_error:-no error line found}"
  ((restarts <= MAX_RESUMES)) || training_failed "training failed $restarts times"
  n=${#errors[@]}
  if ((n >= 3)) && [[ -n $last_error && ${errors[n - 2]} == "$last_error" && ${errors[n - 3]} == "$last_error" ]]; then
    training_failed "the same error three times in a row; waiting for a person"
  fi
  sleep 30
done

# --- stage 3: greedy evaluation, base and trained; stage 4: analysis -------------------------------------------------
EVAL_SECONDS=$(hours "$(cfg supervisor.eval_timeout_hours)")
if [[ $MODE == smoke ]]; then
  CUDA_VISIBLE_DEVICES=0 timeout "$EVAL_SECONDS" "${PY[@]}" -m rl.eval --out "$ROOT" --run "$TRAIN_DIR" --splits public
  "${PY[@]}" -m rl.analyze --run "$TRAIN_DIR" --public-only
  "${PY[@]}" -m rl.smoke_summary --run "$TRAIN_DIR"
  log "smoke summary: $TRAIN_DIR/smoke_summary.json (launch_ok $(json_field "$TRAIN_DIR/smoke_summary.json" launch_ok))"
else
  CUDA_VISIBLE_DEVICES=0 timeout "$EVAL_SECONDS" "${PY[@]}" -m rl.eval --out "$ROOT" --run "$TRAIN_DIR" \
    --splits public hidden
  "${PY[@]}" -m rl.analyze --run "$TRAIN_DIR"
fi
log "pod_run $MODE finished"
