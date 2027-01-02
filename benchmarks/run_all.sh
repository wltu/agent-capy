#!/usr/bin/env bash
# Full 3-stage, 3-agent harness benchmark pipeline (489 trials across 163 unique tasks):
#   Stage 1 (1A/1B/1C): Terminal-Bench CPU-only (63 tasks) — capy, pi, opencode
#   Stage 2 (2A/2B/2C): SWE-bench Verified (50 stratified tasks, seed 42) — capy, pi, opencode
#   Stage 3 (3A/3B/3C): SWE-bench Multilingual (50 stratified tasks, seed 42) — capy, pi, opencode
#
# Defaults to OpenRouter (deepseek/deepseek-v4.1-flash-1214) with concurrency=8 (Option A: single x86_64 VM).
#
# Examples:
#   # Full suite on OpenRouter (requires OPENROUTER_API_KEY)
#   OPENROUTER_API_KEY=sk-or-... bash benchmarks/run_all.sh
#
#   # Run a single stage, sub-stage, or comma-separated list of stages/sub-stages
#   STAGE=1 OPENROUTER_API_KEY=sk-or-... bash benchmarks/run_all.sh
#   STAGE=1a,1c RUN_TAG=or-ds41f1214-v3 OPENROUTER_API_KEY=sk-or-... bash benchmarks/run_all.sh
#   STAGE=1a,1c,2,3 RUN_TAG=or-ds41f1214-v3 OPENROUTER_API_KEY=sk-or-... bash benchmarks/run_all.sh
#
#   # Local capy-infer fallback ($0, sequential)
#   BACKEND=local bash benchmarks/run_all.sh
set -uo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="."

HARBOR="benchmarks/.venv/bin/harbor"
LOG_DIR="benchmarks/results"
mkdir -p "$LOG_DIR"

BACKEND="${BACKEND:-openrouter}"
STAGE="${STAGE:-all}"
PRUNE_BETWEEN_STAGES="${PRUNE_BETWEEN_STAGES:-1}"
MAX_TURNS="${MAX_TURNS:-200}"
CODEINTEL="${CODEINTEL:-}"
OPENCODE_V2_VERSION="${OPENCODE_V2_VERSION:-2.7.0}"

if [ "$BACKEND" = "openrouter" ]; then
  if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    echo "ERROR: OPENROUTER_API_KEY is not set (or pass BACKEND=local for capy-infer)." >&2
    exit 1
  fi
  export OPENAI_API_KEY="$OPENROUTER_API_KEY"
  ENDPOINT="${ENDPOINT:-https://openrouter.ai/api/v1}"
  MODEL_ID="${MODEL_ID:-deepseek/deepseek-v4.1-flash-1214}"
  CONCURRENCY="${CONCURRENCY:-8}"
  CONTEXT_WINDOW="${CONTEXT_WINDOW:-262144}"
  RESERVE_OUTPUT="${RESERVE_OUTPUT:-65536}"
  CAPY_MODEL="openai/$MODEL_ID"
  PI_MODEL="openai/$MODEL_ID"
  OPENCODE_MODEL="openrouter/$MODEL_ID"
  API_KEY_NAME="OPENROUTER_API_KEY"
  RUN_TAG="${RUN_TAG:-or-ds41f1214}"
elif [ "$BACKEND" = "local" ]; then
  export OPENAI_API_KEY="${OPENAI_API_KEY:-capy-local}"
  ENDPOINT="${ENDPOINT:-http://host.docker.internal:8080/v1}"
  MODEL_ID="${MODEL_ID:-muse-glimmer-1.5-4bit}"
  CONCURRENCY="${CONCURRENCY:-1}"
  CONTEXT_WINDOW="${CONTEXT_WINDOW:-65536}"
  RESERVE_OUTPUT="${RESERVE_OUTPUT:-16384}"
  CAPY_MODEL="capy-infer/$MODEL_ID"
  PI_MODEL="openai/$MODEL_ID"
  OPENCODE_MODEL="capy-infer/$MODEL_ID"
  API_KEY_NAME="OPENAI_API_KEY"
  RUN_TAG="${RUN_TAG:-local}"
else
  echo "ERROR: unknown BACKEND='$BACKEND' (expected 'openrouter' or 'local')" >&2
  exit 1
fi

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_DIR/pipeline.log"
}

want_stage() {
  local id="$1"
  local group="${id:0:1}"
  local req_list token
  req_list="$(printf '%s' "$STAGE" | tr '[:upper:]' '[:lower:]')"
  IFS=',' read -ra tokens <<< "$req_list"
  for token in "${tokens[@]}"; do
    token="${token//[[:space:]]/}"
    if [ "$token" = "all" ] || [ "$token" = "$id" ] || [ "$token" = "$group" ]; then
      return 0
    fi
  done
  return 1
}

want_group() {
  local g="$1"
  want_stage "${g}a" || want_stage "${g}b" || want_stage "${g}c"
}

check_backend() {
  if [ "$BACKEND" = "local" ]; then
    if ! curl -sf http://127.0.0.1:8080/health >/dev/null; then
      log "ERROR: capy-infer HTTP server on 127.0.0.1:8080 is not reachable!"
      exit 1
    fi
  fi
}

prune_docker_images() {
  if [ "$PRUNE_BETWEEN_STAGES" = "1" ]; then
    log "=== Pruning unused Docker containers, images, and build cache to reclaim disk ==="
    docker container prune -f >/dev/null 2>&1 || true
    docker image prune -af >/dev/null 2>&1 || true
    docker builder prune -af >/dev/null 2>&1 || true
    df -h / | tail -n 1 | tee -a "$LOG_DIR/pipeline.log"
  fi
}

FAILED=0

run_capy() {
  local job_name="$1"
  local dataset="$2"
  shift 2
  check_backend
  local ci_args=()
  [ -n "$CODEINTEL" ] && ci_args=(--ak "codeintel=$CODEINTEL")
  log "=== Running capy: job=$job_name dataset=$dataset model=$CAPY_MODEL concurrency=$CONCURRENCY codeintel=${CODEINTEL:-auto(min_files=20)} ==="
  "$HARBOR" run \
    --dataset "$dataset" \
    "$@" \
    --agent benchmarks.harbor_capy_agent:CapyAgent \
    --model "$CAPY_MODEL" \
    --base-url "$ENDPOINT" \
    --skip-credential-checks \
    ${ci_args[@]+"${ci_args[@]}"} \
    --ak "max_turns=$MAX_TURNS" \
    --ak "context_window=$CONTEXT_WINDOW" \
    --ak "reserve_output=$RESERVE_OUTPUT" \
    --n-concurrent "$CONCURRENCY" \
    --jobs-dir benchmarks/jobs \
    --job-name "$job_name" \
    --yes || { log "WARN: $job_name exited non-zero ($?)"; FAILED=1; }
}

run_pi() {
  local job_name="$1"
  local dataset="$2"
  shift 2
  check_backend
  log "=== Running pi: job=$job_name dataset=$dataset model=$PI_MODEL concurrency=$CONCURRENCY ==="
  "$HARBOR" run \
    --dataset "$dataset" \
    "$@" \
    --agent pi \
    --model "$PI_MODEL" \
    --base-url "$ENDPOINT" \
    --api-format openai_chat_completions \
    --api-key-name "$API_KEY_NAME" \
    --ak "max_turns=$MAX_TURNS" \
    --ak "max_output_tokens=$RESERVE_OUTPUT" \
    --ak "context_window=$CONTEXT_WINDOW" \
    --n-concurrent "$CONCURRENCY" \
    --jobs-dir benchmarks/jobs \
    --job-name "$job_name" \
    --yes || { log "WARN: $job_name exited non-zero ($?)"; FAILED=1; }
}

run_opencode() {
  local job_name="$1"
  local dataset="$2"
  shift 2
  check_backend
  local provider="${OPENCODE_MODEL%%/*}"
  local model_id="${OPENCODE_MODEL#*/}"
  local oc_cfg
  oc_cfg=$(printf '{"providers":{"%s":{"models":{"%s":{"limit":{"context":%s,"output":%s}}}}},"agents":{"build":{"steps":%s}}}' \
    "$provider" "$model_id" "$CONTEXT_WINDOW" "$RESERVE_OUTPUT" "$MAX_TURNS")
  log "=== Running opencode-v2: job=$job_name dataset=$dataset model=$OPENCODE_MODEL version=$OPENCODE_V2_VERSION concurrency=$CONCURRENCY ==="
  "$HARBOR" run \
    --dataset "$dataset" \
    "$@" \
    --agent opencode-v2 \
    --model "$OPENCODE_MODEL" \
    --base-url "$ENDPOINT" \
    --api-format openai_chat_completions \
    --api-key-name "$API_KEY_NAME" \
    --ak "version=$OPENCODE_V2_VERSION" \
    --ak "disable_web_search=true" \
    --ak "opencode_config=$oc_cfg" \
    --n-concurrent "$CONCURRENCY" \
    --jobs-dir benchmarks/jobs \
    --job-name "$job_name" \
    --yes || { log "WARN: $job_name exited non-zero ($?)"; FAILED=1; }
}

VERIFIED_ARGS=()
while IFS= read -r iid; do
  [ -n "$iid" ] && VERIFIED_ARGS+=(--include-task-name "$iid")
done < benchmarks/verified50_ids.txt

MULTILINGUAL_ARGS=()
while IFS= read -r iid; do
  [ -n "$iid" ] && MULTILINGUAL_ARGS+=(--include-task-name "$iid")
done < benchmarks/multilingual50_ids.txt

log "=== Benchmark pipeline starting (backend=$BACKEND endpoint=$ENDPOINT model=$MODEL_ID concurrency=$CONCURRENCY stage=$STAGE run_tag=$RUN_TAG) ==="

# ------------------------------------------------------------------------------
# Stage 1: Terminal-Bench CPU-only (63 tasks) — capy -> pi -> opencode (189 trials)
# ------------------------------------------------------------------------------
if want_stage 1a; then
  run_capy "tb-cpu-${RUN_TAG}-capy" "terminal-bench/terminal-bench-cpu-only"
fi
if want_stage 1b; then
  run_pi "tb-cpu-${RUN_TAG}-pi" "terminal-bench/terminal-bench-cpu-only"
fi
if want_stage 1c; then
  run_opencode "tb-cpu-${RUN_TAG}-opencode" "terminal-bench/terminal-bench-cpu-only"
fi
if want_group 1 && want_group 2; then
  prune_docker_images
fi

# ------------------------------------------------------------------------------
# Stage 2: SWE-bench Verified (50 stratified tasks, seed 42) — capy -> pi -> opencode (150 trials)
# ------------------------------------------------------------------------------
if want_stage 2a; then
  run_capy "swebench-v50-${RUN_TAG}-capy" "swebench-verified@1.0" ${VERIFIED_ARGS[@]+"${VERIFIED_ARGS[@]}"}
fi
if want_stage 2b; then
  run_pi "swebench-v50-${RUN_TAG}-pi" "swebench-verified@1.0" ${VERIFIED_ARGS[@]+"${VERIFIED_ARGS[@]}"}
fi
if want_stage 2c; then
  run_opencode "swebench-v50-${RUN_TAG}-opencode" "swebench-verified@1.0" ${VERIFIED_ARGS[@]+"${VERIFIED_ARGS[@]}"}
fi
if want_group 2 && want_group 3; then
  prune_docker_images
fi

# ------------------------------------------------------------------------------
# Stage 3: SWE-bench Multilingual (50 stratified tasks, seed 42) — capy -> pi -> opencode (150 trials)
# ------------------------------------------------------------------------------
if want_stage 3a; then
  run_capy "swebench-m50-${RUN_TAG}-capy" "swebench_multilingual@1.0" ${MULTILINGUAL_ARGS[@]+"${MULTILINGUAL_ARGS[@]}"}
fi
if want_stage 3b; then
  run_pi "swebench-m50-${RUN_TAG}-pi" "swebench_multilingual@1.0" ${MULTILINGUAL_ARGS[@]+"${MULTILINGUAL_ARGS[@]}"}
fi
if want_stage 3c; then
  run_opencode "swebench-m50-${RUN_TAG}-opencode" "swebench_multilingual@1.0" ${MULTILINGUAL_ARGS[@]+"${MULTILINGUAL_ARGS[@]}"}
fi
if want_group 1 || want_group 2 || want_group 3; then
  prune_docker_images
fi

log "=== Benchmark pipeline complete (failed=$FAILED) ==="
exit "$FAILED"
