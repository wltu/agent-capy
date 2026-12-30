#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="."
export OPENAI_API_KEY="capy-local"

HARBOR="benchmarks/.venv/bin/harbor"
PY="benchmarks/.venv/bin/python"
ENDPOINT="http://host.docker.internal:8080/v1"
MODEL_ID="muse-glimmer-1.5-4bit"
LOG_DIR="benchmarks/results"
mkdir -p "$LOG_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_DIR/pipeline.log"
}

check_server() {
  if ! curl -sf http://127.0.0.1:8080/health >/dev/null; then
    log "ERROR: capy-infer HTTP server on 127.0.0.1:8080 is not reachable!"
    exit 1
  fi
}

log "=== Benchmark pipeline starting (endpoint=$ENDPOINT, model=$MODEL_ID) ==="
check_server

# ------------------------------------------------------------------------------
# Stage 1: Terminal-Bench CPU-only (63 tasks) — capy -> pi -> opencode
# ------------------------------------------------------------------------------
log "=== Stage 1A: Terminal-Bench CPU-only (63 tasks) — capy (full stack) ==="
"$HARBOR" run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --agent benchmarks.harbor_capy_agent:CapyAgent \
  --model "capy-infer/$MODEL_ID" \
  --base-url "$ENDPOINT" \
  --skip-credential-checks \
  --ak codeintel=treesitter \
  --ak max_turns=100 \
  --ak context_window=65536 \
  --ak reserve_output=16384 \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs \
  --job-name tb-cpu-full-capy \
  --yes || log "WARN: Stage 1A exited non-zero ($?)"

check_server
log "=== Stage 1B: Terminal-Bench CPU-only (63 tasks) — pi ==="
"$HARBOR" run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --agent pi \
  --model "openai/$MODEL_ID" \
  --base-url "$ENDPOINT" \
  --api-format openai_chat_completions \
  --api-key-name OPENAI_API_KEY \
  --ak max_turns=100 \
  --ak max_output_tokens=16384 \
  --ak context_window=65536 \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs \
  --job-name tb-cpu-full-pi \
  --yes || log "WARN: Stage 1B exited non-zero ($?)"

check_server
log "=== Stage 1C: Terminal-Bench CPU-only (63 tasks) — opencode ==="
"$HARBOR" run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --agent opencode \
  --model "capy-infer/$MODEL_ID" \
  --base-url "$ENDPOINT" \
  --api-format openai_chat_completions \
  --api-key-name OPENAI_API_KEY \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs \
  --job-name tb-cpu-full-opencode \
  --yes || log "WARN: Stage 1C exited non-zero ($?)"

# ------------------------------------------------------------------------------
# Stage 2: SWE-bench Verified (50-task stratified slice, seed 42) — capy -> pi -> opencode
# ------------------------------------------------------------------------------
INCLUDE_ARGS=()
while IFS= read -r iid; do
  [ -n "$iid" ] && INCLUDE_ARGS+=(--include-task-name "$iid")
done < benchmarks/verified50_ids.txt

check_server
log "=== Stage 2A: SWE-bench Verified (50 tasks) — capy (full stack) ==="
"$PY" benchmarks/run_swebench.py \
  --dataset verified \
  --subset 50 \
  --seed 42 \
  --provider capy-infer \
  --model "$MODEL_ID" \
  --endpoint "$ENDPOINT" \
  --codeintel treesitter \
  --max-turns 100 \
  --context-window 65536 \
  --reserve-output 16384 \
  --run-id swebench-verified50-capy \
  --grade || log "WARN: Stage 2A exited non-zero ($?)"

check_server
log "=== Stage 2B: SWE-bench Verified (same 50 tasks via Harbor) — pi ==="
"$HARBOR" run \
  --dataset swe-bench/swe-bench-verified \
  "${INCLUDE_ARGS[@]}" \
  --agent pi \
  --model "openai/$MODEL_ID" \
  --base-url "$ENDPOINT" \
  --api-format openai_chat_completions \
  --api-key-name OPENAI_API_KEY \
  --ak max_turns=100 \
  --ak max_output_tokens=16384 \
  --ak context_window=65536 \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs \
  --job-name swebench-verified50-pi \
  --yes || log "WARN: Stage 2B exited non-zero ($?)"

check_server
log "=== Stage 2C: SWE-bench Verified (same 50 tasks via Harbor) — opencode ==="
"$HARBOR" run \
  --dataset swe-bench/swe-bench-verified \
  "${INCLUDE_ARGS[@]}" \
  --agent opencode \
  --model "capy-infer/$MODEL_ID" \
  --base-url "$ENDPOINT" \
  --api-format openai_chat_completions \
  --api-key-name OPENAI_API_KEY \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs \
  --job-name swebench-verified50-opencode \
  --yes || log "WARN: Stage 2C exited non-zero ($?)"

# ------------------------------------------------------------------------------
# Stage 3: SWE-bench Multilingual (50-task stratified slice, seed 42) — capy
# ------------------------------------------------------------------------------
check_server
log "=== Stage 3: SWE-bench Multilingual (50 tasks) — capy (full stack) ==="
"$PY" benchmarks/run_swebench.py \
  --dataset multilingual \
  --subset 50 \
  --seed 42 \
  --provider capy-infer \
  --model "$MODEL_ID" \
  --endpoint "$ENDPOINT" \
  --codeintel treesitter \
  --max-turns 100 \
  --context-window 65536 \
  --reserve-output 16384 \
  --run-id swebench-multilingual50-capy \
  --grade || log "WARN: Stage 3 exited non-zero ($?)"

log "=== Benchmark pipeline complete ==="
