#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="."
export OPENAI_API_KEY="capy-local"

HARBOR="benchmarks/.venv/bin/harbor"
ENDPOINT="http://host.docker.internal:8080/v1"
MODEL_ID="muse-glimmer-1.5-4bit"
LOG_DIR="benchmarks/results"
mkdir -p "$LOG_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_DIR/cmp5.log"
}

TASKS=(
  --include-task-name terminal-bench/vllm-deepseek-streaming
  --include-task-name terminal-bench/vf2-speedup-networkx
  --include-task-name terminal-bench/gsea-proteomics
  --include-task-name terminal-bench/formal-crypto
)

log "=== Paired 4-task comparison starting (opencode -> pi) ==="

log "=== Running opencode on 4 paired tasks ==="
"$HARBOR" run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  "${TASKS[@]}" \
  --agent opencode \
  --model "capy-infer/$MODEL_ID" \
  --base-url "$ENDPOINT" \
  --api-format openai_chat_completions \
  --api-key-name OPENAI_API_KEY \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs \
  --job-name tb-cpu-cmp4-opencode \
  --yes || log "WARN: opencode cmp4 exited non-zero ($?)"

log "=== Running pi on 4 paired tasks ==="
"$HARBOR" run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  "${TASKS[@]}" \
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
  --job-name tb-cpu-cmp4-pi \
  --yes || log "WARN: pi cmp4 exited non-zero ($?)"

log "=== Paired 4-task comparison complete ==="
