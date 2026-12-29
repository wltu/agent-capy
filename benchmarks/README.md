# External Benchmarks Setup (`agent-capy`)

100% local (`$0` API spend) external benchmark adapters and runners for `agent-capy` (Terminal-Bench via Harbor, SWE-bench Verified & Multilingual).

## Installed tools

- **Harbor (`harbor`)** — official runner for Terminal-Bench (`~/.local/bin/harbor` and `benchmarks/.venv/bin/harbor`)
- **SWE-bench (`swebench`)** — official Docker fail-to-pass grading harness in `benchmarks/.venv`
- **Peer harnesses (all local Ollama compatible):**
  - **OpenCode (`opencode`)** — installed via Homebrew + pre-integrated in Harbor (`-a opencode`)
  - **Pi (`pi`)** — installed via Homebrew (`pi-coding-agent`) + pre-integrated in Harbor (`-a pi`)
  - **mini-swe-agent (`mini-swe-agent`)** — installed via `uv tool` + pre-integrated in Harbor (`-a mini-swe-agent`)
- **Linux `capy` binary** — cross-compiled to `benchmarks/bin/capy-linux-aarch64` (and/or `capy-linux-x86_64`) via `cargo zigbuild`

## Before running any benchmark

1. Start **Docker Desktop** (`open -a Docker`) and verify `docker info` succeeds.
2. Start **`capy-infer serve`** on your Mac (`127.0.0.1:8080`, reached by containers at `http://host.docker.internal:8080/v1`), or run **Ollama** (`127.0.0.1:11434`, reached at `http://host.docker.internal:11434/v1`):
   ```sh
   ./crates/capy-infer/target/release/capy-infer serve \
     --model "$MODEL_DIR/Muse-Glimmer-1.5-30B-MLX-4bit" \
     --draft-model "$MODEL_DIR/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit" \
     --draft-block-size 16 --draft-adaptive false --spec-ngram 0 \
     --http 127.0.0.1:8080 --socket /tmp/capy-infer.sock \
     --kv-budget-gb 14 --kv-disk-dir /tmp/capy-infer-kv --kv-disk-budget-gb 8 \
     --mem-cap-gb 42 --prefill-step-size 2048 --interleave-prefill-chunk 512 \
     --max-batch-size 8 --eager-load --async-eval true --ff-tokens true \
     --batched-sdpa true --compile-fusion true
   ```
3. Whenever you edit `agent-capy` Rust code, refresh the Linux container binaries (targeting glibc 2.28 for broad Ubuntu/Debian container compatibility):
   ```sh
   cargo zigbuild --release --bin capy --target aarch64-unknown-linux-gnu.2.28
   cp target/aarch64-unknown-linux-gnu/release/capy benchmarks/bin/capy-linux-aarch64
   cargo zigbuild --release --bin capy --target x86_64-unknown-linux-gnu.2.28
   cp target/x86_64-unknown-linux-gnu/release/capy benchmarks/bin/capy-linux-x86_64
   ```

## Stage 1: Terminal-Bench (via Harbor)

Verified official Harbor Hub datasets (no cloud GPU needed):
- `terminal-bench/terminal-bench-cpu-only` (63 tasks — CPU-only tasks ideal for macOS Docker Desktop)
- `terminal-bench/terminal-bench-2-1` (89 tasks — latest Terminal-Bench 2.1)
- `swe-bench/swe-bench-verified` (500 tasks — lets you run `capy`, `pi`, and `opencode` head-to-head on SWE-bench Verified with the exact same Harbor runner!)

```sh
# 1. capy (full stack) on local capy-infer (MLX + DFlash2 + Radix KV + grammar)
PYTHONPATH=. benchmarks/.venv/bin/harbor run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --agent benchmarks.harbor_capy_agent:CapyAgent \
  --model capy-infer/muse-glimmer-1.5-4bit \
  --base-url http://host.docker.internal:8080/v1 \
  --skip-credential-checks \
  --ak codeintel=treesitter \
  --ak max_turns=50 \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs

# 2. capy v1 baseline (grep only, 1 attempt)
PYTHONPATH=. benchmarks/.venv/bin/harbor run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --agent benchmarks.harbor_capy_agent:CapyAgent \
  --model capy-infer/muse-glimmer-1.5-4bit \
  --base-url http://host.docker.internal:8080/v1 \
  --skip-credential-checks \
  --ak codeintel=off \
  --ak attempts=1 \
  --ak max_turns=50 \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs

# 3. Minimalist peer: Pi (same capy-infer server)
harbor run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --agent pi \
  --model openai/muse-glimmer-1.5-4bit \
  --base-url http://host.docker.internal:8080/v1 \
  --ae OPENAI_API_KEY=capy-local \
  --skip-credential-checks \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs

# 4. Full-featured OSS peer: OpenCode (same capy-infer server)
harbor run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --agent opencode \
  --model openai/muse-glimmer-1.5-4bit \
  --base-url http://host.docker.internal:8080/v1 \
  --ae OPENAI_API_KEY=capy-local \
  --skip-credential-checks \
  --n-concurrent 1 \
  --jobs-dir benchmarks/jobs
```

## Stage 2: SWE-bench Verified & Multilingual

```sh
# Dry-run: verify dataset loading & stratified 50-task ablation slice (no Docker/LLM calls)
benchmarks/.venv/bin/python benchmarks/run_swebench.py --dataset verified --subset 50 --seed 42 --dry-run

# Run 50-task ablation slice on local Ollama
benchmarks/.venv/bin/python benchmarks/run_swebench.py \
  --dataset verified --subset 50 --seed 42 \
  --model qwen3.8-27b:latest --codeintel treesitter \
  --run-id capy-verified50-qwen38

# Grade generated predictions with the official SWE-bench harness
benchmarks/.venv/bin/python -m swebench.harness.run_evaluation \
  --dataset_name SWE-bench/SWE-bench_Verified \
  --predictions_path benchmarks/results/capy-verified50-qwen38/predictions.jsonl \
  --max_workers 2 --run_id capy-verified50-qwen38

# Full SWE-bench Multilingual (300 tasks, 9 languages)
benchmarks/.venv/bin/python benchmarks/run_swebench.py \
  --dataset multilingual \
  --model qwen3.8-27b:latest --codeintel treesitter \
  --run-id capy-multilingual-qwen38
```
