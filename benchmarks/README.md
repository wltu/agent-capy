# External Benchmarks (`agent-capy`)

External benchmark adapters and runners comparing **`capy`**, **`opencode`**, and **`pi`** across:
- **Stage 1 (1A/1B/1C):** Terminal-Bench CPU-only (`terminal-bench/terminal-bench-cpu-only`, **63 tasks** — 189 trials)
- **Stage 2 (2A/2B/2C):** SWE-bench Verified (`swebench-verified@1.0`, **50 stratified tasks, seed 42** in `verified50_ids.txt` — 150 trials)
- **Stage 3 (3A/3B/3C):** SWE-bench Multilingual (`swebench_multilingual@1.0`, **50 stratified tasks, seed 42** in `multilingual50_ids.txt` — 150 trials)

**Total:** 489 trials across 163 unique tasks, all run through Harbor with identical prompts, containers, and verifiers.

## Option A: Single `x86_64` GCP VM + OpenRouter (Recommended)

### 1. Create the VM (`e2-standard-16`, 16 vCPU / 64 GB RAM / 300 GB SSD)
```sh
gcloud compute instances create capy-bench-vm \
  --zone=us-central1-a \
  --machine-type=e2-standard-16 \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=300GB \
  --boot-disk-type=pd-balanced \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP
```
*(Drop the last two `--provisioning-model=SPOT` flags for on-demand if you don't want preemption risk — ~$0.54/hr vs. ~$0.16/hr Spot.)*

### 2. SSH in, clone, and bootstrap
```sh
gcloud compute ssh capy-bench-vm --zone=us-central1-a

git clone -b benchmark https://github.com/wltu/agent-capy.git
cd agent-capy
bash benchmarks/setup_gcp_vm.sh
newgrp docker
```

### 3. Smoke-test 1 task, then run the full 489-trial suite in `tmux`
```sh
tmux new -s bench
export OPENROUTER_API_KEY="sk-or-v1-..."

# Optional 1-task smoke test (~2 min, ~$0.04)
PYTHONPATH=. OPENAI_API_KEY="$OPENROUTER_API_KEY" benchmarks/.venv/bin/harbor run \
  --dataset terminal-bench/terminal-bench-cpu-only \
  --include-task-name terminal-bench/react-lead-form \
  --agent benchmarks.harbor_capy_agent:CapyAgent \
  --model openai/deepseek/deepseek-v4.1-flash-1214 \
  --base-url https://openrouter.ai/api/v1 \
  --skip-credential-checks \
  --ak codeintel=treesitter --ak max_turns=100 --ak context_window=131072 --ak reserve_output=16384 \
  --jobs-dir benchmarks/jobs --job-name smoke-capy-or --yes

# Full 489-trial suite (Stages 1, 2, 3 across capy, pi, opencode; prunes images between stages)
CONCURRENCY=8 bash benchmarks/run_all.sh
```

Useful env overrides for `benchmarks/run_all.sh`:
- `STAGE=all|1|2|3|1a|1b|1c|2a|2b|2c|3a|3b|3c` — run a single stage or agent
- `MODEL_ID=deepseek/deepseek-v4.1-flash-1214` — OpenRouter model slug
- `CONCURRENCY=8` — parallel Docker trials per Harbor job
- `PRUNE_BETWEEN_STAGES=1` — runs `docker image prune -af` between Stage 1 → 2 → 3 while sharing image layers across `capy`, `pi`, and `opencode` inside each stage
- `BACKEND=local` — switches back to local `capy-infer` (`http://host.docker.internal:8080/v1`, `CONCURRENCY=1`, `$0` API spend)

### 4. Inspect & copy results back, then delete the VM
```sh
# Summarize all finished jobs
benchmarks/.venv/bin/harbor view benchmarks/jobs

# From your MacBook: pull results & logs
gcloud compute scp --recurse capy-bench-vm:~/agent-capy/benchmarks/jobs ./benchmarks/jobs-gcp --zone=us-central1-a

# Delete VM when finished so disk/compute billing stops
gcloud compute instances delete capy-bench-vm --zone=us-central1-a
```

## Standalone SWE-bench `predictions.jsonl` runner

`benchmarks/run_swebench.py` remains available for standalone SWE-bench runs (supports `--concurrency` and official `swebench.harness.run_evaluation` grading):
```sh
OPENROUTER_API_KEY="sk-or-v1-..." benchmarks/.venv/bin/python benchmarks/run_swebench.py \
  --dataset verified --subset 50 --seed 42 \
  --provider openai --endpoint https://openrouter.ai/api/v1 \
  --model deepseek/deepseek-v4.1-flash-1214 --codeintel treesitter \
  --concurrency 8 --context-window 131072 --run-id capy-v50-ds41f1214 --grade
```
