# External Benchmarks (`agent-capy`)

External benchmark adapters and runners comparing **`capy`**, **`opencode`**, and **`pi`** across:
- **Stage 1 (1A/1B/1C):** Terminal-Bench CPU-only (`terminal-bench/terminal-bench-cpu-only`, **63 tasks** — 189 trials)
- **Stage 2 (2A/2B/2C):** SWE-bench Verified (`swebench-verified@1.0`, **50 stratified tasks, seed 42** in `verified50_ids.txt` — 150 trials)
- **Stage 3 (3A/3B/3C):** SWE-bench Multilingual (`swebench_multilingual@1.0`, **50 stratified tasks, seed 42** in `multilingual50_ids.txt` — 150 trials)

**Total:** 489 trials across 163 unique tasks, all run through Harbor with identical prompts, containers, and verifiers.

## Latest Results (`deepseek/deepseek-v4.1-flash-1214`, OpenRouter)

| Benchmark | `capy` (v4) | `pi` (v2/v3) | `opencode-v2` (v3) |
| --- | ---: | ---: | ---: |
| **Terminal-Bench CPU (63)** | **20/63 (31.7%)** · $8.62 · 0 exc | 22/63 (34.9%) · $6.16 · 0 exc | 30/63 (47.6%)* · $8.14 · 1 exc |
| **SWE-bench Verified (50)** | **47/50 (94.0%)** · $0.41 · 0 exc | 48/50 (96.0%) · $0.29 · 0 exc | 46/50 (92.0%) · $0.31 · 0 exc |
| **SWE-bench Multilingual (50)** | **47/50 (94.0%)** · $0.54 · 0 exc | 48/50 (96.0%) · $0.50 · 0 exc | 48/50 (96.0%) · $0.44 · 0 exc |
| **Combined (163 tasks)** | **114/163 (69.9%)** · **$9.56** · **0 exc** | **118/163 (72.4%)** · **$6.95** · **0 exc** | **124/163 (76.1%)** · **$8.89** · **1 exc** |

*\*`opencode-v2` exceeded the 200-step cap on 7 Terminal-Bench trials (3 passes at 367–586 steps); capped at <=200 steps it is 27/63 (42.9%) on Stage 1 and 121/163 (74.2%) combined.*

See [`RESULTS.md`](RESULTS.md) for the full 489-trial analysis, token/compaction breakdown, iteration progression (`v1` → `v4`), and per-task failure analysis.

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
  --ak max_turns=200 --ak context_window=262144 --ak reserve_output=65536 \
  --jobs-dir benchmarks/jobs --job-name smoke-capy-or --yes

# Full 489-trial suite (Stages 1, 2, 3 across capy, pi, opencode; prunes images between stages)
CONCURRENCY=8 bash benchmarks/run_all.sh
```

Useful env overrides for `benchmarks/run_all.sh`:
- `STAGE=all|1|2|3|1a|1b|1c|...` — run a single stage, sub-stage, or comma-separated list (e.g. `STAGE=1a,2a,3a` or `STAGE=1c,2b,2c,3b,3c`)
- `RUN_TAG=or-ds41f1214` — job-name tag suffix (e.g. `RUN_TAG=or-ds41f1214-v4`)
- `MODEL_ID=deepseek/deepseek-v4.1-flash-1214` — OpenRouter model slug
- `CONCURRENCY=8` — parallel Docker trials per Harbor job
- `OPENCODE_V2_VERSION=2.7.0` — pinned `@opencode/cli` version for `opencode-v2`
- `PRUNE_BETWEEN_STAGES=1` — prunes stopped containers, unused images, and Docker build cache (`docker builder prune -af`) between stages and on completion while sharing image layers across agents inside each stage
- `BACKEND=local` — switches back to local `capy-infer` (`http://host.docker.internal:8080/v1`, `CONCURRENCY=1`, `$0` API spend)

### 4. Resume failed trials, inspect & copy results back, then stop/delete the VM
```sh
# Resume an interrupted job or retry specific exception types in place
benchmarks/.venv/bin/harbor jobs resume -p benchmarks/jobs/<job-name> -f CancelledError

# Summarize all finished jobs
benchmarks/.venv/bin/harbor view benchmarks/jobs

# From your MacBook: pull results & logs
gcloud compute scp --recurse capy-bench-vm:~/agent-capy/benchmarks/jobs ./benchmarks/jobs-gcp --zone=us-central1-a

# Stop or delete VM when finished so disk/compute billing stops
gcloud compute instances stop capy-bench-vm --zone=us-central1-a
gcloud compute instances delete capy-bench-vm --zone=us-central1-a
```

## Standalone SWE-bench `predictions.jsonl` runner

`benchmarks/run_swebench.py` remains available for standalone SWE-bench runs (supports `--concurrency` and official `swebench.harness.run_evaluation` grading):
```sh
OPENROUTER_API_KEY="sk-or-v1-..." benchmarks/.venv/bin/python benchmarks/run_swebench.py \
  --dataset verified --subset 50 --seed 42 \
  --provider openai --endpoint https://openrouter.ai/api/v1 \
  --model deepseek/deepseek-v4.1-flash-1214 \
  --concurrency 8 --context-window 262144 --reserve-output 65536 --run-id capy-v50-ds41f1214 --grade
```
