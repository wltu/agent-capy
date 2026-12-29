# Gate NG6 Report: Eval Science & Self-Tuning

Dec 29, 2026 · branch `eval-science` (on top of `wasm-tools` / `v1.0.0`)

## Summary

NG6 upgrades `capy-eval` into a statistically disciplined evaluation instrument and adds a budgeted, leak-guarded self-tuning loop (`capy-eval tune`):
- Pure library crate `crates/capy-eval` (`34` unit tests) + CLI/runner integration in `src/eval/` (`25` unit tests):
  - Overflow-safe unbiased **`pass@k`** and **`all@k`** (`pass^k`) estimators (`stats.rs`).
  - **95% Wilson score CIs** for per-task pass rates and **seeded task-cluster paired bootstrap CIs** (`B = 10,000`, `seed = 42`) with explicit `Win` / `Regression` / `Inconclusive` verdicts (`compare_stats.rs`).
  - **Automated flaky-task detection** (`n >= 4`, `0.2 < p < 0.8`, plus `--verify-checks` to separate model stochasticity from nondeterministic check scripts) and **deterministic failure taxonomy clustering** plus optional `--llm-cluster` judge clustering (`analyze.rs`).
  - **20 curated, zero-dependency, multi-file tasks** (10 Rust + 10 Python) split 50/50 into `evals/train/` and `evals/held-out/`, locked by SHA-256 content hashes in `evals/split.toml` and enforced by `capy-eval split-verify` and `capy-eval tune` (`split.rs`).
  - **`TuningOverlay` TOML** (`--overlay <path>`) with `#[serde(deny_unknown_fields)]`, prompt/tool-description char caps, lexical leak checks against `evals/train/` fixture tokens, and structural isolation from `Policy` / `SandboxConfig` / check commands (`overlay.rs`).
  - **Budgeted `capy-eval tune`** two-stage screening loop with append-only `ledger.jsonl`, `--resume` support, multi-objective scoring (pass rate minus token-bloat penalty), and paired CI acceptance gating (`ledger.rs`, `tune_core.rs`, `src/eval/tune.rs`).

## Gate NG6 Verification Checklist

| # | Gate NG6 Requirement | Evidence | Status |
|---|---|---|---|
| 1 | Unbiased `pass@k` and `all@k` (`pass^k`) from `n >= k` independent trials, verified by math unit tests | `crates/capy-eval/src/stats.rs` (`34` crate tests, including exact fraction checks & `n = 500` overflow safety); printed per task and macro-averaged across `train/` and `held-out/` (`runs=4`) | **PASS** |
| 2 | `capy-eval compare <a> <b>` with 95% Wilson CIs + paired bootstrap CI declaring `Win`/`Regression` only when CI excludes 0 | `crates/capy-eval/src/compare_stats.rs` (`identical -> Inconclusive`, `1-task flip -> Inconclusive`, `+30% on 12 tasks -> Win`, symmetry test) + live paired comparisons below | **PASS** |
| 3 | Flaky-task detection + failure taxonomy clustering (+ optional `--llm-cluster` & `--verify-checks`) | `capy-eval analyze` flagged 3 flaky tasks per run (`model_stochasticity`, `0` nondeterministic checks under `--verify-checks`), ranked Pareto failure buckets, and `--llm-cluster` returned 3 cited root-cause clusters on live probe | **PASS** |
| 4 | Strict `evals/train/` vs `evals/held-out/` split enforced by code | `capy-eval split-verify`: `10 train, 10 held-out (0 overlaps, all hashes match evals/split.toml)`; overlap/drift/symlink/leak tests pass | **PASS** |
| 5 | Budgeted `capy-eval tune` logs candidates to `ledger.jsonl`, enforces budgets, and tests final winner ONCE on `evals/held-out/` | `evals/tune/ng6-live/ledger.jsonl` logged 4 entries, respected `time_budget_exhausted` (round 1) & `max_candidates_reached` (resumed), accepted `candidate-2`, and validated ONCE on `evals/held-out/` (`+25.0pp [+5.0pp, +47.5pp]`, `WIN`) | **PASS** |

## Calibration Probe & `--llm-cluster` (`evals/train/`)

Before running the multi-run tuning loop, a 1-run calibration probe on `evals/train/` against the local `capy-infer` MLX daemon (`muse-glimmer-1.5-4bit` + 4-bit `DFlash-2` draft model, `--codeintel off`, `--runs 1`, `--temperature 0.2`, `--trial-concurrency 4`) confirmed non-saturated signal:
- **Probe pass rate:** `4/10 (40.0%)`, `0/78 (0.0%)` malformed tool calls (`evals/results/ng6-train-probe.jsonl`).
- **Live `--llm-cluster` analysis (`~10s` judge pass):** surfaced 3 root-cause clusters with exact `(task, run)` citations:
  1. Policy-denied `bash` calls causing headless stalls/retries.
  2. Open-ended exploration / redundant edits hitting the 300s trial timeout.
  3. Missed edge-case specification handling on `py-rate-limiter`.

## Budgeted `capy-eval tune` Run (`evals/tune/ng6-live/`)

- **Model & runtime:** `capy-infer` (`muse-glimmer-1.5-4bit`, `/tmp/capy-infer.sock`), `--runs 4 --screen-runs 2 --concurrency 3 --temperature 0.2 --trial-timeout 300`.
- **Session 1** (`--budget-minutes 75 --budget-tokens 3500000 --max-candidates 4 --candidates-per-round 2`) evaluated baseline `candidate-0` (40 trials) and `candidate-1` Stage 1 (20 trials, `65.0%`), then stopped cleanly before Stage 2 on `time_budget_exhausted`.
- **Session 2** resumed cleanly via `--resume evals/tune/ng6-live` (`--budget-minutes 150 --budget-tokens 4500000 --max-candidates 3 --candidates-per-round 2`), evaluating `candidate-2` through Stage 1 + Stage 2 (40 trials) and screening out `candidate-3` at Stage 1 (20 trials), stopping on `max_candidates_reached`.
- **Total tuning spend:** `2,313,089` tokens (`2,310,102` eval + `2,987` proposer) across 4 ledger entries (`120` total trials).

### Experiment Ledger

| Candidate | Parent | Stage | Accepted | Train `pass@1` | `pass@4` | `all@4` | Score | Avg Tok | Decision Reason |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `candidate-0` | `-` | `baseline` | yes | 37.5% | 50.0% | 20.0% | 0.375 | 16,948 | baseline incumbent |
| `candidate-1` | `candidate-0` | `screened_out` | no | 65.0% | — (`p@2=80%`) | — (`a@2=50%`) | 0.650 | 20,992 | stopped before Stage 2 (`time_budget_exhausted`): Stage 1 score `0.650` at 2 runs |
| `candidate-2` | `candidate-0` | `evaluated` | **yes** | **75.0%** | **90.0%** | **60.0%** | **0.748** | 21,592 | accepted (paired CI `WIN`): score `0.375 -> 0.748` (`+0.373`, paired `pass@1` `+37.5pp [+17.5pp, +60.0pp]`) |
| `candidate-3` | `candidate-0` | `screened_out` | no | 50.0% | — (`p@2=60%`) | — (`a@2=40%`) | 0.500 | 17,434 | screened out at 2 runs: score `0.500 < incumbent 0.748 - 0.05` |

### Winning Overlay (`candidate-2`, `best-overlay.toml`)

Zero task-name or fixture-filename tokens leaked (verified by automated lexical leak checker):

```toml
system_prompt_addendum = "Headless execution: bash and run are denied by policy and will never succeed. Never call bash or run, and never retry a denied call. Work only with read_file, write_file, edit_file, glob, and grep. Be time-boxed: inspect the relevant files first (aim for at most 4 reads), make the minimal complete edit, then stop and finish. Do not explore unrelated files, do not rewrite files you have not read, and do not loop on verification you cannot execute. If a requirement is ambiguous, implement the most conservative interpretation and finish rather than continuing to investigate."

[tools.bash]
addendum = "Do not use this tool. It is denied in headless mode. Use file tools only and finish without executing commands."

[tools.run]
addendum = "Do not use this tool. It is denied in headless mode. Use file tools only and finish without executing commands."
```

## Side-by-Side Validation: `train Δ` vs Untouched `held-out Δ`

`best-overlay.toml` (`candidate-2`) was evaluated **strictly once** on the untouched `evals/held-out/` split (`--runs 4 --temperature 0.2 --trial-concurrency 3 --trial-timeout 300 --verify-checks`). Paired 95% CIs use task-cluster bootstrap (`B = 10,000`, `seed = 42`, 10 shared tasks per split).

| Split | Metric | Baseline | Tuned (`candidate-2`) | Paired Δ (95% CI) | Verdict |
|---|---|---:|---:|---:|---|
| **`evals/train/`** | `pass@1` | 37.5% `[15.0%, 62.5%]` (15/40) | **75.0%** `[52.5%, 95.0%]` (30/40) | **`+37.5pp [+17.5pp, +60.0pp]`** | **WIN** |
| **`evals/train/`** | `pass@4` / `all@4` | 50.0% / 20.0% | **90.0% / 60.0%** | `+40.0pp [+10.0, +70.0]` / `+40.0pp [+10.0, +70.0]` | **WIN** |
| **`evals/train/`** | Avg Latency | 256.4s | **201.2s** | **`-55.15s [-72.72s, -37.59s]`** | Faster |
| **`evals/train/`** | Avg Tokens / Trial | 16,948 | 21,592 | `+4,644 [-3,407, +13,651]` | Inconclusive |
| **`evals/held-out/`** | `pass@1` | 47.5% `[20.0%, 75.0%]` (19/40) | **72.5%** `[47.5%, 92.5%]` (29/40) | **`+25.0pp [+5.0pp, +47.5pp]`** | **WIN** |
| **`evals/held-out/`** | `pass@4` / `all@4` | 60.0% / 30.0% | **80.0% / 50.0%** | `+20.0pp [+0.0, +50.0]` / `+20.0pp [+0.0, +50.0]` | Positive |
| **`evals/held-out/`** | Avg Latency | 252.8s | **225.6s** | **`-27.55s [-45.42s, -11.62s]`** | Faster |
| **`evals/held-out/`** | Avg Tokens / Trial | 16,278 | 18,721 | `+2,443 [-5,138, +10,450]` | Inconclusive |

- **Malformed tool calls:** `0.0%` across every run (`0/245` tuned train, `0/293` held-out baseline, `0/247` held-out tuned).
- **Task-level regressions:** **none** on either `evals/train/` or `evals/held-out/`.
- **Note on avg tokens:** Timed-out baseline trials killed at 300s record `0` tokens in trial telemetry, which depresses baseline average tokens on 0/4 tasks. On tasks that already completed in baseline, `candidate-2` *reduced* tokens by 10–42% (e.g., `py-log-rollup`: `43,459 -> 25,170`; `rs-lru-ttl`: `38,712 -> 29,830`; `rs-topo-cycle`: `40,932 -> 30,098`).

### Per-Task Breakdown (`evals/train/`)

| Task | Baseline (Wilson 95% CI) | Tuned (Wilson 95% CI) | Δ | Avg Time | Status |
|---|---|---|---|---:|---|
| `py-csv-dialect` | 50% `[15, 85]` | **100%** `[51, 100]` | +50% | 295.0s → 212.1s | improved |
| `py-migration-runner` | 0% `[0, 49]` | **100%** `[51, 100]` | +100% | 300.0s → 222.3s | improved |
| `py-rate-limiter` | 0% `[0, 49]` | **25%** `[5, 70]` | +25% | 204.6s → 149.2s | improved |
| `py-semver-range` | 0% `[0, 49]` | **50%** `[15, 85]` | +50% | 300.0s → 280.6s | improved |
| `py-template-engine` | 0% `[0, 49]` | **100%** `[51, 100]` | +100% | 298.1s → 204.2s | improved |
| `rs-cron-next` | 0% `[0, 49]` | 0% `[0, 49]` | +0% | 300.0s → 265.2s | unchanged |
| `rs-ini-parser` | 50% `[15, 85]` | **75%** `[30, 95]` | +25% | 264.5s → 239.3s | improved |
| `rs-interval-merge` | 100% `[51, 100]` | 100% `[51, 100]` | +0% | 144.4s → 120.0s | unchanged |
| `rs-lru-ttl` | 100% `[51, 100]` | 100% `[51, 100]` | +0% | 194.7s → 151.2s | unchanged |
| `rs-topo-cycle` | 75% `[30, 95]` | **100%** `[51, 100]` | +25% | 262.5s → 168.2s | improved |

### Per-Task Breakdown (`evals/held-out/`, single final validation)

| Task | Baseline (Wilson 95% CI) | Tuned (Wilson 95% CI) | Δ | Avg Time | Status |
|---|---|---|---|---:|---|
| `py-dag-scheduler` | 75% `[30, 95]` | **100%** `[51, 100]` | +25% | 256.7s → 182.9s | improved |
| `py-glob-matcher` | 0% `[0, 49]` | 0% `[0, 49]` | +0% | 300.0s → 300.0s | unchanged |
| `py-json-patch` | 0% `[0, 49]` | **75%** `[30, 95]` | +75% | 300.0s → 288.7s | improved |
| `py-log-rollup` | 100% `[51, 100]` | 100% `[51, 100]` | +0% | 255.2s → 174.2s | unchanged |
| `py-trie-autocomplete` | 0% `[0, 49]` | **75%** `[30, 95]` | +75% | 300.0s → 269.5s | improved |
| `rs-expr-eval` | 0% `[0, 49]` | 0% `[0, 49]` | +0% | 300.0s → 300.0s | unchanged |
| `rs-ledger-reconcile` | 100% `[51, 100]` | 100% `[51, 100]` | +0% | 183.0s → 169.9s | unchanged |
| `rs-patch-apply` | 25% `[5, 70]` | **100%** `[51, 100]` | +75% | 292.7s → 252.5s | improved |
| `rs-ring-log` | 100% `[51, 100]` | 100% `[51, 100]` | +0% | 165.7s → 156.7s | unchanged |
| `rs-url-router` | 75% `[30, 95]` | 75% `[30, 95]` | +0% | 278.2s → 261.7s | unchanged |

### Flaky Tasks & Failure Taxonomy (`capy-eval analyze`)

| Run | Failures | Top Failure Buckets | Flagged Flaky Tasks (`n=4`, `0.2 < p < 0.8`) | Nondeterministic Checks (`--verify-checks`) |
|---|---:|---|---|---:|
| Train baseline (`candidate-0`) | 25/40 | `timeout`: 20 (80%), `test_assertion_failed`: 5 (20%) | `py-csv-dialect` (2/4), `rs-ini-parser` (2/4), `rs-topo-cycle` (3/4) | — |
| Train tuned (`candidate-2`) | 10/40 | `test_assertion_failed`: 7 (70%), `timeout`: 3 (30%) | `py-semver-range` (2/4), `py-rate-limiter` (1/4), `rs-ini-parser` (3/4) | — |
| Held-out baseline | 21/40 | `timeout`: 21 (100%) | `py-dag-scheduler` (3/4), `rs-patch-apply` (1/4), `rs-url-router` (3/4) | **0** (all `model_stochasticity`) |
| Held-out tuned | 11/40 | `timeout`: 11 (100%) | `py-json-patch` (3/4), `py-trie-autocomplete` (3/4), `rs-url-router` (3/4) | **0** (all `model_stochasticity`) |

## Honest Scientific Takeaways & Promotion Decision

1. **Genuine generalization with a visible optimism gap:** `candidate-2` lifted `evals/train/` by `+37.5pp [+17.5pp, +60.0pp]` (`37.5% -> 75.0%`) and lifted the untouched `evals/held-out/` split by **`+25.0pp [+5.0pp, +47.5pp]`** (`47.5% -> 72.5%`, `WIN`, zero regressions, `-27.55s` mean latency). Both splits converged to ~73–75% `pass@1`, showing that the ~12.5pp gap between train Δ and held-out Δ reflects both a higher held-out baseline (`47.5%` vs `37.5%`) and modest selection optimism rather than task overfitting.
2. **Why it worked (and why we did NOT promote `best-overlay.toml` blindly into global interactive defaults):**
   - `capy-eval tune` accurately diagnosed the dominant headless failure mode from baseline transcripts: under headless `capy -p` default permissions, `bash` and `run` are denied by policy, so the agent wasted turns attempting or retrying denied commands and over-exploring until hitting the 300s timeout (`20/25` train failures and `21/21` held-out failures were timeouts).
   - `candidate-2` eliminated those retries and bounded read→edit→finish turns, collapsing train timeouts `20 -> 3` and held-out timeouts `21 -> 11`.
   - **Promotion decision:** Because `candidate-2` explicitly instructs `"Never call bash or run... It is denied in headless mode"`, promoting it verbatim into `capy`'s global interactive default prompt would degrade interactive TUI/REPL sessions (and `--yes` runs) where `bash` and `run` *are* permitted and essential for running tests. Accordingly, **`best-overlay.toml` is kept as a headless-eval `--overlay` artifact rather than merged into default prompts.**
   - **Actionable engineering follow-up surfaced by NG6:** In headless mode when `Policy` statically denies `bash`/`run`, `capy` should either omit denied shell tools from the headless tool schema or append a concise headless-only policy note ("never retry a policy-denied tool") dynamically based on the active `Policy`.

## Reproduction Commands

```sh
# 1. Verify split integrity (10 train / 10 held-out, zero overlap)
./target/release/capy-eval split-verify

# 2. Run unit tests (34 capy-eval crate + 25 src/eval)
cargo test -p capy-eval && cargo test --lib eval::

# 3. Budgeted self-tuning on train/ (strictly isolated from held-out/)
./target/release/capy-eval tune \
  --capy-bin ./target/release/capy \
  --train evals/train --manifest evals/split.toml \
  --provider capy-infer --endpoint /tmp/capy-infer.sock --model muse-glimmer-1.5-4bit \
  --runs 4 --screen-runs 2 --concurrency 3 --temperature 0.2 --trial-timeout 300 \
  --budget-minutes 150 --budget-tokens 4500000 --max-candidates 3 --candidates-per-round 2 \
  --out-dir evals/tune/ng6-live

# 4. Single final untouched validation on held-out/
./target/release/capy-eval \
  --capy-bin ./target/release/capy --suite evals/held-out \
  --provider capy-infer --endpoint /tmp/capy-infer.sock --model muse-glimmer-1.5-4bit \
  --runs 4 --temperature 0.2 --trial-concurrency 3 --trial-timeout 300 --verify-checks \
  --out evals/results/ng6-heldout-baseline.jsonl

./target/release/capy-eval \
  --capy-bin ./target/release/capy --suite evals/held-out \
  --provider capy-infer --endpoint /tmp/capy-infer.sock --model muse-glimmer-1.5-4bit \
  --runs 4 --temperature 0.2 --trial-concurrency 3 --trial-timeout 300 --verify-checks \
  --overlay evals/tune/ng6-live/best-overlay.toml \
  --out evals/results/ng6-heldout-tuned.jsonl

# 5. Offline statistical comparison & failure analysis
./target/release/capy-eval compare evals/tune/ng6-live/candidates/candidate-0.jsonl evals/tune/ng6-live/candidates/candidate-2.jsonl
./target/release/capy-eval compare evals/results/ng6-heldout-baseline.jsonl evals/results/ng6-heldout-tuned.jsonl
./target/release/capy-eval analyze evals/results/ng6-heldout-baseline.jsonl
./target/release/capy-eval analyze evals/results/ng6-heldout-tuned.jsonl
```
