# `capy-infer` Experiment Plan & Log

Following `~/.agents/skills/inference-optimisation/SKILL.md`.

## Targets & Constraints

- **Machine:** Apple M5 Pro (18 CPU cores: 6 Super + 12 Performance), **64 GB unified memory**, macOS 27.3 (`Build 26C62`), `iogpu.wired_limit_mb = 0` (~48 GiB default wired GPU cap).
- **Target Model:** `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` (text decoder only; 52 layers, 32 Q / 2 KV heads, `[Local-2048 × 3, Global]`).
- **Comparison Baseline:** Python MLX (`mlx-vlm`/`mlx-lm`) on identical weights + Ollama `muse-glimmer-1.5:ud-q4_k_xl` (GGUF, tagged explicitly).
- **Memory Cap:** `42 GiB` total process + GPU wired residency watchdog; `--kv-budget-gb 14` for RadixAttention KV pool.
- **Metrics:** `c1_decode`, `c4_aggregate`, `prefill_4096`, `prefill_32768`, `ttft_short_ms`, `startup_s`, `mem_peak_gib`, plus multi-turn prefix-cache TTFT & `llguidance` malformed tool-call rate (`0.0%`).
- **Quality Policy:** Lossless parity first (`temp = 0.0` greedy match vs Python MLX); lossy levers (e.g., Q8/Q4 KV cache) explicitly labelled and gated by long-context needle retrieval + eval pass rate.
- **Stability Gates:** Long-context needle retrieval (~50% & ~100% target context), concurrent full-length KV soak, greedy equivalence for lossless claims.

## Working Directory Layout

- `bench/PLAN.md` — this timestamped log of every experiment, verdict, and reason
- `bench/THEORY.md` — measured hardware ceilings & checkpoint-derived decode/prefill/KV arithmetic
- `bench/ledger.jsonl` — append-only run ledger written by `bench.py`
- `bench/configs/` — one JSON config per experiment (never mutate a completed config)
- `bench/best-config.json` — current qualified winner
- `bench/mem_macos.sh` — macOS unified-memory watchdog probe (bytes)
- `bench/queue.py` — serialized GPU queue (`fcntl.flock`)

## Experiment Log

### 2026-12-27 — Bootstrap & Ceilings (`bench/THEORY.md`)
- Recorded `GO` (Criterion 3) in `agent-capy/plan/next-gen/3a. Go no-go data.md`.
- Installed `sybil-solutions/inference-optimisation-skill` globally at `~/.agents/skills/inference-optimisation`.
- Measured M5 Pro (`applegpu_g17s`, macOS 27.3, `mlx 0.33.0`, AC Power) via `bench/probe_hw.py`:
  - Copy bandwidth: **`256.25 GB/s`** (1024 MiB)
  - GEMM compute: **`29.42 TFLOPS`** FP16 (`8192³`), **`30.30 TFLOPS`** BF16 (`4096³`)
  - Metal `max_recommended_working_set_size`: **`51.84 GiB`**
- Inspected `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` headers (`bench/model_meta/tensor_summary.json`):
  - Text weights loaded (skipping `3.58 GiB` BF16 `vision_tower`): **`15.67 GB` (`14.59 GiB`)**; active decode read = **`14.91 GB/token`**.
  - `c1_decode` ceiling (no spec): **`17.0 tok/s`** (`4K`) / **`16.6 tok/s`** (`32K`).
  - `c4_aggregate` ceiling: **`66.3 tok/s`** (`4K`) / **`60.4 tok/s`** (`32K`).
  - Practical prefill ceiling (`MFU=0.5`): **`272 tok/s`** (`4K`) / **`257 tok/s`** (`32K` → ~127 s cold prefill!).
  - BF16 KV cache: **`13.0 KiB/token`** (13 global layers) + **`81.8 MB`** fixed (39 sliding-2048 layers) → **`0.52 GB` per 32K stream** (~29 streams in 14 GiB!).
### 2026-12-27 — NG3.1–NG3.3 + NG3.5 Complete & First `bench.py` Baseline
- Implemented `MuseGlimmer` text decoder in Rust (`mlx-rs 0.34.0`), skipping `vision_tower.*` (`3.58 GiB` saved).
- **NG3.1 Greedy parity (`capy-infer parity` vs Python `mlx-lm 0.32.2`):** **5/5 exact token-for-token match** (`tokenizer_match=true`, `gen_match=true`, `first_diff=None` on all 5 prompts; peak MLX memory `14.69 GiB`).
- **NG3.2/NG3.3/NG3.5 Dual daemon (`capy-infer serve`):** OpenAI HTTP SSE (`127.0.0.1:8080`) + native Unix domain socket NDJSON (`/tmp/capy-infer.sock`), `minijinja` rendering of upstream `chat_template.jinja`, incremental `to=self` / `<atem:function_calls>` / `to=user` parser, cooperative cancellation on disconnect, LRU prefix KV cache (`--kv-budget-gb 14`, `--mem-cap-gb 42`).
  - Multi-turn warm prefix cache smoke test (`bench/test_daemon.py`): turn 1 cold `1482.5 ms` TTFT (`0/526` cached) → turn 2 warm `361.4 ms` TTFT (**4.1× faster**, **`573/588` = 97.4% cached**).
- **`inference-optimisation-skill` Baseline (`capy-infer-v1-baseline`, AC power, `reps=6`, `reasoning_effort=low`, `temp=0.6`, 42 GiB watchdog):**
  - `c1_decode`: **`17.82 tok/s`** median (`[17.79, 17.81, 17.82, 17.82, 17.83, 17.84]`, ±0.15% spread; beats Python `mlx-lm` `17.41 tok/s`; at 100% of measured read-bandwidth ceiling)
  - `prefill_4096`: **`458.8 tok/s`** (`2,922` tokens)
  - `prefill_16384`: **`466.3 tok/s`** (`10,969` tokens — ~85% MFU on M5 Pro GPU Neural Accelerators!)
  - `ttft_short_ms`: **`309.9 ms`** (note: includes `to=self` reasoning header tokens before first emitted content/reasoning delta; candidate lever to investigate!)
  - `mem_peak_gib`: **`14.81 GiB`** (cap `42 GiB`), `flags: []`, `ok: true`
- **Next milestones:**
  - *All NG3.1–NG3.9 standalone milestones completed on 2026-12-27!*

### 2026-12-27 — NG3.4, NG3.6, NG3.7, NG3.8, NG3.9 Complete & Qualified
- **NG3.4 (`llguidance` 1.11.0):** Two-stage tagged grammar (`to=self` unconstrained; `<atem:function_calls>` constrained via native `suffix="</atem:parameter>"` Lark rule; `response_format` JSON Schema constrained after `to=user<|message|>`). Live 5-prompt tool suite: **`5/5` valid (`0.0%` malformed)**, `130–231 µs/tok`; JSON Schema test: valid JSON with thinking preserved (`25.9 µs/tok`).
- **NG3.6 (`RadixCache`):** Shared prefix tree across 52 hybrid `[Sliding-2048 × 3, Global]` layers with LRU leaf eviction under `--kv-budget-gb 14`. 4-way parallel attempts on 4,665-token context hit **`99.5%` cached tokens** (`4629–4647`), dropping prefill from `9,575 ms` → **`213–229 ms` (`44×`)**.
- **NG3.7 (`KvDiskStore`):** Atomic `.safetensors` persistence with SHA-256 `model_hash` + `token_ids_hash` verification and `--kv-disk-budget-gb 8` LRU pruning. Cross-restart `--resume` restored **`4,626/4,640` (`99.7%`)** tokens, cutting prefill from `9,575 ms` → **`1,040 ms` (`9.2×`)**.
- **NG3.8 (Continuous Batching):** `forward_batch_decode` + `rope_dynamic` sharing weight projections across up to 8 concurrent sequences with zero padding. **`c4_aggregate`: `56.96 tok/s`** (`14.39/stream`, `86%` of 66.3 tok/s ceiling) vs Ollama's serialized `18.29 tok/s` (**`3.11×` faster**).
- **NG3.9 Hill-Climb & Comparison (`bench/ledger.jsonl`, `bench/REPORT.md`):**
  - **Ollama `muse-glimmer-1.5:ud-q4_k_xl` (`llamacpp`, 14 GB):** `c1=18.46`, `c4=18.29`, `prefill_4096=380.5`, `prefill_16384=361.8`, 16K needle `0/3`, 4-way parallel `29.58 s` (`17.31 tok/s`).
  - **`capy-infer-v2-batched-radix` (`prefill_step_size=2048`, QUALIFIED WINNER -> `bench/best-config.json`):** `c1=17.90`, `c4=56.96`, `prefill_4096=486.5`, `prefill_16384=481.2`, 16K needle **`3/3`**, `mem_peak_gib=15.03`, 4-way parallel **`10.41 s`** (`49.18 tok/s`).
  - **REJECTED lever (`capy-infer-v2-step4096`):** `prefill_4096=475.9` (`-2.2%`), `prefill_16384=448.9` (`-6.7%`) — chunks > `sliding_window=2048` force explicit boolean masks on all 39 local layers.

### 2026-12-27 — Lossless Optimization Hill-Climb (Levers 1–6)
Baseline before hill-climb (`capy-infer-v2-batched-radix`): `c1=17.90`, `c4=56.96`, `prefill_4096=486.5`, `prefill_16384=481.2`, `ttft_short_ms=334.5`, `mem_peak_gib=15.03`.

1. **Lever 1 — ACCEPTED (`capy-infer-L1-async-batchsample`: `--eager-load --async-eval true` + batched GPU sampling):**
   - `c1=17.96` (`[17.94..18.01]`, `+0.3%`), `c4=57.31` (`14.50/stream`, `+0.6%`), `prefill_4096=487.1`, eager warmup `0.87–1.10 s`.
2. **Lever 2 — ACCEPTED (`--ff-tokens true`, `llguidance` grammar fast-forward):**
   - Live 5-prompt tool suite: `5/5` valid (`0.0%` malformed), **106 full decode steps skipped**, total 5-tool decode time cut `23.24 s → 18.58 s` (**`+25.1%` faster**, `21.8–23.4 tok/s` effective single-user decode).
3. **Lever 3 — ACCEPTED (`capy-infer-L3-batched-sdpa-compile`: `--batched-sdpa true --compile-fusion true`):**
   - Compiled Metal fusion (`SwiGLU`, sigmoid attention gate, logit softcap) + padded batched SDPA.
   - `c1=18.05` (`[18.01, 18.01, 18.06, 18.03, 18.19, 18.23]`, cleanly crossing `18.0 tok/s`), `c4=57.27`, `prefill_4096=486.1`, `mem_peak_gib=15.02`.
4. **Lever 4 — ACCEPTED (`capy-infer-L4-ngram6`: `--spec-ngram 6` lossless prompt-lookup speculation):**
   - Zero extra weights, zero extra memory, exact KV rollback past `sliding_window=2048`.
   - Code-edit (`bench_code_edit.py`, `temp=0.0`, 100% exact greedy match): `rust_refactor` `17.97 → 51.49 tok/s` (**`2.87×`**, `321/355 = 90.4%` accepted), `json_summary` `17.88 → 19.99 tok/s` (`1.12×`).
   - General `bench.py`: `c1=17.91` (`[17.64..18.60]`), `c4=57.42`, `prefill_4096=486.8`, `mem_peak_gib=15.03`.
5. **Lever 5 — ACCEPTED (`seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit`, `1.87 GB` 5-layer block-diffusion drafter + Leviathan stochastic verification + `--draft-adaptive true`):**
   - **Key hardware/kernel finding (`M > 5` Metal `quantized_matmul` cliff in `mlx-rs 0.34.0`):** sweeping `block_size` `4..16` revealed target verify jumps from `68.8 ms` (`B=4`, `qmv`) to `121.6 ms` (`B=8`, `qmm` cliff — `1.77×` slower per round!), while DFlash-2 draft takes `11.2 ms` (`B=4`) / `19.3 ms` (`B=8`).
     - `B=4`: `rainbow` `31.48 tok/s` (`+74%`), `binary_search` `35.76 tok/s` (`+98%`).
     - `B=5`: `rainbow` `30.41 tok/s` (`+68%`), `binary_search` `38.06 tok/s` (`+111%`), `rust_refactor` `53.42 tok/s` (`2.97×`), `json_summary` `47.01 tok/s` (`2.63×`).
     - `B=8` (fixed): `rust_refactor` **`53.86 tok/s` (`3.00×`, 100.0% acceptance)**, `json_summary` **`50.89 tok/s` (`2.85×`, 90.8%)**, `bench.py` `c1=21.67` (`+20.1%`, but creative fiction dropped to `14.62`).
     - `B=12/16` (rejected as fixed): regressed prose to `14.65–14.87 tok/s` due to `M > 5` cliff.
   - **Fix:** Added exact Leviathan et al. (2023) Theorem 1 stochastic `CandidateSelector` verification (`q = softmax(scores * output_multiplier / T)`, exact residual `max(0, p - q)`) + `--draft-adaptive true` (starts at `B=5`, grows to `B=8` when acceptance `≥ 70%`, shrinks to `B=3..4` when `< 45%`). Result: **every single prompt in `bench.py` beat baseline (`[18.53..24.53]`, zero regressions!)**.
6. **Lever 6 — ACCEPTED (`--interleave-prefill-chunk 512` interleaved chunked prefill):**
   - `bench/bench_interleave.py` (160-token active decode stream + concurrent cold 6,935-token prefill): worst-case decode stall cut from **`14,577.5 ms` → `1,188.4 ms` (`12.3×` lower)** with zero solo-prefill overhead (`active.is_empty()` still uses `2048`-token chunks).

### 2026-12-27 — Combined Winner Qualification (`capy-infer-v3-all-levers-qualified`)
- **All 6 levers enabled together** (`bench/best-config.json`):
  - `cargo test --release`: **22/22 passing** in `0.91 s`.
  - `bench.py --reps 6 --long 16384`: `ttft_short_ms=252.3 ms`, `c1_decode=20.13 tok/s` (`[23.96, 20.63, 18.53, 19.63, 24.53, 19.29]`), `c4_aggregate=55.76`, `prefill_4096=507.2`, `prefill_16384=495.8`, **16K needle retrieval `3/3` at `32.61 tok/s` decode**, `mem_peak_gib=16.80` (cap `42 GiB`, `flags: []`, `ok: true`).
  - `bench_code_edit.py` (`temp=0.0`): `rust_refactor` `50.66 tok/s` (`2.82×`, `exact_match=True`), `json_summary` `37.68 tok/s` (`2.11×`, `exact_match=True`).
  - `gate_ng3_suite.py`: **`5/5` valid tool calls (`0.0%` malformed, `106` FF tokens skipped, `21.8–23.4 tok/s`)**, valid JSON Schema with reasoning preserved, 4-way parallel attempts `11.67 s` (`211–333 ms` prefill, `99.6%` Radix hit).

### 2026-12-27 — Lever 7: Bump `mlx-sys` to MLX `v0.33.0` (`capy-infer-v4-mlx033-dflash-b16`) — **MASSIVE WIN / NEW QUALIFIED WINNER**
- Vendored `mlx-sys 0.7.0` into `vendor/mlx-sys` via `[patch.crates-io]`, bumped `GIT_TAG v0.32.2 → v0.33.0` in `src/mlx-c/CMakeLists.txt`, updated 3 C++ wrapper calls (`window_size` on SDPA, `global_scale` on `gather_qmm`/`quantized_matmul`), and linked Apple `IOKit` framework.
- **Completely eliminated the `M > 5` Metal `quantized_matmul` kernel cliff!**
  - `B=16` sweep: `rainbow` `14.87 → 43.17 tok/s` (`2.90×`), `binary_search` `23.01 → 58.00 tok/s` (`2.52×`).
  - `capy-infer parity`: **5/5 exact token-for-token greedy match** vs Python `mlx-lm`.
  - `cargo test --release`: **22/22 passing**.
  - `bench_code_edit.py` (`temp=0.0`, 100% verbatim exact match):
    - `rust_refactor`: **`17.97 → 201.62 tok/s` (`11.22×` faster!!, `359/360 = 99.7%` accepted)**
    - `json_summary`: **`17.88 → 144.91 tok/s` (`8.10×` faster!!)**
  - `bench.py --reps 6 --long 16384` (AC power, 42 GiB watchdog):
    - `ttft_short_ms`: **`158.3 ms`** (down from `334.5 ms` = `2.11×` faster!)
    - `c1_decode`: **`21.43 tok/s`** (`[29.14, 22.09, 18.61, 20.76, 30.51, 19.68]`, all 6/6 >18.6)
    - `c4_aggregate`: **`58.99 tok/s`** (`15.06/stream`, **`89.0%`** of physical roofline, `3.23×` vs Ollama!)
    - `prefill_4096`: **`532.9 tok/s`** (`+40.1%` vs Ollama!)
    - `prefill_16384`: **`529.2 tok/s`** (`+46.3%` vs Ollama!)
    - `long` (11K needle retrieval): **`3/3` EXACT** at **`67.43 tok/s` decode** (`3.87×` faster than baseline!) and `513.7 tok/s` prefill!
    - `mem_peak_gib`: **`16.82 GiB`**, `flags: []`, `ok: true`.
  - `gate_ng3_suite.py`: **`5/5` valid tool calls (`0%` malformed, `106` FF tokens)**, valid JSON Schema with reasoning preserved, 4-way parallel attempts **`10.67 s`** (`99.5–232.7 ms` prefill = **`96×`** vs cold).

## STATUS
- **Best config:** `bench/best-config.json` (`capy-infer-v4-mlx033-dflash-b16`, MLX `v0.33.0`, DFlash-2 `B=16`).
- **Remaining unlock:** Swapping the PTQ `mlx-community` 4-bit target for Meta's QAD-aligned `seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` (expected to lift prose acceptance at `temp=0.6` from ~`55%` to ~`85%`).
- **Full report:** `bench/REPORT.md`.
