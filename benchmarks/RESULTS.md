# External Benchmark Report (`agent-capy`)

Head-to-head comparison of **`capy`**, **`pi`**, and **`opencode-v2`** across **163 unique tasks (489 total trials)** spanning systems engineering, multimodal/CAD debugging, and multi-language software engineering, executed through [Harbor](https://github.com/laude-institute/harbor) (`0.32.0`) with identical task prompts, Docker environments, and verifiers.

## Experimental Setup

| Parameter | Value |
| --- | --- |
| **Model** | `deepseek/deepseek-v4.1-flash-1214` via OpenRouter (`https://openrouter.ai/api/v1`) |
| **Context / Output / Turn Limits** | `context_window=262144`, `reserve_output=65536`, `max_turns=200` (default provider temperature) |
| **Infrastructure** | Single `x86_64` GCP VM (`e2-standard-16`, 16 vCPU / 64 GB RAM / 300 GB SSD), `CONCURRENCY=8` |
| **Agents** | `capy` (`benchmark` branch, `v4`, commits through `f455b88`), `pi` (Harbor built-in), `opencode-v2` (`@opencode/cli@2.7.0`, `disable_web_search=true`) |
| **Datasets** | Stage 1: `terminal-bench/terminal-bench-cpu-only` (63 tasks)<br>Stage 2: `swebench-verified@1.0` (50 stratified tasks, seed 42, [`verified50_ids.txt`](verified50_ids.txt))<br>Stage 3: `swebench_multilingual@1.0` (50 stratified tasks, seed 42, [`multilingual50_ids.txt`](multilingual50_ids.txt)) |

> **Step-limit note for `opencode-v2`:** Although `opencode.json` configured `"agents": {"build": {"steps": 200}}` (matching `capy` and `pi`), `@opencode/cli@2.7.0` internally resets its per-prompt step counter when background-shell completions inject synthetic messages. On Stage 1, 7 `opencode-v2` trials exceeded 205 steps (up to 586 steps), including 3 passes (`pretrain-shard-corruption` at 399 steps, `rs-archive-clone` at 367 steps, and `telecom-entity-resolution` at 586 steps). On Stages 2 and 3, all three agents stayed well under 200 steps.

---

## Overall Scoreboard (489 Trials)

| Benchmark | `capy` (v4) | `pi` (v2/v3) | `opencode-v2` (v3) |
| --- | ---: | ---: | ---: |
| **Stage 1: Terminal-Bench CPU (63)** | **20/63 (31.7%)** · $8.62 · 0 exc | 22/63 (34.9%) · $6.16 · 0 exc | 30/63 (47.6%)* · $8.14 · 1 exc |
| **Stage 2: SWE-bench Verified (50)** | **47/50 (94.0%)** · $0.41 · 0 exc | 48/50 (96.0%) · $0.29 · 0 exc | 46/50 (92.0%) · $0.31 · 0 exc |
| **Stage 3: SWE-bench Multilingual (50)** | **47/50 (94.0%)** · $0.54 · 0 exc | 48/50 (96.0%) · $0.50 · 0 exc | 48/50 (96.0%) · $0.44 · 0 exc |
| **Combined (163 unique tasks)** | **114/163 (69.9%)** · **$9.56** · **0 exc** | **118/163 (72.4%)** · **$6.95** · **0 exc** | **124/163 (76.1%)** · **$8.89** · **1 exc** |

*\*Capped at <=200 steps (excluding the 3 `opencode-v2` Terminal-Bench wins that finished at 367–586 steps): `opencode-v2` is **27/63 (42.9%)** on Stage 1 and **121/163 (74.2%)** combined.*

### Token & Turn Efficiency Breakdown

| Stage | Agent | Pass | Exc | Cost ($/pass) | Input Tokens (Cache %) | Uncached In | Output Tokens* | Avg / Max Turns |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Terminal-Bench (63)** | `capy` (v4) | 20/63 | 0 | $8.62 ($0.43) | 707.2M (**96.9%**) | 21.8M | 11.3M | 96.4 / 200 |
| **Terminal-Bench (63)** | `pi` (v2) | 22/63 | 0 | $6.16 ($0.28) | 494.9M (96.8%) | 15.8M | 9.3M | 73.6 / 204 |
| **Terminal-Bench (63)** | `opencode-v2` (v3) | 30/63 | 1 | $8.14 ($0.27) | 658.9M (95.9%) | 27.3M | 2.8M* | 97.1 / 586 |
| **SWE-bench Verified (50)** | `capy` (v4) | 47/50 | 0 | $0.41 ($0.01) | 23.9M (92.3%) | 1.8M | 0.4M | 18.4 / 45 |
| **SWE-bench Verified (50)** | `pi` (v3) | 48/50 | 0 | $0.29 ($0.01) | 15.7M (91.4%) | 1.3M | 0.3M | 16.5 / 38 |
| **SWE-bench Verified (50)** | `opencode-v2` (v3) | 46/50 | 0 | $0.31 ($0.01) | 20.6M (92.8%) | 1.5M | 0.1M* | 17.2 / 38 |
| **SWE-bench Multilingual (50)** | `capy` (v4) | 47/50 | 0 | $0.54 ($0.01) | 45.0M (**94.8%**) | 2.3M | 0.5M | 23.7 / 125 |
| **SWE-bench Multilingual (50)** | `pi` (v3) | 48/50 | 0 | $0.50 ($0.01) | 29.6M (93.0%) | 2.1M | 0.4M | 18.2 / 101 |
| **SWE-bench Multilingual (50)** | `opencode-v2` (v3) | 48/50 | 0 | $0.44 ($0.01) | 33.2M (94.4%) | 1.9M | 0.2M* | 18.8 / 91 |

*\*Harbor's `opencode-v2` trajectory parser records reasoning tokens under `extra.reasoning_tokens` rather than `n_output_tokens`, so `opencode-v2`'s displayed output token column understates its true completion tokens (total `cost_usd` is unaffected).*

---

## `capy` Iteration Progression & Harness Fixes

Running Terminal-Bench at scale exposed concrete harness and provider defects that were fixed and verified across four iterations on Stage 1:

| Iteration | Terminal-Bench Pass | Exceptions / Agent Errors | Compactions | Cost | Key Changes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`v1` (initial)** | 3/37 (8.1%, stopped early) | 2 Harbor crashes + 1 network abort + 14 bash daemon hangs | — | — | Baseline before Harbor/harness hardening (`max_turns=100`, `temperature=0.0`). |
| **`v2`** | 17/62 (27.4%) | 7 `EmptyReply` errors | 207 | — | Added exponential backoff for transient HTTP/stream errors, truncation recovery without 65k reasoning/prose bloat, detached bash daemon handling + `TimeoutWithOutput`, `--allow-outside-root`, Harbor `skills` & SSE/Streamable HTTP MCP wiring, `max_turns=200`. |
| **`v3`** | 21/63 (33.3%) | 0 agent errors (1 `VerifierTimeoutError`) | 201 | $9.74 | Removed forced `temperature=0.0` (cut 65k-token greedy loops by 94%), raised read/bash output caps to 32 KB (`READ_LIMIT=32_000`, 12 KB head + 20 KB tail), added two-phase Stage-1 compaction (Phase 1a reasoning/prose elision → Phase 1b tool elision), capped usable-input output reserve at 16,384, tracked provider `cost_usd` & `cached_tokens`. |
| **`v4` (final)** | **20/63 (31.7%)** | **0** | **64 (-68%)** | **$8.62 (-11.5%)** | Preserved provider-calibrated token anchor across Stage-1 elisions + added **85% compaction hysteresis** (`91cc7d1`); added **multimodal image support in `read_file`** (PNG/JPEG/GIF/WebP across OpenAI-compat, Anthropic, Gemini) with vision-patch token budgeting (`f455b88`); added Docker container + build-cache pruning to `benchmarks/run_all.sh` (`848f633`). |

---

## Stage-by-Stage Findings

### Stage 1: Terminal-Bench CPU-only (63 tasks)

- **Statistical parity with `pi`:** `capy` (`20/63`, 31.7%) finished within 2 tasks of `pi` (`22/63`, 34.9%), with **9 head-to-head wins over `pi`** (`cad-model`, `distributed-dedup`, `hof-topology-interpenetration`, `interleaved-vigenere`, `kv-live-surgery`, `photonic-waveguide-routing`, `roy-polymorph-cn`, `telecom-entity-resolution`, `wal-recovery-ordering`) and 11 losses.
- **5 unique wins over `opencode-v2`:** `cumulative-layout-shift`, `distributed-dedup`, `mvcc-lsm-compaction`, `roy-polymorph-cn`, and `wal-recovery-ordering`.
- **Multimodal `read_file` impact:** `capy` performed **327 PNG reads** across Stage 1 with `0` vision errors, flipping **`cad-model`** (`1.0`, 85 turns, 26 PNGs, `$0.084` — where `pi` scored `0`) and **`layout-config-recreation2`** (`1.0`, 193 turns, 26 PNGs, `$0.181`) from `max_turns` failures to passes.
- **Compaction hysteresis impact:** Eliminated the Stage-1 anchor-loss thrashing loop (`layout-config-recreation` dropped from **36 → 3** compactions; `retro-console-soc` **18 → 2**; suite-wide **201 → 64**, cutting input tokens from 811M → 707M and spend from $9.74 → $8.62).
- **Reliability:** `0` exceptions across all 63 tasks (`opencode-v2` had 1 `NonZeroAgentExitCodeError` from an unretried OpenRouter `ECONNRESET` on `shadow-relay`).

### Stage 2 & Stage 3: SWE-bench Verified & Multilingual (100 tasks total)

`capy` achieved **94/100 (94.0%)** with **0 exceptions** and **0 compactions**, matching `opencode-v2` (**94/100**) and within 2 tasks of `pi` (**96/100**), while beating `opencode-v2` on SWE-bench Verified (**47/50** vs **46/50**).

Across all 100 SWE-bench tasks, every single `capy` miss exited cleanly (`status=ok`, `0` harness errors), and **only 1 task out of 100 was a unique `capy` miss**:

| Suite | Failed Task | `capy` | `pi` | `opencode-v2` | Root Cause |
| --- | --- | :---: | :---: | :---: | --- |
| **Verified** | `psf__requests-1766` | 0 | 0 | 0 | Container SSL cert bundle failure (`SSLError: certificate verify failed`) affecting all 3 harnesses. |
| **Verified** | `django__django-10999` | 0 | 0 | 0 | Model regex logic missed 5 negative `parse_duration` edge cases (`-00:01:01`, `-01:01`, `-01:-01`). |
| **Verified** | `django__django-15732` | 0 | 1 | 1 | **Only unique miss:** model filtered `primary_key` constraints in `alter_unique_together`, missing columns with both `unique=True` and `unique_together`. |
| **Multilingual** | `astral-sh__ruff-15394` | 0 | 1 | 0 | Passed 8/9 PIE800 tests; missed 1 snapshot line (`PIE800_PIE800.py:30`). |
| **Multilingual** | `gin-gonic__gin-2755` | 0 | 0 | 1 | Model replaced fixed-cap slice expansion with `append` in `tree.go`, failing `TestTreeInvalidParamsType`. |
| **Multilingual** | `jekyll__jekyll-9141` | 0 | 1 | 0 | Passed 4/5 doctor conflict-dedup tests; missed 1 Minitest assertion (`Expected: 104`). |

---

## Future Optimization Opportunities

No remaining harness defects block release; the remaining gap relative to `pi` (cost) and `opencode-v2` (Stage 1 pass rate) points to two clear product improvements for a future iteration:

1. **Turn & token efficiency:** `capy` averaged `96.4` turns (`$8.62`) vs `pi`'s `73.6` turns (`$6.16`) on Terminal-Bench, and `23.7` vs `18.2` turns on SWE-bench Multilingual. Tightening system/tool prompt conciseness and reducing exploratory overhead is the primary lever to reduce API cost by ~25%.
2. **Async background-shell job tool:** `opencode-v2`'s non-blocking shell execution and polling workflow helps on long multi-service/systems tasks (`mp-checkpoint-consolidation`, `payments-pipeline-fix`, `protein-autointerp-disulfide`, `uefi-bootkit`, `vpp-loss-divergence`), where synchronous 30s/120s `bash` calls require manual backgrounding.
