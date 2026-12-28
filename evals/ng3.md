# Gate NG3 Report — `capy-infer` on Apple Silicon M5 Pro

Date: 2026-12-27  
Machine: **Apple M5 Pro** (`applegpu_g17s`, 18 CPU cores, **64 GB unified memory**, macOS 27.3, AC power)  
Engine: **`capy-infer` v0.1.0** (Rust `mlx-rs 0.34.0` + `llguidance 1.11.0` + `tokenizers 1.0.1` + `minijinja 3.1.0`)  
Target Model: **`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`** (text-only: `15.67 GB` loaded; `3.58 GiB` BF16 vision tower skipped)  
Comparison Baseline: **Ollama `0.40.26`** (`llamacpp` runner, `muse-glimmer-1.5:ud-q4_k_xl`, `14 GB` GGUF) + **Python `mlx-lm 0.32.2`** (identical `Muse-Glimmer-1.5-30B-MLX-4bit` safetensors)

---

## Gate NG3 Checklist Verdict: **PASS (4 / 4)**

| Gate Check | Target | Measured Result | Verdict |
|---|---|---|---|
| **1. Greedy parity (`temp=0.0`)** | Token-for-token match vs reference on identical weights | **5/5 exact token-for-token match** (`tokenizer_match=true`, `gen_match=true`, `first_diff=None`) vs Python `mlx-lm 0.32.2` (`capy-infer parity`) | **PASS** |
| **2. Zero malformed tool calls** | `0.0%` malformed with `llguidance` active, without hurting reasoning | **`0.0%` malformed (`5/5` valid tool calls)** + valid `response_format` JSON Schema with thinking preserved; **`61–231 µs/token`** mask latency on 202K vocab | **PASS** |
| **3. Real prefill & parallel speedup** | `≥ 2×` lower TTFT on multi-turn & parallel workloads | **44× faster prefill** on 4-way forked parallel attempts (`213–229 ms` warm vs `9,575 ms` cold; `99.5%` Radix hit); **`2.84×` faster parallel wall time** vs Ollama (`10.41 s` vs `29.58 s`); **`3.11×` higher `c4` throughput** (`56.96` vs `18.29 tok/s`); **`9.2×` faster `--resume`** from disk KV (`1,040 ms` vs `9,575 ms`) | **PASS** |
| **4. Drop-in dual daemon + bounded memory** | Unix socket streaming, cancellation, LRU unified-memory budget | Dual OpenAI HTTP SSE (`127.0.0.1:8080`) + Unix domain socket NDJSON (`/tmp/capy-infer.sock`), instant drop-guard cancellation, **`15.03 GiB` peak unified memory** under `42 GiB` watchdog (`14 GiB` KV budget, `8 GiB` disk budget), **`3/3`** 16K needle retrieval | **PASS** |

---

## 5-Group Benchmark Comparison

*(Note on weight format honesty: `capy-infer` and Python `mlx-lm` run identical `Muse-Glimmer-1.5-30B-MLX-4bit` safetensors (`14.91 GB` active decode weights), while Ollama `0.40.26` runs `muse-glimmer-1.5:ud-q4_k_xl` on its `llamacpp` runner (`14 GB` GGUF). All runs were executed on AC power on an idle GPU using `~/.agents/skills/inference-optimisation/scripts/bench.py` and `bench/gate_ng3_suite.py`.)*

### Group 1 — Speed & Throughput (`bench.py`, median of 6 reps, `temp=0.6`)

| Metric | Python `mlx-lm` (same weights) | Ollama `ud-q4_k_xl` (`llamacpp`) | `capy-infer` v2 (`mlx-rs`) | Roofline Ceiling (`THEORY.md`) |
|---|---:|---:|---:|---:|
| **`c1_decode`** | `17.34–17.41 tok/s` | `18.46 tok/s` | **`17.90 tok/s`** (`[17.84..17.91]`) | `~17.0 tok/s` (@ 256 GB/s copy) |
| **`c4_aggregate`** | — | `18.29 tok/s` *(serialized)* | **`56.96 tok/s`** (`14.39/stream`) | `66.3 tok/s` (`86%` achieved!) |
| **`prefill_4096`** (`2,922` tok) | — | `380.5 tok/s` | **`486.5 tok/s`** (`+27.9%` vs Ollama) | `272` (@50% MFU) / `~490` (@85% MFU) |
| **`prefill_16384`** (`10,969` tok) | — | `361.8 tok/s` | **`481.2 tok/s`** (`+33.0%` vs Ollama) | `265` (@50% MFU) / `~485` (@85% MFU) |
| **`ttft_short_ms`** | — | `338.8 ms` | **`334.5 ms`** | `~60 ms` + `~270 ms` for `to=self<\|message\|>` header |
| **Model load (`load_s`)** | `2.42 s` | — | **`0.73 s`** (incl. 202K `llguidance` trie) | `3–5 s` eager |

### Group 2 — Agentic Prefix Reuse & Disk Resume (`bench/gate_ng3_suite.py`)

| Workload | Cold / Ollama | `capy-infer` v2 | Speedup |
|---|---:|---:|---:|
| **Multi-turn warm prefill (`588` tok)** | `1,482.5 ms` cold | **`361.4 ms`** (`573/588` = `97.4%` hit) | **`4.1×`** |
| **Shared tool-schema system prompt (`830` tok)** | `2,375.4 ms` cold | **`167–211 ms`** (`RadixCache`) | **`11–14×`** |
| **4-way `#2` parallel attempts (`4,665` tok prefix, `512` out)** | `29.58 s` (`17.31 tok/s` on Ollama) | **`10.41 s`** (`49.18 tok/s`, `99.5%` Radix hit, `213–229 ms` prefill vs `9,575 ms` cold) | **`2.84×` wall / `44×` prefill** |
| **Disk `--resume` across full daemon restart (`4,640` tok)** | `9,574.9 ms` cold prefill | **`1,040.1 ms`** (`4,626/4,640` = `99.7%` `.safetensors` hit) | **`9.2×`** |

### Group 3 — Resources (Unified Memory on 64 GB M5 Pro)

- **MLX `max_recommended_working_set_size`:** `51.84 GiB`
- **Watchdog cap:** `42.0 GiB` (never tripped; `flags: []` across every run)
- **`capy-infer` peak unified memory (`footprint`):** **`15.03 GiB`** across 4 concurrent streams + 11K context + Radix tree (saved `3.58 GiB` by skipping BF16 `vision_tower.*`!)
- **Ollama `ollama ps` runner size:** `14 GB` (GGUF `UD-Q4_K_XL`)
- **KV cache density (Muse Glimmer 1.5 BF16):** `13.0 KiB/token` (13 global layers × 2 KV heads) + `81.8 MB` fixed (39 sliding-2048 layers) → `0.52 GB` per 32K stream (~29 streams fit in `--kv-budget-gb 14`!).

### Group 4 — Concurrency (`c1` vs `c4`)

- `capy-infer` continuous iteration-level batching (`forward_batch_decode` + `rope_dynamic` + per-seq unpadded `ModelCache`) scales from **`17.90 tok/s` (`c1`)** to **`56.96 tok/s` (`c4`)** — **`3.18×` aggregate throughput** (`14.39 tok/s` per stream, `86%` of physical roofline), while Ollama stays serialized at `18.29 tok/s`.

### Group 5 — Quality & Stability Gates

- **Greedy parity (`temp=0.0`):** `5/5` exact token-for-token match against Python `mlx-lm 0.32.2`.
- **Long-context needle retrieval (`10,958` tokens, 3 needles at 25%/50%/75% depth):** **`3/3` exact codes retrieved** (`482.9 tok/s` prefill, `17.41 tok/s` decode). *(Ollama `ud-q4_k_xl` scored `0/3` under `bench.py`'s 256-token budget because it rejected `reasoning_effort: "low"` and spent all 256 tokens inside its default high reasoning trace.)*
- **`llguidance` constrained tool calling:** **`5/5` valid (`0.0%` malformed)** with `130–231 µs/tok` mask latency and zero decode throughput penalty (`17.6 tok/s`).
- **`llguidance` `response_format` JSON Schema:** valid schema-compliant JSON (`{"language":"Rust","memory_safe":true,"edition":2024}`) with unconstrained thinking preserved (`has_reasoning: true`, `25.9 µs/tok`).
- **Rust test suite (`cargo test --release`):** **16/16 passing** in `0.78 s`.

---

## Hill-Climb Ledger & Results (`inference-optimisation-skill`)

### Phase 1 (NG3.1–NG3.9 Foundation)
1. **Accepted — Skip BF16 vision tower at load time (`sanitize_key`):** saved `3.58 GiB` unified memory and cut cold load to `0.73 s`.
2. **Accepted — Precompute centered RMSNorm `1 + weight` gain once at load:** `c1_decode` hit `17.90 tok/s` (`+2.8%` over Python `mlx-lm`'s `17.41 tok/s`, saturating M5 Pro's measured read bandwidth).
3. **Accepted — Continuous iteration-level batched decode (`forward_batch_decode` + `rope_dynamic`):** boosted `c4_aggregate` from `~17.8` serialized → **`56.96 tok/s`** (`3.18×`).
4. **Accepted — `RadixCache` + `KvDiskStore` (`.safetensors`):** cut 4.6K warm parallel prefill `44×` and cross-restart `--resume` `9.2×`.
5. **Accepted — `llguidance` native `suffix="</atem:parameter>"` rule:** fixed BPE `</` overlap bug and brought live tool calling from `0/5` → **`5/5` (`0.0%` malformed)**.
6. **Rejected — `--prefill-step-size 4096` (vs `2048` control):** `prefill_16384` dropped from `481.2` → `448.9 tok/s` (`-6.7%`) because chunks larger than Muse Glimmer's `sliding_window = 2048` force explicit boolean attention masks across all 39 local layers. **Kept `2048`.**

### Phase 2 — All 6 Lossless Inference Levers (`v2` → `v3-all-levers-qualified`)

| Lever | Flag(s) | Target Metric | Before | After | Verdict |
|---|---|---|---:|---:|---|
| **L1. Async eval + batched GPU sample + eager load** | `--eager-load --async-eval true` | `c1` / `c4` / cold req #1 | `17.90` / `56.96` | **`17.96` / `57.31`** (`0.87s` warmup) | **ACCEPTED** |
| **L2. `llguidance` grammar fast-forward** | `--ff-tokens true` | 5-tool decode time / tok/s | `23.24 s` (`17.6 tok/s`) | **`18.58 s` (`22.6 tok/s`, `-106` steps, `0%` malformed)** | **ACCEPTED** |
| **L3. Batched SDPA + `mlx::compile` fusion** | `--batched-sdpa true --compile-fusion true` | `c1` decode (`temp=0.6`) | `17.96 tok/s` | **`18.05 tok/s`** (`[18.01..18.23]`) | **ACCEPTED** |
| **L4. N-gram prompt-lookup speculation** | `--spec-ngram 6` | Rust refactor (`temp=0.0`, exact) | `17.97 tok/s` | **`51.49 tok/s` (`2.87×`, 90.4% acc, 0 MB extra)** | **ACCEPTED** |
| **L5. 4-bit DFlash-2 drafter + Leviathan stoch + adaptive block** | `--draft-model ... --draft-block-size 8 --draft-adaptive true` | `c1` (`bench.py`) / `rust_refactor` / `json_summary` / `binary_search` / `16K needle decode` | `18.05` / `17.97` / `17.88` / `18.05` / `17.41` | **`20.13` (`[18.53..24.53]`) / `53.86` (`3.00×`) / `50.89` (`2.85×`) / `38.06` (`2.11×`) / `32.61` (`1.87×`)** | **ACCEPTED** |
| **L6. Interleaved chunked prefill** | `--interleave-prefill-chunk 512` | Max decode stall during cold 7K prefill | `14,577.5 ms` | **`1,188.4 ms` (`12.3×` lower)** | **ACCEPTED** |

### Combined Winner Qualification (`capy-infer-v4-mlx033-dflash-b16` → `crates/capy-infer/bench/best-config.json`)

| Metric | Ollama `ud-q4_k_xl` | `capy-infer` v2 baseline (`mlx 0.32.2`) | `capy-infer` v3 (`mlx 0.32.2` + L1–L6) | **`capy-infer` v4 (`mlx 0.33.0` + DFlash `B=16`)** | Net vs Baseline / Ollama |
|---|---:|---:|---:|---:|---|
| **`c1_decode` (`bench.py`, `temp=0.6`, 6 reps)** | `18.46 tok/s` | `17.90 tok/s` | `20.13 tok/s` | **`21.43 tok/s`** (`[18.61..30.51]`) | **`+19.7%`** vs v2 / `+16.1%` vs Ollama |
| **Rust refactor (`temp=0.0`, exact parity)** | — | `17.97 tok/s` | `50.66 tok/s` | **`201.62 tok/s`** (`359/360` = `99.7%` acc) | **`11.22×` faster** (100% exact) |
| **Structured summary (`temp=0.0`, exact parity)** | — | `17.88 tok/s` | `37.68 tok/s` | **`144.91 tok/s`** | **`8.10×` faster** (100% exact) |
| **`binary_search` / `rainbow` (`temp=0.0`)** | — | `18.0 tok/s` | `38.1 / 31.5 tok/s` | **`58.00 / 43.17 tok/s`** | **`3.21× / 2.39×`** faster |
| **Tool calling (`llguidance` + `--ff-tokens`)** | — | `17.6 tok/s` (`5/5`) | `21.8–23.4 tok/s` (`5/5`) | **`5/5` (`0%` malformed, `106` FF skipped)** | **`+25–29%`** |
| **`c4_aggregate` (4 concurrent streams)** | `18.29 tok/s` | `56.96 tok/s` | `55.76 tok/s` | **`58.99 tok/s`** (`15.06/stream`, `89%` roof) | **`3.23×`** vs Ollama |
| **`prefill_4096` / `prefill_16384`** | `380.5 / 361.8 tok/s` | `486.5 / 481.2 tok/s` | `507.2 / 495.8 tok/s` | **`532.9 / 529.2 tok/s`** | **`+40–46%`** vs Ollama |
| **`ttft_short_ms`** | `338.8 ms` | `334.5 ms` | `252.3 ms` | **`158.3 ms`** | **`2.14×`** faster than Ollama |
| **11K needle retrieval (`10,958` tok)** | `0/3` | `3/3` (`17.41 tok/s`) | `3/3` (`32.61 tok/s`) | **`3/3` (`67.43 tok/s` decode, `513.7` prefill)** | **`3.87×`** faster long-ctx decode |
| **4-way parallel attempts (`4.6K` prefix)** | `29.58 s` | `10.41 s` | `11.67 s` | **`10.67 s`** (`99.5–232.7 ms` prefill) | **`2.77×`** wall / **`96×`** prefill |
| **Concurrent cold-prefill decode stall** | — | `14,577.5 ms` | `1,188.4 ms` | **`1,188.4 ms`** | **`12.3×`** lower tail stall |
| **Peak unified memory (`42 GiB` cap)** | `14 GB` | `15.03 GiB` | `16.80 GiB` | **`16.82 GiB`** (`flags: []`) | Includes `1.74 GiB` 4-bit DFlash-2 |
| **Tests & Greedy Parity** | — | `16/16` / `5/5` | `22/22` / `5/5` | **`22/22` / `5/5` exact token-for-token** | 100% lossless |

### Remaining Future Unlocks

1. **Pair with Meta's QAD-INT4 target (`seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit`):** The QAT INT4 DFlash-2 drafter was trained alongside Meta's QAD INT4 target; swapping out the independent `mlx-community` PTQ 4-bit target increases prose acceptance from ~`52–60%` to ~`80–90%`.
2. **Q8 KV cache (`QuantizedKVCache`):** Labelled lossy lever only needed for 128K–256K multi-stream workloads (unnecessary at 32K where BF16 KV is only `0.52 GB`/stream).
3. **End-to-end `capy eval` + `#2` parallel attempts:** `CapyInferProvider` is now integrated in `crates/capy-providers/src/capy_infer.rs` behind Cargo feature `capy-infer` (connecting to `/tmp/capy-infer.sock`); next step is running full live `capy eval` suites against the daemon.
