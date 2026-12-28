# `capy-infer` — Architectural Decisions & Build Plan

Date: 2026-12-27  
Owner: @Willy  
Target System: **Apple M5 Pro** (18 CPU cores: 6 Super + 12 Performance, **64 GB unified memory**, macOS 27.3, `iogpu.wired_limit_mb = 0` → ~48 GiB default wired GPU ceiling)

This crate develops `capy-infer` (Next-Gen #3) with its own `Cargo.lock` excluded from the root `agent-capy` workspace so Linux/Windows builds never depend on Apple Metal/Xcode, while `agent-capy` connects to it over Unix domain sockets via `CapyInferProvider` behind Cargo feature `capy-infer`.

## Locked Decisions

| # | Decision | Choice | Rationale |
|---|---|---|---|
| 1 | **NG3.0 Go/No-Go** | **GO** (Criterion 3: ML systems learning + M5 Pro inference optimization) | Logged in `agent-capy/plan/next-gen/3a. Go no-go data.md`. |
| 2 | **Workspace isolation** | Excluded crate (`crates/capy-infer`) with its own `Cargo.lock` | Keeps Apple MLX / Xcode Metal toolchain isolated from the cross-platform root `agent-capy` workspace. |
| 3 | **Inference backend** | **`mlx-rs`** (`oxiglade/mlx-rs`, wrapping Apple `mlx-c`) | Native Metal + M5 GPU Neural Accelerators, full Rust control over forward pass, KV arrays, and Radix tree. Requires full Xcode + MetalToolchain (`xcodebuild -downloadComponent MetalToolchain`). |
| 4 | **Target model** | **`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`** (text decoder only; skip ~1.8B BF16 vision tower) | Pure dense 52-layer transformer (~28B text params), 32 Q heads / **2 KV heads**, `[Local-2048 × 3, Global]` attention pattern (~20× less long-context KV per token than Qwen3-32B), built for local agentic coding, plus official `DFlash-2` (~2.8B) speculative drafter for future hill-climbing. Synthetic tiny config used for fast `cargo test` unit tests. |
| 5 | **Reference oracles** | **Two-tier:** Python `mlx-vlm` / `mlx-lm` on identical `Muse-Glimmer-1.5-30B-MLX-4bit` safetensors + Ollama (`muse-glimmer-1.5:ud-q4_k_xl`) | `mlx-vlm`/`mlx-lm` gives exact weight/engine greedy token parity (NG3.1) and apples-to-apples MLX speed baselines; Ollama `ud-q4_k_xl` is the real-world daily-driver comparison (explicitly tagged GGUF vs MLX 4-bit). |
| 6 | **Serving protocol** | **Dual:** OpenAI-compatible HTTP on TCP (`127.0.0.1:<port>`) + Unix domain socket NDJSON (`capy-infer.sock`) | TCP OpenAI SSE (`/v1/chat/completions`, `/v1/models`, `/health`) works natively with `inference-optimisation-skill`'s `bench.py` and `agent-capy`'s `openai_compat` provider; UDS NDJSON mirrors `capy-core::provider::Provider` (`text_delta`, `reasoning_delta`, `tool_call_delta`, `done`, `session_id`, `prefix_hint`, `cache_hit_tokens`, cancel-on-close). |
| 7 | **Memory & KV budget** | **Balanced (64 GB unified):** `42 GiB` watchdog cap, `--kv-budget-gb 14`, `64`-token Radix blocks | Leaves ~22 GB headroom for macOS/IDE and stays safely under the ~48 GiB wired GPU cap. FP16 KV first for exact greedy parity; Q8/Q4 KV quantization tested later as controlled hill-climb levers. |
| 8 | **Sliding-window + RadixAttention** | Unified 64-token Radix block tree across all 52 layers | All 52 layers append into 64-token blocks; the 39 local layers attend over only the trailing `≤ 32` blocks (2,048 tokens) and can drop stale local-layer KV tensors beyond the 2,048-token window while retaining only the 13 global layers for deep prefix reuse. |
| 9 | **Constrained decoding** | **`llguidance`** two-stage tagged grammar | Unconstrained `<think>`/reasoning and free text; strict JSON-Schema mask compiled from `tools: &[ToolSpec]` inside Muse Glimmer 1.5's tool-call delimiters (+ OpenAI `response_format` JSON Schema on HTTP). |
| 10 | **Disk KV persistence** | Native `.safetensors` under `$XDG_CACHE_HOME/capy-infer/kv/` | Tagged with `model_hash` + `token_ids_hash` + `kv_dtype` + `block_size`, bounded by `--kv-disk-budget-gb` with LRU pruning. |
| 11 | **Optimization discipline** | `sybil-solutions/inference-optimisation-skill` (`~/.agents/skills/inference-optimisation`) | Measured hardware ceilings first (`bench/THEORY.md`), one change per experiment, interleaved `control → candidate → control` via `bench.py`, persisted in `bench/ledger.jsonl` and `bench/PLAN.md`, qualified by long-context needle retrieval + concurrent KV soak + greedy equivalence. |

## Build Order

1. **Bootstrap (`NG3.0` + Ceilings):** Repo setup, M5 Pro measured memory bandwidth & GEMM FLOPs (`bench/THEORY.md`), Python MLX & Ollama baselines in `bench/ledger.jsonl`.
2. **NG3.1 — `Muse-Glimmer-1.5` text decoder in `mlx-rs` + greedy parity:** Affine 4-bit linear, Gated Attention (32:2 GQA, `[Local-2048 × 3, Global]`), RoPE, SwiGLU, `tokenizers`; token-for-token greedy parity (`temp = 0.0`) against Python MLX on 5 prompts.
3. **NG3.2 — Dual HTTP + UDS daemon:** `capy-infer serve --model ... --http 127.0.0.1:8080 --socket ...`, streaming SSE + NDJSON, mid-stream cancellation, first `bench.py` comparison.
4. **NG3.3 — Chat template (`minijinja`) + incremental reasoning / tool-call parser:** Snapshot-tested with `insta`, multi-turn greedy parity.
5. **NG3.4 — Two-stage `llguidance` constrained decoding:** < 1 ms/token mask overhead, 0.0% malformed tool calls, preserved pass rate.
6. **NG3.5 — Single-session prefix KV cache:** Common-prefix detection, suffix-only prefill, exact greedy parity.
7. **NG3.6 — RadixAttention prefix tree + unified-memory LRU:** 64-token blocks, sliding-window pruning for local layers, strict `--kv-budget-gb 14` byte accounting.
8. **NG3.7 — Disk KV persistence (`.safetensors`):** Fast `--resume` with hash verification + `--kv-disk-budget-gb` LRU.
9. **NG3.8 — Batched decoding:** Shared Radix prefix + batched decode steps for concurrent / parallel attempts.
10. **NG3.9 — `inference-optimisation-skill` hill-climb & 5-group report:** Controlled A/B levers (KV quant, prefill chunking, compile/graph caching, optional `DFlash-2` speculative decoding) under the 42 GiB cap, needle + soak gates, `bench/report.md`.
11. **`agent-capy` integration:** `CapyInferProvider` integrated behind feature `capy-infer` in `crates/capy-providers/src/capy_infer.rs` with `/setup`, `/model`, and `capy doctor` support.
