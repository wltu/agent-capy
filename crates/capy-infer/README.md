# `capy-infer`

A standalone Rust + Apple MLX (`mlx-rs`) local inference daemon built for **Apple Silicon M5 Pro** (64 GB unified memory, Metal + GPU Neural Accelerators), integrated with `agent-capy` via `CapyInferProvider` (feature `capy-infer`) and optimized using `sybil-solutions/inference-optimisation-skill`.

## Key Features

- **Native Rust `Muse-Glimmer-1.5` text decoder (`mlx-rs 0.34.0`)**: 52-layer dense transformer with centered RMSNorms (precomputed `1 + w` gain), scaleless embedding & QK norm (`qk_scale_factor = 3.87`), sigmoid attention gating, `[Sliding-2048 × 3, Global NoPE]` attention, `output_multiplier`, `tanh` logit softcap, and automatic skipping of the `3.58 GiB` BF16 vision tower (`5/5` exact token-for-token greedy parity with Python `mlx-lm`).
- **Two-stage `llguidance` constrained decoding + fast-forward (`--ff-tokens`)**: Unconstrained private reasoning (`to=self`) and prose with zero overhead; strict `llguidance 1.11.0` grammar inside `<atem:function_calls>...</atem:function_calls>` (`0.0%` malformed tool calls, `+25%` tool decode speedup via 106 skipped boilerplate decode steps) and OpenAI `response_format` JSON Schema (`~34 µs/tok`).
- **Lossless speculative decoding (`src/speculative.rs`, `src/dflash.rs`)**:
  - **Native 4-bit DFlash-2 block-diffusion drafter (`--draft-model`, `--draft-block-size 16`)**: 5-layer companion drafter (`1.74 GiB`) with dynamic causal convolutions, bilinear `CandidateSelector`, exact sliding-window KV rollback, and exact Leviathan Theorem 1 stochastic verification (`21.43 tok/s` median across all 6 `bench.py` prompts, `67.43 tok/s` at 11K context, up to `11.2×` on code refactors / `8.1×` on structured summaries with 100% exact parity).
  - **Prompt-lookup N-gram speculation (`--spec-ngram 6`)**: Zero extra weights, zero extra memory (`2.87×` on code refactors, `51.49 tok/s`, 100% lossless).
- **Interleaved chunked prefill (`--interleave-prefill-chunk 512`)**: Interleaves incoming long-prompt prefill chunks with active decode steps, cutting worst-case concurrent decode stall `12.3×` (`14.6 s → 1.19 s`) with zero solo-prefill overhead (`532.9 tok/s` at 4K, `529.2 tok/s` at 16K on MLX v0.33.0).
- **RadixAttention prefix tree (`src/radix.rs`)**: Shares KV caches across turns, sessions, and forked parallel attempts with `1×` shared root memory and strict unified-memory LRU leaf eviction (`--kv-budget-gb`).
- **Disk KV-cache persistence (`src/kv_store.rs`)**: Atomic `.safetensors` save/restore with SHA-256 `model_hash` + `token_ids_hash` verification and `--kv-disk-budget-gb` LRU pruning for instant `--resume`.
- **Continuous iteration-level batching (`src/model.rs`, `src/server.rs`)**: Batched Metal decode (`forward_batch_decode` + `rope_dynamic`) reading model weights once across up to `--max-batch-size` concurrent streams (`58.99 tok/s` `c4_aggregate` vs `18.29 tok/s` serialized on Ollama — `3.23×` speedup, `89%` of hardware roofline).
- **Dual protocol**:
  - **OpenAI-compatible HTTP SSE** (`--http 127.0.0.1:8080`): `/health`, `/v1/models`, `/v1/chat/completions` (streaming & non-streaming, `usage.prompt_tokens_details.cached_tokens`).
  - **Unix domain socket NDJSON** (`--socket /tmp/capy-infer.sock`): mirrors `agent-capy`'s `Provider` trait (`text_delta`, `reasoning_delta`, `tool_call`, `done`, cooperative cancel on disconnect).

## Quick Start

Requires full Xcode + Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`).

```bash
# Run all 22 release unit tests (synthetic tiny MuseGlimmer, DFlash-2, Leviathan spec, Radix, disk KV, llguidance)
cargo test --release

# Build optimized binary
cargo build --release

# Verify 5/5 token-for-token greedy parity against Python mlx-lm
./target/release/capy-infer parity \
  --model bench/models/Muse-Glimmer-1.5-30B-MLX-4bit \
  --reference bench/parity_ref.json

# Start the dual HTTP + Unix-socket daemon (qualified v4 best config on MLX v0.33.0)
./target/release/capy-infer serve \
  --model bench/models/Muse-Glimmer-1.5-30B-MLX-4bit \
  --draft-model bench/models/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit \
  --draft-block-size 16 \
  --draft-adaptive false \
  --spec-ngram 0 \
  --http 127.0.0.1:8080 \
  --socket /tmp/capy-infer.sock \
  --kv-budget-gb 14 \
  --kv-disk-dir /tmp/capy-infer-kv \
  --kv-disk-budget-gb 8 \
  --mem-cap-gb 42 \
  --prefill-step-size 2048 \
  --interleave-prefill-chunk 512 \
  --max-batch-size 8 \
  --eager-load \
  --async-eval true \
  --ff-tokens true \
  --batched-sdpa true \
  --compile-fusion true
```

## Benchmarks & Documentation

- [DECISIONS.md](DECISIONS.md) — locked architecture & design decisions
- [bench/THEORY.md](bench/THEORY.md) — measured M5 Pro hardware bandwidth/TFLOPS & roofline ceilings
- [evals/ng3.md](../../evals/ng3.md) — full 5-group Gate NG3 benchmark report vs Ollama & Python `mlx-lm`
- [bench/PLAN.md](bench/PLAN.md) — `inference-optimisation-skill` experiment log & verdicts
- [bench/ledger.jsonl](bench/ledger.jsonl) — raw `bench.py` run ledger
