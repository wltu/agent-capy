# Theoretical Ceilings — Apple M5 Pro + `Muse-Glimmer-1.5-30B-MLX-4bit`

Measured on **2026-12-27** on **AC Power** using `bench/probe_hw.py` (`mlx 0.33.0`, `mlx-metal 0.33.0`, macOS 27.3).

## 1. Measured Hardware Baseline (Do Not Trust Spec Sheets)

- **Chip:** Apple M5 Pro (`applegpu_g17s`), 18 CPU cores (6 Super + 12 Performance)
- **Unified Memory:** `64.0 GiB` total (`68,719,476,736` B)
- **Metal `max_recommended_working_set_size`:** **`51.84 GiB`** (`55,662,788,608` B) → our `42 GiB` watchdog cap keeps ~`9.8 GiB` safety margin below Metal's own recommended ceiling and ~`22 GiB` below physical RAM.
- **Measured Metal Memory Bandwidth** (large float32 copy, 2× buffer bytes, median of 20 runs):
  - `256 MiB`: `242.20 GB/s` (`2.217 ms`)
  - `512 MiB`: `245.18 GB/s` (`4.379 ms`)
  - **`1024 MiB`: `256.25 GB/s`** (`8.381 ms`, p10 `8.175 ms`, p90 `8.473 ms`)
- **Measured Metal Compute** (square GEMM, median of 6–10 runs, M5 GPU Neural Accelerators):
  - FP16 `4096³`: `28.86 TFLOPS` (`4.76 ms`)
  - **FP16 `8192³`: `29.42 TFLOPS`** (`37.37 ms`) — zero thermal throttling drop at `8192³`
  - **BF16 `4096³`: `30.30 TFLOPS`** (`4.54 ms`)
  - BF16 `8192³`: `28.91 TFLOPS` (`38.03 ms`)

## 2. Checkpoint Component Sizes (`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`)

Extracted directly from the 4 safetensors headers (`bench/model_meta/tensor_summary.json`):

| Component | Quant / Dtype | Exact Bytes | GB (10⁹) | GiB (2³⁰) | Loaded in `capy-infer`? |
|---|---|---:|---:|---:|---|
| `vision_tower.*` (50 layers) | BF16 | `3,843,691,520` | `3.8437` | `3.5797` | **No (skipped for text-only)** |
| `language_model.model.embed_tokens` | 4-bit affine (`g=64`) | `756,467,712` | `0.7565` | `0.7045` | Yes (1-row lookup per token) |
| `language_model.model.layers.*` + norms (52 layers) | 4-bit affine (`g=64`) + BF16 norms | `14,157,378,560` | `14.1574` | `13.1851` | Yes (read every decode step) |
| `language_model.lm_head` (202,048 vocab) | 4-bit affine (`g=64`) | `756,467,712` | `0.7565` | `0.7045` | Yes (read every decode step) |
| **Total loaded text weights** | | **`15,670,313,984`** | **`15.6703`** | **`14.5941`** | Saves **3.58 GiB** vs VLM |
| **Active weight bytes read per decode step** | | **`14,913,846,272`** | **`14.9138`** | **`13.8896`** | `text_dense + lm_head` |

### Key Architectural Facts (`bench/model_meta/config.json`)
- **52 layers**, `hidden_size = 6656`, `intermediate_size = 19968` (SwiGLU), `vocab_size = 202048`.
- **Attention:** `32` Q heads, **`2` KV heads** (`head_dim = 128`, 16:1 GQA), **Gated Attention** (`self_attn.gate_proj`: `[4096, 6656]`), 4 RMSNorms per layer (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`), `qk_scale_factor = 3.87`, `output_multiplier = 0.19611613513818404`, `final_logit_softcapping = 20.0`.
- **Layer pattern (`[Sliding, Sliding, Sliding, Full] × 13`):**
  - **39 `sliding_attention` layers:** `sliding_window = 2048`, `rope_theta = 500000.0`.
  - **13 `full_attention` layers:** full context (`max_position_embeddings = 1,048,576`), **`layer_rope_theta = 0` (NoPE — no RoPE on global layers!)**.
- **Active linear parameters per token:** `52 × 483.92M + 1.345B (lm_head)` = **`26.51B`**.

## 3. KV-Cache Arithmetic (BF16 Baseline)

- **Global layers (13 layers, grows with context `L`):**
  - `13 × 2 (K,V) × 2 kv_heads × 128 head_dim × 2 B` = **`13,312` B/token (`13.0 KiB/token`)**
- **Sliding layers (39 layers, capped at `min(L, 2048)` tokens):**
  - `39 × 2 × 2 × 128 × 2 B` = `39,936` B/token → **fixed cap of `81.8 MB` (`78.0 MiB`) per stream** once `L ≥ 2048`!

| Context `L` | Global KV (13 layers) | Sliding KV (39 layers) | Total BF16 KV / stream | Streams fitting in `14 GiB` KV budget |
|---:|---:|---:|---:|---:|
| `4K` | `54.5 MB` | `81.8 MB` | `0.136 GB` | `~110` |
| `32K` | `436.2 MB` | `81.8 MB` | `0.518 GB` | `~29` |
| `128K` | `1.745 GB` | `81.8 MB` | `1.827 GB` | `~8` |
| `256K` | `3.490 GB` | `81.8 MB` | `3.572 GB` | `~4` |

*(Q8 KV cache halves the global KV term to `6.5 KiB/token` — testable later as a labelled lossy lever.)*

## 4. Theoretical Performance Ceilings (`256.25 GB/s`, `29.42 TFLOPS`, `MFU = 0.50`)

### Decode Ceilings (Memory-Bandwidth Bound, No Speculation)
*(Formula: `aggregate_tok_s = bandwidth / ((weights_gb + n * kv_gb_per_stream(L)) / n)`. Note: upstream `ceiling.py` has a bug multiplying by `n` twice for `n > 1`; the table below uses the exact physical formula.)*

| Concurrency `N` | `4K` ctx | `32K` ctx | `128K` ctx | `256K` ctx | Notes |
|---:|---:|---:|---:|---:|---|
| **`c1`** (single user) | **`17.0 tok/s`** | **`16.6 tok/s`** | **`15.3 tok/s`** | **`13.9 tok/s`** | Hard physics ceiling without speculation! |
| **`c2`** (aggregate / per-stream) | `33.7` (`16.9`) | `32.1` (`16.1`) | `27.6` (`13.8`) | `23.2` (`11.6`) | Weights read once across both streams |
| **`c4`** (aggregate / per-stream) | **`66.3`** (`16.6`) | **`60.4`** (`15.1`) | **`46.1`** (`11.5`) | **`35.1`** (`8.8`) | Key target for `#2` parallel attempts batching! |

**Strategic takeaway from ceilings:**
1. Without speculative decoding, single-user `c1_decode` is physically capped at **`17.0 tok/s`** at 4K context. The only levers that can break past `17 tok/s` for `c1` are **speculative decoding (`DFlash-2`)** or lower weight bitwidth.
2. **Batching (`c4`)** multiplies aggregate throughput by up to **3.9×** (`66.3 tok/s` ceiling at 4K, `60.4 tok/s` at 32K) because dense weights are read once per batched step.
3. **RadixAttention prefix sharing** directly attacks **prefill** and **TTFT**: avoiding a 32K cold prefill (~126 s at practical ceiling!) drops turn latency from tens of seconds to **< 100 ms**!

### Prefill Ceilings (Compute Bound, `MFU = 0.50` → `14.71 TFLOPS` Practical)

`flops_per_token ≈ 2 × 26.51e9 + 4 × 13 × 32 × 128 × (L / 2) + 4 × 39 × 32 × 128 × min(L/2, 1024)`

| Prompt Length `L` | Linear + Attn GFLOPs/tok | Practical Prefill Ceiling | Cold Prefill Floor (wall time) |
|---:|---:|---:|---:|
| `4K` | `54.1` | **`272 tok/s`** | `15.1 s` |
| `32K` | `57.2` | **`257 tok/s`** | `127.4 s` |
| `128K` | `67.4` | **`218 tok/s`** | `600.7 s` |
| `256K` | `81.1` | **`181 tok/s`** | `1,445.5 s` |

*(Look at the 32K cold prefill floor: **~127 seconds** vs **< 0.5 s** with a warm RadixAttention prefix cache! That single number proves why RadixAttention + disk KV persistence are by far the biggest real-world agentic wins on this chip.)*

### TTFT & Startup Floors
- **Short-prompt TTFT floor:** `14.91 GB / 256.25 GB/s` = **`58.2 ms`** (+ tokenize/schedule overhead → ~65–80 ms practical floor).
- **Startup floor (warm page cache / NVMe):** `15.67 GB / ~5 GB/s` ≈ **`3–5 s`** once weights are cached and Metal shaders are precompiled.
