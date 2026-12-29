# Gate NG4 Report: Code Intelligence (`tree-sitter` + LSP)

Dec 27, 2026 · branch `code-intelligence` (rebased onto `wltu/capy-infer`)

## Summary

NG4 adds `crates/capy-codeintel` behind the default-on `codeintel` Cargo feature:
- Multi-language `tree-sitter` indexing (`Rust`, `Python`, `Go`, `TypeScript`/`TSX`) with parallel initial scans and deterministic `BTreeMap` storage.
- Damped PageRank repo map packed greedily within `[codeintel] repo_map_tokens` (default `1500`), injected as a sanitized `<repo_map>` block at session start (static per session for KV-cache and replay stability).
- Read-only structural navigation tools (`outline`, `find_definition`, `find_references`) auto-allowed by `Policy`, guarded by `PathGuard`, and executed concurrently via Phase 9 read-only batching, plus `/codeintel [map]` in TUI and REPL.
- Incremental reparsing via `notify-debouncer-mini` (~100ms) using `tree-sitter::InputEdit` + synchronous `PostEditHook` refresh inside `edit_file` / `write_file`.
- Lightweight custom stdio JSON-RPC 2.0 LSP client (`lsp-types` + `tokio::io`, no `async-lsp`/`tower`), spawned eagerly in the background with stripped LLM API keys and `ProcessGroupGuard` / `kill_on_drop(true)`.
- Post-edit `didOpen` → `didChange` → `didSave` sync attaching edited-file errors & warnings (errors-first, capped at `max_diagnostics`) directly to `edit_file` / `write_file` results, plus LSP-upgraded `find_definition` and `find_references`.

## Measured Offline & Live-LSP Benchmarks

| Metric | Measured Result | Target / Notes |
|---|---|---|
| Full workspace index (`agent-capy`, release) | **33 ms** (131 files, 3,459 symbols) | `< 200 ms` |
| Full workspace index (`agent-capy`, debug) | **104 ms** (solo) / **189 ms** (parallel test load) | `< 200 ms` release |
| Incremental watcher reparse (200-file fixture, 1 edit) | **1 file reparsed** (`parse_count: 200 → 201`) | Only modified file reparsed |
| Repo map determinism (`agent-capy`) | **Byte-identical** across repeated builds & `--codeintel treesitter` vs `full` | 100% deterministic |
| Live `rust-analyzer` definition + post-edit `E0308` | **Pass (< 1s)** on temp Rust crate via `EditFileTool` | Live diagnostics in edit result |
| Child process teardown on drop | **Verified dead (`kill(pid, 0)` ESRCH)** via `ProcessGroupGuard` | Zero orphaned LSPs |
| Multi-language parity | **Rust, Python, Go, TypeScript, TSX** pass shared index/repo-map/tool/LSP tests | 4+ languages |

## Static Prompt Prefix Overhead (`capy -p --dry-run`)

Measured directly from the compiled `capy` binary across `--codeintel off | treesitter | full`:

| Repository | Mode | System Prompt | Tool Schemas | Total Prefix | Delta vs `off` |
|---|---|---:|---:|---:|---:|
| `multi-file-trait-method` (8 Rust files) | `off` | ~344 tok | 7 tools (~1,461 tok) | ~1,805 tok | — |
| `multi-file-trait-method` (8 Rust files) | `treesitter` / `full` | ~735 tok | 10 tools (~2,003 tok) | ~2,738 tok | **+933 tok** (+391 repo map, +542 schemas) |
| `agent-capy` (136+ Rust files) | `off` | ~334 tok | 7 tools (~1,461 tok) | ~1,795 tok | — |
| `agent-capy` (136+ Rust files) | `treesitter` / `full` | ~1,864 tok | 10 tools (~2,003 tok) | ~3,867 tok | **+2,072 tok** (+1,530 repo map, +542 schemas) |

Notes:
- On small repos (8 files), the repo map naturally scales down to **~391 tokens** rather than padding to `1500`.
- On large repos (`agent-capy`), the repo map stays strictly within the `1500`-token budget (+30 tokens for the `<repo_map>` wrapper header).
- Because the `<repo_map>` block is static across turns, prefix KV caching amortizes the one-time prefix cost across multi-turn sessions.

## Live LLM Ablation (`capy-eval` on `capy-infer`)

Executed on Apple M5 Pro against the local `capy-infer` v4 daemon (`muse-glimmer-1.5-4bit` + 4-bit DFlash-2, `temp=0.0`, `runs=1`) across all 7 tasks in `evals/suite/`:

| Mode | Pass Rate | Malformed | Total Turns | Tool Calls | Prompt Tokens | Completion Tokens | Total Tokens | Total Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`off`** (baseline) | **7/7 (100.0%)** | 0/47 (0.0%) | 35 (5.0 avg) | 47 | 114,220 | 6,180 | 120,400 | 304.9s |
| **`treesitter`** (repo map + AST tools) | **7/7 (100.0%)** | 0/44 (0.0%) | **33** (-5.7%) | **44** (-6.4%) | 134,514 (+17.8%) | **5,936** (-3.9%) | 140,450 (+16.7%) | **291.5s** (-4.4%) |
| **`full`** (+ live LSP diagnostics) | **7/7 (100.0%)** | 0/43 (0.0%) | **33** (-5.7%) | **43** (-8.5%) | 140,908 (+23.4%) | **5,934** (-4.0%) | 146,842 (+22.0%) | 303.5s (-0.5%) |

### Per-Task Breakdown

| Task | `off` (turns / tokens / wall) | `treesitter` (turns / tokens / wall) | `full` (turns / tokens / wall) |
|---|---:|---:|---:|
| `add-feature` | 4t / 13,740 / 54.3s | 5t / 19,938 / 54.1s | 5t / 20,001 / 57.5s |
| `multi-file-rename` | 7t / 25,736 / 55.2s | 10t / 43,037 / 50.4s | 10t / 49,095 / 57.8s |
| `multi-file-trait-method` | 5t / 20,405 / 68.4s | **4t** / 21,155 / 68.1s | **4t** / 21,413 / 69.5s |
| `py-off-by-one` | 5t / 15,748 / 30.7s | **4t / 15,564** / 30.2s | **4t / 15,557 / 29.8s** |
| `read-only-diagnosis` | 5t / 14,147 / 15.6s | **2t / 7,040** / 15.2s | **2t / 7,064 / 15.0s** |
| `refactor-extract` | 4t / 14,860 / 59.7s | 4t / 16,695 / **48.3s** | 4t / 16,696 / 48.4s |
| `tally-bug` | 5t / 15,764 / 21.1s | **4t** / 17,021 / 25.3s | **4t** / 17,016 / 25.4s |

### Honest Takeaways

- **What clearly paid its way:**
  - **Repo map + tree-sitter navigation (`treesitter`)** cut `read-only-diagnosis` from **5 → 2 turns (-60%)** and **14,147 → 7,040 tokens (-50.2%)**, cut 1 turn each on `multi-file-trait-method`, `py-off-by-one`, and `tally-bug`, lowered total completion tokens (**-3.9%**) and tool calls (**47 → 44**), and reduced total wall-clock time (**304.9s → 291.5s, -4.4%**) thanks to `capy-infer`'s RadixCache reusing the static `<repo_map>` prefix across turns.
  - **Zero regressions & zero malformed calls (`0/47`, `0/44`, `0/43`)** across all three modes.
- **What did not pay its token cost on small (2–8 file) eval repos:**
  - On small fixtures where `off` already achieves **100% pass rate (7/7)** and `cargo test` runs in <1s, the ~930-token static prefix (`<repo_map>` + 3 extra tool schemas) increased cumulative prompt tokens on multi-turn edits (`multi-file-rename` went 7 → 10 turns, **25,736 → 43,037 tokens** in `treesitter` and **49,095** in `full`, where intermediate-state `rust-analyzer` errors during a partial rename added ~6K prompt tokens before all files were updated).
  - **`full` vs `treesitter`** added ~12s total wall-clock overhead across 7 trials (~1.7s/trial for background `rust-analyzer` warm-up + bounded post-edit diagnostic waits) and trimmed 1 more tool call (`44 → 43`).

### Reproduction Commands

```sh
# 1. Baseline (grep + read_file only)
./target/release/capy-eval --capy-bin ./target/release/capy --provider capy-infer --endpoint /tmp/capy-infer.sock --model muse-glimmer-1.5-4bit --temperature 0.0 --runs 1 --codeintel off --out evals/results/ng4-capy-infer-off.jsonl

# 2. Tree-sitter only (repo map + outline / find_definition / find_references)
./target/release/capy-eval --capy-bin ./target/release/capy --provider capy-infer --endpoint /tmp/capy-infer.sock --model muse-glimmer-1.5-4bit --temperature 0.0 --runs 1 --codeintel treesitter --out evals/results/ng4-capy-infer-treesitter.jsonl --baseline evals/results/ng4-capy-infer-off.jsonl

# 3. Full (tree-sitter + live LSP diagnostics & navigation)
./target/release/capy-eval --capy-bin ./target/release/capy --provider capy-infer --endpoint /tmp/capy-infer.sock --model muse-glimmer-1.5-4bit --temperature 0.0 --runs 1 --codeintel full --out evals/results/ng4-capy-infer-full.jsonl --baseline evals/results/ng4-capy-infer-off.jsonl
```

Compare saved runs offline at any time with:

```sh
./target/release/capy-eval compare evals/results/ng4-capy-infer-off.jsonl evals/results/ng4-capy-infer-full.jsonl
```
