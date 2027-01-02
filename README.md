# agent-capy

[![CI](https://github.com/wltu/agent-capy/actions/workflows/ci.yml/badge.svg)](https://github.com/wltu/agent-capy/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wltu/agent-capy)](https://github.com/wltu/agent-capy/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A terminal AI coding agent and evaluation harness in Rust for macOS and Linux. Run `capy` with no subcommands to launch the interactive capybara TUI (with first-run setup wizard, live `/model` switching, IDE selection chips, `/undo`/`/fork`/`/replay` time travel, `/parallel` worktree attempts, tree-sitter/LSP code intelligence, WASI Preview 2 WebAssembly tools, and crash-resumable `/run` workflows), pair it with cloud providers or the companion **`capy-infer`** Apple Silicon MLX daemon, run scriptable deny-by-default headless pipelines (`capy -p`), and measure or self-tune prompt/tool configurations with **`capy-eval`**.

## Architecture & Measured Benchmarks

Every major subsystem is isolated in its own Cargo crate with recorded, reproducible gate evaluations under [`evals/`](evals/):

| Subsystem | Architecture | Key Measured Results | Report |
| --- | --- | --- | --- |
| **Local MLX Inference** (`crates/capy-infer`) | Standalone Rust `mlx-rs` daemon for Apple Silicon: RadixAttention prefix tree, `.safetensors` disk KV cache, `llguidance` grammar + fast-forward, 4-bit DFlash-2 speculative decoding, interleaved prefill, continuous batching (UDS + HTTP) | **58.99 tok/s** `c4` (**3.23×** vs Ollama), **44×–96×** warm parallel prefill, **9.2×** faster disk `--resume`, **0.0%** malformed tool calls (`5/5` exact parity vs Python `mlx-lm`), **158 ms** TTFT | [`evals/ng3.md`](evals/ng3.md) · [README](crates/capy-infer/README.md) |
| **Time Travel & Replay** (`crates/capy-replay`) | Offline deterministic `/replay`, `/fork --at`, `/undo`, `/redo` via hidden `refs/capy/*` git refs and APFS `clonefile` / Linux `FICLONE` CoW snapshots | **25.4 ms** CoW checkpoint vs **233.4 ms** naive copy (**9.2×** faster on 1,500 files); 20-step offline replay in **< 50 ms** with zero git index/branch pollution | [`evals/ng1.md`](evals/ng1.md) |
| **Code Intelligence** (`crates/capy-codeintel`) | 8-language tree-sitter symbol index (Rust, Python, Go, TS, JS, Java, C, C++), damped PageRank `<repo_map>`, AST navigation tools, debounced watcher, stdio LSP diagnostics | **33 ms** full workspace index (131 files, 3,459 symbols); **1-file** incremental watcher reparse; **-60%** turns & **-50.2%** tokens on `read-only-diagnosis` | [`evals/ng4.md`](evals/ng4.md) |
| **Real Isolation** (`crates/capy-sandbox`, `crates/capy-vm-agent`) | Seatbelt / Landlock + SSRF-safe HTTP CONNECT egress proxy + Linux NetNS/`cgroups v2` + throwaway CoW workspaces (`capy apply`) + optional Firecracker / Apple VZ microVMs | **5/5** hostile escape suite pass (host & CI); raw-IP / DNS-rebinding SSRF blocked (`403`); destructive `rm -rf` contained in CoW; real `capy-vm-agent` e2e pass | [`evals/ng5.md`](evals/ng5.md) · [Threat Model](docs/threat-model.md) |
| **Eval Science & Self-Tuning** (`crates/capy-eval`, `capy-eval`) | Unbiased `pass@k`/`all@k`, 95% Wilson & task-cluster paired bootstrap CIs, flaky/failure clustering, SHA-256 `train`/`held-out` split, budgeted `capy-eval tune` loop | **+25.0pp `[+5.0, +47.5]`** `WIN` (**47.5% → 72.5%**, `-27.6s` latency, 0 regressions) on untouched `evals/held-out/` (`+37.5pp` on `evals/train/`) | [`evals/ng6.md`](evals/ng6.md) |
| **WASM Tool Plugins** (`crates/capy-wasm`, `crates/capy-wasm-sdk`) | `wasmtime` WASI Preview 2 + WIT capability-sandboxed tools (Rust & Python guests), pre-execution SHA-256 pinning, fuel/epoch/memory caps, hot-reload, `.cwasm` cache | **0.39 ms** Rust / **5.61 ms** Python warm call latency; **111×** faster `.cwasm` cache load (**6 ms** vs 668 ms); hostile probes trapped cleanly | [`evals/ng7.md`](evals/ng7.md) |
| **External Benchmarks** (`benchmarks/`) | Head-to-head Harbor suite (`capy` vs `pi` & `opencode-v2`) across 163 tasks / 489 trials (`deepseek-v4.1-flash-1214`): Terminal-Bench CPU (63), SWE-bench Verified (50) & Multilingual (50) | **47/50 (94.0%)** SWE-bench Verified, **47/50 (94.0%)** SWE-bench Multilingual, **20/63 (31.7%)** Terminal-Bench (**114/163 = 69.9%** combined, **$9.56**, **0 exceptions**) | [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) · [README](benchmarks/README.md) |

> **Feature scope note:** Hardware-virtualized microVMs (Firecracker on Linux / Apple `Virtualization.framework` on macOS) are an **optional** Cargo feature (`--features microvm`, not enabled in default builds) and require provisioning a guest kernel + ext4 rootfs (`scripts/build-vm-image.sh`). `capy-infer` is an excluded standalone Apple Silicon MLX daemon crate (`crates/capy-infer`, built separately on macOS with Xcode Metal), while the `capy-infer` client provider is enabled by default in `capy`.

## Highlights

- **Five providers behind one trait**: Local **Ollama** and **`capy-infer`** (Apple Silicon MLX daemon over UDS/HTTP) plus **OpenAI / ChatGPT**, **Anthropic / Claude**, and native **Google Gemini** with shared SSE streaming, live model discovery, daily `models.dev` pricing & context-window sync, and optional Cargo features (`--no-default-features` builds strictly local Ollama).
- **Interactive capybara TUI (`capy-tui`)**: Streaming Markdown rendering, copy-friendly single-column layout with stacked `Tools` strip (`F2`/`Alt+T`), mouse-wheel chat scrolling, drag-to-copy, `/copy` (`Alt+Y`), built-in & custom color themes (`/theme`), searchable `/` slash-command palette, scrollable diff approvals, `--ascii` mode, and `--no-tui` `reedline` fallback.
- **Time travel & parallel attempts (`capy-replay`, `capy-harness`)**: Roll back and branch sessions with `/undo`, `/redo`, `/fork --at <step>`, and zero-side-effect offline `/replay` backed by hidden git refs and APFS/FICLONE CoW snapshots, or fan out `N` isolated git-worktree attempts with `/parallel` or `capy -p --attempts N` (`--check`, `--model-judge`).
- **Code intelligence (`capy-codeintel`)**: 8-language tree-sitter symbol indexing (`Rust`, `Python`, `Go`, `TypeScript`, `JavaScript`, `Java`, `C`, `C++`), static PageRank `<repo_map>` (auto-gated on repos with `>= 20` indexed files by default, overridable via `--codeintel`), structural navigation tools (`outline`, `find_definition`, `find_references`), and live stdio LSP post-edit diagnostics.
- **Extensible, sandboxed tools (`capy-wasm`, `capy-mcp`, `capy-sandbox`)**: Nine built-in tools (`read_file` with 32 KB UTF-8 paging and multimodal PNG/JPEG/GIF/WebP support, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash` with optional `background=true` & per-call `timeout_secs`, `bash_job`, `todo_write`), capability-sandboxed WASI Preview 2 WebAssembly plugins (`wasm__*` with pre-execution SHA-256 pinning and hot-reload), and MCP servers over stdio, SSE, or Streamable HTTP (`mcp__<server>__<tool>`) behind a single `Policy` choke point, unified `PathGuard`, OS sandboxing (Seatbelt / Landlock, SSRF-safe CONNECT egress proxy, Linux NetNS/`cgroups v2`, throwaway CoW workspaces + `capy apply`), and optional `--features microvm` (Firecracker / Apple VZ). See [SECURITY.md](SECURITY.md) and [docs/threat-model.md](docs/threat-model.md).
- **IDE code-selection bridge (`/ide`)**: Send highlighted code from VS Code, Cursor, or Zed (`Cmd+Shift+L`) directly into the active `capy` terminal as context chips over a local mode-`0600` Unix socket.
- **Durable project memory & autonomous runs**: In-session `/plan`, `/features`, `/feature`, and crash-resumable `/run` workflows backed by `.capy/features.json`, `verify.toml`, `handoff.json` context resets, Planner/Generator/Evaluator roles, sprint contracts, stub detection, and a live `/run` dashboard.
- **Headless CI pipelines & statistical evals**: Deny-by-default one-shot execution (`capy -p` with `text`, `json`, and `stream-json` output and typed exit codes) plus `capy-eval` (`pass@k`/`all@k`, paired bootstrap `compare`, `analyze`, `split-verify`, and budgeted `tune`). See [CHANGELOG.md](CHANGELOG.md).

## Install & Quickstart

Supports **macOS** (Apple Silicon & Intel) and **Linux** (`x86_64` & `aarch64`), with either a local server ([Ollama](https://ollama.com) or [`capy-infer`](crates/capy-infer/README.md)) or an API key for Anthropic, OpenAI, or Gemini.

### Option 1: Prebuilt binary from GitHub Releases

Download the tarball for your platform from the [GitHub Releases](https://github.com/wltu/agent-capy/releases) page, verify its checksum against `SHA256SUMS.txt`, and place `capy` (and optionally `capy-eval`) on your `PATH`:

```sh
# Example: macOS Apple Silicon (replace v1.1.0 and target as needed)
curl -LO https://github.com/wltu/agent-capy/releases/download/v1.1.0/agent-capy-v1.1.0-aarch64-apple-darwin.tar.gz
tar -xzf agent-capy-v1.1.0-aarch64-apple-darwin.tar.gz
install -m 755 agent-capy-v1.1.0-aarch64-apple-darwin/capy /usr/local/bin/capy
```

> **macOS note:** If you download the tarball through a browser instead of `curl`, macOS may quarantine the unsigned binary. Clear the quarantine attribute with `xattr -d com.apple.quarantine /usr/local/bin/capy` if Gatekeeper blocks launch.

### Option 2: Build from source

Needs Rust (`cargo`):

```sh
cargo install --path .

# Optional: include Firecracker / Apple Virtualization.framework microVM support
cargo install --path . --features microvm
```

To build the standalone Apple Silicon MLX daemon (`capy-infer`), see [`crates/capy-infer/README.md`](crates/capy-infer/README.md).

### Day 0: Run `capy`

Just run `capy` in any project directory (the current directory is the project root). On your first run, `capy` opens an interactive **Setup Wizard** inside the TUI that detects local Ollama models, configures cloud providers, tests connectivity, and writes `~/.config/capy/config.toml` (with any saved API keys isolated in a mode-`0600` `~/.config/capy/credentials.toml`, while environment variables always take priority).

```sh
# Interactive capybara TUI (runs first-run setup wizard if unconfigured)
capy
capy --no-tui                                     # plain reedline REPL
capy --ascii                                      # pure 7-bit ASCII mode (SSH-safe)

# Temporary per-invocation overrides (take priority without editing config.toml)
capy --provider anthropic --model claude-sonnet-4-6
capy --provider capy-infer --endpoint /tmp/capy-infer.sock
capy --continue                                   # resume latest session for this project
capy --resume "auth-refactor"                     # resume by session name or ID prefix

# Review and apply diffs produced by isolated CoW / microVM /run sessions
capy apply --list
capy apply <run-id-or-patch> --diff
```

### Daily Interactive Workflows (Slash Commands)

Type `/` as the first character of your input to open the searchable slash-command menu (`Tab` completes, `Enter` executes):

| Command | Purpose |
| --- | --- |
| `/setup` | Open the full 9-tab settings editor (Providers, Pricing, General/Theme, Profiles, Roles, Run, Sandbox, Permissions, MCP) |
| `/model [provider:model] [--global]` | Switch provider/model live without losing chat history (saved per-folder by default; `--global` / `Ctrl+G` updates global default) |
| `/theme [name]` | Preview and pick a color palette (`capy`, `tokyo-night`, `gruvbox`, `catppuccin`, `nord`, `light`, `mono`, `custom`) |
| `/sessions [chain <id>]` | Browse, resume (`Enter`), or rename (`Ctrl+R`) saved sessions (including `[forked from ...]` lineage) |
| `/rename <name>` | Give the active session a friendly name (shown in the status bar and searchable via `/resume`) |
| `/resume <name-or-id>` · `/continue` | Switch to a saved session by name/prefix or resume the latest session |
| `/undo [n] [--steps] [--force]` · `/redo` | Roll back or re-apply turns and restore workspace files via git/CoW checkpoints (warns before undoing external tool steps) |
| `/fork [session] --at <step> [--no-restore-files] [--model <m>]` | Branch a session at `<step>` with history + working tree restored and switch into it live |
| `/replay [session] [--strict]` | Replay a saved session offline with zero API or tool side effects and report exact divergence |
| `/checkpoints [list [session] \| gc [--older-than 30d]]` | Inspect turn checkpoints or prune expired git refs and CoW snapshots |
| `/parallel [--attempts N] [--check "cmd"] <task>` | Run `N` isolated parallel attempts in git worktrees, verify/judge, and merge the winner |
| `/plan <goal> [--force]` | Plan durable project memory (`.capy/spec.md`, `features.json`, `verify.toml`, `progress.md`) with interactive Plan Review modal |
| `/features` | Open the interactive feature board (`Enter` works a feature, `r` starts `/run`) |
| `/feature [id]` | Run one guarded Generator (+ optional Evaluator) session on the next or specified feature |
| `/run [goal \| resume] [opts]` | Launch a crash-resumable multi-feature autonomous run in the live Run Dashboard and return to chat on completion |
| `/new` · `/clear` · `/compact` | Start a fresh session or compact conversation context on demand |
| `/usage` · `/config` · `/doctor` | Inspect token/USD usage, effective merged config, or run connectivity & sandbox diagnostics |
| `/codeintel [map]` · `/wasm` · `/mcp` | Inspect tree-sitter/LSP index & ranked `<repo_map>`, discovered WASM tools & approvals, or connected MCP servers |
| `/sandbox` · `/permissions` | Inspect active OS sandbox / isolation rules and effective permission policy |
| `/ide [status \| target \| install <vscode\|cursor\|zed> \| live <on\|off>]` | Install, target, or inspect IDE code-selection bridge (`Cmd+Shift+L` / live highlight chips) |
| `/clear-context` | Remove all pinned IDE code-selection context chips above the input box |
| `/copy [code \| all \| <n>]` | Copy the last reply, last fenced code block, full transcript, or Nth-latest reply (`Alt+Y` copies the last reply) |
| `/reasoning` · `/help [cmd]` · `/exit` | Toggle reasoning display (`Alt+R`), view command help, or quit |

In interactive TUI mode, streaming Markdown/reasoning, scrollable diff approvals (`y`/`n`/`Esc`/`a`/`Ctrl-C`, scroll with `j`/`k`/`PgUp`/`PgDn` or mouse wheel), drag-to-copy inside the conversation pane (`--no-mouse` disables mouse capture; `Alt+Y` or `/copy` copies cleanly), live tool activity (`F2`/`Alt+T`), IDE selection chips (`Cmd+Shift+L` in VS Code/Cursor/Zed, `Ctrl+X` to remove last chip), word delete (`Cmd+Delete`, `Option+Delete`, `Ctrl+W`, `Ctrl+U`), `Ctrl-D` / double `Ctrl-C` exit, and the capybara bath-level context meter run in a panic-safe alternate screen (diagnostic logs go to `$XDG_DATA_HOME/capy/logs/tui.log`).

## Headless mode (`-p` / `--print`)

One-shot execution requires `-p` / `--print`. Headless mode never opens the TUI/REPL, never enters raw terminal mode, and never prompts on stdin. Any tool call that would ask is **denied automatically** unless allowed by config (`allow_run`, `allow_bash`), `--allow-writes` (allows `write_file`/`edit_file` while keeping `deny_*` rules and `PathGuard` strictly enforced), `--trust-wasm <name>=<sha256>`, or `--dangerously-allow-all` (for disposable containers only; explicit deny rules still win).

```sh
# Plain text (quiet stderr on normal runs; pure answer on stdout)
capy -p "summarize Cargo.toml"
echo "list all crates in this workspace" | capy -p

# Versioned JSON (schema_version: 1) — requires -p
capy -p --output-format json "what does Cargo.toml declare?" | jq '{schema_version, status, answer, turns, usage}'

# Streaming NDJSON (one event per flushed line, ending with a result event) — requires -p
capy -p --output-format stream-json "check src/main.rs" | jq -c '{type}'

# Allow file edits in automated coding pipelines (run/bash/mcp still stay denied unless allowlisted in config)
capy -p --allow-writes --temperature 0.0 "fix the typo in README.md"

# Parallel git-worktree attempts with verification and automatic patch/apply
capy -p --allow-writes --attempts 4 --check "cargo test" --apply "fix the parser edge case"

# Headless project workflows (same slash commands as interactive chat)
capy -p "/features"
capy -p --trust --allow-writes "/feature F002 --auto-commit"
capy -p --trust --allow-writes "/run --max-duration 45m"
capy -p --trust --allow-writes "/run resume"
capy -p "/sessions"

# Multi-step scripted pipeline using saved sessions
capy -p "read Cargo.toml"
capy -p --continue "now list the workspace crates"
```

- Passing a positional prompt without `-p` exits with code `2` and reminds you to use `-p` (or bare `capy` for interactive chat).
- Unrecognized `/` strings (such as `capy -p "/src/main.rs"`) pass through cleanly as normal prompts.
- When `<prompt>` is passed with `-p`, stdin is ignored (so CI jobs with an open pipe never hang). When `<prompt>` is omitted, `-p` reads piped stdin (rejecting empty stdin or a TTY with exit code `2`).
- In `json` and `stream-json` modes, stdout is strictly valid JSON/NDJSON on both success and failure (including startup/config errors), and stderr stays quiet so scripts never mix streams.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Runtime, provider, I/O, or empty-reply error (also `capy-eval --threshold` miss) |
| `2` | CLI usage, config parse/validation, missing API key, disabled feature, unknown/ambiguous session ID, or missing `-p` |
| `3` | Stopped at `--max-turns` without a final answer |
| `130` | Cancelled via `SIGINT` (Ctrl-C) |

## Eval suite & self-tuning (`capy-eval`)

The evaluation harness ships as a dedicated `capy-eval` binary backed by `crates/capy-eval`. It runs cheat-proof fixture suites (`evals/suite/` 7 tasks, `evals/train/` 10 tasks, `evals/held-out/` 10 tasks locked by SHA-256 hashes in `evals/split.toml`, plus `evals/resets/`, `evals/long_runs/`, and `evals/suite-hard/`) against the real `capy` binary (`-p --output-format stream-json`). Each trial copies `repo/` into a fresh `TempDir`, injects hidden grading tests from `check/` *after* `capy` exits, tags malformed tool calls across 5 categories (`bad_json`, `unknown_tool`, `schema_mismatch`, `faked_call`, `truncated`), computes unbiased `pass@k` / `all@k` (`pass^k`) with 95% Wilson CIs, and writes JSONL results under `evals/results/`.

```sh
# Run the 7-task core suite (3 trials/task at temperature 0.0) and require >= 75% pass rate
capy-eval --runs 3 --temperature 0.0 --threshold 75

# Run a single task with explicit model/provider or codeintel ablation
capy-eval --task tally-bug --runs 1 --model qwen3.8-27b
capy-eval --suite evals/suite --runs 1 --codeintel full

# Compare two saved JSONL runs offline with 95% Wilson + task-cluster paired bootstrap CIs
capy-eval compare evals/results/<baseline>.jsonl evals/results/<current>.jsonl

# Detect flaky tasks and cluster failure taxonomy (add --llm-cluster for judge root-cause themes)
capy-eval analyze evals/results/<run>.jsonl

# Verify train/held-out split integrity (zero overlap, SHA-256 content hashes match evals/split.toml)
capy-eval split-verify

# Budgeted two-stage prompt/tool overlay tuning on train/ (strictly isolated from held-out/)
capy-eval tune --train evals/train --manifest evals/split.toml --runs 4 --screen-runs 2 --budget-minutes 60
```

Recorded evaluation reports under [`evals/`](evals/):
- **Next-Gen & v1.1.0 gates:** [`ng1` (Time Travel)](evals/ng1.md) · [`ng3` (`capy-infer`)](evals/ng3.md) · [`ng4` (Code Intel)](evals/ng4.md) · [`ng5` (Real Isolation)](evals/ng5.md) · [`ng6` (Eval Science & Tune)](evals/ng6.md) · [`ng7` (WASM Tools)](evals/ng7.md)
- **External benchmarks:** [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) · [`benchmarks/README.md`](benchmarks/README.md) *(489 trials across Terminal-Bench CPU-only, SWE-bench Verified 50, and SWE-bench Multilingual 50)*
- **Core v1.0.0 gates:** [`gate1`](evals/gate1.md) · [`gate2`](evals/gate2.md) · [`gate3`](evals/gate3.md) · [`gate4`](evals/gate4.md) · [`gate5`](evals/gate5.md) · [`gate6`](evals/gate6.md) · [`gate7`](evals/gate7.md) · [`gate8`](evals/gate8.md) · [`gate9`](evals/gate9.md) · [`gate10`](evals/gate10.md) · [`gate11`](evals/gate11.md) · [`gate12`](evals/gate12.md)

### External benchmarks (Terminal-Bench & SWE-bench)

External Harbor-based harness comparisons (`capy` vs. `pi` and `opencode-v2` across 163 unique tasks / 489 trials on `deepseek/deepseek-v4.1-flash-1214`) live under [`benchmarks/`](benchmarks/README.md). In the latest run ([`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)), `capy` completed all 163 tasks with **0 exceptions**, scoring **47/50 (94.0%)** on SWE-bench Verified, **47/50 (94.0%)** on SWE-bench Multilingual, and **20/63 (31.7%)** on Terminal-Bench CPU-only (**114/163 = 69.9%** overall).

## CLI reference (`capy`)

| Flag | Default | Purpose |
| --- | --- | --- |
| `-p, --print` | `false` | Headless mode: no prompts, no TUI/REPL, deny-by-default permissions, quiet stderr (required for one-shot prompts and `-p "/..."` workflows) |
| `--output-format` | `text` | Headless output format: `text`, `json`, or `stream-json` (requires `-p`) |
| `--allow-writes` | `false` | Allow `write_file` and `edit_file` without prompting (`deny_*` rules and `PathGuard` still win) |
| `--dangerously-allow-all` | `false` | Auto-allow file writes, `run`, and `bash` in headless `-p` mode (for disposable containers; explicit deny rules and `PathGuard` still win) |
| `--allow-outside-root` | `false` | Allow file tools to read/write paths outside the canonicalized project root in headless `-p` mode (for disposable containers; also implied by `--no-sandbox --dangerously-allow-all`; explicit deny rules still win) |
| `--codeintel` | *(config)* | Override code intelligence mode: `off`, `treesitter`, or `full` (`treesitter`/`full` force activation regardless of `min_files`) |
| `--attempts` | `1` | Run `N` parallel worktree attempts in `-p` mode (companions: `--check`, `--diversity`, `--wait-all`, `--model-judge`, `--judge-model`, `--apply`, `--output-patch`, `--concurrency`, `--model-concurrency`, `--shared-target`) |
| `--isolation` | *(config)* | Isolation tier override: `auto`, `sandbox`, `cow`, or `microvm` (`microvm` requires `--features microvm`) |
| `--overlay <PATH>` | | Load a `capy-eval` `TuningOverlay` TOML (prompt addenda, tool description addenda, context thresholds) |
| `--trust-wasm <NAME=SHA256>` | | Pre-approve a WASM tool digest non-interactively (repeatable) |
| `--trust` | `false` | Trust `.capy/verify.toml` and `.capy/features.json` non-interactively (requires `-p`) |
| `--dry-run` | `false` | Print the provider request JSON (including discovered tool schemas) without calling the model (requires `-p`) |
| `-c, --continue` | | Resume the most recent saved session for this project |
| `--resume <NAME_OR_ID>` | | Resume a specific saved session by name, full ID, or unique prefix |
| `--provider` | `ollama` | Provider override: `ollama`, `anthropic`, `openai`, `gemini`, or `capy-infer` |
| `-m, --model` | *(config)* | Model name override (takes priority over saved config without mutating files) |
| `-e, --endpoint` | *(per provider)* | Provider API base URL or Unix socket path override |
| `--temperature` | *(provider default)* | Sampling temperature forwarded to the provider (`0.0..=2.0`) |
| `--max-turns` | `20` | Model calls per turn before giving up (exit `3`) |
| `--timeout` | `30` | Command and MCP tool timeout in seconds |
| `--context-window` | *(catalog / 32768)* | Model context window override in tokens (minimum `1024`) |
| `--reserve-output` | `min(4096, window/4)` | Output tokens reserved inside the context window (also default `max_tokens` for cloud providers) |
| `--config <PATH>` | `~/.config/capy/config.toml` | Path to a user config TOML file |
| `--no-sandbox` | `false` | Disable OS-level Seatbelt / Landlock command sandboxing |
| `--load-agents-md` | `true` | Pass `--load-agents-md=false` to skip loading project `AGENTS.md` |
| `--show-reasoning` | `true` | Pass `--show-reasoning=false` to hide reasoning |
| `--no-tui` | `false` | Disable the full-screen `ratatui` TUI and use the plain `reedline` REPL |
| `--ascii` | `false` | Force pure 7-bit ASCII borders and mascot frames in the TUI (auto-enabled for `TERM=dumb`) |
| `--no-mouse` | `false` | Disable mouse-wheel chat scrolling and built-in drag-to-copy in the TUI |

Subcommand: `capy apply [--list | <run-id-or-patch>] [--diff] [--dry-run] [--apply-commits] [--allow-capy] [--cleanup]` reviews and applies changes produced inside an isolated CoW or microVM `/run` workspace.

## Configuration

Settings merge in precedence order: built-in defaults → user config → project `.capy/config.toml` → per-folder preferences (`$XDG_DATA_HOME/capy/projects/<project-key>.toml`, skipped when `--config` is passed) → CLI flags.

- **User config (macOS & Linux):** `$XDG_CONFIG_HOME/capy/config.toml`, falling back to `~/.config/capy/config.toml`. Edits made via `/setup` or `/theme` use `toml_edit` to preserve existing comments and formatting.
- **Secrets:** Environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) always win. Optional saved keys from `/setup` are stored in a dedicated mode-`0600` `~/.config/capy/credentials.toml` (never in `config.toml`; putting `api_key` in `config.toml` is rejected, and `Debug` output redacts all secrets).
- **Model catalog:** Pricing and context windows auto-refresh daily in the background from `https://models.dev/api.json` (cached in `$XDG_DATA_HOME/capy/catalog.json`, with bundled offline fallback); explicit `[pricing.*]` and `[profiles.*]` in user config always take precedence.
- **Project config:** `<project_root>/.capy/config.toml`. Security- and cost-sensitive keys — `provider`, `model`, `[providers.*]`, `endpoint`, `pricing`, `mcp_servers`, `load_agents_md`, `context_window`, `reserve_output_tokens`, `compact_threshold_pct`, `context_strategy`, `max_resets`, `profiles`, `roles`, `v2`, `run`, `checkpoints`, `codeintel`, `sandbox`, `theme`, `theme_colors`, `permissions.allow_run`, and `permissions.allow_bash` — are rejected in project config so untrusted repositories cannot redirect API keys, switch to paid providers, spawn arbitrary MCP/LSP binaries, weaken sandbox/checkpoint/role settings, bypass context limits, or grant command execution.

```toml
provider = "ollama"                   # "ollama" | "capy-infer" | "anthropic" | "openai" | "gemini"; user config / CLI only
endpoint = "http://localhost:11434/v1" # legacy top-level shortcut for Ollama
model = "qwen3.8-27b"                 # fallback model if [providers.<active>].model is unset
max_turns = 20
timeout_secs = 30
show_reasoning = true
load_agents_md = true                 # user config only
context_window = 32768                # user config only
reserve_output_tokens = 4096          # defaults to min(4096, context_window / 4); user config only
compact_threshold_pct = 80            # user config only

[providers.ollama]
endpoint = "http://localhost:11434/v1"
model = "qwen3.8-27b"

[providers.capy_infer]
endpoint = "/tmp/capy-infer.sock"     # Unix domain socket or http://127.0.0.1:8080/v1
model = "muse-glimmer-1.5-4bit"

[providers.anthropic]
model = "claude-sonnet-4-6"
# endpoint = "https://api.anthropic.com/v1"
# max_tokens = 4096                   # defaults to effective_reserve_output_tokens()

[providers.openai]
model = "gpt-4o"

[providers.gemini]
model = "gemini-2.5-pro"

[codeintel]                           # user config / CLI only
enabled = true
min_files = 20                        # auto-activates on repos with >= 20 indexed source files
repo_map_tokens = 1500
lsp = true

[checkpoints]                         # user config only
backend = "auto"                      # "auto" | "git" | "cow" | "off"
ttl_days = 30

[pricing."claude-sonnet-4-6"]         # exact match first, then longest prefix; USD shown only when priced
input_per_million = 3.0
output_per_million = 15.0

[mcp_servers.docs]                    # user config only; supports stdio (command/args) or url + transport ("sse" | "streamable-http")
command = "npx"
args = ["-y", "@modelcontextprotocol/server-everything"]
env = { LOG_LEVEL = "warn" }

[permissions]
allow_run = [["cargo", "test"]]       # exact argv (optional trailing "*"); user config only
deny_run = [["git", "push", "*"]]
allow_bash = ["echo hi"]              # exact command, no shell metacharacters; user config only
deny_bash = ["rm -rf"]                # substring deny rule
deny_tools = []                       # tool names to deny outright (including e.g. "mcp__docs__delete", "wasm__tool")
deny_paths = []                       # extra globs added to built-in secret-path denies
```

`[permissions]` lists union across user and project layers, and **deny always beats allow, `--allow-writes`, and session approvals**. `allow_run` entries must name a specific program (not `"*"`). For `[sandbox]` and `[sandbox.microvm]` options, see [docs/threat-model.md](docs/threat-model.md).

## Workspace & feature flags

`agent-capy` is organized as a Cargo workspace with a strictly one-way dependency graph (`capy` → adapter crates → `capy-core`):

- **Root (`agent-capy` / `capy` & `capy-eval` binaries):** CLI argument parsing (`src/main.rs`), exit-code classification (`src/exit.rs`), terminal rendering (`src/cli.rs`), interactive REPL (`src/repl.rs`), TUI driver (`src/tui.rs`), time-travel & parallel drivers (`src/time_travel.rs`, `src/parallel.rs`, `src/apply.rs`), setup & diagnostics (`src/setup.rs`, `src/diagnostics.rs`), IDE socket bridge (`src/ide.rs`, `editors/vscode/`), project-memory & long-run drivers (`src/project.rs`, `src/run.rs`), headless text/JSON/NDJSON runner (`src/headless.rs`), and the standalone `capy-eval` binary (`src/bin/capy_eval.rs`, `src/eval/`).
- **`crates/capy-core`:** `Message`, `Provider`, `Tool`, and `Sandbox` traits, `Registry`, `agent` loop (`AgentEvent`, `MalformedKind`, parallel read-only dispatch), `ContextManager`, `Policy`, `SessionWriter`, `AppConfig`, `Prompts`, and terminal text sanitization (zero `reqwest`, `rmcp`, `clap`, `ratatui`, `wasmtime`, `tree-sitter`, or `landlock`).
- **`crates/capy-tools`:** 9 built-in tools (`read_file`, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash`, `bash_job`, `todo_write`), sandboxed command executor (`exec.rs`), background job manager (`bg_jobs.rs`), timeout-bounded git runner (`git.rs`), `PathGuard`, and `AGENTS.md` loader.
- **`crates/capy-providers`:** Shared `sse` parser, Ollama OpenAI-compatible client (with feature-gated `openai` and `capy-infer` UDS/HTTP support), feature-gated native `anthropic`, and feature-gated native `gemini`.
- **`crates/capy-codeintel`:** 8-language tree-sitter symbol indexing, PageRank repo map, debounced live watcher, and stdio LSP integration (`outline`, `find_definition`, `find_references`, post-edit diagnostics).
- **`crates/capy-replay`:** Offline deterministic session replay and hidden-git-ref / APFS-`clonefile` / Linux-`FICLONE` checkpoint `/undo`, `/redo`, and `/fork`.
- **`crates/capy-wasm` & `crates/capy-wasm-sdk`:** Capability-sandboxed WASI Preview 2 (`wasmtime` + WIT) WebAssembly tool host, pre-execution SHA-256 approval & `.cwasm` cache, and guest SDK (with Rust & Python examples in `examples/wasm-tools/`).
- **`crates/capy-eval`:** Unbiased `pass@k`/`all@k`, Wilson & paired bootstrap statistics, failure/flaky analyzer, SHA-256 split verifier, and tuning overlay engine behind `capy-eval`.
- **`crates/capy-mcp`:** `rmcp` stdio, SSE, and Streamable HTTP client, `McpTool` adapter, and `McpManager` lifecycle handler.
- **`crates/capy-harness`:** Durable project memory (`features.json`, `verify.toml`, `progress.md`, tamper guard), `handoff.json` resets, Planner/Generator/Evaluator roles, sprint contracts, parallel git-worktree runner, stub scanner, and crash-resumable `RunController` (`RunEvent`).
- **`crates/capy-sandbox` & `crates/capy-vm-agent`:** OS-level command isolation via macOS `/usr/bin/sandbox-exec` (Seatbelt), Linux Landlock/NetNS/`cgroups v2`, SSRF-safe HTTP CONNECT egress proxy, throwaway CoW workspaces, and optional (`--features microvm`) Firecracker / Apple `Virtualization.framework` microVMs (with excluded Linux guest agent `crates/capy-vm-agent`).
- **`crates/capy-infer`:** Excluded standalone Apple Silicon MLX inference daemon with RadixAttention, `.safetensors` disk KV cache, `llguidance` constrained decoding + fast-forward, 4-bit DFlash-2 speculative decoding, interleaved prefill, and continuous batching.
- **`crates/capy-tui`:** Pure-consumer `ratatui` interface (panic-safe terminal guard, streaming Markdown conversation, drag-to-copy & `/copy`, scrollable diff approval modal, stacked tool activity strip, live `/run` dashboard, original capybara mascot & bath-level context meter).

Optional Cargo features (`default = ["openai", "anthropic", "gemini", "capy-infer", "mcp", "sandbox", "tui", "codeintel", "wasm"]`; note `microvm` is **opt-in**, not in `default`):

```sh
cargo build                                              # default stack (all providers, codeintel, WASM, MCP, OS sandbox, TUI)
cargo build --features microvm                           # default stack + optional Firecracker / Apple VZ microVMs
cargo build --no-default-features                        # strictly local-only build (Ollama + plain REPL; omits cloud, MCP, sandbox, TUI, codeintel, wasm)
cargo build --no-default-features --features openai      # Ollama + OpenAI
cargo build --no-default-features --features anthropic   # Ollama + Anthropic
cargo build --no-default-features --features gemini      # Ollama + Gemini
cargo build --no-default-features --features capy-infer  # Ollama + capy-infer client
cargo build --no-default-features --features mcp         # Ollama + MCP
cargo build --no-default-features --features sandbox     # Ollama + OS sandbox
cargo build --no-default-features --features microvm     # Ollama + OS sandbox + Firecracker/VZ microVMs
cargo build --no-default-features --features codeintel   # Ollama + tree-sitter/LSP code intelligence
cargo build --no-default-features --features wasm        # Ollama + WebAssembly tools
cargo build --no-default-features --features tui         # Ollama + capybara TUI
```

## Prompt overrides, `AGENTS.md`, sessions & compaction

- **Prompt overrides:** Built-in prompts live in `crates/capy-core/prompts/` (`system.md`, `compact.md`, `tools/<name>.md`). Place overrides under `$XDG_CONFIG_HOME/capy/prompts/` (or `~/.config/capy/prompts/`). Project `.capy/prompts/` directories are ignored.
- **`AGENTS.md`:** If `<project_root>/AGENTS.md` is a regular UTF-8 file inside the canonicalized project root, `capy` appends it after core safety rules inside a fenced `<project_instructions path="AGENTS.md">` block (capped at 16 KB).
- **Sessions:** Non-dry-run sessions (interactive and headless) are logged as append-only, per-line-flushed JSONL under `$XDG_DATA_HOME/capy/sessions/<project-key>/<uuidv7>.jsonl`. Truncated lines from `kill -9` are skipped with a warning and cleaned before appending; interrupted tool calls are repaired on `--continue` / `--resume`.
- **Two-stage compaction:** When provider-anchored token estimates cross `compact_threshold_pct` of usable input (`context_window - min(reserve_output_tokens, 16384)`), Stage 1 runs in two phases — eliding old reasoning/prose first, then bulky old tool outputs — with anchor preservation and an 85% hysteresis target (keeping raw JSONL intact). If still above target, Stage 2 summarizes older turns with `prompts/compact.md` at safe turn boundaries while persisting a `compaction` checkpoint.

## Tools & approval

Every tool call passes through a single `Policy` choke point before execution; unknown or external tools fail closed to `Ask` (or `Deny` in `-p` headless mode).

- **Read-only (default `Allow`):** `read_file` (32 KB line-numbered UTF-8 paging plus multimodal PNG/JPEG/GIF/WebP images up to 5 MiB), `glob`, `grep` (gitignore-aware, capped, confined by `PathGuard`), `todo_write` (in-memory task tracking), plus code-intelligence navigation tools (`outline`, `find_definition`, `find_references`) when active.
- **Path protection:** `PathGuard` confines all file tools to the canonicalized project root (blocking `..`, outside symlinks, and symlink loops; relaxable in disposable containers via `--allow-outside-root`) and denies sensitive paths by default (`.git`, `.git/**`, `.env`, `.env.*`, `**/.env`, `**/.env.*`, `**/*.pem`, `**/*.key`, plus `permissions.deny_paths`).
- **Commands (`run`, `bash`, and `bash_job`, default `Ask`):** Prefer shell-free `run` (`program` + `args`) so exact `allow_run` rules stay safe against metacharacter injection; `bash` is never auto-allowed when a command contains shell control syntax (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`, `\n`, `\r`). Both `run` and `bash` accept per-call `timeout_secs` (up to `600`s). Long-running servers or jobs can run via `bash(background=true)` in isolated process groups (with mode-`0600` temp logs cleaned up on exit) and be managed with `bash_job` (read-only `status`/`output`/`wait`/`list` auto-allow; `kill` requires approval unless in a sandboxed worktree). Prompts show `Approve? [y/N/a]` (`a` / `always` allows that exact command for the current session only).
- **Edits (`write_file` and `edit_file`, default `Ask`):** Show a context-limited unified diff and refuse outside-project, denied, binary, and ambiguous/missing `edit_file` matches *before* prompting. Prompts show `Approve? [y/N]` (or auto-allow when `--allow-writes` is passed).
- **WASM tools (`wasm__<name>`):** Discovered from `~/.config/capy/tools/` and `.capy/tools/` with sidecar capability manifests (`.toml`), pinned by pre-execution `sha256(wasm || 0x00 || manifest)` approval (or `--trust-wasm` in `-p`), confined by `PathGuard`-validated WASI preopens and fuel/epoch/memory limits; only host-verified read-only WASM tools auto-allow.
- **MCP tools (`mcp__<server>__<tool>`, default `Ask`):** Supports `stdio`, `sse`, and `streamable-http` transports; tool names sanitized to `^[a-zA-Z0-9_-]{1,64}$`, descriptions capped and labeled `[MCP server: <name>]`, stdio server stderr redirected to `$XDG_DATA_HOME/capy/logs/mcp-<name>.log`, calls bounded by `timeout_secs`, and server crashes return a `ToolError` without terminating `capy`.

## Known limits

- **Platforms:** Supports macOS and Linux (Windows is not yet supported). `capy-infer` requires Apple Silicon macOS with Xcode Metal Toolchain.
- **MicroVM feature:** Firecracker (Linux KVM) and Apple `Virtualization.framework` (macOS) microVMs require building with `--features microvm` and provisioning a guest kernel + rootfs (`scripts/build-vm-image.sh`; macOS additionally requires ad-hoc signing via `scripts/codesign-macos-vm.sh`).
- `/run` defaults to 1 hour attended (up to 4h with `--allow-long-run`); unattended multi-hour runs (`--yolo`, up to 24h) require verified isolation (`--isolation microvm` with `--features microvm`, or full Linux CoW + NetNS + `cgroups v2`) plus an explicit budget flag, and changes return via `capy apply` after human review. See [docs/threat-model.md](docs/threat-model.md).
- Commands and MCP tool calls time out after 30 seconds by default (configurable via `timeout_secs` / `--timeout`, with per-call `timeout_secs` overrides up to 600s on `run`/`bash` or `bash(background=true)` + `bash_job` for long-running jobs; timed-out commands are killed along with their Unix process group via `libc::kill` and return any captured partial stdout/stderr), and commands have no stdin.
- Command output keeps a 12 KB head + 20 KB tail per stream (`read_file` uses 32 KB line-numbered paging or up to 5 MiB raster images; MCP/WASM tool results are capped at `READ_LIMIT`).
- Session `a` (always) approvals apply only to the current process (they are not persisted across `--continue` / `--resume`).

## Security & Changelog

- Security model and vulnerability reporting: [SECURITY.md](SECURITY.md)
- Isolation threat model: [docs/threat-model.md](docs/threat-model.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)

## License

MIT
