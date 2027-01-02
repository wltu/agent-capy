# agent-capy

[![CI](https://github.com/wltu/agent-capy/actions/workflows/ci.yml/badge.svg)](https://github.com/wltu/agent-capy/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wltu/agent-capy)](https://github.com/wltu/agent-capy/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A terminal AI coding agent in Rust for macOS and Linux. Run `capy` with no subcommands to launch the interactive capybara TUI (with a guided first-run setup wizard), switch local or cloud models live with `/model`, attach highlighted IDE code with `Cmd+Shift+L`, drive multi-feature builds with `/plan`, `/features`, `/feature`, and `/run`, run scriptable deny-by-default headless pipelines (`capy -p` with versioned `json` and `stream-json` output), and benchmark models with the standalone `capy-eval` suite.

## Highlights

- **Five providers behind one trait**: Local **Ollama** and **`capy-infer`** (Apple Silicon MLX daemon over UDS/HTTP) plus **OpenAI / ChatGPT**, **Anthropic / Claude**, and native **Google Gemini** with shared SSE streaming, live model discovery, daily `models.dev` pricing & context-window sync, and optional Cargo features (`--no-default-features` builds strictly local Ollama).
- **Interactive capybara TUI (`capy-tui`)**: Streaming Markdown rendering, copy-friendly single-column layout with stacked `Tools` strip (`F2`/`Alt+T`), mouse-wheel chat scrolling, drag-to-copy, `/copy` (`Alt+Y`), built-in & custom color themes (`/theme`), searchable `/` slash-command palette, scrollable diff approvals, `--ascii` mode, and `--no-tui` `reedline` fallback.
- **IDE code-selection bridge (`/ide`)**: Send highlighted code from VS Code, Cursor, or Zed (`Cmd+Shift+L`) directly into the active `capy` terminal as context chips over a local mode-`0600` Unix socket.
- **Safety & OS sandboxing**: Eight built-in tools (`read_file` with UTF-8 paging and multimodal PNG/JPEG/GIF/WebP support, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash`, `todo_write`) plus tree-sitter/LSP code-intelligence tools, WebAssembly plugins (`wasm__*`), and stdio/SSE/Streamable-HTTP MCP servers (`mcp__<server>__<tool>`) behind a single `Policy` choke point, unified `PathGuard`, mode-`0600` credential storage, and OS-level kernel/microVM sandboxing (macOS Seatbelt / Linux Landlock / Firecracker / Apple VZ). See [SECURITY.md](SECURITY.md).
- **Durable project memory & autonomous runs**: In-session `/plan`, `/features`, `/feature`, and crash-resumable `/run` workflows backed by `.capy/features.json`, `verify.toml`, `handoff.json` context resets, Planner/Generator/Evaluator roles, sprint contracts, stub detection, and a live `/run` dashboard.
- **Headless CI pipelines & evals**: Deny-by-default one-shot execution (`capy -p` with `text`, `json`, and `stream-json` output and typed exit codes) plus the standalone `capy-eval` benchmark runner. See [CHANGELOG.md](CHANGELOG.md).

## Install & Quickstart

Supports **macOS** (Apple Silicon & Intel) and **Linux** (`x86_64` & `aarch64`), with either a running [Ollama](https://ollama.com) server (for example, `ollama pull qwen3.8-27b`) or an API key for Anthropic, OpenAI, or Gemini.

### Option 1: Prebuilt binary from GitHub Releases

Download the tarball for your platform from the [GitHub Releases](https://github.com/wltu/agent-capy/releases) page, verify its checksum against `SHA256SUMS.txt`, and place `capy` (and optionally `capy-eval`) on your `PATH`:

```sh
# Example: macOS Apple Silicon (replace v1.0.0 and target as needed)
curl -LO https://github.com/wltu/agent-capy/releases/download/v1.0.0/agent-capy-v1.0.0-aarch64-apple-darwin.tar.gz
tar -xzf agent-capy-v1.0.0-aarch64-apple-darwin.tar.gz
install -m 755 agent-capy-v1.0.0-aarch64-apple-darwin/capy /usr/local/bin/capy
```

> **macOS note:** If you download the tarball through a browser instead of `curl`, macOS may quarantine the unsigned binary. Clear the quarantine attribute with `xattr -d com.apple.quarantine /usr/local/bin/capy` if Gatekeeper blocks launch.

### Option 2: Build from source

Needs Rust (`cargo`):

```sh
cargo install --path .
```

### Day 0: Run `capy`

Just run `capy` in any project directory (the current directory is the project root). On your first run, `capy` opens an interactive **Setup Wizard** inside the TUI that detects local Ollama models, configures cloud providers, tests connectivity, and writes `~/.config/capy/config.toml` (with any saved API keys isolated in a mode-`0600` `~/.config/capy/credentials.toml`, while environment variables always take priority).

```sh
# Interactive capybara TUI (runs first-run setup wizard if unconfigured)
capy
capy --no-tui                                     # plain reedline REPL
capy --ascii                                      # pure 7-bit ASCII mode (SSH-safe)

# Temporary per-invocation overrides (take priority without editing config.toml)
capy --provider anthropic --model claude-sonnet-4-6
capy --continue                                   # resume latest session for this project
capy --resume "auth-refactor"                     # resume by session name or ID prefix
```

### Daily Interactive Workflows (Slash Commands)

Type `/` as the first character of your input to open the searchable slash-command menu (`Tab` completes, `Enter` executes):

| Command | Purpose |
| --- | --- |
| `/setup` | Open the full 9-tab settings editor (Providers, Pricing, General/Theme, Profiles, Roles, Run, Sandbox, Permissions, MCP) |
| `/model [provider:model] [--global]` | Switch provider/model live without losing chat history (saved per-folder by default; `--global` / `Ctrl+G` updates global default) |
| `/theme [name]` | Preview and pick a color palette (`capy`, `tokyo-night`, `gruvbox`, `catppuccin`, `nord`, `light`, `mono`, `custom`) |
| `/sessions [chain <id>]` | Browse, resume (`Enter`), or rename (`Ctrl+R`) saved sessions for this project |
| `/rename <name>` | Give the active session a friendly name (shown in the status bar and searchable via `/resume`) |
| `/resume <name-or-id>` · `/continue` | Switch to a saved session by name/prefix or resume the latest session |
| `/new` · `/clear` | Start a fresh session |
| `/compact` | Compact conversation context on demand |
| `/plan <goal> [--force]` | Plan durable project memory (`.capy/spec.md`, `features.json`, `verify.toml`, `progress.md`) with interactive Plan Review modal |
| `/features` | Open the interactive feature board (`Enter` works a feature, `r` starts `/run`) |
| `/feature [id]` | Run one guarded Generator (+ optional Evaluator) session on the next or specified feature |
| `/run [goal \| resume] [opts]` | Launch a crash-resumable multi-feature autonomous run in the live Run Dashboard and return to chat on completion |
| `/usage` · `/config` · `/doctor` | Inspect token/USD usage, effective merged config, or run connectivity & sandbox diagnostics |
| `/mcp` · `/sandbox` · `/permissions` | Inspect connected MCP servers/tools, active OS sandbox rules, and effective permission policy |
| `/ide [status \| target \| install <vscode\|cursor\|zed> \| live <on\|off>]` | Install, target, or inspect IDE code-selection bridge (`Cmd+Shift+L` / live highlight chips) |
| `/clear-context` | Remove all pinned IDE code-selection context chips above the input box |
| `/copy [code \| all \| <n>]` | Copy the last reply, last fenced code block, full transcript, or Nth-latest reply (`Alt+Y` copies the last reply) |
| `/reasoning` · `/help [cmd]` · `/exit` | Toggle reasoning display, view command help, or quit |

In interactive TUI mode, streaming Markdown/reasoning, scrollable diff approvals (`y`/`n`/`Esc`/`a`/`Ctrl-C`, scroll with `j`/`k`/`PgUp`/`PgDn` or mouse wheel), drag-to-copy inside the conversation pane (`--no-mouse` disables mouse capture; `Alt+Y` or `/copy` copies cleanly), live tool activity (`F2`/`Alt+T`), IDE selection chips (`Cmd+Shift+L` in VS Code/Cursor/Zed, `Ctrl+X` to remove last chip), word delete (`Cmd+Delete`, `Option+Delete`, `Ctrl+W`, `Ctrl+U`), `Ctrl-D` / double `Ctrl-C` exit, and the capybara bath-level context meter run in a panic-safe alternate screen (diagnostic logs go to `$XDG_DATA_HOME/capy/logs/tui.log`).

## Headless mode (`-p` / `--print`)

One-shot execution requires `-p` / `--print`. Headless mode never opens the TUI/REPL, never enters raw terminal mode, and never prompts on stdin. Any tool call that would ask is **denied automatically** unless allowed by config (`allow_run`, `allow_bash`) or `--allow-writes` (which allows `write_file`/`edit_file` while keeping `deny_*` rules and `PathGuard` strictly enforced).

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

## Eval suite (`capy-eval`)

The eval harness ships as a dedicated `capy-eval` binary (isolated from `capy --help`). It runs the cheat-proof fixture tasks in `evals/suite/`, `evals/resets/`, and `evals/long_runs/` sequentially against the real `capy` binary (`-p --output-format stream-json`). Each trial copies `repo/` into a fresh `TempDir` (never modifying the fixture), injects hidden grading tests from `check/` *after* `capy` exits, tags malformed tool calls across all 5 categories (`bad_json`, `unknown_tool`, `schema_mismatch`, `faked_call`, `truncated`), writes JSONL results under `evals/results/`, prints a ready-to-paste `3a. Go/no-go data` markdown row, and automatically compares against the previous run in the same directory.

```sh
# Run the full 6-task suite (3 sequential trials/task at temperature 0.0) and require >= 75% pass rate
capy-eval --runs 3 --temperature 0.0 --threshold 75

# Run a single task with explicit model/provider
capy-eval --task tally-bug --runs 1 --model qwen3.8-27b

# Compare any two saved JSONL runs offline (no model or provider required)
capy-eval compare evals/results/<baseline>.jsonl evals/results/<current>.jsonl
```

Recorded gate evaluation reports live under [`evals/`](evals/): [`gate1`](evals/gate1.md) · [`gate2`](evals/gate2.md) · [`gate3`](evals/gate3.md) · [`gate4`](evals/gate4.md) · [`gate5`](evals/gate5.md) · [`gate6`](evals/gate6.md) · [`gate7`](evals/gate7.md) · [`gate8`](evals/gate8.md) · [`gate9`](evals/gate9.md) · [`gate10`](evals/gate10.md) · [`gate11`](evals/gate11.md) · [`gate12`](evals/gate12.md).

### External benchmarks (Terminal-Bench & SWE-bench)

External Harbor-based harness comparisons (`capy` vs. `pi` and `opencode-v2` across 163 unique tasks / 489 trials on `deepseek/deepseek-v4.1-flash-1214`) live under [`benchmarks/`](benchmarks/README.md). In the latest run ([`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)), `capy` completed all 163 tasks with **0 exceptions**, scoring **47/50 (94.0%)** on SWE-bench Verified, **47/50 (94.0%)** on SWE-bench Multilingual, and **20/63 (31.7%)** on Terminal-Bench CPU-only (**114/163 = 69.9%** overall).

## CLI reference (`capy`)

| Flag | Default | Purpose |
| --- | --- | --- |
| `-p, --print` | `false` | Headless mode: no prompts, no TUI/REPL, deny-by-default permissions, quiet stderr (required for one-shot prompts and `-p "/..."` workflows) |
| `--output-format` | `text` | Headless output format: `text`, `json`, or `stream-json` (requires `-p`) |
| `--allow-writes` | `false` | Allow `write_file` and `edit_file` without prompting (`deny_*` rules and `PathGuard` still win) |
| `--dangerously-allow-all` | `false` | Auto-allow file writes, `run`, and `bash` in headless `-p` mode (for disposable containers; explicit deny rules and `PathGuard` still win) |
| `--allow-outside-root` | `false` | Allow file tools to read/write paths outside the canonicalized project root (for disposable benchmark containers; requires `-p`, explicit deny rules still win) |
| `--codeintel` | *(config)* | Override code intelligence mode: `off`, `treesitter`, or `full` (`treesitter`/`full` force activation regardless of `min_files`) |
| `--attempts` | `1` | Run `N` parallel worktree attempts in `-p` mode (with `--check`, `--model-judge`, `--apply`, `--concurrency`, `--model-concurrency`) |
| `--isolation` | *(config)* | Isolation mode override for `/run`: `auto`, `cow`, or `microvm` |
| `--overlay <PATH>` | | Load a `capy-eval` tuning overlay TOML |
| `--trust-wasm <NAME=SHA256>` | | Pre-approve a WASM tool digest non-interactively |
| `--trust` | `false` | Trust `.capy/verify.toml` and `.capy/features.json` non-interactively (requires `-p`) |
| `--dry-run` | `false` | Print the provider request JSON (including discovered MCP tool schemas) without calling the model (requires `-p`) |
| `-c, --continue` | | Resume the most recent saved session for this project |
| `--resume <NAME_OR_ID>` | | Resume a specific saved session by name, full ID, or unique prefix |
| `--provider` | `ollama` | Provider override: `ollama`, `anthropic`, `openai`, `gemini`, or `capy-infer` |
| `-m, --model` | *(config)* | Model name override (takes priority over saved config without mutating files) |
| `-e, --endpoint` | *(per provider)* | Provider API base URL override |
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

## Configuration

Settings merge in precedence order: built-in defaults → user config → project `.capy/config.toml` → per-folder preferences (`$XDG_DATA_HOME/capy/projects/<project-key>.toml`, skipped when `--config` is passed) → CLI flags.

- **User config (macOS & Linux):** `$XDG_CONFIG_HOME/capy/config.toml`, falling back to `~/.config/capy/config.toml`. Edits made via `/setup` or `/theme` use `toml_edit` to preserve existing comments and formatting.
- **Secrets:** Environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) always win. Optional saved keys from `/setup` are stored in a dedicated mode-`0600` `~/.config/capy/credentials.toml` (never in `config.toml`; putting `api_key` in `config.toml` is rejected, and `Debug` output redacts all secrets).
- **Model catalog:** Pricing and context windows auto-refresh daily in the background from `https://models.dev/api.json` (cached in `$XDG_DATA_HOME/capy/catalog.json`, with bundled offline fallback); explicit `[pricing.*]` and `[profiles.*]` in user config always take precedence.
- **Project config:** `<project_root>/.capy/config.toml`. `provider`, `endpoint`, `providers.*.endpoint`, `providers.*.max_tokens`, `pricing`, `mcp_servers`, `load_agents_md`, `context_window`, `reserve_output_tokens`, `compact_threshold_pct`, `context_strategy`, `max_resets`, `profiles`, `roles`, `v2`, `run`, `sandbox`, `theme`, `theme_colors`, `permissions.allow_run`, and `permissions.allow_bash` are rejected in project config so untrusted repositories cannot redirect API keys, switch to paid providers, spawn arbitrary MCP binaries, weaken sandbox/role/theme settings, bypass context limits, or grant command execution.

```toml
provider = "ollama"                   # "ollama" | "anthropic" | "openai" | "gemini"; user config / CLI only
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

[providers.anthropic]
model = "claude-sonnet-4-6"
# endpoint = "https://api.anthropic.com/v1"
# max_tokens = 4096                   # defaults to effective_reserve_output_tokens()

[providers.openai]
model = "gpt-4o"

[providers.gemini]
model = "gemini-2.5-pro"

[pricing."claude-sonnet-4-6"]         # exact match first, then longest prefix; USD shown only when priced
input_per_million = 3.0
output_per_million = 15.0

[mcp_servers.docs]                    # user config only; stderr logs to $XDG_DATA_HOME/capy/logs/mcp-docs.log
command = "npx"
args = ["-y", "@modelcontextprotocol/server-everything"]
env = { LOG_LEVEL = "warn" }

[permissions]
allow_run = [["cargo", "test"]]       # exact argv (optional trailing "*"); user config only
deny_run = [["git", "push", "*"]]
allow_bash = ["echo hi"]              # exact command, no shell metacharacters; user config only
deny_bash = ["rm -rf"]                # substring deny rule
deny_tools = []                       # tool names to deny outright (including e.g. "mcp__docs__delete")
deny_paths = []                       # extra globs added to built-in secret-path denies
```

`[permissions]` lists union across user and project layers, and **deny always beats allow, `--allow-writes`, and session approvals**. `allow_run` entries must name a specific program (not `"*"`).

## Workspace & feature flags

`agent-capy` is organized as a Cargo workspace with a strictly one-way dependency graph (`capy` → adapter crates → `capy-core`):

- **Root (`agent-capy` / `capy` & `capy-eval` binaries):** CLI argument parsing (`src/main.rs`), exit-code classification (`src/exit.rs`), terminal rendering (`src/cli.rs`), interactive REPL (`src/repl.rs`), TUI driver (`src/tui.rs`), setup & diagnostics (`src/setup.rs`, `src/diagnostics.rs`), IDE socket bridge (`src/ide.rs`, `editors/vscode/`), project-memory & long-run drivers (`src/project.rs`, `src/run.rs`), headless text/JSON/NDJSON runner (`src/headless.rs`), and the standalone `capy-eval` binary (`src/bin/capy_eval.rs`, `src/eval/`).
- **`crates/capy-core`:** `Message`, `Provider`, `Tool`, and `Sandbox` traits, `Registry`, `agent` loop (`AgentEvent`, `MalformedKind`, parallel read-only dispatch), `ContextManager`, `Policy`, `SessionWriter`, `AppConfig`, `Prompts`, and terminal text sanitization (zero `reqwest`, `rmcp`, `clap`, `ratatui`, or `landlock`).
- **`crates/capy-tools`:** 8 built-in tools (`read_file`, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash`, `todo_write`), sandboxed command executor (`exec.rs`), `PathGuard`, and `AGENTS.md` loader.
- **`crates/capy-providers`:** Shared `sse` parser, Ollama OpenAI-compatible client (with feature-gated `openai` and `capy-infer` UDS/HTTP support), feature-gated native `anthropic`, and feature-gated native `gemini`.
- **`crates/capy-codeintel`:** Tree-sitter symbol indexing, PageRank repo map, live watcher, and LSP integration (`outline`, `find_definition`, `find_references`, post-edit diagnostics).
- **`crates/capy-replay`:** Offline session replay and git/CoW checkpoint `/undo`, `/redo`, and `/fork`.
- **`crates/capy-wasm` & `crates/capy-wasm-sdk`:** Capability-sandboxed WASI Preview 2 WebAssembly tool host and guest SDK.
- **`crates/capy-eval`:** Statistical evaluation, dataset split, and tuning overlay engine behind `capy-eval`.
- **`crates/capy-mcp`:** `rmcp` stdio client, `McpTool` adapter, and `McpManager` lifecycle handler.
- **`crates/capy-harness`:** Durable project memory (`features.json`, `verify.toml`, `progress.md`, tamper guard), `handoff.json` resets, Planner/Generator/Evaluator roles, sprint contracts, parallel worktree runner, stub scanner, and crash-resumable `RunController` (`RunEvent`).
- **`crates/capy-sandbox` & `crates/capy-vm-agent`:** OS-level command isolation via macOS `/usr/bin/sandbox-exec` (Seatbelt), Linux Landlock/NetNS/cgroups v2, egress proxy, CoW workspaces, and Firecracker / Apple VZ microVMs (with excluded guest agent `crates/capy-vm-agent`).
- **`crates/capy-infer`:** Excluded standalone Apple Silicon MLX inference daemon with RadixAttention, disk KV cache, `llguidance` grammar, and speculative decoding.
- **`crates/capy-tui`:** Pure-consumer `ratatui` interface (panic-safe terminal guard, streaming Markdown conversation, drag-to-copy & `/copy`, scrollable diff approval modal, stacked tool activity strip, live `/run` dashboard, original capybara mascot & bath-level context meter).

Optional Cargo features (`default = ["openai", "anthropic", "gemini", "capy-infer", "mcp", "sandbox", "tui", "codeintel", "wasm"]`):

```sh
cargo build                                              # full stack (all providers, codeintel, WASM, MCP, OS sandbox, TUI)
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

- **Read-only (default `Allow`):** `read_file` (line-numbered UTF-8 paging plus multimodal PNG/JPEG/GIF/WebP images), `glob`, and `grep` (gitignore-aware, capped, confined by `PathGuard`).
- **Path protection:** `PathGuard` confines all five file tools to the canonicalized project root (blocking `..`, outside symlinks, and symlink loops; relaxable in disposable containers via `--allow-outside-root`) and denies sensitive paths by default (`.git`, `.git/**`, `.env`, `.env.*`, `**/.env`, `**/.env.*`, `**/*.pem`, `**/*.key`, plus `permissions.deny_paths`).
- **Commands (`run` and `bash`, default `Ask`):** Prefer shell-free `run` (`program` + `args`) so exact `allow_run` rules stay safe against metacharacter injection; `bash` is never auto-allowed when a command contains shell control syntax (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`, `\n`, `\r`). Prompts show `Approve? [y/N/a]` (`a` / `always` allows that exact command for the current session only).
- **Edits (`write_file` and `edit_file`, default `Ask`):** Show a context-limited unified diff and refuse outside-project, denied, binary, and ambiguous/missing `edit_file` matches *before* prompting. Prompts show `Approve? [y/N]` (or auto-allow when `--allow-writes` is passed).
- **MCP tools (`mcp__<server>__<tool>`, default `Ask`):** Supports `stdio`, `sse`, and `streamable-http` transports; names sanitized to `^[a-zA-Z0-9_-]{1,64}$`, descriptions capped and labeled `[MCP server: <name>]`, server stderr redirected to `$XDG_DATA_HOME/capy/logs/mcp-<name>.log`, calls bounded by `timeout_secs`, and server crashes return a `ToolError` without terminating `capy`.

## Known limits

- **Platforms:** Supports macOS and Linux (Windows is not yet supported).
- `/run` defaults to 1 hour attended (up to 4h with `--allow-long-run`); unattended multi-hour runs (`--yolo`, up to 24h) require verified isolation (`--isolation microvm` or full Linux CoW + NetNS + `cgroups v2`) plus an explicit budget flag, and changes return via `capy apply` after human review. See [docs/threat-model.md](docs/threat-model.md).
- Commands and MCP tool calls time out after 30 seconds by default (commands are killed along with their Unix process group via `libc::kill` and return any captured partial stdout/stderr, configurable via `timeout_secs` or `--timeout`), and commands have no stdin.
- Command output keeps a 12 KB head + 20 KB tail per stream (`read_file` uses 32 KB line-numbered paging or up to 5 MiB raster images; MCP tool results are capped at `READ_LIMIT`).
- Session `a` (always) approvals apply only to the current process (they are not persisted across `--continue` / `--resume`).

## Security & Changelog

- Security model and vulnerability reporting: [SECURITY.md](SECURITY.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)

## License

MIT
