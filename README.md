# agent-capy

[![CI](https://github.com/wltu/agent-capy/actions/workflows/ci.yml/badge.svg)](https://github.com/wltu/agent-capy/actions/workflows/ci.yml)

A terminal AI coding agent in Rust, shipped as one binary from a modular Cargo workspace. It runs local models (Ollama) or cloud models (Anthropic Claude, OpenAI ChatGPT, Google Gemini) through a tool-use loop to read, edit, and run code, asks before risky actions in interactive mode, runs scriptable deny-by-default headless pipelines (`-p` with versioned `json` and `stream-json` output), and measures itself with a cheat-proof multi-run `capy eval` suite.

## Status

**v2 complete (Phase 12 / Gate 12 passed).** `capy` runs across four providers behind a shared `Provider` trait (**Ollama**, **OpenAI / ChatGPT**, **Anthropic / Claude**, and native **Google Gemini**) with shared SSE streaming, `--temperature` control, and config-driven USD cost tracking; splits cleanly into an 8-crate Cargo workspace (`capy`, `capy-core`, `capy-tools`, `capy-providers`, `capy-mcp`, `capy-harness`, `capy-sandbox`, `capy-tui`) with optional feature flags (`openai`, `anthropic`, `gemini`, `mcp`, `sandbox`, `tui` — `--no-default-features` is strictly local Ollama only); exposes seven built-in tools (`read_file`, `run`, `bash`, `glob`, `grep`, `write_file`, `edit_file`) plus stdio MCP tools (`mcp__<server>__<tool>`) behind a single `Policy` choke point, unified `PathGuard`, and OS-level kernel sandboxing (macOS Seatbelt / Linux Landlock); supports multi-session project memory (`capy init`), structured context resets with session chains, Planner/Generator/Evaluator roles with sprint contracts and parallel read-only tool dispatch, crash-resumable multi-feature `capy run` orchestration with budgets and stall rollback, an interactive `ratatui` capybara TUI (`--no-tui` preserves the plain `reedline` REPL), non-interactive headless pipelines (`-p`, `--output-format text|json|stream-json`, `--allow-writes`, typed exit codes), and a cheat-proof eval runner (`capy eval`, `capy eval compare`). Gate evaluations: [`evals/gate1.md`](evals/gate1.md) · [`evals/gate2.md`](evals/gate2.md) · [`evals/gate3.md`](evals/gate3.md) · [`evals/gate4.md`](evals/gate4.md) · [`evals/gate5.md`](evals/gate5.md) · [`evals/gate6.md`](evals/gate6.md) · [`evals/gate7.md`](evals/gate7.md) · [`evals/gate8.md`](evals/gate8.md) · [`evals/gate9.md`](evals/gate9.md) · [`evals/gate10.md`](evals/gate10.md) · [`evals/gate11.md`](evals/gate11.md) · [`evals/gate12.md`](evals/gate12.md).

v1 & v2 roadmap:

- [x] Single model call to a local model (Ollama) & agent loop with tool use
- [x] Built-in tools (`read_file`, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash`), `Policy` choke point, `PathGuard`, and session always-allow
- [x] Multi-provider support (Ollama, OpenAI/ChatGPT, Anthropic/Claude, Google Gemini) behind a shared `Provider` trait
- [x] Streaming output (text, reasoning, and tool calls), interactive REPL, saved/resumable sessions, and two-stage context compaction
- [x] MCP client support (stdio via `rmcp`, behind `Policy`) and headless mode (`-p`, versioned `json`/`stream-json`, `capy eval`)
- [x] Durable project memory (`capy init`, `.capy/features.json`, `.capy/verify.toml`, tamper guard, one-feature-per-session)
- [x] Structured context resets (`.capy/handoff.json`, model profiles, session chains, early wrap-up detection)
- [x] Multi-agent roles (Planner / Generator / Evaluator), sprint contracts, stub detection, and parallel read-only tool execution
- [x] Long-running `capy run` controller with crash-safe `.capy/run.json` resume, wall-clock/token/cost budgets, stall rollback, and run reports
- [x] OS-level command sandboxing (`capy-sandbox`: macOS Seatbelt + Linux Landlock, read-only `.git`/`.capy/`, default-off network)
- [x] Full-screen `ratatui` capybara TUI (`capy-tui`) with scrollable diff approval modal, live `capy run` dashboard, bath-level context meter, and `--no-tui` fallback

## Quickstart

Needs Rust (`cargo`) and either a running [Ollama](https://ollama.com) server (for example, `ollama pull qwen3.8-27b`) or an API key for Anthropic, OpenAI, or Gemini exported in your shell.

```sh
cargo install --path .
```

Minimal `~/.config/capy/config.toml` for local Ollama (so you don't need to pass `--model` every time):

```toml
provider = "ollama"
endpoint = "http://localhost:11434/v1"
model = "qwen3.8-27b"
```

Run `capy` in any project directory (the current directory is the project root):

```sh
# Interactive capybara TUI (Ctrl-C cancels a turn, Ctrl-D exits; use --no-tui for plain REPL)
capy
capy --no-tui                                     # plain reedline REPL
capy --ascii                                      # pure 7-bit ASCII mode (SSH-safe)

# Multi-feature autonomous run with live TUI dashboard (or add --no-tui)
capy run "Build a CLI that summarizes CSV files"
capy run --resume

# One-shot interactive mode
capy "what does this repo do?"

# Cloud providers (API keys come strictly from env vars, never config.toml)
export ANTHROPIC_API_KEY="sk-ant-..."
capy --provider anthropic --model claude-sonnet-4-6 "explain src/main.rs"

export OPENAI_API_KEY="sk-..."
capy --provider openai --model gpt-4o "explain src/main.rs"

export GEMINI_API_KEY="AIza..."
capy --provider gemini --model gemini-2.5-pro "explain src/main.rs"

# Sessions
capy sessions                                     # list saved sessions for this project
capy --continue                                   # resume the latest session in the REPL
capy --resume <id-prefix> "follow up"             # resume a specific session with a follow-up task
```

In interactive TUI mode, streaming text/reasoning, scrollable diff approvals (`y`/`n`/`Esc`/`a`/`Ctrl-C`, scroll with `j`/`k`/`PgUp`/`PgDn`), live tool activity (`F2`/`Alt+T`), reasoning toggle (`Alt+R`/`/reasoning`), and the capybara bath-level context meter run in a panic-safe alternate screen (diagnostic logs go to `$XDG_DATA_HOME/capy/logs/tui.log`). Pass `--no-tui` for the plain `reedline` REPL. In both interactive modes, `/clear` starts a fresh session, `/usage` shows cumulative tokens/cost and context fullness, and `/exit` or `/quit` (or Ctrl-D) exits.

## Headless mode (`-p` / `--print`)

Headless mode never opens the REPL, never enters raw terminal mode, and never prompts on stdin. Any tool call that would ask is **denied automatically** unless allowed by config (`allow_run`, `allow_bash`) or `--allow-writes` (which allows `write_file`/`edit_file` while keeping `deny_*` rules and `PathGuard` strictly enforced).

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

# Multi-step scripted pipeline using saved sessions
capy -p "read Cargo.toml"
capy -p --continue "now list the workspace crates"
```

- When `<task>` is passed with `-p`, stdin is ignored (so CI jobs with an open pipe never hang). When `<task>` is omitted, `-p` reads piped stdin (rejecting empty stdin or a TTY with exit code `2`).
- In `json` and `stream-json` modes, stdout is strictly valid JSON/NDJSON on both success and failure (including startup/config errors), and stderr stays quiet so scripts never mix streams.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Runtime, provider, I/O, or empty-reply error (also `capy eval --threshold` miss) |
| `2` | CLI usage, config parse/validation, missing API key, disabled feature, unknown/ambiguous session ID, or empty headless prompt |
| `3` | Stopped at `--max-turns` without a final answer |
| `130` | Cancelled via `SIGINT` (Ctrl-C) |

## Eval suite (`capy eval`)

`capy eval` runs the 6 cheat-proof fixture tasks in `evals/suite/` (5 zero-dependency Rust crates + 1 stdlib Python `unittest` repo) sequentially against the real `capy` binary (`-p --output-format stream-json`). Each trial copies `repo/` into a fresh `TempDir` (never modifying the fixture), injects hidden grading tests from `check/` *after* `capy` exits, tags malformed tool calls across all 5 categories (`bad_json`, `unknown_tool`, `schema_mismatch`, `faked_call`, `truncated`), writes JSONL results under `evals/results/`, prints a ready-to-paste `3a. Go/no-go data` markdown row, and automatically compares against the previous run in the same directory.

```sh
# Run the full 6-task suite (3 sequential trials/task at temperature 0.0) and require >= 75% pass rate
capy eval --runs 3 --temperature 0.0 --threshold 75

# Run a single task with explicit model/provider
capy eval --task tally-bug --runs 1 --model qwen3.8-27b

# Compare any two saved JSONL runs offline (no model or provider required)
capy eval compare evals/results/<baseline>.jsonl evals/results/<current>.jsonl
```

## CLI reference

| Flag / Command | Default | |
| --- | --- | --- |
| `init` | | Initialize durable project memory (`.capy/features.json`, `verify.toml`, `progress.md`) |
| `run` | | Drive a crash-resumable multi-feature long run (`--resume`, `--max-duration`, `--max-tokens`, `--max-cost-usd`, `--no-tui`, `--ascii`, `--mouse`, `--no-sandbox`) |
| `sessions` | | List saved sessions for the current project (or `--chain <ID>` to inspect a reset chain) |
| `eval` | | Run the eval suite (`--suite`, `--task`, `--runs`, `--temperature`, `--max-turns`, `--trial-timeout`, `--threshold`, `--out`, `--baseline`, `--provider`, `--endpoint`, `--model`, `--config`) |
| `eval compare <BASE> <CURR>` | | Compare two saved eval JSONL runs offline |
| `--no-tui` | `false` | Disable the full-screen `ratatui` TUI and fall back to the plain `reedline` REPL (or line output for `capy run`) |
| `--ascii` | `false` | Force pure 7-bit ASCII borders and mascot frames in the TUI (also auto-enabled for `TERM=dumb`) |
| `--mouse` | `false` | Enable mouse-wheel scrolling in the TUI (off by default so native terminal text selection works) |
| `--no-sandbox` | `false` | Disable OS-level Seatbelt / Landlock command sandboxing |
| `--provider` | `ollama` | Model provider: `ollama`, `anthropic`, `openai`, or `gemini` |
| `-e, --endpoint` | *(per provider)* | Override provider API base URL |
| `-m, --model` | *(required)* | Model name (required here or in config) |
| `--max-turns` | `20` | Model calls before giving up (exit `3`) |
| `--timeout` | `30` | Command and MCP tool timeout in seconds |
| `--temperature` | *(provider default)* | Sampling temperature forwarded to the provider (`0.0..=2.0`) |
| `-p, --print` | `false` | Headless mode: no prompts, no REPL, deny-by-default permissions, quiet stderr |
| `--allow-writes` | `false` | Allow `write_file` and `edit_file` without prompting (`deny_*` rules and `PathGuard` still win) |
| `--output-format` | `text` | Headless output format: `text`, `json`, or `stream-json` (`json`/`stream-json` require `-p`) |
| `--show-reasoning` | `true` | Pass `--show-reasoning=false` to hide reasoning on stderr |
| `--load-agents-md` | `true` | Pass `--load-agents-md=false` to skip loading project `AGENTS.md` |
| `--context-window` | `32768` | Model context window in tokens (minimum `1024`) |
| `--reserve-output` | `min(4096, window/4)` | Output tokens reserved inside the context window (also default `max_tokens` for cloud providers) |
| `-c, --continue` | | Resume the most recent saved session for this project |
| `--resume <ID>` | | Resume a specific saved session by full ID or unique prefix |
| `--config` | | Path to a user config TOML file (replaces `~/.config/capy/config.toml`) |
| `--dry-run` | | Print the provider request JSON (including discovered MCP tool schemas) and exit without creating a session file (requires `<task>`) |

## Configuration

Settings merge in precedence order: built-in defaults → user config → project `.capy/config.toml` → CLI flags.

- **User config (macOS & Linux):** `$XDG_CONFIG_HOME/capy/config.toml`, falling back to `~/.config/capy/config.toml`.
- **Project config:** `<project_root>/.capy/config.toml`. `provider`, `endpoint`, `providers.*.endpoint`, `providers.*.max_tokens`, `pricing`, `mcp_servers`, `load_agents_md`, `context_window`, `reserve_output_tokens`, `compact_threshold_pct`, `permissions.allow_run`, and `permissions.allow_bash` are rejected in project config so untrusted repositories cannot redirect API keys, switch to paid providers, spawn arbitrary MCP binaries, bypass context limits, or grant command execution.
- **Secrets:** API keys are read **only** from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `GEMINI_API_KEY`. Putting `api_key` in TOML is rejected by `deny_unknown_fields`, and provider `Debug` implementations redact keys to `[REDACTED]`.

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

- **Root (`agent-capy` / `capy` binary):** CLI argument parsing (`src/main.rs`), exit-code classification (`src/exit.rs`), terminal rendering (`src/cli.rs`), interactive REPL (`src/repl.rs`), TUI driver (`src/tui.rs`), project-memory & long-run drivers (`src/project.rs`, `src/run.rs`), headless text/JSON/NDJSON runner (`src/headless.rs`), and eval runner + regression comparison (`src/eval/`).
- **`crates/capy-core`:** `Message`, `Provider`, `Tool`, and `Sandbox` traits, `Registry`, `agent` loop (`AgentEvent`, `MalformedKind`, parallel read-only dispatch), `ContextManager`, `Policy`, `SessionWriter`, `AppConfig`, `Prompts`, and terminal text sanitization (zero `reqwest`, `rmcp`, `clap`, `ratatui`, or `landlock`).
- **`crates/capy-tools`:** 7 built-in tools, sandboxed command executor (`exec.rs`), `PathGuard`, and `AGENTS.md` loader.
- **`crates/capy-providers`:** Shared `sse` parser, Ollama OpenAI-compatible client (with feature-gated `openai` support), feature-gated native `anthropic`, and feature-gated native `gemini`.
- **`crates/capy-mcp`:** `rmcp` stdio client, `McpTool` adapter, and `McpManager` lifecycle handler.
- **`crates/capy-harness`:** Durable project memory (`features.json`, `verify.toml`, `progress.md`, tamper guard), `handoff.json` resets, Planner/Generator/Evaluator roles, sprint contracts, stub scanner, and crash-resumable `RunController` (`RunEvent`).
- **`crates/capy-sandbox`:** OS-level command isolation via macOS `/usr/bin/sandbox-exec` (Seatbelt) and Linux Landlock.
- **`crates/capy-tui`:** Pure-consumer `ratatui` interface (panic-safe terminal guard, streaming conversation, scrollable diff approval modal, tool activity pane, live `capy run` dashboard, original capybara mascot & bath-level context meter).

Optional Cargo features (`default = ["openai", "anthropic", "gemini", "mcp", "sandbox", "tui"]`):

```sh
cargo build                                              # full stack (all providers, MCP, OS sandbox, TUI)
cargo build --no-default-features                        # strictly local-only build (Ollama + plain REPL; omits cloud, MCP, sandbox, TUI)
cargo build --no-default-features --features openai      # Ollama + OpenAI
cargo build --no-default-features --features anthropic   # Ollama + Anthropic
cargo build --no-default-features --features gemini      # Ollama + Gemini
cargo build --no-default-features --features mcp         # Ollama + MCP
cargo build --no-default-features --features sandbox     # Ollama + OS sandbox
cargo build --no-default-features --features tui         # Ollama + capybara TUI
```

## Prompt overrides, `AGENTS.md`, sessions & compaction

- **Prompt overrides:** Built-in prompts live in `crates/capy-core/prompts/` (`system.md`, `compact.md`, `tools/<name>.md`). Place overrides under `$XDG_CONFIG_HOME/capy/prompts/` (or `~/.config/capy/prompts/`). Project `.capy/prompts/` directories are ignored.
- **`AGENTS.md`:** If `<project_root>/AGENTS.md` is a regular UTF-8 file inside the canonicalized project root, `capy` appends it after core safety rules inside a fenced `<project_instructions path="AGENTS.md">` block (capped at 16 KB).
- **Sessions:** Non-dry-run sessions (interactive and headless) are logged as append-only, per-line-flushed JSONL under `$XDG_DATA_HOME/capy/sessions/<project-key>/<uuidv7>.jsonl`. Truncated lines from `kill -9` are skipped with a warning and cleaned before appending; interrupted tool calls are repaired on `--continue` / `--resume`.
- **Two-stage compaction:** When anchored token estimates cross `compact_threshold_pct` of usable input (`context_window - reserve_output_tokens`), Stage 1 elides bulky old tool outputs (keeping raw JSONL intact), and Stage 2 summarizes older turns with `prompts/compact.md` at safe turn boundaries while persisting a `compaction` checkpoint.

## Tools & approval

Every tool call passes through a single `Policy` choke point before execution; unknown or external tools fail closed to `Ask` (or `Deny` in `-p` headless mode).

- **Read-only (default `Allow`):** `read_file` (with `offset`/`limit` paging), `glob`, and `grep` (gitignore-aware, capped, confined by `PathGuard`).
- **Path protection:** `PathGuard` confines all five file tools to the canonicalized project root (blocking `..`, outside symlinks, and symlink loops) and denies sensitive paths by default (`.git`, `.git/**`, `.env`, `.env.*`, `**/.env`, `**/.env.*`, `**/*.pem`, `**/*.key`, plus `permissions.deny_paths`).
- **Commands (`run` and `bash`, default `Ask`):** Prefer shell-free `run` (`program` + `args`) so exact `allow_run` rules stay safe against metacharacter injection; `bash` is never auto-allowed when a command contains shell control syntax (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`, `\n`, `\r`). Prompts show `Approve? [y/N/a]` (`a` / `always` allows that exact command for the current session only).
- **Edits (`write_file` and `edit_file`, default `Ask`):** Show a context-limited unified diff and refuse outside-project, denied, binary, and ambiguous/missing `edit_file` matches *before* prompting. Prompts show `Approve? [y/N]` (or auto-allow when `--allow-writes` is passed).
- **MCP tools (`mcp__<server>__<tool>`, default `Ask`):** Sanitized to `^[a-zA-Z0-9_-]{1,64}$`, descriptions capped and labeled `[MCP server: <name>]`, server stderr redirected to `$XDG_DATA_HOME/capy/logs/mcp-<name>.log`, calls bounded by `timeout_secs`, and server crashes return a `ToolError` without terminating `capy`.

## Known limits

- `capy run` defaults to 1 hour attended (up to 4h with `--allow-long-run`); unattended overnight runs (`--unattended`) remain refused until container/VM isolation (Beyond v2).
- Commands and MCP tool calls time out after 30 seconds by default (commands are killed along with their Unix process group via `libc::kill`, configurable via `timeout_secs` or `--timeout`), and commands have no stdin.
- Command output keeps a 4 KB head + 6 KB tail per stream (`read_file` uses line-numbered paging; MCP tool results are capped at `READ_LIMIT`).
- Session `a` (always) approvals apply only to the current process (they are not persisted across `--continue` / `--resume`).

## License

MIT
