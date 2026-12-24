# agent-capy

[![CI](https://github.com/wltu/agent-capy/actions/workflows/ci.yml/badge.svg)](https://github.com/wltu/agent-capy/actions/workflows/ci.yml)

A terminal AI coding agent in Rust, shipped as one binary from a modular Cargo workspace. It runs local models (Ollama) or cloud models (Anthropic Claude, OpenAI ChatGPT, Google Gemini) through a tool-use loop to read, edit, and run code, and asks before risky actions. Supports external stdio MCP servers, config-driven USD cost tracking, saved resumable sessions, and two-stage context compaction.

## Status

Phase 5 done. `capy` runs across four providers behind a shared `Provider` trait (**Ollama**, **OpenAI / ChatGPT**, **Anthropic / Claude**, and native **Google Gemini**) with shared SSE streaming and per-turn / cumulative USD cost reporting from config; splits cleanly into a 5-crate Cargo workspace (`capy`, `capy-core`, `capy-tools`, `capy-providers`, `capy-mcp`) with optional feature flags (`openai`, `anthropic`, `gemini`, `mcp` — `--no-default-features` is strictly local Ollama only); exposes seven built-in tools (`read_file`, `run`, `bash`, `glob`, `grep`, `write_file`, `edit_file`) plus user-configured stdio MCP tools (`mcp__<server>__<tool>`) behind a single `Policy` choke point and unified `PathGuard`; loads TOML config, user-level prompt overrides, and fenced `AGENTS.md` project instructions; persists append-only crash-safe JSONL sessions (`capy sessions`, `--continue`, `--resume`) with two-stage context compaction; and runs either as an interactive `reedline` REPL (with Ctrl-C turn cancellation) or in one-shot mode. Gate evaluations: [`evals/gate1.md`](evals/gate1.md) · [`evals/gate2.md`](evals/gate2.md) · [`evals/gate3.md`](evals/gate3.md) · [`evals/gate4.md`](evals/gate4.md) · [`evals/gate5.md`](evals/gate5.md).

v1 roadmap:

- [x] Single model call to a local model (Ollama)
- [x] Agent loop with tool use
- [x] Built-in tools: `read_file`, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash`
- [x] Permission prompts, config allow/deny rules, and session always-allow
- [x] Multi-provider support (Ollama, OpenAI/ChatGPT, Anthropic/Claude, Google Gemini) behind a shared `Provider` trait
- [x] Streaming output (text, reasoning, and tool calls)
- [x] Interactive REPL with Ctrl-C cancellation
- [x] Saved, resumable sessions
- [x] Context compaction
- [x] MCP client support (stdio via `rmcp`, behind `Policy`)
- [ ] Headless mode (`--print`, JSON output)

## Try it

Needs Rust and either a running [Ollama](https://ollama.com) server (for example, `ollama pull qwen3.8-27b`) or an API key for Anthropic, OpenAI, or Gemini exported in your shell.

```sh
cargo install --path .
cd some/project

# Local Ollama (default provider)
capy --model qwen3.8-27b                          # interactive REPL (Ctrl-C cancels a turn, Ctrl-D exits)
capy --model qwen3.8-27b "what does this repo do?" # one-shot mode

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

Set `model` (or `[providers.<name>].model`) in a config file (below) to omit `--model`. The directory you start `capy` in is the project root. Answers go to stdout; reasoning, tool calls, diffs, compaction notices, token counts, and USD costs go to stderr. In the REPL, `/clear` resets conversation history and starts a fresh session file, `/usage` shows cumulative tokens/cost and context fullness, and `/exit` or `/quit` (or Ctrl-D) exits.

| Flag / Command | Default | |
| --- | --- | --- |
| `sessions` | | List saved sessions for the current project (does not require `--model` or a provider) |
| `--provider` | `ollama` | Model provider: `ollama`, `anthropic`, `openai`, or `gemini` |
| `-e, --endpoint` | *(per provider)* | Override provider API base URL |
| `-m, --model` | *(required)* | Model name (required here or in config) |
| `--max-turns` | `20` | Model calls before giving up (exit 1) |
| `--timeout` | `30` | Command and MCP tool timeout in seconds |
| `--show-reasoning` | `true` | Pass `--show-reasoning=false` to hide reasoning on stderr |
| `--load-agents-md` | `true` | Pass `--load-agents-md=false` to skip loading project `AGENTS.md` |
| `--context-window` | `32768` | Model context window in tokens (minimum `1024`) |
| `--reserve-output` | `min(4096, window/4)` | Output tokens reserved inside the context window (also default `max_tokens` for cloud providers) |
| `-c, --continue` | | Resume the most recent saved session for this project |
| `--resume <ID>` | | Resume a specific saved session by full ID or unique prefix |
| `--config` | | Path to a user config TOML file (replaces `~/.config/capy/config.toml`) |
| `--dry-run` | | Print the provider request JSON (including discovered MCP tool schemas) and exit without creating a session file (requires `<task>`) |

### Configuration

Settings merge in precedence order: built-in defaults → user config → project `.capy/config.toml` → CLI flags.

- **User config (macOS & Linux):** `$XDG_CONFIG_HOME/capy/config.toml`, falling back to `~/.config/capy/config.toml`.
- **Project config:** `<project_root>/.capy/config.toml`. When present, `capy` prints `→ config: .capy/config.toml` on stderr. `provider`, `endpoint`, `providers.*.endpoint`, `providers.*.max_tokens`, `pricing`, `mcp_servers`, `load_agents_md`, `context_window`, `reserve_output_tokens`, `compact_threshold_pct`, `permissions.allow_run`, and `permissions.allow_bash` are rejected in project config so untrusted repositories cannot redirect API keys, switch to paid cloud providers, raise output token limits or spoof pricing, spawn arbitrary MCP binaries, re-enable repo instructions, bypass local context limits, or grant command execution.
- **Secrets:** API keys are read **only** from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `GEMINI_API_KEY` environment variables. Putting `api_key` in TOML is rejected by `deny_unknown_fields`, and provider `Debug` implementations redact keys to `[REDACTED]`.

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

`[permissions]` lists union across user and project layers, and **deny always beats allow and session approvals**. `allow_run` entries must name a specific program (not `"*"`).

Unknown keys, TOML syntax errors, and invalid values fail immediately on startup; parse errors include the file path, line, and column. Passing `--config <path>` requires that file to exist and replaces the user config layer (project `.capy/config.toml` still applies on top).

### Workspace & feature flags

`agent-capy` is organized as a Cargo workspace with a strictly one-way dependency graph (`capy` → adapter crates → `capy-core`):

- **Root (`agent-capy` / `capy` binary):** CLI argument parsing (`src/main.rs`), terminal rendering (`src/cli.rs`), and interactive REPL (`src/repl.rs`).
- **`crates/capy-core`:** `Message`, `Provider` and `Tool` traits, `Registry`, `agent` loop, `ContextManager`, `Policy`, `SessionWriter`, `AppConfig`, and `Prompts` (zero `reqwest`, `rmcp`, `clap`, concrete tools, or provider implementations).
- **`crates/capy-tools`:** 7 built-in tools, `PathGuard`, and `AGENTS.md` loader.
- **`crates/capy-providers`:** Shared `sse` parser, Ollama OpenAI-compatible client (with feature-gated `openai` support), feature-gated native `anthropic`, and feature-gated native `gemini`.
- **`crates/capy-mcp`:** `rmcp` stdio client, `McpTool` adapter, and `McpManager` lifecycle handler.

Optional Cargo features (`default = ["openai", "anthropic", "gemini", "mcp"]`):

```sh
cargo build                                              # full stack (Ollama, OpenAI, Anthropic, Gemini, MCP)
cargo build --no-default-features                        # strictly local-only build (Ollama only; omits cloud providers & rmcp)
cargo build --no-default-features --features openai      # Ollama + OpenAI
cargo build --no-default-features --features anthropic   # Ollama + Anthropic
cargo build --no-default-features --features gemini      # Ollama + Gemini
cargo build --no-default-features --features mcp         # Ollama + MCP
```

### Prompt overrides & `AGENTS.md`

Built-in prompts live in `crates/capy-core/prompts/` (`system.md`, `compact.md`, and `tools/<name>.md`) and are compiled into the binary as defaults. To customize them without recompiling, place overrides under `$XDG_CONFIG_HOME/capy/prompts/` (or `~/.config/capy/prompts/`). Active overrides are logged on stderr (`→ prompt override: ...`), and empty or unreadable override files fail on startup. Project `.capy/prompts/` directories are ignored to prevent prompt injection from cloned repositories.

If `<project_root>/AGENTS.md` exists as a regular UTF-8 file inside the canonicalized project root (symlinks escaping the repo are ignored), `capy` appends it after core safety rules inside a fenced `<project_instructions path="AGENTS.md">` block (capped at 16 KB) and announces `→ project instructions: AGENTS.md (...)` on stderr.

### Sessions & compaction

- **Storage:** Every non-dry-run session is logged as append-only, per-line-flushed JSONL under `$XDG_DATA_HOME/capy/sessions/<project-key>/<uuidv7>.jsonl` (falling back to `~/.local/share/capy/sessions/`), outside your repository so `git status` stays clean.
- **Crash safety:** Truncated trailing lines (including mid-UTF-8 writes) from `kill -9` are skipped with a warning and cleaned before appending; interrupted tool calls or unanswered prompts are repaired automatically on `--continue` / `--resume`.
- **Two-stage compaction:** When anchored token estimates cross `compact_threshold_pct` of usable input (`context_window - reserve_output_tokens`), Stage 1 elides bulky old tool outputs (keeping recent exchanges and raw JSONL intact), and Stage 2 summarizes older turns with `prompts/compact.md` at safe turn boundaries while preserving the original task, recent tail, and a persisted `compaction` checkpoint for resume.

## Tools & approval

Every tool call passes through a single `Policy` choke point before execution; unknown or external tools fail closed to `Ask`.

- **Read-only (default `Allow`):** `read_file` (with `offset`/`limit` paging), `glob`, and `grep` (gitignore-aware, capped, confined by `PathGuard`).
- **Path protection:** `PathGuard` confines all five file tools to the canonicalized project root (blocking `..`, outside symlinks, and symlink loops) and denies sensitive paths by default (`.git`, `.git/**`, `.env`, `.env.*`, `**/.env`, `**/.env.*`, `**/*.pem`, `**/*.key`, plus `permissions.deny_paths`).
- **Commands (`run` and `bash`, default `Ask`):** Prefer shell-free `run` (`program` + `args`) for routine commands so exact `allow_run` rules stay safe against metacharacter injection; `bash` is never auto-allowed when a command contains shell control syntax (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`, `\n`, `\r`). Prompts show `Approve? [y/N/a]` (`a` / `always` allows that exact command for the current session only).
- **Edits (`write_file` and `edit_file`, default `Ask`):** Show a context-limited unified diff and refuse outside-project, denied, binary, and ambiguous/missing `edit_file` matches *before* prompting. Prompts show `Approve? [y/N]`.
- **MCP tools (`mcp__<server>__<tool>`, default `Ask`):** Validated/sanitized to `^[a-zA-Z0-9_-]{1,64}$` (portable across Claude, ChatGPT, and Gemini), descriptions capped and labeled `[MCP server: <name>]`, server stderr redirected to `$XDG_DATA_HOME/capy/logs/mcp-<name>.log`, calls bounded by `timeout_secs`, and server crashes return a `ToolError` without terminating `capy`. Prompts show `Approve? [y/N]` and honor `permissions.deny_tools`.
- `n`, Enter, Esc, or EOF declines. In the REPL, single-key `crossterm` input lets Ctrl-C cancel immediately during an approval prompt without freezing.

## Known limits

- `bash` can still read or write anything your user can once approved; OS-level sandboxing waits for v2.
- Commands and MCP tool calls time out after 30 seconds by default (commands are killed along with their Unix process group via `libc::kill`, configurable via `timeout_secs` or `--timeout`), and commands have no stdin.
- Command output keeps a 4 KB head + 6 KB tail per stream (`read_file` uses line-numbered paging; MCP tool results are capped at `READ_LIMIT`).
- Session `a` (always) approvals apply only to the current process (they are not persisted across `--continue` / `--resume`).

## License

MIT
