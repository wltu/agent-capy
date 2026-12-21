# agent-capy

[![CI](https://github.com/wltu/agent-capy/actions/workflows/ci.yml/badge.svg)](https://github.com/wltu/agent-capy/actions/workflows/ci.yml)

A terminal AI coding agent in Rust, shipped as one binary. It runs Claude or local models through a tool-use loop to read, edit and run code, and it asks before risky actions. Supports MCP tools, saved sessions and a headless mode for scripts, and is meant to be the base for multi-agent pipelines.

## Status

Phase 4 done. `capy` streams text, reasoning, and tool calls over SSE from Ollama's OpenAI-compatible API, exposes seven native tools (`read_file`, `run`, `bash`, `glob`, `grep`, `write_file`, `edit_file`) behind a single `Policy` choke point and unified `PathGuard`, loads TOML config, user-level prompt overrides, and fenced `AGENTS.md` project instructions, persists append-only crash-safe JSONL sessions (`capy sessions`, `--continue`, `--resume`), tracks cumulative token totals and context fullness with two-stage compaction, isolates commands in Unix process groups with head-and-tail truncation, and runs either as an interactive `reedline` REPL (with multi-turn history and Ctrl-C turn cancellation) or in one-shot mode. Gate evaluations: [`evals/gate1.md`](evals/gate1.md) · [`evals/gate2.md`](evals/gate2.md) · [`evals/gate3.md`](evals/gate3.md) · [`evals/gate4.md`](evals/gate4.md).

v1 roadmap:

- [x] Single model call to a local model (Ollama)
- [x] Agent loop with tool use
- [x] Built-in tools: `read_file`, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash`
- [x] Permission prompts, config allow/deny rules, and session always-allow
- [ ] Anthropic API behind a shared `Provider` trait
- [x] Streaming output (text, reasoning, and tool calls)
- [x] Interactive REPL with Ctrl-C cancellation
- [x] Saved, resumable sessions
- [x] Context compaction
- [ ] MCP client support
- [ ] Headless mode (`--print`, JSON output)

## Try it

Needs Rust and a running [Ollama](https://ollama.com) server with a model pulled (for example, `ollama pull qwen3.8-27b`).

```sh
cargo install --path .
cd some/project
capy --model qwen3.8-27b                          # interactive REPL (Ctrl-C cancels a turn, Ctrl-D exits)
capy --model qwen3.8-27b "what does this repo do?" # one-shot mode
capy sessions                                     # list saved sessions for this project
capy --continue                                   # resume the latest session in the REPL
capy --resume <id-prefix> "follow up"             # resume a specific session with a follow-up task
```

Set `model` in a config file (below) to omit `--model`. The directory you start `capy` in is the project root. Answers go to stdout; reasoning, tool calls, diffs, compaction notices, and token counts go to stderr. In the REPL, `/clear` resets conversation history and starts a fresh session file, `/usage` shows cumulative tokens and context fullness, and `/exit` or `/quit` (or Ctrl-D) exits.

| Flag / Command | Default | |
| --- | --- | --- |
| `sessions` | | List saved sessions for the current project (does not require `--model` or Ollama) |
| `-e, --endpoint` | `http://localhost:11434/v1` | OpenAI-compatible base URL |
| `-m, --model` | *(required)* | Model name (required here or in config) |
| `--max-turns` | `20` | Model calls before giving up (exit 1) |
| `--timeout` | `30` | Command timeout in seconds |
| `--show-reasoning` | `true` | Pass `--show-reasoning=false` to hide reasoning on stderr |
| `--load-agents-md` | `true` | Pass `--load-agents-md=false` to skip loading project `AGENTS.md` |
| `--context-window` | `32768` | Model context window in tokens (minimum `1024`) |
| `--reserve-output` | `min(4096, window/4)` | Output tokens reserved inside the context window |
| `-c, --continue` | | Resume the most recent saved session for this project |
| `--resume <ID>` | | Resume a specific saved session by full ID or unique prefix |
| `--config` | | Path to a user config TOML file (replaces `~/.config/capy/config.toml`) |
| `--dry-run` | | Print the request JSON and exit without creating a session file (requires `<task>`) |

### Configuration

Settings merge in precedence order: built-in defaults → user config → project `.capy/config.toml` → CLI flags.

- **User config (macOS & Linux):** `$XDG_CONFIG_HOME/capy/config.toml`, falling back to `~/.config/capy/config.toml`.
- **Project config:** `<project_root>/.capy/config.toml`. When present, `capy` prints `→ config: .capy/config.toml` on stderr. `endpoint`, `load_agents_md`, `context_window`, `reserve_output_tokens`, `compact_threshold_pct`, `permissions.allow_run`, and `permissions.allow_bash` are rejected in project config so untrusted repositories cannot redirect model traffic, re-enable repo instructions, bypass local context limits, or grant command execution.

```toml
endpoint = "http://localhost:11434/v1"
model = "qwen3.8-27b"
max_turns = 20
timeout_secs = 30
show_reasoning = true
load_agents_md = true                 # user config only
context_window = 32768                # user config only
reserve_output_tokens = 4096          # defaults to min(4096, context_window / 4); user config only
compact_threshold_pct = 80            # user config only

[permissions]
allow_run = [["cargo", "test"]]       # exact argv (optional trailing "*"); user config only
deny_run = [["git", "push", "*"]]
allow_bash = ["echo hi"]              # exact command, no shell metacharacters; user config only
deny_bash = ["rm -rf"]                # substring deny rule
deny_tools = []                       # tool names to deny outright
deny_paths = []                       # extra globs added to built-in secret-path denies
```

`[permissions]` lists union across user and project layers, and **deny always beats allow and session approvals**. `allow_run` entries must name a specific program (not `"*"`).

Unknown keys, TOML syntax errors, and invalid values (such as a missing `model`, `max_turns = 0`, `timeout_secs = 0`, `reserve_output_tokens >= context_window`, or `compact_threshold_pct` outside `10..=95`) fail immediately on startup; parse errors include the file path, line, and column. Passing `--config <path>` requires that file to exist and replaces the user config layer (project `.capy/config.toml` still applies on top).

### Prompt overrides & `AGENTS.md`

Built-in prompts live in `prompts/system.md`, `prompts/compact.md`, and `prompts/tools/<name>.md` and are compiled into the binary as defaults. To customize them without recompiling, place overrides under `$XDG_CONFIG_HOME/capy/prompts/` (or `~/.config/capy/prompts/`). Active overrides are logged on stderr (`→ prompt override: ...`), and empty or unreadable override files fail on startup. Project `.capy/prompts/` directories are ignored to prevent prompt injection from cloned repositories.

If `<project_root>/AGENTS.md` exists as a regular UTF-8 file inside the canonicalized project root (symlinks escaping the repo are ignored), `capy` appends it after core safety rules inside a fenced `<project_instructions path="AGENTS.md">` block (capped at 16 KB) and announces `→ project instructions: AGENTS.md (...)` on stderr.

### Sessions & compaction

- **Storage:** Every non-dry-run session is logged as append-only, per-line-flushed JSONL under `$XDG_DATA_HOME/capy/sessions/<project-key>/<uuidv7>.jsonl` (falling back to `~/.local/share/capy/sessions/`), outside your repository so `git status` stays clean.
- **Crash safety:** Truncated trailing lines (including mid-UTF-8 writes) from `kill -9` are skipped with a warning and cleaned before appending; interrupted tool calls or unanswered prompts are repaired automatically on `--continue` / `--resume`.
- **Two-stage compaction:** When anchored token estimates cross `compact_threshold_pct` of usable input (`context_window - reserve_output_tokens`), Stage 1 elides bulky old tool outputs (keeping recent exchanges and raw JSONL intact), and Stage 2 summarizes older turns with `prompts/compact.md` at safe turn boundaries while preserving the original task, recent tail, and a persisted `compaction` checkpoint for resume.

## Tools & approval

Every tool call passes through a single `Policy` choke point before execution; unknown or future tools fail closed to `Ask`.

- **Read-only (default `Allow`):** `read_file` (with `offset`/`limit` paging), `glob`, and `grep` (gitignore-aware, capped, confined by `PathGuard`).
- **Path protection:** `PathGuard` confines all five file tools to the canonicalized project root (blocking `..`, outside symlinks, and symlink loops) and denies sensitive paths by default (`.git`, `.git/**`, `.env`, `.env.*`, `**/.env`, `**/.env.*`, `**/*.pem`, `**/*.key`, plus `permissions.deny_paths`).
- **Commands (`run` and `bash`, default `Ask`):** Prefer shell-free `run` (`program` + `args`) for routine commands so exact `allow_run` rules stay safe against metacharacter injection; `bash` is never auto-allowed when a command contains shell control syntax (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`, `\n`, `\r`). Prompts show `Approve? [y/N/a]` (`a` / `always` allows that exact command for the current session only).
- **Edits (`write_file` and `edit_file`, default `Ask`):** Show a context-limited unified diff and refuse outside-project, denied, binary, and ambiguous/missing `edit_file` matches *before* prompting. Prompts show `Approve? [y/N]`.
- `n`, Enter, Esc, or EOF declines. In the REPL, single-key `crossterm` input lets Ctrl-C cancel immediately during an approval prompt without freezing.

## Known limits

- `bash` can still read or write anything your user can once approved; OS-level sandboxing waits for v2.
- Commands are killed after 30 seconds by default (along with their Unix process group via `libc::kill`, configurable via `timeout_secs` or `--timeout`), and there's no stdin, so interactive programs fail.
- Command output keeps a 4 KB head + 6 KB tail per stream (`read_file` uses line-numbered paging).
- Session `a` (always) approvals apply only to the current process (they are not persisted across `--continue` / `--resume`).

## License

MIT
