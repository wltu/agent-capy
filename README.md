# agent-capy

[![CI](https://github.com/wltu/agent-capy/actions/workflows/ci.yml/badge.svg)](https://github.com/wltu/agent-capy/actions/workflows/ci.yml)

A terminal AI coding agent in Rust, shipped as one binary. It runs Claude or local models through a tool-use loop to read, edit and run code, and it asks before risky actions. Supports MCP tools, saved sessions and a headless mode for scripts, and is meant to be the base for multi-agent pipelines.

## Status

Phase 2 done. `capy` streams text, reasoning, and tool calls over SSE from Ollama's OpenAI-compatible API, exposes six native tools (`read_file`, `bash`, `glob`, `grep`, `write_file`, `edit_file`), shows context-limited unified diffs before writes/edits, and runs either as an interactive `reedline` REPL (with multi-turn history and Ctrl-C turn cancellation) or in one-shot mode. Gate evaluations: [`evals/gate1.md`](evals/gate1.md) · [`evals/gate2.md`](evals/gate2.md).

v1 roadmap:

- [x] Single model call to a local model (Ollama)
- [x] Agent loop with tool use
- [x] Built-in tools: `read_file`, `write_file`, `edit_file`, `glob`, `grep`, `bash`
- [ ] Permission prompts and a config allowlist (prompts and diffs done)
- [ ] Anthropic API behind a shared `Provider` trait
- [x] Streaming output (text, reasoning, and tool calls)
- [x] Interactive REPL with Ctrl-C cancellation
- [ ] Saved, resumable sessions
- [ ] Context compaction
- [ ] MCP client support
- [ ] Headless mode (`--print`, JSON output)

## Try it

Needs Rust and a running [Ollama](https://ollama.com) server with the model pulled (`ollama pull qwen3.8-27b`).

```sh
cargo install --path .
cd some/project
capy                          # interactive REPL (Ctrl-C cancels a turn, Ctrl-D exits)
capy "what does this repo do?" # one-shot mode
```

The directory you start `capy` in is the project root. Answers go to stdout; reasoning, tool calls, diffs, and token counts go to stderr. In the REPL, `/clear` resets conversation history and `/exit` or `/quit` (or Ctrl-D) exits.

| Flag | Default | |
| --- | --- | --- |
| `-e, --endpoint` | `http://localhost:11434/v1` | OpenAI-compatible base URL |
| `-m, --model` | `qwen3.8-27b` | Model name |
| `--max-turns` | `20` | Model calls before giving up (exit 1) |
| `--show-reasoning` | `true` | Pass `--show-reasoning=false` to hide reasoning on stderr |
| `--dry-run` | | Print the request JSON and exit (requires `<task>`) |

## Tools & approval

- **Read-only (no prompt):** `read_file` (with `offset`/`limit` paging), `glob`, and `grep` (gitignore-aware, capped, project-root confined).
- **Approval required:** `write_file` and `edit_file` show a context-limited unified diff (and refuse outside-project paths, binary files, and ambiguous/missing `edit_file` matches *before* prompting). `bash` shows the exact command with control/bidi characters escaped.
- Only `y` approves; `n`, Enter, Esc, or EOF declines. In the REPL, single-key `crossterm` input lets Ctrl-C cancel immediately during an approval prompt without freezing.

## Known limits

- `bash` can read or write anything your user can; the approval prompt is the only guard. There's no command allowlist yet, so `cargo test` asks every time.
- Tool output is cut at 10 KB per file or stream (head only).
- Commands are killed after 30 seconds, and there's no stdin, so interactive programs fail.
- REPL history is in memory only (no saved/resumable sessions or compaction yet).

## License

MIT
