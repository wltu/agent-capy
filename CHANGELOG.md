# Changelog

All notable changes to `agent-capy` are documented in this file.

## [1.0.0] - 2026-12-27

First stable release of `agent-capy` (`capy` + `capy-eval`), a terminal AI coding agent built in Rust for macOS and Linux.

### Highlights

- **Zero-subcommand CLI & Guided Onboarding**: Run `capy` directly in any project directory to launch the interactive capybara TUI with a first-run Setup Wizard (`/setup`), live model discovery, daily `models.dev` pricing/context-window sync, comment-preserving `toml_edit` config editing, and mode-`0600` credential storage (`~/.config/capy/credentials.toml`) with environment-variable precedence.
- **Multi-Provider Streaming**: Shared `Provider` trait across **Ollama**, **OpenAI / ChatGPT**, **Anthropic / Claude**, and native **Google Gemini** with SSE streaming, live `/model` switching (persisted per folder), and optional Cargo features (`--no-default-features` for strictly local Ollama).
- **Polished Interactive TUI**: Streaming Markdown rendering (headings, bold/italic, inline code, syntax-colored fenced code blocks, aligned tables, lists, blockquotes), copy-friendly full-width single-column layout with stacked `Tools` strip (`F2`/`Alt+T`), mouse-wheel chat scrolling, drag-to-copy inside the conversation pane, `/copy` (`Alt+Y`), built-in & custom color themes (`/theme`), searchable `/` slash-command palette, word deletion, `Ctrl-D` / double `Ctrl-C` exit, `--ascii` 7-bit mode, and `--no-tui` `reedline` fallback.
- **IDE Code-Selection Bridge (`/ide`)**: Send highlighted editor code (`Cmd+Shift+L` in VS Code, Cursor, or Zed) directly into the active `capy` terminal as context chips over a mode-`0600` Unix socket, with live selection tracking, multi-session routing, and automatic terminal focus.
- **Safety, Tools & OS Sandboxing**: Seven built-in tools (`read_file`, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash`) plus stdio MCP servers (`mcp__<server>__<tool>`) behind a single `Policy` choke point, `PathGuard` secret protection, scrollable diff approvals, and OS-level kernel sandboxing (macOS Seatbelt and Linux Landlock).
- **Durable Project Memory & Multi-Feature Runs**: In-session `/plan`, `/features`, `/feature`, and crash-resumable `/run` workflows backed by `.capy/features.json`, `verify.toml`, `handoff.json` context resets, Planner/Generator/Evaluator roles, sprint contracts, stub detection, and a live Run Dashboard.
- **Scriptable Headless Pipelines & Evals**: Deny-by-default one-shot mode (`capy -p`) with plain text, versioned `json`, and streaming `stream-json` NDJSON outputs, typed exit codes, plus the standalone `capy-eval` benchmark suite.
- **Prebuilt Releases**: Automated GitHub Release binaries (`capy` + `capy-eval`) with SHA-256 checksums for macOS (Apple Silicon & Intel) and Linux (`x86_64` & `aarch64`).
