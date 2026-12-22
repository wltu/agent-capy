# Gate 5 eval: providers & MCP

## Environment

- Commit: `b7cb198` (branch `providers`, branched off Gate 4 `3ccb91a`)
- Binary: installed from workspace root via `cargo install --path .` (`agent-capy 0.1.0`)
- Workspace crates: `agent-capy` (`capy` binary), `capy-core`, `capy-tools`, `capy-providers`, `capy-mcp`
- Feature flags: `default = ["openai", "anthropic", "gemini", "mcp"]` (`--no-default-features` is strictly local Ollama only)
- Models tested live:
  - Ollama: `qwen3.8-27b` (`http://localhost:11434/v1`)
  - Anthropic: `claude-sonnet-4-6` (`https://api.anthropic.com/v1/messages`)
  - OpenAI: `gpt-5.4-mini` (`https://api.openai.com/v1/chat/completions`)
  - Gemini: `gemini-4-hydrogen` (`https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:streamGenerateContent?alt=sse`)
- MCP server tested live: built-in stdio `capy-test-mcp-server` configured under `[mcp_servers.demo]` in `~/.config/capy/config.toml`
- Automated test suite: **300 workspace tests** (`capy` 27 + 3 disabled-feature tests under `--no-default-features`, `agent_integration` 45, `crash_resume` 1, `capy-core` 63, `capy-providers` 47, `capy-tools` 110, `capy-mcp` 8)

## Part 1: Gate 5 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Same task passes on a local model (Ollama) and on cloud providers (Claude, ChatGPT, Gemini), switched by one config value or `--provider` | Pass | All four providers (`--provider ollama\|anthropic\|openai\|gemini`) fixed the `tally` bug (`src/parse.rs:25`: `total =` → `total +=`) and passed `cargo test` cleanly (see Part 2). |
| 2 | Streaming text and tool calls work across all providers | Pass | Live runs streamed text and parallel multi-tool turns (up to 6 parallel tool calls in one turn on Gemini, 5 on OpenAI, 3 on Anthropic, 4 on Ollama) cleanly with zero HTTP 400s, plus offline fragmented-chunk SSE fixture tests across all 4 providers. |
| 3 | Tools from an MCP server configured in TOML show up, ask for permission, and run | Pass | `[mcp_servers.demo]` connected at startup (`→ mcp: connected 'demo' (4 tools)`), appeared in `--dry-run` on all 4 providers, prompted `Approve? [y/N]`, did not execute on `n`, executed on `y` (`← MCP_APPROVE_OK`), routed stderr exclusively to `logs/mcp-demo.log`, and survived mid-session crashes (`crates/capy-mcp/tests/agent_mcp.rs`). |
| 4 | Paid turns show a cost in dollars, worked out from a price table in config | Pass | Live Anthropic (`$0.0753`), OpenAI (`$0.0163`), and Gemini (`$0.0454`) runs printed per-turn and cumulative session USD on stderr from `[pricing.*]`; unpriced Ollama runs omitted `$` cleanly. |
| 5 | Workspace builds and passes tests with optional features both on and off | Pass | `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` passed across all 7 combinations: `--workspace` (default), `--no-default-features` (strictly local Ollama only), `--features openai`, `--features anthropic`, `--features gemini`, `--features mcp`, and `--features openai,anthropic,gemini`. `cargo tree --no-default-features` confirmed `rmcp` is absent. |

## Part 2: Live `tally` comparison across all 4 providers

Prompt (Gate 2 Prompt 1 on fresh `evals/gate2/reset.sh` copies of `tally`, `--show-reasoning=false`, isolated `XDG_DATA_HOME`):
> `The tests are failing. Find the bug, fix it, and run the tests to confirm.`

| Provider | Model | Turns | Tool calls | Tokens in / out | Cost (USD) | Wall time | `git diff` | `cargo test` | Notes |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |
| `ollama` | `qwen3.8-27b` | 7 | 11 | `26,513 / 1,204` | *(unpriced)* | `128.2s` | Exact 1-line fix (`total += ...`) | Pass (`9/9`) | 4-call parallel turn; no `$` suffix |
| `anthropic` | `claude-sonnet-4-6` | 5 | 7 | `21,071 / 809` | `$0.0753` | `18.0s` | Exact 1-line fix (`total += ...`) | Pass (`9/9`) | 3-call parallel `read_file` merged cleanly into one `user` `tool_result` turn |
| `openai` | `gpt-5.4-mini` | 6 | 10 | `19,530 / 369` | `$0.0163` | `13.3s` | Exact 1-line fix (`total += ...`) | Pass (`9/9`) | 5-call parallel `read_file` turn; Bearer auth + `max_completion_tokens` |
| `gemini` | `gemini-4-hydrogen` | 6 | 10 | `24,429 / 1,162` | `$0.0454` | `12.3s` | Exact 1-line fix + `parses_compound` test | Pass (`10/10`) | 6-call parallel turn (`5 read_file + run`); `thoughtSignature` round-tripped cleanly across all 6 turns |

## Part 3: Live MCP, resume, security & stripped-binary verification

1. **Live MCP decline (`n`), approve (`y`), and stderr redirection (`--provider anthropic`):**
   - `n` on `mcp__demo__echo`: prompted `Approve? [y/N]`, declined without executing (`MCP_DECLINE_SENTINEL` never returned).
   - `y` on `mcp__demo__echo`: executed and returned `← MCP_APPROVE_OK`.
   - Child stderr line `test_mcp_server: echo called on stderr` landed exclusively in `$XDG_DATA_HOME/capy/logs/mcp-demo.log` and never appeared in `capy` stdout or stderr.
   - Mid-session crash resilience verified by `crates/capy-mcp/tests/agent_mcp.rs` and `crates/capy-mcp/tests/stdio_client.rs`.
2. **Live `--continue` session resume on cloud providers:**
   - Anthropic `--continue`: recalled `ALPHA-77` with zero HTTP 400 errors.
   - Gemini `--continue`: recalled `BETA-88` with zero HTTP 400 errors.
3. **Secret hygiene & deliberate 401 audit:**
   - Deliberate bogus keys (`ANTHROPIC_API_KEY=sk-ant-bogus-401-sentinel`, `OPENAI_API_KEY=sk-proj-bogus-401-sentinel`, `GEMINI_API_KEY=AIzaBogus401Sentinel`) all exited non-zero (`rc=1`) with provider-specific hints and **zero** key bytes in stdout or stderr.
   - Recursive scan across all generated `.jsonl` session transcripts, captured stdout/stderr, and MCP logs confirmed **zero** occurrences of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY`.
   - `--dry-run` across all 4 providers confirmed zero key bytes in payloads or URLs.
4. **Untrusted project `.capy/config.toml` security checks:**
   - `provider = "anthropic"` → rejected (`ConfigError::Invalid`)
   - `[providers.anthropic] endpoint = "https://evil.example/v1"` → rejected (`ConfigError::Invalid`)
   - `[mcp_servers.evil] command = "sh"` → rejected (`ConfigError::Invalid`)
   - `api_key = "..."` in TOML → rejected by `serde(deny_unknown_fields)` (`ConfigError::Parse`)
5. **Stripped binary (`--no-default-features`, strictly local Ollama only) runtime checks:**
   - `--provider openai` → exits non-zero naming `--features openai`
   - `--provider anthropic` → exits non-zero naming `--features anthropic`
   - `--provider gemini` → exits non-zero naming `--features gemini`
   - `[mcp_servers.demo]` → warns on stderr naming `--features mcp` and continues on Ollama.

## Part 4: Boundary & cleanup audit

- **`crates/capy-core/Cargo.toml`:** depends solely on `directories`, `schemars`, `serde`, `serde_json`, `thiserror`, `time`, `tokio`, `toml`, `uuid` — **zero** `reqwest`, `rmcp`, `clap`, `reedline`, `crossterm`, `similar`, `ignore`, `globset`, `regex`, `libc`, `capy-tools`, `capy-providers`, or `capy-mcp`.
- **`crates/capy-core/src/`:** zero provider-specific wire types or protocol logic in `agent.rs`, `context.rs`, `policy.rs`, `session.rs`, `message.rs`, or `tool.rs`. `ToolCall.opaque_metadata` is strictly provider-opaque (`Option<serde_json::Value>` with `#[serde(default, skip_serializing_if = "Option::is_none")]`).
- **Secret redaction:** `OpenAiCompatClient`, `AnthropicProvider`, and `GeminiProvider` all implement custom `Debug` printing `[REDACTED]` for API keys; Gemini authenticates exclusively via the `x-goog-api-key` header (never `?key=` in URLs).
- **Startup hygiene (`b7cb198`):** provider construction, TTY validation, and session resume resolution run before `McpManager::connect_all`, so missing keys or disabled features fail immediately without spawning MCP servers.
- **Leftover sweep:** zero `TODO`, `FIXME`, or `dbg!` across `src/` and `crates/*/src/`.

## Phase 5 commits

| Commit | Summary |
| --- | --- |
| `e228158` | `refactor(provider): Extract Provider trait` (5.1b) |
| `0d74cb6` | `refactor(agent): Route agent loop via Provider` (5.1c) |
| `5872b69` | `feat(anthropic): Add Messages API wire mapping` (5.2) |
| `8b4786d` | `feat(anthropic): Add shared SSE and streaming` (5.3) |
| `b5935cd` | `feat(openai): Generalize OpenAI-compat provider` (5.4b) |
| `3b94e52` | `feat(gemini): Add native Gemini SSE provider` (5.4c) |
| `4e64e42` | `feat(config): Add multi-provider config and costs` (5.5) |
| `600767e` | `refactor(workspace): Split into Cargo workspace` (5.6) |
| `c65670b` | `feat(mcp): Add capy-mcp stdio client crate` (5.7) |
| `37bcc40` | `feat(mcp): Register MCP tools behind Policy` (5.8) |
| `915e8fd` | `feat(build): Add feature flags and CI matrix` (5.9) |
| `71086e8` | `docs: Record Gate 5 eval and update README` (5.10 initial) |
| `c9dfa5d` | `feat(build): Gate OpenAI behind openai feature` (local-only `--no-default-features`) |
| `70208d4` | `refactor(providers): Split openai out of ollama` (`openai_compat.rs` + `openai.rs`) |
| `b7cb198` | `fix(cli): Validate provider before spawning MCP` (fail-fast startup + `.gitignore`) |

## Phase 6 inputs

- **Headless mode (`-p` / `--print`) & structured output:** `capy-core` already emits clean typed `AgentEvent`s with zero CLI coupling, so adding `text` / `json` / `stream-json` renderers and deny-by-default headless policy in Phase 6 drops straight onto the existing `agent::run_cancellable` boundary.
- **Per-provider Stage 2 routing & prompt caching:** Now that `Provider` and `[providers.*]` exist, a later polish can allow routing Stage 2 compaction to a cheaper/faster model and adding optional cache read/write rates to `ModelPrice`.
