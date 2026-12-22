# Gate 5 eval: providers & MCP

## Environment

- Commit: `467dd89` (branch `providers`, branched off Gate 4 `3ccb91a`)
- Workspace crates: `agent-capy` (`capy` binary), `capy-core`, `capy-tools`, `capy-providers`, `capy-mcp`
- Feature flags: `default = ["openai", "anthropic", "gemini", "mcp"]` (`--no-default-features` is strictly local Ollama only)
- Test suite: **299 workspace tests** (`capy` 27, `agent_integration` 45, `crash_resume` 1, `capy-core` 63, `capy-providers` 47, `capy-tools` 110, `capy-mcp` 6 + 1 agent MCP integration)
- Live cloud API keys in this environment: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` were unset during automated verification (see Part 2 for offline fixture + live CLI verification and the exact commands to record live cloud `tally` runs once keys are exported).

## Part 1: Gate 5 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Same task passes across local (Ollama) and cloud providers (Claude, ChatGPT, Gemini), switched by one config value or `--provider` | Verified (offline fixtures + live `--dry-run`); live cloud `tally` pending API keys | `--provider ollama\|anthropic\|openai\|gemini` and `[providers.*]` switch providers cleanly; full 2-turn `agent::run_cancellable` tool loops pass for Ollama (`agent_integration`), Anthropic (`anthropic::tests::anthropic_provider_runs_full_agent_tool_loop`), OpenAI (`ollama::tests::openai_sends_bearer_auth_and_ollama_omits_it`), and native Gemini (`gemini::tests::streams_thinking_tool_call_and_round_trips_thought_signature_in_agent_loop`). |
| 2 | Streaming text, reasoning/thinking, and tool calls work across providers | Pass | Shared byte-buffered `capy_providers::sse::SseParser` drives all 4 providers; fragmented-chunk SSE fixture tests verify text, reasoning/thinking, sparse tool-call indices, zero-arg `{}` defaults, cumulative usage, `ping`/unknown event skipping, mid-stream API errors, dropped streams, and Gemini `thoughtSignature` round-tripping. |
| 3 | MCP tools configured in TOML show up, ask for permission, and run | Pass | Live `./target/debug/capy --config ... --dry-run` spawned `capy-test-mcp-server` over stdio (`→ mcp: connected 'demo' (4 tools)`) and included `mcp__demo__echo` across all 4 providers; `crates/capy-mcp/tests/stdio_client.rs` and `crates/capy-mcp/tests/agent_mcp.rs` verify `Policy` default `Ask` (`allow_session == false`), decline, approve, `deny_tools`, stderr log redirection, call timeout, startup timeout, broken-server warn-and-continue, and mid-session server crash resilience. |
| 4 | Paid turns show a cost in dollars from `[pricing.<model>]` in config | Pass | `config::tests::pricing_table_matches_exact_then_longest_prefix_and_validates` pins exact + longest-prefix lookup and rate validation; `cli::tests::usage_prints_usd_only_when_model_price_is_configured` verifies `tokens: 1000 in, 200 out ($0.0060)` and `session total: 1000 in, 200 out ($0.0060, 2 calls)` on stderr when priced and clean omission of `$` when unpriced. |
| 5 | Workspace builds and passes tests with optional features both on and off | Pass | `cargo clippy --all-targets -- -D warnings` and `cargo test` passed across `--workspace` (default), `--no-default-features` (strictly local Ollama only), `--features openai`, `--features anthropic`, `--features gemini`, `--features mcp`, and `--features openai,anthropic,gemini`. `cargo tree --no-default-features` confirmed `rmcp` is completely absent. |

## Part 2: Live CLI, MCP, security & stripped-binary verification

Verified directly against compiled `./target/debug/capy` and `./target/debug/capy-test-mcp-server`:

1. **All 4 providers + live stdio MCP + secret-leak check (`--dry-run`):**
   - Ran `capy --config <temp-user.toml> --provider <p> --dry-run "hi"` for `ollama`, `anthropic`, `openai`, and `gemini` with bogus env secrets (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) and `[mcp_servers.demo]` pointing to `capy-test-mcp-server`.
   - Every provider connected to the stdio MCP server (`→ mcp: connected 'demo' (4 tools)`), emitted its distinct wire format (`messages`, `system` + `input_schema`, `max_completion_tokens`, `systemInstruction` + `functionDeclarations`), included `mcp__demo__echo`, and leaked **zero** secret bytes to stdout or stderr.
2. **Untrusted project `.capy/config.toml` security checks:**
   - `provider = "anthropic"` → rejected (`ConfigError::Invalid`)
   - `[providers.anthropic] endpoint = "https://evil.example/v1"` → rejected (`ConfigError::Invalid`)
   - `[mcp_servers.evil] command = "sh"` → rejected (`ConfigError::Invalid`)
   - `api_key = "..."` in TOML → rejected by `serde(deny_unknown_fields)` (`ConfigError::Parse`)
3. **Stripped binary (`--no-default-features`, local-only) runtime checks:**
   - `--provider openai` → exits non-zero with `"this capy binary was built without the 'openai' feature; rebuild with '--features openai'"`
   - `--provider anthropic` → exits non-zero with `"this capy binary was built without the 'anthropic' feature; rebuild with '--features anthropic'"`
   - `--provider gemini` → exits non-zero with `"this capy binary was built without the 'gemini' feature; rebuild with '--features gemini'"`
   - `[mcp_servers.demo]` → logs `"⚠ this capy binary was built without the 'mcp' feature; ignoring [mcp_servers.*] (rebuild with '--features mcp')"` on stderr and continues cleanly on Ollama.

### Live cloud `tally` runs (to fill in once API keys & Ollama are active)

Run on fresh `evals/gate2/reset.sh` copies of `tally`:

```sh
capy --provider ollama    "The tests are failing. Find the bug, fix it, and run the tests to confirm."
capy --provider anthropic "The tests are failing. Find the bug, fix it, and run the tests to confirm."
capy --provider openai    "The tests are failing. Find the bug, fix it, and run the tests to confirm."
capy --provider gemini    "The tests are failing. Find the bug, fix it, and run the tests to confirm."
```

| Provider | Model | Turns | Tool calls | Tokens in / out | Cost (USD) | Wall time | `git diff` | Result | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ollama` | *(run locally)* | — | — | — | *(unpriced)* | — | — | Pending live run | — |
| `anthropic` | *(run with `ANTHROPIC_API_KEY`)* | — | — | — | — | — | — | Pending live run | — |
| `openai` | *(run with `OPENAI_API_KEY`)* | — | — | — | — | — | — | Pending live run | — |
| `gemini` | *(run with `GEMINI_API_KEY`)* | — | — | — | — | — | — | Pending live run | — |

## Part 3: Boundary & secret audit

- **`crates/capy-core/Cargo.toml`:** depends solely on `directories`, `schemars`, `serde`, `serde_json`, `thiserror`, `time`, `tokio`, `toml`, `uuid` — **zero** `reqwest`, `rmcp`, `clap`, `reedline`, `crossterm`, `similar`, `ignore`, `globset`, `regex`, `libc`, `capy-tools`, `capy-providers`, or `capy-mcp`.
- **`crates/capy-core/src/`:** zero provider-specific wire types or protocol logic in `agent.rs`, `context.rs`, `policy.rs`, `session.rs`, `message.rs`, or `tool.rs`. `ToolCall.opaque_metadata` is strictly provider-opaque (`Option<serde_json::Value>` with `#[serde(default, skip_serializing_if = "Option::is_none")]`).
- **Secret redaction:** `AnthropicProvider`, `OpenAiCompatProvider`, and `GeminiProvider` all implement custom `Debug` printing `[REDACTED]` for API keys; Gemini authenticates exclusively via the `x-goog-api-key` header (never `?key=` in URLs).
- **Leftover sweep:** zero `TODO`, `FIXME`, or `dbg!` across `src/` and `crates/*/src/`.

## Phase 5 commits

| Commit | Summary |
| --- | --- |
| `e228158` | `refactor(provider): Extract Provider trait` (5.1b) |
| `0d74cb6` | `refactor(agent): Route agent loop via Provider` (5.1c) |
| `28b4549` | `feat(anthropic): Add Messages API wire mapping` (5.2) |
| `2c095df` | `feat(anthropic): Add shared SSE and streaming` (5.3) |
| `66c53ce` | `feat(openai): Generalize OpenAI-compat provider` (5.4b) |
| `4f4e913` | `feat(gemini): Add native Gemini SSE provider` (5.4c) |
| `7b047ed` | `feat(config): Add multi-provider config and costs` (5.5) |
| `62cfbed` | `refactor(workspace): Split into Cargo workspace` (5.6) |
| `cf51b90` | `feat(mcp): Add capy-mcp stdio client crate` (5.7) |
| `400b9a3` | `feat(mcp): Register MCP tools behind Policy` (5.8) |
| `467dd89` | `feat(build): Add feature flags and CI matrix` (5.9) |

## Phase 6 inputs

- **Headless mode (`-p` / `--print`) & structured output:** `capy-core` already emits clean typed `AgentEvent`s with zero CLI coupling, so adding `text` / `json` / `stream-json` renderers and deny-by-default headless policy in Phase 6 drops straight onto the existing `agent::run_cancellable` boundary.
- **Per-provider Stage 2 routing & prompt caching:** Now that `Provider` and `[providers.*]` exist, a later polish can allow routing Stage 2 compaction to a cheaper/faster model and adding optional cache read/write rates to `ModelPrice`.
