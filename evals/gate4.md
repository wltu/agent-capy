# Gate 4 eval: context & sessions

## Environment

- Commit: `4a19033` (branch `session`; live forced-8k + `kill -9` checks originally run on `237bcd9`, followed by Stage 2 latency benchmarking and post-review hardening through `4a19033`)
- Binary: built with `cargo build` (`agent-capy 0.1.0`)
- Model: `qwen3.8-27b:latest` (`7d218ab794f1`, Ollama `0.40.23` on `localhost:11434`, `100% GPU`, server `CONTEXT 32768`)
- Test config: isolated `--config` with `model = "qwen3.8-27b:latest"`, `show_reasoning = false`, `allow_run = [["cargo", "test"]]`, and isolated `XDG_DATA_HOME`

## Part 1: Gate 4 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Session fills `--context-window 8192`, compacts, and keeps working | Pass | 3-turn `tally` run under `--context-window 8192` (usable `4096`, 80% threshold `3276` at the time) triggered Stage 1 five times (`elided 4`, `4`, `1`, `3`, `6` tool outputs) and Stage 2 twice (`11` msgs → `kept_tail=9`, then `17` msgs → `kept_tail=1`, dropping actual input from `4905` to `2996` tokens) and completed all 3 turns cleanly with zero orphaned tool calls or compaction loops. |
| 2 | After compaction, model still knows original task and changed files | Pass | Turn 3 (after 2 Stage 2 compactions and `--continue` replay, with zero tool calls) accurately recalled the exact Turn 1 task (`Read src/parse.rs, src/lib.rs, src/format.rs, and Cargo.toml...`) and exact fix (`src/parse.rs`, line 25 in `parse_duration`: `total = ...` → `total += ...`). |
| 3 | `capy sessions`, `--continue`, and `--resume <id>` work | Pass | `capy sessions` worked in an empty dir without `--model`; listed `S2` (`CAPY-99`) newest-first before `S1` (`OTTER-42`) scoped per project; `--continue` resumed `S2` and answered `CAPY-99`; `--resume <18-char prefix>` resumed `S1`; JSONL file count stayed strictly 2 (append-only, with `session_resumed` audit events). |
| 4 | `kill -9` mid-turn loses at most the active turn and resumes cleanly | Pass | Live `SIGKILL` during Turn 2 left 5 flushed JSONL lines (through `tool_result` for `Cargo.toml`); `capy --continue` printed `warning: closed interrupted tool turn before resuming` and answered `tally` / edition `2024` without calling tools. Also verified deterministically by `tests/crash_resume.rs`. |
| 5 | Token use shows after each turn, and total shows at exit | Pass | Every turn printed `tokens: X in, Y out` on stderr; exit printed `session total: ...` on stderr and carried prior totals across `--continue` / `--resume` (reaching `39587 in, 14707 out (12 calls)` on the 3-turn `tally` run, matching the 12 JSONL `usage` events). |
| 6 | `AGENTS.md` takes effect from turn 1 and stdout stays pure | Pass | `--dry-run` showed fenced `<project_instructions path="AGENTS.md">`; live run ended stdout with `[TALLY-OK]` while `→ project instructions: AGENTS.md (60 bytes)`, session ID, per-turn tokens, and `session total` stayed strictly on stderr. Opt-out added via `load_agents_md` / `--load-agents-md=false`. |

## Part 2: Forced 8k compaction & token-math log (`tally`)

| Point in session | Action / compaction | Estimated tokens | Ollama `prompt_tokens` | Error |
| --- | --- | --- | --- | --- |
| Turn 1, call 1 | Initial prompt + 7 tool specs | unanchored | `2108` | calibrated base |
| Turn 1, call 2 | After 4 `read_file` + `cargo test` | `~3419` (warn) | `3898` | `-12.3%` |
| Turn 1, call 3 | Stage 1 elided 4 outputs (`~997` freed) | below `3276` | `2681` | dropped `1217` |
| Turn 1, call 4 | After `cargo test` pass (9/9) | below `3276` | `3028` | — |
| Turn 2, call 1 (`--continue`) | Stage 1 elided 4 outputs (`~997` freed) | below `3276` | `3212` | — |
| Turn 2, call 2 | Stage 1 elided 1 output (`~206` freed) | below `3276` | `3101` | — |
| Turn 2, call 3 | Stage 2 #1 (`11` msgs, `kept_tail=9`) | `~4154` (warn) | `4557` | `-8.8%` |
| Turn 2, call 4 | Stage 1 elided 3 outputs (`~733` freed) | `~3918` (warn) | `3522` | `+11.2%` |
| Turn 2, call 5 | After re-reading 3 files | `~4481` (warn) | `4905` | `-8.6%` |
| Turn 3, call 1 (`--continue`) | Stage 1 (`6` outputs) + Stage 2 #2 (`17` msgs, `kept_tail=1`) | `~2643` | `2996` | `-11.8%` |

Across all measured checkpoints, the anchored + calibrated estimator stayed within **±12.3%** of Ollama's reported `prompt_tokens`.

## Part 3: Stage 2 summarization benchmark (`prompts/compact.md` on `tally` transcript)

Because `qwen3.8-27b` spent `2,359` and `5,639` output tokens (mostly hidden reasoning) during the initial Stage 2 run, we benchmarked all Stage 2 options on Ollama `0.40.23` against the same `tally` transcript (`facts_intact` checks `src/parse.rs`, line `25`, `parse_duration`, and `+=`):

| Option | Model | Total time | Out tokens | Reasoning chars | Content chars | Key facts intact |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline (default) | `qwen3.8-27b` | `55.3s` | `574` | `1,319` | `968` | Yes |
| `reasoning_effort = "none"` | `qwen3.8-27b` | `16.3s` | `156` | `0` | `561` | Dropped line `25` |
| `reasoning_effort = "low"` | `qwen3.8-27b` | `36.7s` | `395` | `403` | `943` | Yes |
| `max_tokens = 1024` only | `qwen3.8-27b` | `73.0s` | `828` | `1,462` | `1,482` | Yes |
| `reasoning_effort = "none"` + `max_tokens = 1024` | `qwen3.8-27b` | `20.1s` | `230` | `0` | `688` | Yes |
| Model swap + `reasoning_effort = "none"` | `inkling-2-mini` | `52.1s` | `993` | `1,503` | `1,970` | Yes *(ignored `none`)* |

**Decision (`4a19033`):** send `reasoning_effort: "low"` on Stage 2 calls (cutting reasoning ~3.3× while retaining exact line numbers and avoiding VRAM swaps) wrapped in a `120s` timeout that degrades cleanly by skipping Stage 2.

## Part 4: Live `kill -9` & bugs caught during Gate 4

- **Live `SIGKILL` check:** killed `capy` (PID `60879`) mid-Turn-2 after `read_file("Cargo.toml")` had flushed (`5` lines on disk: `session_started`, `user_message`, `usage`, `assistant_message`, `tool_result`). `capy --continue` repaired the open tool turn cleanly (`warning: closed interrupted tool turn before resuming`), preserved prior usage (`2096 in, 66 out`), and answered accurately (`tally`, edition `2024`) with zero HTTP 400 errors.
- **Bugs caught and fixed during live testing & review:**
  1. `f73b1ef`: 8-char UUIDv7 short IDs only change every ~65.5 s, causing back-to-back sessions to fail `--resume` as ambiguous; widened `short_id_str` to 18 chars (`xxxxxxxx-xxxx-xxxx`).
  2. `237bcd9`: Post-compaction unanchored estimates undercounted Ollama's ~950-token chat-template + tool-schema overhead, and Stage 2 could summarize a tiny middle slice into a longer summary; calibrated fixed overhead on Turn 1 and skipped Stage 2 when middle < 150 tokens or summary ≥ original.
  3. `f5de34f`–`4a19033`: Auto-scaled default `reserve_output_tokens` to `min(4096, context_window / 4)` with `--reserve-output`, restricted context budget and `load_agents_md` to user config + CLI, recorded `SessionResumed` audit events, and bounded Stage 2 with `reasoning_effort: "low"` + 120s timeout.

## Phase 4 commits

| Commit | Summary |
| --- | --- |
| `d17689c` | `feat(session): Add JSONL session transcript writer` (4.1) |
| `fbbd08e` | `feat(session): Add sessions list and resume flags` (4.2) |
| `88f4f4a` | `feat(session): Harden crash recovery on resume` (4.3a) |
| `61f464a` | `test(session): Add SIGKILL mid-turn resume test` (4.3b) |
| `740cd06` | `feat(usage): Track cumulative session token totals` (4.4a) |
| `2dc7f9f` | `refactor(ollama): Borrow request wire types` (4.4b) |
| `6cb1705` | `feat(config): Add context budget settings and flag` (4.5a) |
| `bc39850` | `feat(context): Add anchored budget tracker` (4.5b) |
| `e89cf98` | `feat(context): Add Stage 1 tool-output compaction` (4.6) |
| `b42e067` | `feat(context): Add Stage 2 turn-summary compaction` (4.7) |
| `7963ddf` | `feat(prompts): Load fenced AGENTS.md instructions` (4.8a) |
| `987cae6` | `fix(cli): Separate streamed text from tool headers` (4.8b) |
| `f73b1ef` | `fix(session): Widen short session ID for UUIDv7` (4.9 live fix) |
| `237bcd9` | `fix(context): Calibrate overhead and skip bloat` (4.9 live fix) |
| `f5de34f` | `feat(config): Scale default reserve and add flag` (decision #2) |
| `afdf933` | `feat(config): Make context budget user-config only` (decision #3) |
| `3d79295` | `feat(prompts): Add load_agents_md opt-out toggle` (decision #4) |
| `41152a6` | `feat(session): Record SessionResumed audit events` (decision #8) |
| `4a19033` | `perf(context): Bound Stage 2 reasoning and timeout` (decision #1) |

## Cleanup & ownership audit

- **Build & tests:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (0 warnings), and `cargo test` (**258 unit + 1 SIGKILL integration test passed; 0 failed**).
- **Ownership:** `ollama::build_request` / `to_wire` borrow `&'a str` and `&'a ToolSpec` with zero per-message clones; `context.rs` mutates `history` in place with zero whole-`Vec<Message>` clones.
- **Leftover sweep (`src/`):** zero `TODO`, `FIXME`, `dbg!`, or non-test `.unwrap()`; `anyhow` confined strictly to `src/main.rs` and `src/repl.rs`; only the 4 pre-existing `#[allow(dead_code)]` attributes on reserved `AgentEvent` fields remain.

## Phase 5 inputs

- **Per-provider compaction options:** `reasoning_effort: "low"` + 120s timeout handles Ollama thinking models well, while Phase 5's `Provider` trait should generalize per-provider options (so non-Ollama servers never choke on `reasoning_effort` and cloud setups can route Stage 2 to a fast model like Haiku without local VRAM swaps).
- **Stage 1 re-read tension under very small windows:** auto-scaling `reserve_output_tokens` (`min(4096, window / 4)`) raised usable input at 8k from `4096` to `6144` tokens, which reduces how often Stage 1 tightens from 2 recent groups down to 1.
