# Gate 6 eval: headless mode, evals & v1 finish line

## Environment

- Commit: `9de8093` (branch `headless-evals`, branched off Gate 5 `552887e`)
- Binary: installed from workspace root via `cargo install --path .` (`agent-capy 0.1.0`)
- Local model tested live:
  - Ollama: `0.40.23`, engine `llamacpp`, `qwen3.8-27b:latest` (`7d218ab794f1`, `25 GB`, `100% GPU`, `32768` context)
- Automated test suite: **341 workspace tests** passing with `INSTA_UPDATE=no` (45 `capy` unit + 8 `insta` snapshots, 45 `agent_integration`, 1 `crash_resume`, 14 `wiremock` `headless_cli`, plus `capy-core`, `capy-tools`, `capy-providers`, `capy-mcp` suites)
- Feature matrix: `cargo fmt --all -- --check`, `cargo clippy ... -- -D warnings`, and `INSTA_UPDATE=no cargo test` all green locally across all 7 feature combinations (`--workspace`, `--no-default-features`, `openai`, `anthropic`, `gemini`, `mcp`, `openai,anthropic,gemini`). Push `headless-evals` to trigger the `ubuntu-latest` + `macos-latest` GitHub Actions run (`.github/workflows/ci.yml` now enforces `INSTA_UPDATE: "no"`).

## Gate 6 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | `capy -p "task"` runs with no prompts, prints the answer, and exits with a meaningful code | Pass | Live Part 1 verified `-p` text, piped stdin, and exact exit codes (`0`, `1`, `2`, `3`) plus `130` (`SIGINT`) in `tests/headless_cli.rs`, with zero `std::process::exit` calls in `src/`. |
| 2 | `--output-format json` and `stream-json` produce versioned output a script can parse, locked by snapshot tests | Pass | Both emit `schema_version: 1` (valid JSON / flushed NDJSON on both success and startup/turn errors, quiet stderr), verified live against Ollama and locked by 6 `insta` snapshots in `src/snapshots/`. |
| 3 | In headless mode, anything that would ask is denied unless an explicit flag or config rule allows it | Pass | `Policy::with_headless(true)` converts every `Decision::Ask` to `Decision::Deny`; live test without `--allow-writes` blocked `write_file` (`hello.txt` not created, `is_error: true`), while `--allow-writes` permitted `write_file`/`edit_file` while keeping `deny_*`, `PathGuard`, `bash`, `run`, and `mcp__*` strictly enforced. |
| 4 | `capy eval` runs the fixture suite across multiple runs, reports a pass rate per task (plus malformed-call stats for `3a. Go/no-go data`), compares against previous runs, and the local model clears the `>= 75%` threshold | Pass | Full 6-task × 3-run sweep (`--runs 3 --temperature 0.0 --threshold 75`) on `qwen3.8-27b` scored **18/18 (100.0%)** with **0/109 (0.0%)** malformed tool calls, logged to `plan/next-gen/3a. Go no-go data.md`, and printed a clean diff against the earlier run (`Regressions: none`). |
| 5 | CI runs fmt, clippy, and tests (with `INSTA_UPDATE=no`) on Linux and macOS, and it's green | Pass (local; push pending) | `.github/workflows/ci.yml` sets `INSTA_UPDATE: "no"` globally across `ubuntu-latest` and `macos-latest` and all 7 feature combinations; full 7-way matrix passed locally on macOS. |
| 6 | Someone else can install and run `capy` from `README.md` alone | Pass | Fresh-user walkthrough in clean temp `XDG_CONFIG_HOME` / `XDG_DATA_HOME` using only the minimal `config.toml` from `README.md` ran `capy -p --output-format json`, `capy sessions`, and offline `capy eval compare` cleanly on the first try. |

## Part 1: Live headless CLI & exit-code checks (`qwen3.8-27b`)

All runs executed against the installed release binary (`~/.cargo/bin/capy`) in isolated `XDG_CONFIG_HOME` / `XDG_DATA_HOME` with `--temperature 0.0`:

| # | Check | Exit code | Result |
| --- | --- | ---: | --- |
| 1 | `capy -p "say hi in three words"` | `0` | Pure stdout (`Hi there friend\n`), empty stderr |
| 2 | `echo "say hi in three words" \| capy -p` | `0` | Pure stdout (`Hi there friend\n`), empty stderr |
| 3 | `capy -p --output-format json "say hi in three words"` | `0` | Valid JSON (`schema_version: 1`, `status: "ok"`, `turns: 1`, `2064 in / 51 out`), empty stderr |
| 4 | `capy -p --output-format stream-json "what does Cargo.toml declare?"` | `0` | 448 valid NDJSON lines (`session_start` → `tool_call_started` → ... → `result`), empty stderr |
| 5 | Deny-by-default (`create hello.txt with hi`, no `--allow-writes`) | `0` | `hello.txt` **not** created; `write_file` returned `is_error: true`, model recovered cleanly |
| 6 | `--allow-writes` (`create hello.txt with hi`) | `0` | `hello.txt` created with `"hi"` |
| 7a | Empty piped stdin (`capy -p < /dev/null`) | `2` | `Error: headless mode (-p) received empty stdin` |
| 7b | Max turns (`--output-format json --max-turns 1 "read every file in src/ and summarize"`) | `3` | Valid JSON with `"status": "max_turns"`, `turns: 1`, empty stderr |
| 7c | Unreachable provider (`--output-format json --endpoint http://127.0.0.1:1 "hi"`) | `1` | Valid JSON with `"status": "error"`, empty stderr |
| 7d | `SIGINT` mid-stream (verified in `tests/headless_cli.rs`) | `130` | Valid JSON with `"status": "cancelled"` |

## Part 2: Full `capy eval` sweep on local Ollama (`qwen3.8-27b`)

Command (locked Gate 6 threshold: **`>= 75%`**):
```sh
capy eval --runs 3 --temperature 0.0 --threshold 75 --model qwen3.8-27b
```

Suite: 6 cheat-proof tasks under `evals/suite/` (5 zero-dep Rust crates + 1 stdlib Python `unittest` repo), hidden grading files injected from `check/` *after* `capy` exits, fresh `TempDir` per trial, total wall time `41m 18s`:

| Task | Language / Type | Pass Rate | Avg Turns | Avg Tokens | Avg Time | Malformed |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `add-feature` | Rust (new API + edge cases) | `3/3 (100%)` | `4.0` | `13,670` | `211.8s` | `0` |
| `multi-file-rename` | Rust (3-file rename + grep check) | `3/3 (100%)` | `5.0` | `15,708` | `90.8s` | `0` |
| `py-off-by-one` | Python stdlib `unittest` (boundary bugs) | `3/3 (100%)` | `7.3` | `22,924` | `203.7s` | `0` |
| `read-only-diagnosis` | Rust (`forbid_edits = true`, no `--allow-writes`) | `3/3 (100%)` | `3.0` | `7,516` | `49.7s` | `0` |
| `refactor-extract` | Rust (extract shared helper) | `3/3 (100%)` | `6.0` | `23,171` | `159.7s` | `0` |
| `tally-bug` | Rust (`edit_file` double-match trap) | `3/3 (100%)` | `6.0` | `18,686` | `108.4s` | `0` |
| **Overall** | **6 tasks × 3 runs** | **`18/18 (100.0%)`** | **`5.2`** | **`16,946`** | **`137.4s`** | **`0/109 (0.0%)`** |

- **Malformed tool calls (`3a. Go/no-go data`):** `0/109 (0.0%)` across all 5 categories (`bad_json=0`, `unknown_tool=0`, `schema_mismatch=0`, `faked_call=0`, `truncated=0`), `response_format=off`. Logged in `plan/next-gen/3a. Go no-go data.md`.
- **Regression comparison:** Automatic comparison against the earlier 1-run `tally-bug` baseline printed clean per-task deltas (`tally-bug: 100% -> 100% (+0%)`, 5 `new` tasks, `Regressions: none`). Offline `capy eval compare` passed with zero config or model flags.

## Part 3: Fresh-user walkthrough & cleanup audit

- **Fresh-user `README.md` walkthrough:** Created only `~/.config/capy/config.toml` from `README.md`'s 3-line Quickstart snippet inside an isolated temp `XDG_CONFIG_HOME` / `XDG_DATA_HOME`. Verified `capy -p --output-format json "say hi in three words"`, `capy sessions`, and offline `capy eval compare` all succeeded on the first try with zero undocumented steps.
- **Cleanup audit:**
  - Zero `TODO`, `FIXME`, or `dbg!` across `src/` and `crates/*/src/`.
  - Zero `std::process::exit` in `src/` or library crates (only the test fixture binary `capy-test-mcp-server` calls it intentionally to simulate crashes).
  - Zero `#[allow(dead_code)]` in `src/` or `capy-core` (all 4 remaining attributes on `AgentEvent` were removed in `ae76caf`).
  - `crates/capy-core` stays strictly free of `reqwest`, `rmcp`, `clap`, concrete tools, eval machinery, and provider implementations.
  - All 8 `insta` snapshots (`src/snapshots/` and `src/eval/snapshots/`) are committed and pass under `INSTA_UPDATE=no`.

## Phase 6 commits

| Commit | Summary |
| --- | --- |
| `76a92c1` | `feat(headless): Add -p mode and headless policy` (6.1) |
| `ae76caf` | `feat(headless): Add JSON output and insta tests` (6.2) |
| `ffcc828` | `feat(cli): Return typed ExitCode from main` (6.3) |
| `7509864` | `test(headless): Add wiremock CLI integration suite` (6.4) |
| `a3d8b9e` | `test(evals): Add 6 cheat-proof eval fixtures` (6.5) |
| `ae7f681` | `feat(providers): Add temperature to ChatOptions` (6.6b) |
| `3684991` | `feat(eval): Add capy eval runner and compare view` (6.6c + 6.7) |
| `721ee5a` | `docs: Harden CI snapshots and polish v1 README` (6.8) |
| `9de8093` | `build(eval): Update Cargo.lock for eval deps` |

## v1 Retrospective

### 1. What held up well across Phases 1–6

- **`AgentEvent` as the single seam:** Interactive CLI (`cli.rs`), REPL (`repl.rs`), headless plain text, `json`, `stream-json`, and `capy eval` all consume the same event stream without touching the agent loop.
- **Single `Policy` choke point + `PathGuard`:** Adding MCP tools (Phase 5) and headless deny-by-default + `--allow-writes` (Phase 6) required zero per-tool permission hacks and kept `deny_*` strictly dominant everywhere.
- **`Provider` trait + 5-crate workspace:** Keeping `capy-core` dependency-clean made `--temperature`, `wiremock` binary tests, and `--no-default-features` local-only builds trivial to maintain.
- **Typed `thiserror` error enums:** Mapping exit codes (`0`, `1`, `2`, `3`, `130`) and malformed tool-call categories (`bad_json`, `unknown_tool`, `schema_mismatch`, `truncated`) came straight from typed variants rather than fragile string matching.
- **Cheat-proof evals with hidden post-run `check/` files:** Running `capy` as a subprocess in a fresh `TempDir` and injecting grading checks only after exit caught real bugs and proved `capy` works identically on Rust and Python repos.

### 2. Sharp edges & tech debt to address before/during v2

- **Double JSON parse in `Typed::run`:** `agent.rs` calls `parse_input` (raw JSON → `Value`) for `Policy::decide`, and `Typed::run` deserializes `Value` into `T::Input` again — fine at v1 scale, clean to simplify if tool call volume rises.
- **Harder eval tasks for v2:** `qwen3.8-27b` scored `100%` (`18/18`, `0/109` malformed) on the 6 v1 tasks, which confirms the harness is rock-solid — v2 evals should add harder multi-file / long-context / tricky-refactor tasks to regain discrimination headroom as prompts and models evolve.
- **Per-provider Stage 2 compaction routing & prompt-cache pricing:** Routing Stage 2 summaries to a smaller/cheaper model and tracking cached input token discounts in `ModelPrice` will matter once v2 runs span many sessions.
- **Live eval wall time on local 27B models:** 18 trials took ~41 minutes sequentially (~137s/trial on `qwen3.8-27b`); keeping quick single-task `--task` smoke runs and `--runs 1` dev loops separate from full `--runs 3` gate sweeps keeps iteration fast.

### 3. Recommended v2 phase order

Following `plan/v2/v2 specs.md`, the cleanest order into v2 is:

1. **Phase 11 (OS sandbox — Seatbelt on macOS / Landlock on Linux) early or in parallel with Phase 7:** Headless mode and `capy eval` now run real commands automatically; OS-level project confinement eliminates the biggest remaining safety limit before multi-session runs (`Phase 10`).
2. **Phase 7 (Project memory) → Phase 8 (Context resets) → Phase 9 (Roles: planner / generator / evaluator + parallel tool calls) → Phase 10 (Long runs):** Build the core long-running loop strictly in dependency order, using Phase 6's `capy eval` + `capy eval compare` to verify every toggle pays its way.
3. **Phase 12 (The capybara TUI):** Layer on top once the long-run dashboard state from Phases 7–10 is concrete.
