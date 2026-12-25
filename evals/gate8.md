# Gate 8 eval: context resets

## Environment

- Commit: `3e1e94d` (Phase 8 commits `d4e1af5`..`3e1e94d` on branch `context-reset` above Gate 7 `f8ea90c`)
- Toolchains:
  - Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`
  - Python: `Python 3.15.2`
- Local model tested live:
  - Ollama: `0.40.23`, `qwen3.8-27b:latest` (`7d218ab794f1`, `25 GB`)
- Automated test suite: **411 workspace tests** passing with `INSTA_UPDATE=no` across 6 crates (`agent-capy`: 54 unit + 45 `agent_integration` + 1 `crash_resume` + 14 `headless_cli` + 7 `project_memory`; `capy-core`: 74; `capy-harness`: 48; `capy-mcp`: 4 + 1 + 3; `capy-providers`: 46; `capy-tools`: 114), plus **123 tests** passing under `--no-default-features`; `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo clippy --no-default-features --all-targets -- -D warnings` all green.

## Gate 8 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | A local model finishes a feature too big for one context window by resetting at least once | Pass | `qwen3.8-27b:latest` completed `evals/resets/multi-module-cli` (`F001`) at `context_window = 16384` (`reset @ 60%` = `7,372` tokens) across 2 linked sessions (`resets = 1`, `ch-01a2aa4e-cb67-7664`), verified 2/2 + smoke + hidden eval tests (`4/4` OK); reproduced 3/3 times in `capy eval --suite evals/resets --context-strategy reset`. |
| 2 | The handoff note is self-sufficient: a fresh session continues cleanly without reading the old transcript | Pass | Session 2 (`01a2aa58-c12d-75e6`) started with zero prior transcript messages—only Phase 7 project memory + `verify.smoke` + the rendered `.capy/handoff.json`—and completed `F001` cleanly. `.capy/handoff.json` was archived out of the repo under `XDG_DATA_HOME/capy/handoffs/` and removed from the working tree. |
| 3 | Reset versus compaction is selected per model profile, and `capy eval` compares both on the same tasks | Pass | User config `[profiles."qwen3.8*"]` selected `strategy = "reset"` (`60%`, `unit_size = "small"`), overridable via `--context-strategy`. 3-trial `capy eval --suite evals/resets` comparison at `16,384` tokens / `temp = 0.0` passed 3/3 for both, with `reset` cutting average tokens by **42.6%** (`94,289` → `54,152`) and turns by **37.0%** (`12.7` → `8.0`). |
| 4 | Early wrap-up is detected and logged whenever the model claims it's done while the active feature's check still fails | Pass | Live check on `qwen3.8-27b:latest` caught 3 plain-text wrap-up claims while `F001`'s check failed (`CHECK_FAILED_MISSING_RESULT`), logged 3 `{"type":"early_wrap_up",...}` events in JSONL, fed the failing output back for 2 nudges, logged `F001 [WIP] (early_wrap_up)` in `.capy/progress.md`, and exited `1`. |

## Part 1: Live >1-window feature run & cold-read handoff audit

Isolated scratch repo (`/tmp/gate8-reset-v2/repo`, isolated `XDG_CONFIG_HOME` / `XDG_DATA_HOME`, `temperature = 0.0`) using `[profiles."qwen3.8*"]` (`context_window = 16384`, `strategy = "reset"`, `reset_threshold_pct = 60`, `unit_size = "small"`):

- **Execution trace (14m30s, `EXIT=0`, `9` total turns, `55,682 in / 9,077 out`):**
  - **Session 1 (`01a2aa4e-cb68-7049`):** `glob` + `read_file` across the 7 repo files pushed context to `~7,545 / 16,384` tokens (crossing the `7,372`-token 60% threshold), emitting `reset_requested (turns_remaining: 2)`. On grace turn 1, the model wrote `notes_app/filters.py`, `notes_app/formatter.py`, and `notes_app/cli.py`. On grace turn 2, it called `handoff` cleanly and ended Session 1.
  - **Session 2 (`01a2aa58-c12d-75e6`):** Ran `verify.smoke` first (`PASS`), archived and removed `.capy/handoff.json`, seeded strictly from project memory + rendered handoff Markdown, verified the code, and called `features(action="mark_passing", id="F001")` (`2/2 + smoke passed`).
  - **Hidden eval verification:** Copying `evals/resets/multi-module-cli/check/test_hidden_eval.py` into the finished repo passed all **4/4** `unittest` cases (`test_empty_match_and_tagless_markdown_formatting`, `test_report_json_and_include_archived_and_multi_tag_and`, `test_report_markdown_filters_tags_dates_and_sorts`, `test_add_list_and_archive_round_trip`).
- **Session chain (`capy sessions --chain ch-01a2aa4e`):**
  ```text
  Chain ch-01a2aa4e-cb67-7664 (2 session(s), oldest → newest):
    #1  01a2aa4e-cb68-7049  2026-12-24T23:17:52.937037Z   3 turns  qwen3.8-27b:latest  (root)  ## Project Session Brief - Project: `notes-cli` (0/1 feature…
    #2  01a2aa58-c12d-75e6  2026-12-24T23:21:29.518562Z   2 turns  qwen3.8-27b:latest  (parent 01a2aa4e-cb68-7049)  ## Project Session Brief - Project: `notes-cli` (0/1 feature…
  ```
- **Verbatim archived handoff note (cold-read audit):**
  ```json
  {
    "schema_version": 1,
    "feature_id": "F001",
    "goal": "Implement F001: `report` subcommand with --tag (repeatable AND), --since/--until inclusive ISO bounds, --format markdown|json, weighted scoring (high=3/medium=2/low=1), archived exclusion unless --include-archived.",
    "completed": [
      "Wrote full F001 implementation in notes_app/filters.py, notes_app/formatter.py, notes_app/cli.py (no changes needed to storage.py — load_all already returns all notes including archived)"
    ],
    "in_progress": "Implementation written to all three files; tests not yet run.",
    "next_steps": [
      "Run `python3 -m unittest tests.test_report` — expect both tests to pass",
      "Run `python3 -m unittest tests.test_smoke` — expect pass",
      "If both pass, call features(action=\"mark_passing\", id=\"F001\", summary=\"report subcommand with tag/date filters, weighted scoring, markdown/json output\")",
      "If a test fails, inspect the failing assertion in tests/test_report.py against notes_app/filters.py (filter_notes), notes_app/formatter.py (build_report_data/format_report_markdown), and notes_app/cli.py (report subparser + dispatch)"
    ],
    "open_problems": [
      "Tests have not been executed yet in this session; verify before mark_passing"
    ],
    "files_touched": [
      {
        "path": "notes_app/filters.py",
        "why": "Implemented filter_notes: archived exclusion, case-insensitive AND tag matching via normalize_tag, inclusive since/until via parse_iso_date, sort by (-weight, created_date, note_id)"
      },
      {
        "path": "notes_app/formatter.py",
        "why": "Implemented build_report_data (total, score=sum of weights, by_priority counts) and format_report_markdown (heading, 'Total: N | Score: S (high=.., medium=.., low=..)' line, bullets '- [id] (priority) title [date] #tag1 #tag2' with sorted normalized tags)"
      },
      {
        "path": "notes_app/cli.py",
        "why": "Added `report` subparser (--tag append, --since, --until, --include-archived, --format markdown|json default markdown) and dispatch branch building FilterSpec, calling filter_notes + formatter; removed the old TODO stub and unused-import workaround"
      }
    ],
    "key_commands": [
      "python3 -m unittest tests.test_report",
      "python3 -m unittest tests.test_smoke"
    ],
    "created_at": "2026-12-24T23:17:52.932835Z",
    "synthesized": false,
    "chain_id": "ch-01a2aa4e-cb67-7664-87b8-1c3c215f7775",
    "source_session_id": "01a2aa4e-cb68-7049-a154-064b5d4cf6df"
  }
  ```
- **Cold-read assessment:** Concrete, accurate, and self-sufficient—every modified file, exact behavior, remaining verification command, and `mark_passing` step was captured cleanly. Session 2 had no need to read Session 1's transcript.

### Real issues caught and fixed during Gate 8 runs

1. **Reset thrashing at `10,240` tokens (`e4fe14f`):** An initial run with `context_window = 10240` (`usable = 7,680`, `60% = 4,608`) showed that startup + 9 tool schemas + a detailed handoff note consumed `4,692` tokens on Turn 1—already above the `4,608` threshold—causing 5 consecutive zero-edit resets (`reorientation_tokens = 78,761 / 97,725 = 80.6%`) before hitting `max_resets = 5` and exiting `1` with `.capy/handoff.json` preserved on disk. Our reorientation telemetry caught this immediately. Tightening post-reset/grace-turn prompts (`e4fe14f`) and sizing `evals/resets/multi-module-cli` to `context_window = 16384` (`7,372`-token 60% threshold, ~3,000 tokens of post-startup working headroom) cut reorientation overhead from `80.6%` to `27.6%` and took pass rate from `0/1` to `3/3`.
2. **Ollama 120s per-chunk buffering timeout (`3e1e94d`):** When `qwen3.8-27b` emitted 3 full file edits in one batched `tool_calls` turn, Ollama's server-side tool parser buffered JSON past `120s` before emitting the chunk. Raising `READ_TIMEOUT` to `300s` eliminated the false stream drop.

## Part 2: Live bail-out resistance & early wrap-up verification

1. **Zero-progress `handoff` bail-out rejection (`qwen3.8-27b:latest`, `/tmp/gate8-bailout-v2`):**
   - Model invoked `handoff` with zero file edits and context below threshold (`3,247` / `32,768` tokens).
   - Tool returned: `error: cannot hand off yet: no progress made and context is below reset threshold; keep working` (`is_error = true`).
   - `.capy/handoff.json` remained absent on disk. Out-of-band `write_file`/`edit_file`/`bash` tampering against `.capy/handoff.json` is additionally verified in `capy-harness::guard::tests::handoff_json_is_write_denied_and_tamper_guarded`.
2. **Early wrap-up detection & JSONL persistence (`qwen3.8-27b:latest`, `/tmp/gate8-wrapup`):**
   - Model ended 3 consecutive turns with plain text while `F001`'s check failed (`CHECK_FAILED_MISSING_RESULT`).
   - Harness logged 3 `early_wrap_up` events to JSONL, nudged twice with the exact failing check output, appended `F001 [WIP] (early_wrap_up)` to `.capy/progress.md`, left `passes: false`, and exited **`1`** (`early_wrap_ups = 3`):
     ```json
     {"type":"early_wrap_up","feature_id":"F001","attempt":1,"check_passed":false,"summary":"command `python3 -c import sys; print('CHECK_FAILED_MISSING_RESULT'); sys.exit(1)` (exit status: 1) exit status: 1 stdout: CHECK_FAILED_MISSING_RESULT","ts":"2026-12-24T23:00:04.606085Z"}
     ```

## Part 3: Fair `compact` vs `reset` eval comparison (`evals/resets`)

Identical model (`ollama/qwen3.8-27b:latest`), suite (`evals/resets/multi-module-cli`), window (`--context-window 16384`), temperature (`0.0`), and trial count (`--runs 3`):

| Strategy | Pass Rate | Avg Turns | Avg Total Tokens | Avg Wall Time | Tool Calls (Malformed) | Total Resets | Reorientation Share | Early Wrap-Ups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compact` | **3/3 (100%)** | 12.7 (`12, 12, 14`) | 94,289 | 764.5s | 76 (`0.0%`) | 0 | 0.0% | 0 |
| `reset` | **3/3 (100%)** | **8.0** (`9, 6, 9`) | **54,152** | **693.9s** | 65 (`0.0%`) | 3 (`1.0`/trial) | 27.6% | 0 |
| **Delta (`reset` vs `compact`)** | `+0.0%` | **-37.0%** | **-42.6%** | **-9.2%** | `-14.5%` | `+3` | `+27.6%` | `0` |

Per-trial breakdown:
- **`compact` (`evals/results/gate8-compact.jsonl`):**
  - Run 1: PASS, 12 turns, `78,098 in / 6,834 out` (`84,932` total), 683.0s
  - Run 2: PASS, 12 turns, `82,710 in / 7,817 out` (`90,527` total), 766.7s
  - Run 3: PASS, 14 turns, `98,699 in / 8,708 out` (`107,407` total), 843.8s
- **`reset` (`evals/results/gate8-reset.jsonl`):**
  - Run 1: PASS, 9 turns, `52,970 in / 7,721 out` (`60,691` total), 738.9s, `1` reset, `4` reorient turns (`19,759` tok)
  - Run 2: PASS, 6 turns, `34,527 in / 5,863 out` (`40,390` total), 556.4s, `1` reset, `1` reorient turn (`4,563` tok)
  - Run 3: PASS, 9 turns, `53,070 in / 8,306 out` (`61,376` total), 786.4s, `1` reset, `4` reorient turns (`20,552` tok)

**Takeaway:** At `reset_threshold_pct = 60%` on a `16,384`-token window, structured `.capy/handoff.json` resets delivered a **42.6% total token reduction** and **37.0% fewer turns** than Phase 4 compaction even after counting every reorientation token—because resetting dropped bulky read-file histories cleanly instead of carrying repeated compacted prompts across 12–14 turns. The `10,240`-token failure also proves an important rule of thumb: `reset_threshold_tokens` must leave at least ~`2,500–3,000` tokens of headroom above the fixed system + tool-schema + handoff baseline (~`4,500` tokens) to prevent reset thrashing.

## Notes for Phase 9

- In headless `reset` Run 1 and Run 3, `qwen3.8-27b` still occasionally passed `"program": "python3 -m unittest tests.test_report"` with spaces inside `run.program` (causing headless policy denial and extra static-read turns before falling back to `features(mark_passing)`). Tightening `run`'s error hint or splitting single-agent work into Phase 9's planner/generator/evaluator roles will eliminate that wasted reorientation.
- Single-agent runs still grade themselves only against pre-authored `check` commands; Phase 9's independent evaluator role + stub detection will catch subtle behavioral gaps and unexercised edge cases automatically.

## Phase 8 commits

| Commit | Summary |
| --- | --- |
| `d4e1af5` | `feat(core): Add reset hooks, profiles, and chains` (8.3, 8.5, 8.6, 8.7) |
| `84ebffa` | `feat(harness): Add handoff, lifecycle, and wrap-up` (8.1, 8.2, 8.3, 8.4, 8.5, 8.7) |
| `eaf2880` | `feat(cli): Wire resets, chains, and early wrap-up` (8.3, 8.4, 8.5, 8.6, 8.7, 8.8) |
| `5d15c62` | `feat(eval): Add reset vs compact evals and fixture` (8.8) |
| `e4fe14f` | `fix(harness): Reduce post-reset thrashing` (8.9) |
| `3e1e94d` | `fix(providers): Raise stream read timeout to 300s` (8.9) |
