# Gate 10 eval: long runs (`capy run`)

## Environment

- Branch: `long-runs` (Phase 10 commits `d7b66dc`..`b4f7c5b` above Gate 9 `807d278`)
- Toolchains:
  - Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew)`
  - Python: `Python 3.15.2`
  - Ollama: `0.40.26`
- Local model tested live (Ollama):
  - `muse-glimmer-1.5:ud-q4_k_xl` (`def9870c9796`, `19 GB`, `llamacpp`, 100% GPU, `capy` context window `32768`, reset threshold `60%`)
- Automated test suite: **451 workspace tests** passing across 6 crates (`agent-capy`: 58 unit + 45 `agent_integration` + 1 `crash_resume` + 14 `headless_cli` + 5 `long_run_integration` + 9 `project_memory`; `capy-core`: 77; `capy-harness`: 72 unit + 3 `roles_integration`; `capy-mcp`: 4 + 1 + 3; `capy-providers`: 46; `capy-tools`: 116), plus `INSTA_UPDATE=no cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo check --no-default-features --all-targets` all clean.

## Gate 10 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | `capy run "<one-paragraph description>"` builds a CLI with ~10 features on a local model, within budget, with every feature verified | Pass | Live run in `/tmp/gate10-cli` (`bookmarks-cli`) planned 10 features (`F001`–`F010`) from one paragraph, built `bookmarks.py` (693 LOC) + `tests/test_bookmarks.py` (1,525 LOC, **144/144 `unittest` tests passing**), finishing 9/10 inside a single 2h resumed run (6.27 features/hr) + `F009` in an 11m29s follow-up pass → **10/10 verified** (`passes: true`, 2x check + smoke, clean git history). |
| 2 | Time and token (and optional USD cost) budgets stop a run cleanly, leaving the repo committed and state resumable | Pass | Live `--max-duration 10m` run in `/tmp/gate10-cli` stopped cleanly at `10m 00s` mid-`F002`: created `wip(F002): paused at budget limit` (`9dc3dc3`), wrote `.capy/handoff.json`, left `git status` empty, persisted `.capy/run.json` (`BudgetExceeded`, `paused_stage: "building"`), and generated `.capy/reports/<run-id>.{md,json}`. Token, USD cost, and `SIGTERM` stops additionally verified in `runner` unit tests and `tests/long_run_integration.rs`. |
| 3 | Stall detection stops a run (or skips the stuck feature) after failing the same feature 3 times, explaining why | Pass | Live `/tmp/gate10-stall` (`F001` hardcoded `sys.exit(1)`, `F002` solvable) skipped `F001` cleanly (`per-feature time limit 300s reached`), saved `.capy/sprints/skipped-F001.patch`, rolled back `impossible.txt`, built & committed `F002` (`af084c5`), and stopped with `StopReason::Stalled` explaining `F001`. Live `task-tracker-cli` (Evaluator ON) also proved global `Stalled` after 3 consecutive skips (`F001`, `F002`, `F003`). Attempt-cap (3 tries) & 2x identical-error early stall verified in `tests/long_run_integration.rs` and `runner::tests`. |
| 4 | `capy run --resume` continues a stopped or `kill -9`'d run from the exact last persisted step | Pass | Live `/tmp/gate10-cli` resumed cleanly **twice** (`resume_count: 2`): first after the 10m wall-clock `BudgetExceeded` stop (granting a fresh budget window while keeping lifetime totals), and second after a real **`SIGKILL` (`pkill -9`, exit 137)** mid-`F002` (`stage: "building"`), preserving uncorrupted `.capy/run.json` and continuing without re-running `F001`. |
| 5 | A run report (Markdown + JSON) lists features, sessions, resets, evaluator verdicts, elapsed time, and tokens | Pass | `.capy/reports/<run-id>.md` and `.json` written atomically on every run finish (pass, budget stop, and stall), listing features, attempts, resets, skip patch paths, sessions, elapsed time, tokens, throughput (`features/hr`), and efficiency (`features/1M tok`); formats locked by 6 `insta` snapshots in `capy-harness::report`. |
| 6 | Runs default to 1 hour, attended; longer budgets require an explicit flag, and unattended overnight runs are refused until Real isolation (#5) exists | Pass | Live CLI verified all 4 guardrails exit `2` with actionable messages (`--unattended`, `--max-duration 2h` without `--allow-long-run`, `--max-duration 5h --allow-long-run`, and `--max-cost-usd 1.00` on unpriced local model). |

---

## Part 1: Safe Duration, Unattended & Pricing Guardrails (Live CLI)

```text
$ capy run --unattended "test"
Error: validation error: unattended overnight runs (`--unattended`) are refused until Real isolation (#5) exists

$ capy run --max-duration 2h "test"
Error: validation error: `--max-duration` (7200s) exceeds the 1h default; pass `--allow-long-run` explicitly for attended runs up to 4h

$ capy run --max-duration 5h --allow-long-run "test"
Error: validation error: `--max-duration` (18000s) exceeds the 4h attended ceiling; overnight runs (>4h) are refused until Real isolation (#5) exists

$ capy run --max-cost-usd 1.00 "test"
Error: validation error: `--max-cost-usd` requires `[pricing]` entries for active model(s): muse-glimmer-1.5:ud-q4_k_xl
```

---

## Part 2: 10-Feature CLI (`bookmarks-cli`) + Budget Stop + Real `kill -9` `--resume`

Scratch repo: `/tmp/gate10-cli`, model: `ollama/muse-glimmer-1.5:ud-q4_k_xl`.

### Phase A — Planning + 10m Wall-Clock Budget Stop
- Command: `printf "y\n" | capy run --allow-writes --no-evaluator --max-duration 10m --max-feature-duration 15m --show-reasoning=false "<one-paragraph 10-feature bookmarks CLI spec>"`
- Planner ran read-only (`glob`, `grep`, `write_plan`) and produced `.capy/spec.md`, `.capy/verify.toml`, and 10 ordered features (`F001`–`F010`), approved once (`y`).
- `F001` passed 2/2 + smoke (`f8b4f64`) at `9m 45s`; `F002` started and hit the 10m wall-clock cap at `10m 00s`.
- **Post-stop state verified:**
  - `git status --short`: clean (empty)
  - `git log -1 --oneline`: `9dc3dc3 wip(F002): paused at budget limit`
  - `.capy/handoff.json`: present (1,091 bytes)
  - `.capy/run.json`: `"stage": "finished"`, `"paused_stage": "building"`, `"active_feature": "F002"`, `"stop_reason": {"kind": "budget_exceeded", "limit": "wall_clock", "detail": "wall-clock limit 600s reached"}`

### Phase B — Budget `--resume` + Real `kill -9` (`SIGKILL`) Mid-Build
- Command: `capy run --resume --allow-writes --no-evaluator --max-duration 2h --allow-long-run --max-feature-duration 15m --show-reasoning=false < /dev/null`
- Resumed directly at `F002` (`resume_count: 1`, consumed `.capy/handoff.json`).
- Killed mid-build with `pkill -9 -f "capy run --resume"` → **exit code 137**.
- `.capy/run.json` validated cleanly with `python3 -m json.tool` (`"stage": "building"`, `"active_feature": "F002"`, `"resume_count": 1`).

### Phase C — Post-`kill -9` `--resume` & Follow-up Completion (`10/10`)
- Resumed via `capy run --resume --allow-writes --no-evaluator --max-duration 2h --allow-long-run --max-feature-duration 15m --show-reasoning=false < /dev/null`.
- Completed **9/10 features** (`F001`–`F008` + `F010`) in `1h 26m 10s` cumulative across **20 sessions, 7 context resets, 2 resumes, 2,316,043 tokens** (`6.27 features/hr`, `3.89 features/1M tokens`).
- `F009` (`export`) hit its 15m per-feature budget after 2 resets while writing tests against the growing 1,400-line test file → saved `.capy/sprints/skipped-F009.patch` (13,793 bytes), rolled back cleanly, and let `F010` (`summary`) build and pass 13/13 tests cleanly (`476e79a`).
- A single follow-up `capy run --trust --allow-writes --no-evaluator --max-duration 20m --max-feature-duration 15m` picked up `F009` automatically from `.capy/features.json` (no `<goal>` needed) and completed it in `11m 29s` (3 resets, 386,776 tokens) → **`all features passed` (`10/10`)**, `Ran 144 tests in 4.572s OK`, clean `git status`.

### Final `git log --oneline` (`/tmp/gate10-cli`)
```text
70943cf (HEAD -> main) feat(F009): Export command implemented: JSON (default, all fields, I
476e79a feat(F010): summary command implemented (compute_summary + cmd_summa
4454ce7 feat(F008): Duplicate-URL rejection already in bookmarks.py; added 1
866d5f3 feat(F007): Added favorite/unfavorite commands and list --favorites
cebbeb9 feat(F006): Added list --tag case-insensitive tag filtering with fil
4a89843 feat(F005): Added tag/untag commands storing lowercase deduplicated
3bce477 feat(F004): Added delete command removing bookmark by ID (non-zero e
8c21d1f feat(F003): Added case-insensitive search by title/URL substring (re
4d06da5 feat(F002): Added list command printing bookmarks in ID order with I
9dc3dc3 wip(F002): paused at budget limit
f8b4f64 feat(F001): Scaffolded bookmarks.py with --db and add command (seque
0ed36fb chore: init repo
```

### Verbatim Excerpt of Generated Run Report (`.capy/reports/run-01a2b1ca8f0d71aabed294a664fc2d6e.md`)
```markdown
# Run Report: run-01a2b1ca8f0d71aabed294a664fc2d6e

- **Stop reason:** stalled: 1 feature(s) skipped: F009 (per-feature time limit 900s reached)
- **Elapsed:** 1h 26m 10s
- **Features:** 9/10 passed (1 skipped, 0 pending)
- **Sessions / Resets / Resumes:** 20 sessions, 7 resets, 2 resumes
- **Tokens:** 2316043 total (2238409 in, 77634 out)
- **Throughput:** 6.27 features/hour
- **Efficiency:** 3.89 features/1M tokens
```

---

## Part 3: Live Stall Detection & Rollback (`/tmp/gate10-stall`)

Repo with `F001` (always exits `1`, prints `IMPOSSIBLE_CHECK_ERROR`) and `F002` (create `ok.txt` containing `'hello gate10'` AND assert `impossible.txt` does **not** exist):
- `F001` created `impossible.txt`, failed `mark_passing` run 1/2, performed a cooperative reset, and hit `--max-feature-duration 5m`.
- Harness saved `.capy/sprints/skipped-F001.patch` (370 bytes) and rolled back `impossible.txt` cleanly.
- `F002` confirmed `impossible.txt` was absent, created `ok.txt`, passed 2/2 + smoke in **53s**, and committed `af084c5`.
- Final report: `stalled: 1 feature(s) skipped: F001 (per-feature time limit 300s reached)`, `1/2 passed`, `78,344` tokens, `git status` clean.

---

## Part 4: Long-Run Eval Baseline (`evals/long_runs/task-tracker-cli`)

6-feature self-contained Python CLI fixture graded by hidden `checks/test_hidden.py`, model: `ollama/muse-glimmer-1.5:ud-q4_k_xl`, `temperature = 0.0`, `runs = 1`, `max_duration = 45m`, `max_feature_duration = 10m`:

| Configuration | Hidden Eval | Features Verified | Sessions (Resets) | Total Tokens | Wall Time | Features / Hour | Features / 1M Tokens | Stop Reason |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Default v2 (Evaluator + Contracts ON) | **FAIL (0/1)** | `0/6` | 8 (`0`) | 399,178 | `1800.4s` (30m) | `0.00` | `0.00` | `stalled: 3 feature(s) skipped: F001, F002, F003 (600s cap)` |
| `--no-evaluator` (Generator + 2x verify) | **PASS (1/1)** | **`6/6`** | 7 (`1`) | 874,984 | `1885.7s` (31m 26s) | **`11.45`** | **`6.86`** | `all features passed` |

`capy eval compare evals/results/gate10-baseline.jsonl evals/results/gate10-baseline-no-eval.jsonl`:
```text
Overall pass rate: 0.0% -> 100.0% (+100.0%)
Malformed rate:    0.0% -> 0.0% (+0.0%)
Context strategy:  default -> default (resets: 0 -> 1, reorient: 0.0% -> 0.0%, early wrap-ups: 0 -> 0)
Long-run metrics:  0/6 -> 6/6 features (features/hr: 0.00 -> 11.45, features/1M tok: 0.00 -> 6.86)
Regressions:       none
```

---

## Real Issues Caught & Observations for Phases 11–12

1. **Fixed live (`b4f7c5b`):** During the first live Part 3 run, `ProjectRunExecutor::build` did not auto-allow the user-trusted `verify.toml` + active feature `check` commands in `Policy` (unlike `build_evaluator_policy`), causing `capy run` to block on interactive `[y/N/a]` approval for already-trusted check commands. Auto-allowing those exact trusted commands fixed this immediately while keeping all deny rules and untrusted commands gated.
2. **Evaluator wall-clock budget on local 19 GB models:** With sprint contracts + Evaluator enabled on `muse-glimmer-1.5`, a single feature routinely exceeds `10m` (causing `F001`–`F003` to hit the per-feature cap on `task-tracker-cli`), whereas `--no-evaluator` achieved **11.45 features/hr** and **100% hidden eval pass rate**. When enabling Evaluator on local models, set `--max-feature-duration 20m+` or `--no-contracts`, or pair a faster/cloud evaluator.
3. **Growing single test file increases reset rate:** By `F009` in `bookmarks-cli`, `tests/test_bookmarks.py` had grown to ~1,400 lines, causing repeated `read_file` calls to trigger 2–3 resets per feature. Splitting tests per feature file (`tests/test_export.py`) or using targeted line offsets will improve throughput significantly.
4. **Minor telemetry polish noted for Phase 12 / follow-up:** When `run_bounded` cancels `build()` mid-reset on a per-feature timeout, partial usage/reset counts accumulated inside the cancelled future are not flushed back to `RunState` (so a timed-out feature shows `attempts: 0, resets: 0` in the report). Passing a shared atomic/mutex accumulator into `build()` would preserve exact partial token/reset counts on timeouts.
5. **Phase 11 & 12 readiness:** `RunEvent` drove clean real-time status lines with zero text scraping (ready for Phase 12's `ratatui` dashboard), and live runs confirmed `bash` / `run` safety denials work cleanly—Phase 11's Seatbelt/Landlock OS sandbox is the remaining prerequisite before lifting the 4h attended ceiling for overnight unattended runs.

## Phase 10 commits

| Commit | Summary |
| --- | --- |
| `d7b66dc` | `feat(harness): Add long-run controller and reports` (10.1–10.6 core) |
| `867ddeb` | `feat(cli): Wire capy run, resume, and signals` (10.1–10.6 CLI + integration tests) |
| `11007a2` | `feat(eval): Add long-run eval mode and fixture` (10.7) |
| `b4f7c5b` | `fix(run): Allow trusted verify checks in generator` (caught during live Gate 10) |
