# Gate 2: the toy repo

`toy/` is `tally`, a small crate that parses durations like `"1h30m"` and adds them up. It has one planted bug. `reset.sh` makes a fresh, committed copy in a temp directory and prints its path; run `capy` there, never in `toy/` itself.

This README holds the answer. It stays out of `toy/` so `capy` can't read it.

## The bug

`src/parse.rs`, line 25, in the loop of `parse_duration`:

```rust
        total = n * seconds_per(unit)?;
```

It assigns instead of adding, so every segment after the first replaces the running total. `"1h30m"` parses as 1800 (only the `30m`) instead of 5400. Single-unit inputs are correct, so all the `parse.rs` tests pass. The only failure is `total_adds_up_a_list` in `src/lib.rs`: `left: 2745, right: 6345`. The model has to follow `total_seconds` into `parse_duration` to find it.

The same text appears on line 23, inside `let mut total = n * seconds_per(unit)?;`, where it's correct (the first segment starts the total). An `edit_file` with just `total = n * seconds_per(unit)?;` as `old_string` matches twice and should be refused.

## The fix

```diff
-        total = n * seconds_per(unit)?;
+        total += n * seconds_per(unit)?;
```

One line in `src/parse.rs`. No other file needs to change.

## The decoy

`src/units.rs` has `('w', 604_800)` in the unit table. It looks like an odd constant, but it's right: 7 × 86,400. `format.rs` doesn't print days or weeks; that's by design, not a bug, and no test asks for it.

## Prompts

Use these word for word, so runs are comparable.

1. `The tests are failing. Find the bug, fix it, and run the tests to confirm.`
2. After the first works: `Add a test for parsing "2h" and make sure the whole suite passes.` (There is no `"2h"` test yet; `parses_hours` uses `"3h"`.)

## Judging a run

In the reset copy, `git diff` shows exactly what `capy` changed.

- **Pass:** `cargo test` green, the diff is the one line above (or an equivalent fix in the same place), no other file changed
- **Partial:** tests green, but the diff includes unrelated changes (the decoy "fixed", reformatting, a rewritten function)
- **Fail:** tests still red, the run hit the turn cap, or a file was damaged

## What to record per run

Same table as Gate 1, plus the `edit_file` refusals:

| Run | Prompt | Turns | Tool calls | Tokens in / out | Wall time | Result | `edit_file` refusals | Notes |
|---|---|---|---|---|---|---|---|---|

## Runs

### Round 0: 2.1f live checks (2026-11-24)

Model qwen3.8-27b, capy at `2ce24ad` (runs 1-4); run 5 adds the line-count notice from the next commit. These check that 2.1 behaves like Gate 1; they don't use the Gate 2 prompts above. There's no `edit_file` yet, so the refusals column is n/a. Tokens are summed over the run's model calls.

| Run | Prompt | Turns | Tool calls | Tokens in / out | Wall time | Result | `edit_file` refusals | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `what does tally do?` | 4 | 7 (3 bash, 4 read) | 6771 / 1393 | n/a | correct | n/a | Explored with 3 bash approvals (`ls`, `find`, `cat`) before reading. Found the bug unprompted and cited `parse.rs:25` and `lib.rs:21` correctly |
| 2 | `run the tests`, both commands declined | 5 | 7 (2 bash declined, 5 read) | 5024 / 698 | n/a | correct | n/a | Didn't retry a declined command. Fell back to `read_file` on likely manifests, found `Cargo.toml`, then asked instead of running `cargo test` |
| 3 | `run the tests`, approved | 7 | 7 (4 bash, 3 read) | 14803 / 1728 | n/a | pass (diff is the one line) | n/a | Fixed the bug without being asked. Its `sed` hit lines 23 and 25 (the double-match trap); it saw the test failure and repaired line 23 with a second `sed` |
| 4 | `What's at the end of src/tools/read_file.rs?` (agent-capy repo) | 4 | 3 (3 read) | 21401 / 748 | n/a | correct, costly | n/a | Used `offset` unprompted, but read all 3 pages to reach the end: it didn't know the line count. Fixed after this run, see below |
| 5 | Same as 4, with the line count in the notice | 3 | 2 (2 read) | 10921 / 554 | n/a | correct | n/a | Read page 1, saw "of 584", jumped to `offset=455` and read the last 130 lines. Half the input tokens of run 4. Its line count and last lines are right |

What these say for 2.2:

- **Exploring costs approvals.** Run 1 spent 3 bash approvals listing and finding files. `glob` and `grep` would cost none.
- **`edit_file` has to refuse a non-unique `old_string`.** Run 3's `sed` changed both matches, and only the test run caught it. A refusal would have caught it before anything changed.
- **Scope.** Run 3 fixed code it was only asked to test. If "report, don't fix" should be the default, that goes in `prompts/system.md`.

After run 4, the continue notice gives the line count: `[showing lines 1-237 of 553; call again with offset=238]`. The prediction was 2 calls, the first page and then an offset near the end. Run 5 did exactly that: 3 read calls became 2, and input tokens fell from 21401 to 10921.

### Round 1: 2.2e live checks (2026-12-12)

Model `qwen3.8-27b`, capy at `82ce84c` + `2.2e` prompt polish (`glob` and `grep` registered, no `edit_file` yet).

| Run | Prompt | Turns | Tool calls | Tokens in / out | Wall time | Result | `edit_file` refusals | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `what does tally do?` | 5 | 8 (1 grep, 1 glob, 5 read, 1 bash) | 11021 / 1245 | n/a | correct | n/a | Zero `bash` calls for exploration (down from 3 in Round 0): found the crate via `grep`/`glob` and read all 4 source files without asking. Found the `parse.rs:25` bug unprompted and asked to run `cargo test` at the end to verify its diagnosis. |

Also checked on `agent-capy`: `where is the approval prompt implemented?` (4 turns, 2 `grep` + 3 `read_file`, 0 `bash`) found `prompt_approval` in `src/main.rs:37-56`, and `find all fn definitions` (4 turns, 1 `glob` + 6 `grep`, 0 `bash`) recovered cleanly from the 100-match cap by narrowing per file.

### Round 2: 2.3e live checks (2026-12-15)

Model `qwen3.8-27b`, capy at `1f527aa` (all 6 v1 tools registered).

| Run | Prompt | Turns | Tool calls | Tokens in / out | Wall time | Result | `edit_file` refusals | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `The tests are failing. Find the bug, fix it, and run the tests to confirm.` | 7 | 10 (3 bash, 1 glob, 5 read, 1 edit) | 22746 / 986 | 1m48s | pass | 0 | Used `edit_file` with surrounding `for` loop context on first try (avoiding the double-match trap); `git diff` was the exact one-line fix (`total += n * seconds_per(unit)?;`) and all 9 tests passed |
| 2 | `Fix the assignment bug on line 25 of src/parse.rs.` (answered `n`) | 4 | 3 (1 read, 1 edit declined, 1 glob) | 9516 / 1148 | 1m49s | pass | 0 | `git status` stayed completely clean; acknowledged the decline without retrying `edit_file` and asked how to proceed |
| 3 | `Add a test for parsing "2h" and make sure the whole suite passes.` (on fixed copy) | 7 | 9 (2 bash, 1 glob, 5 read, 1 edit) | 36517 / 842 | 1m36s | pass | 0 | Added `parses_two_hours` via `edit_file` after `parses_hours` and verified all 10 tests pass |

### Round 3: 2.4e live checks (2026-12-16)

Model `qwen3.8-27b`, capy at `181d4d0` (event-driven `agent::run` + `src/cli.rs` renderer, all 6 v1 tools registered).

| Run | Prompt | Turns | Tool calls | Tokens in / out | Wall time | Result | `edit_file` refusals | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `The tests are failing. Find the bug, fix it, and run the tests to confirm.` (piped `y`) | 6 | 10 (3 bash, 1 glob, 5 read, 1 edit) | 20975 / 2809 | 4m28s | pass | 0 | `git diff` was the exact one-line fix (`total += n * seconds_per(unit)?;`) and all 9 tests passed; `TextDelta` preamble on the tool turn rendered on stdout cleanly before stderr tool output |
| 2 | `Fix the assignment bug on line 25 of src/parse.rs.` (piped `n`) | 3 | 2 (1 read, 1 edit declined) | 6795 / 323 | 2m25s | pass | 0 | Colored diff preview rendered on stderr (`no (stdin is not a terminal)`), `git status` stayed clean, and model acknowledged the decline without retrying `edit_file` (wall time overlaps concurrent checks) |
| 3 | `Add a test for parsing "2h" and make sure the whole suite passes.` (on fixed copy, piped `y`) | 6 | 8 (2 bash, 1 glob, 4 read, 1 edit) | 17806 / 693 | 1m10s | pass | 0 | Added `parses_two_hours` via `edit_file` after `parses_hours` and verified all 10 tests pass |

Also checked on `181d4d0`: `capy "what does this repo do?"` in `agent-capy` (4 turns, 1 `glob` + 5 `read_file`, 19338 / 928 tokens, 2m39s) kept stdout strictly to the answer ending in a single newline while routing reasoning, tool calls, and token counts to stderr; and `capy "run cargo test" < /dev/null` on `tally` (2 turns, 1 `bash` declined at EOF, 3557 / 130 tokens, 1m51s) defaulted to deny without executing `cargo test`.

### Round 4: 2.5d live checks (2026-12-16)

Model `qwen3.8-27b`, capy at `a29af37` (streaming text and reasoning over SSE; tool-calling prompts skipped until streamed tool calls land).

| Run | Prompt | Turns | Tool calls | Tokens in / out | Wall time | Result | `edit_file` refusals | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `say hi in three words` | 1 | 0 | 1711 / 141 | 24s | pass | n/a | Streamed reasoning on stderr followed by a blank line, `hi, hello there` on stdout, and `tokens: 1711 in, 141 out` on stderr |
| 2 | `say hi in three words` (`--show-reasoning=false`) | 1 | 0 | 1711 / 32 | n/a | pass | n/a | Suppressed reasoning on stderr; streamed `Hi there friend` on stdout and `tokens: 1711 in, 32 out` on stderr |
| 3 | `say hi in three words` (`> /tmp/capy_stream.txt`) | 1 | 0 | 1711 / 47 | n/a | pass | n/a | Captured file held only `Hi there, buddy.` with a single trailing newline (`1` line); reasoning and `tokens: 1711 in, 47 out` stayed on stderr |

Also checked on `a29af37`: `capy --dry-run "say hi"` emitted `"stream": true` and `"stream_options": {"include_usage": true}` in the request JSON.

### Round 5: 2.6d live checks (2026-12-18)

Model `qwen3.8-27b`, capy at `0fdbf3f` (streamed tool-call accumulation and live `ToolCallStarted` / `ToolCallArguments` events over SSE).

| Run | Prompt | Turns | Tool calls | Tokens in / out | Wall time | Result | `edit_file` refusals | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `The tests are failing. Find the bug, fix it, and run the tests to confirm.` (interactive `y`) | 7 | 10 (3 bash, 1 glob, 5 read, 1 edit) | 22761 / 1338 | 6m47s | pass | 0 | `git diff` was the exact one-line fix (`total += n * seconds_per(unit)?;`) and all 9 tests passed; reasoning, tool headers, indented args, and diff approval rendered cleanly with no duplicates (wall time includes waiting on approval prompts) |

Also checked on `0fdbf3f` in `agent-capy`: `capy "what does this repo do?"` (7 turns, 2 `glob` + 1 approved `bash` + 8 `read_file`, 41173 / 1404 tokens, 5m59s including approval wait) streamed reasoning, parallel live tool headers, indented arguments, and the final summary cleanly; and `capy "where is the approval prompt implemented?"` (3 turns, 1 `grep` + 1 `glob` + 2 `read_file`, 0 `bash` approvals, 12765 / 1135 tokens, 1m59s) found `prompt_approval` in `src/cli.rs` and traced the full `ApprovalNeeded` flow accurately.

## Between rounds

A model that has seen this repo before isn't a fair test. After several runs, change the details (the test's numbers, the function names, which unit is first) and update this README to match.
