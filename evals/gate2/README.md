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

## Between rounds

A model that has seen this repo before isn't a fair test. After several runs, change the details (the test's numbers, the function names, which unit is first) and update this README to match.
