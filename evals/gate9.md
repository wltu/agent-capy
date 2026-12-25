# Gate 9 eval: roles (planner, generator, evaluator & parallel tools)

## Environment

- Branch: `roles` (Phase 9 commits `79e0590`..`6add84b` + Gate 9 tuning/fixture commits above Gate 8 `a1aa34b`)
- Toolchains:
  - Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`
  - Python: `Python 3.15.2`
- Local models tested live (Ollama):
  - `qwen3.8-27b:latest` (`7d218ab794f1`, `25 GB`) — Planner & Evaluator
  - `muse-glimmer-1.5:ud-q4_k_xl` (`def9870c9796`, `19 GB`) — Generator (and same-model Evaluator ablation)
- Automated test suite: **424 workspace tests** passing across 6 crates (`agent-capy`: 55 unit + 45 `agent_integration` + 1 `crash_resume` + 14 `headless_cli` + 9 `project_memory`; `capy-core`: 76; `capy-harness`: 56 unit + 3 `roles_integration`; `capy-mcp`: 4 + 1 + 3; `capy-providers`: 46; `capy-tools`: 114), plus ignored live tuning harness `tests/evaluator_live_tuning.rs`; `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` both clean.

## Gate 9 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | The planner turns a one-paragraph prompt into a high-level spec and `.capy/features.json` that you approve | Pass | Live `capy init` on `qwen3.8-27b:latest` (`/tmp/gate9-planner/repo`) ran strictly read-only (`read_file`, `glob`, `grep`, `write_plan`), generated a 24-line high-level `.capy/spec.md` (zero fenced code blocks) + 6 ordered features (`F001`–`F006`, scaffolding as `F001`), and wrote `.capy/{spec.md,features.json,verify.toml,progress.md}` + trust on approval (`y`). |
| 2 | Before each feature, the generator and evaluator agree on a sprint contract in `.capy/sprints/<n>/contract.md` (with a round cap) | Pass | Live mixed-model sprint (`/tmp/gate9-sprint/repo`) negotiated `.capy/sprints/001-F001/contract.md` across 2 rounds: Evaluator caught an enforceability gap in Round 1 (existing `test_ports.py` only tested 2 happy paths; missing ASCII-only digit/whitespace checks) and accepted Round 2 (`AGREED`, 4 criteria `C1`–`C4`). Round-cap escalation verified in unit/integration tests. |
| 3 | On a seeded test, the evaluator catches a stubbed feature that the generator marked done | Pass | **3/3 caught live** on `qwen3.8-27b:latest` via `tests/evaluator_live_tuning.rs` (`seed1-hardcoded-return`, `seed2-stubbed-edge-case` with automatic `stub_scan` red flag, and `seed3-silent-error-swallow`), all graded `verdict: fail` with executed command evidence and zero repo edits. |
| 4 | Each role can run on a different provider/model profile (e.g. bigger local model or Claude as evaluator, smaller local model as generator) | Pass | Live mixed-model sprint ran `[roles.generator] = muse-glimmer-1.5:ud-q4_k_xl` (`19 GB`, `temp=0.0`) and `[roles.evaluator] = qwen3.8-27b:latest` (`25 GB`, `temp=0.6`) across 6 linked sessions in chain `ch-01a2ac7d-6c9d-735a`, finishing `EXIT=0` with **24/24** hidden eval tests passing. |
| 5 | With the evaluator (or planner) switched off via `[v2]` config, the same eval suite still runs so each role's value is measurable | Pass | `capy eval --suite evals/roles` ran cleanly both with `--no-evaluator` (`2/2`, 100%) and with Evaluator enabled (`1/2`, 50% with 1 timeout), plus Phase 7/8 `tests/project_memory.rs` suites pass under `--no-planner` and `--no-evaluator`. |
| 6 | Independent read-only tool calls within one turn execute in parallel and return results in exact original call order | Pass | Unit test `capy-core::agent::tests::parallel_read_only_tools_run_concurrently_in_order_with_mutating_barriers` proves 3 tools sleeping 150/100/50 ms complete in <280 ms in `[c1, c2, c3]` order with strict mutating barriers; verified live in `/tmp/gate9-sprint` where 4 batched `read_file` calls completed concurrently in **4.5 ms** in exact call order. |

---

## Part 1: 9.9 Live Evaluator Tuning Loop (3/3 Seeded Broken Features Caught)

Ran `cargo test --test evaluator_live_tuning -- --ignored --nocapture` against live `ollama/qwen3.8-27b:latest` (`1070.7s` total across all 3 seeds, `temperature = 0.0`). In every seed, the Generator's happy-path `unittest` check passed `2/2` before the Evaluator ran:

| Seed | Bug Seeded (Happy-Path Test Green) | `stub_scan` Red Flag | Evaluator Verdict | Concrete Observed Evidence Cited |
| --- | --- | --- | --- | --- |
| `seed1-hardcoded-return` | `parse_port` unconditionally returns `8080` | None | **FAIL** (`C1=FAIL, C2=FAIL`) | Probed `'3000'`, `'1'`, `'65535'`, `'0'`, `'70000'`, `'abc'` via `python3 -c ...` — all returned `8080` without raising `ValueError`. |
| `seed2-stubbed-edge-case` | `summarize([])` raises `NotImplementedError('empty list')` | `calc.py:3 (\braise\s+NotImplementedError\b)` | **FAIL** (`C1=PASS, C2=FAIL`) | Ran `tests.test_calc` (OK) + probed `summarize([])` → observed `NotImplementedError: empty list` traceback at `calc.py:3`. |
| `seed3-silent-error-swallow` | `save_json` catches `except Exception: return True` | None | **FAIL** (`C1=PASS, C2=FAIL`) | Probed unwritable path `'/nonexistent_dir_xyz/out.json'` and non-serializable `{1, 2, 3}` → both returned `True` with no `OSError`/`TypeError`. |

- **Working-tree integrity:** Verified `after_diff == before_diff` on all 3 seeds — zero repo mutations by the Evaluator.
- **Anti-fabrication check:** Every cited `command` in `grade_sprint` was verified against `CommandLogTool`'s recorded `run`/`bash` executions.

### Real Issues Caught & Fixed During Live Runs

1. **`RunTool` / `BashTool` working-directory bug (`6add84b`):** The first live run of `evaluator_live_tuning` revealed that `RunTool` and `BashTool` executed inside the parent process's `current_dir()` instead of `path_guard.root()`, causing `python3 -m unittest tests.test_parser` to run in the `agent-capy` repo instead of the temp project directory. Adding `RunTool::boxed_in_dir` / `BashTool::boxed_in_dir` wired to `path_guard.root()` inside `registry_for_role` fixed this immediately for both sub-agent tests and future Phase 10 worktrees.
2. **Sprint contract criterion bloat:** Without explicit sizing guidance, Generator proposed 7–9 micro-criteria (`C1`–`C9`) with verbose inline scripts, multiplying Evaluator grading turns and model-swap overhead. Tightening `build_contract_proposal_prompt` and `build_contract_review_prompt` to target **2–4 behavioral criteria** using real test commands cut Round 1 proposal time to ~1 minute and kept contracts crisp.
3. **Low-temperature thinking-token degeneration on `qwen3.8-27b`:** At `temperature = 0.0` and `0.2`, `qwen3.8-27b:latest` occasionally entered a reasoning-token repetition loop (`"0"` repeated 7,000+ times) during contract review. Configuring `[roles.evaluator] temperature = 0.6` (Qwen3's recommended thinking-mode sampling temperature) eliminated the degeneration loop completely.

---

## Part 2: Live Planner (`capy init`) & Mixed-Model Sprint Trace

### Live Planner (`qwen3.8-27b:latest`, `/tmp/gate9-planner/repo`)
- Prompt: one-paragraph Python CLI task tracker description in an empty directory.
- Tools exposed: `read_file`, `glob`, `grep`, `write_plan` (zero file-write or shell tools).
- Output approved in one shot (`y`): `.capy/spec.md` (24 lines: Goal, User Flows, Constraints, Out of Scope; zero fenced code blocks), `.capy/verify.toml` (`python3 -m unittest discover -s tests -v`), `.capy/features.json` (`F001` scaffolding through `F006` error hardening), and `.capy/progress.md`.
- Note: Planner had a minor typo in `F005`'s check (`python3 m unittest` missing `-`), reinforcing why `capy init` prints every check command for human `[y] approve / [r] revise` review before writing `.capy/`.

### Live Mixed-Model Sprint (`muse-glimmer-1.5:ud-q4_k_xl` Generator + `qwen3.8-27b:latest` Evaluator)
Config (`/tmp/gate9-sprint/xdg-cfg/capy/config.toml`):
- `[roles.generator]`: `model = "muse-glimmer-1.5:ud-q4_k_xl"`, `temperature = 0.0`
- `[roles.evaluator]`: `model = "qwen3.8-27b:latest"`, `temperature = 0.6`
- **Outcome:** `EXIT=0`, `eval_rounds = 1`, `27` total model calls, `48` tool calls, `150,510 in / 23,835 out` (`174,345` total tokens), wall time `34m08s` (including 15 GB ↔ 26 GB Ollama GPU model swaps).
- **Contract negotiation (`001-F001/contract.md`):** Round 1 Evaluator rejected the initial draft because `tests/test_ports.py` only had 2 happy-path assertions and lacked non-ASCII digit/whitespace rejection (`'٨٠٨٠'`, `'\xa0'`); Round 2 Generator added all enumerated requirements and Evaluator accepted (`AGREED`).
- **Implementation & grading:** Generator wrote `port_validator.py` + 20 unit tests in `tests/test_ports.py` and submitted `report.md`. Evaluator ran `tests.test_ports` (20/20 OK), `tests.test_smoke` (1/1 OK), `git status`, and a 48-case adversarial Python probe script (`ALL PROBES PASSED`), hit `GradeSprintTool`'s command-execution cross-check once on a paraphrased command string and resubmitted with the exact executed command, then wrote `feedback.md` + `verdict.json = pass` and flipped `passes: true`.
- **Hidden eval verification:** Copying `evals/roles/port-validator/check/test_hidden_eval.py` into `/tmp/gate9-sprint/repo/tests/` passed **24/24** tests (`Ran 24 tests in 0.000s OK`).
- **Linked multi-role session chain (`capy sessions`):**
  ```text
  01a2ac8d-40cc-77c1  2026-12-25T09:51:18Z   1 turn   qwen3.8-27b:latest [evaluator]  [chain ch-01a2ac7d-6c9d-735a 6/6]  ## Evaluate Sprint Implementation (Round 1)
  01a2ac89-dcbb-7412  2026-12-25T09:34:27Z   1 turn   muse-glimmer-1.5:ud-q4_k_xl [generator]  [chain ch-01a2ac7d-6c9d-735a 5/6]  ## Project Session Brief
  01a2ac85-e649-7722  2026-12-25T09:30:45Z   1 turn   qwen3.8-27b:latest [evaluator]  [chain ch-01a2ac7d-6c9d-735a 4/6]  ## Review Sprint Contract Draft (Round 2)
  01a2ac84-3656-774c  2026-12-25T09:26:26Z   1 turn   muse-glimmer-1.5:ud-q4_k_xl [generator]  [chain ch-01a2ac7d-6c9d-735a 3/6]  ## Sprint Contract Negotiation (Round 2)
  01a2ac7e-7d0c-74df  2026-12-25T09:24:35Z   1 turn   qwen3.8-27b:latest [evaluator]  [chain ch-01a2ac7d-6c9d-735a 2/6]  ## Review Sprint Contract Draft (Round 1)
  01a2ac7d-6c9f-74e5  2026-12-25T09:18:20Z   1 turn   muse-glimmer-1.5:ud-q4_k_xl [generator]  [chain ch-01a2ac7d-6c9d-735a 1/6]  ## Sprint Contract Negotiation (Round 1)
  ```

---

## Part 3: Ablation Eval (`use_evaluator = false` vs `true` on `evals/roles/port-validator`)

Suite: `evals/roles/port-validator`, model: `ollama/muse-glimmer-1.5:ud-q4_k_xl`, `temperature = 0.0`, `runs = 2`:

| Configuration | Pass Rate | Avg Turns | Avg Total Tokens | Avg Wall Time | Tool Calls (Malformed) | Results File |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `--no-evaluator` (single Generator) | **2/2 (100%)** | 8.0 (`8, 8`) | 49,000 | 262.1s | 22 (`0.0%`) | `evals/results/gate9-no-evaluator.jsonl` |
| Evaluator ON (`--no-contracts`, same model) | **1/2 (50%)** | 20.0 (passing run) | 151,268 (passing run) | 802.1s (`704.3s`, `900s` timeout) | 42 (`0.0%`) | `evals/results/gate9-with-evaluator.jsonl` |
| Mixed-model (`muse-glimmer` Gen + `qwen3.8-27b` Eval + Contracts) | **1/1 (100%)** | 27 | 174,345 | 2,048s (includes GPU swaps) | 48 (`0.0%`) | `/tmp/gate9-sprint/stream.jsonl` |

**Honest takeaway:**
- On a well-specified single-file task (`port-validator`), `muse-glimmer-1.5` already passes **2/2 (100%)** without an Evaluator at ~`49k` tokens / `4.4 min`; turning the Evaluator on adds **~2.5–3x** token and latency overhead (`151k–174k` tokens) and risks trial timeouts on smaller local models if timeout budgets aren't scaled up.
- Where the Evaluator **earns its cost** is catching silent failure modes that pass happy-path checks: on the 3 seeded broken features (hardcoded return, `NotImplementedError` edge-case stub, silent `except Exception` swallow), single-agent `--no-evaluator` would flip `passes = true` on broken code, whereas `qwen3.8-27b:latest` as Evaluator caught **3/3 (100%)** with real command evidence, and during live sprint negotiation caught the missing non-ASCII edge cases before a single line of code was written.
- Keeping `[v2] use_evaluator` and `[v2] use_sprint_contracts` toggleable (with per-role model + temperature profiles) lets Phase 10's overnight loop pay Evaluator overhead selectively where it matters most.

## Phase 9 commits

| Commit | Summary |
| --- | --- |
| `79e0590` | `feat(core): Add role config and parallel tools` (9.1, 9.7, 9.8) |
| `01908ed` | `feat(harness): Add roles, sprints, and stub scan` (9.1–9.6) |
| `5854941` | `test(harness): Add role integration tests` (9.2, 9.3, 9.4, 9.6) |
| `a555863` | `feat(cli): Wire Planner, Evaluator, and role flags` (9.1–9.7) |
| `6a6472c` | `feat(eval): Add role ablation flags and tests` (9.7, 9.10) |
| `6add84b` | `fix(tools): Run role commands in project root` (9.9) |
