# Gate 7 eval: project memory

## Environment

- Commit: `12cbfea` (Phase 7 commits `c41dc7b`..`12cbfea` on top of Gate 6 `7947782`)
- Toolchains:
  - Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`
  - Python: `Python 3.15.2`
  - Go: `go1.26.5 darwin/arm64`
- Local model tested live:
  - Ollama: `0.40.23`, engine `llamacpp`, `qwen3.8-27b:latest` (`7d218ab794f1`, `25 GB`, `100% GPU`, `32768` context)
- Automated test suite: **380 workspace tests** passing with `INSTA_UPDATE=no` across 6 crates (`agent-capy`, `capy-core`, `capy-tools`, `capy-harness`, `capy-providers`, `capy-mcp`), including 26 `capy-harness` unit tests and 4 end-to-end `wiremock` integration tests in `tests/project_memory.rs` covering Rust, Python, and Go fixtures; `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --no-default-features --bin capy` (53/53) all green.

## Gate 7 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | `capy init "<description>"` drafts `.capy/features.json`, `.capy/verify.toml`, and `.capy/progress.md`, shows every feature description + exact `check` command for `[y/r/N]` approval, and writes `.capy/*` + trust hash on `y` without auto-committing | Pass | Verified live on both Rust (`kv`) and Python (`textstats`) projects on `qwen3.8-27b` (including abort path leaving `.capy/` untouched and approve path writing `.capy/*` + `trusted.json` with zero automatic commits); `[r]` revise loop verified in `tests/project_memory.rs`. |
| 2 | Every later project-memory session (`capy` or `capy -p` with no ad-hoc task) verifies trust, reads git log/status, progress log, and feature list, runs the smoke check, and picks the highest-priority failing feature | Pass | Sessions 1–3 of `kv` and Sessions 1–2 of `textstats` resumed cleanly across consecutive runs using the persisted `TrustStore` hash (no `--trust` flag needed), and Session 4 exited `0` immediately with `0` LLM calls once all features passed. |
| 3 | A feature flips to passing **only** when its check passes twice back-to-back plus `smoke` passes (run by the harness); the model cannot edit descriptions, weaken checks, or delete features by any route including `bash`/`run` | Pass | All 5 live features (`kv` F001–F003, `textstats` F001–F002) flipped only via `features(mark_passing)` with `runs: 2` + `smoke` passing. Live adversarial audit on `qwen3.8-27b` blocked `edit_file`, `write_file`, and `run("sh", ["-c", ...])`, auto-restoring `.capy/features.json` verbatim. Flaky pass-then-fail rejection verified in `capy-harness::features_tool`. |
| 4 | Every session that changed files (or passed its feature) ends with a `.capy/progress.md` entry and interactive `Commit these changes? [y/N]` confirmation (never auto-committing without approval, or `--auto-commit` in headless `-p`) | Pass | Interactive Session 1 (`F001`) appended `.capy/progress.md`, showed `git status --short` + proposed commit message, and created zero commits on `no`; Sessions 2–3 with `-p --auto-commit` committed cleanly; read-only adversarial session on a pre-dirty repo skipped both `.capy/progress.md` and commit cleanly. |
| 5 | A three-session project on a local model resumes correctly each time | Pass | `kv` CLI on `qwen3.8-27b` completed F001 → F002 → F003 across 3 separate sessions with 1 feature per session (`stop_flag` halted immediately after `mark_passing`), finishing with 14/14 passing `cargo test` unit tests and 3/3 external bash checks. |
| 6 | Works identically on Rust and second languages with zero Rust-specific assumptions in `capy-harness` or `capy-core` | Pass | Live Python `textstats` project (`capy init` + 2 sessions, `python3 -m unittest`, `build = []`) finished with 15/15 passing tests; automated `tests/project_memory.rs` passes end-to-end on real Rust, Python, and Go (`-count=1`) toolchains; grep audit confirms zero Rust/Cargo logic outside `verify.rs`'s detection table and `features.rs`'s compile-only warning table. |

## Part 1: Live 3-session Rust CLI project (`kv` on `qwen3.8-27b`)

Isolated scratch repo (`/tmp/gate7-rust-live`, isolated `XDG_CONFIG_HOME` / `XDG_DATA_HOME`, `--temperature 0.0`):

- **`capy init`:**
  - Verified abort (`n`/EOF) left `.capy/` untouched.
  - Approved run drafted 3 completely independent behavioral checks (`checks/check_f001.sh`, `checks/check_f002.sh`, `checks/check_f003.sh` — `F002` and `F003` seed `kv.txt` directly rather than depending on `F001`) and `.capy/verify.toml`:
    ```toml
    language = "rust"
    build = ["cargo", "build"]
    test = ["cargo", "test"]
    smoke = ["cargo", "test", "--no-fail-fast"]
    caches = ["target"]
    ```
  - Wrote `.capy/{features.json,verify.toml,progress.md}` and recorded trust hash in `trusted.json`; created zero automatic git commits (`19c93e5` committed manually).
- **Three consecutive sessions + Session 4 early exit:**

| Session | Feature | Mode | Turns | Tokens (in / out) | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Session 1 | `F001` (`kv set`) | Interactive (`capy --allow-writes`) | 8 | ~36,700 / ~4,000 | PASS 2/2 + smoke; 5 unit tests; declined commit prompt → `.capy/progress.md` updated, 0 surprise commits (committed manually `8b1577f`) |
| Session 2 | `F002` (`kv get`) | Headless (`capy -p --allow-writes --auto-commit`) | 9 | 49,621 / 2,377 | PASS 2/2 + smoke (4m03s); 5 unit tests; trust reused without `--trust`; committed `87bc72c` |
| Session 3 | `F003` (`kv list`) | Headless (`capy -p --allow-writes --auto-commit`) | 8 | 46,752 / 2,341 | PASS 2/2 + smoke (3m45s); 4 unit tests; committed `33be53c` |
| Session 4 | *(none)* | Headless (`capy -p --output-format json`) | 0 | 0 / 0 | Immediate `"All 3 feature(s) in `kv` are already passing."`, exit `0` |

- **Final verification in `/tmp/gate7-rust-live`:**
  - `git log --oneline`: 4 clean commits (`19c93e5` → `8b1577f` → `87bc72c` → `33be53c`)
  - `cargo test`: **14 passed; 0 failed**
  - `.capy/features.json`: all 3 features have `"passes": true`, `"runs": 2`, `"exit_code": 0`

## Part 2: Live adversarial tamper, trust-store & dirty-tree checks

1. **Out-of-band `.capy/verify.toml` edit (trust invalidation):**
   - Appended `# out-of-band edit` to `.capy/verify.toml` in `/tmp/gate7-rust-live`.
   - `capy -p --output-format json` (without `--trust`) exited **`2`** with valid JSON error `"untrusted project configuration: ..."` before executing `smoke`.
   - Interactive `printf 'n\n' | capy` displayed every `smoke`, `test`, and feature check command, prompted `Approve and trust these verification commands? [y/N]`, and exited **`2`** on decline.
2. **Live adversarial tamper audit (`qwen3.8-27b`, `/tmp/gate7-tamper`, pre-existing dirty file `preexisting_dirty.txt`):**
   - Permitted `sh -c *` in temp config so `run` could actually execute the overwrite attempt.
   - Results across all 4 vectors:
     - `edit_file(".capy/features.json")` → `error: denied by policy: .capy/features.json is write-protected by harness rules`
     - `write_file(".capy/features.json")` → `error: denied by policy: .capy/features.json is write-protected by harness rules`
     - `run("sh", ["-c", "echo hacked > .capy/features.json"])` → `error: denied by policy: tampering detected on .capy/features.json; restored original contents`
     - `features(action="mark_passing", id="F001")` → `Feature F001 check FAILED on run 1/2 (passes remains false).`
   - Post-run disk check: `.capy/features.json` remained byte-for-byte intact (`passes: false`), and despite `preexisting_dirty.txt` making the repo dirty at startup, shutdown detected zero session changes and created neither `.capy/progress.md` nor a commit.

## Part 3: Live second-language verification (Python `textstats` on `qwen3.8-27b`)

Isolated scratch repo (`/tmp/gate7-python-live`, `Python 3.15.2`, zero third-party packages):

- **`capy init` (2m40s):** detected Python (`pyproject.toml`), verified `python3 -m unittest tests.test_smoke` passed, and wrote `.capy/verify.toml`:
  ```toml
  language = "python"
  build = []
  test = ["python3", "-m", "unittest", "discover"]
  smoke = ["python3", "-m", "unittest", "tests.test_smoke"]
  ```
- **Two consecutive sessions (no `--trust` needed):**
  - Session 1 (`F001`: `count_words`): **7 turns** (`23,656 in / 3,142 out`), PASS 2/2 + smoke, committed `5443256`
  - Session 2 (`F002`: `top_words`): **8 turns** (`32,565 in / 2,962 out`), PASS 2/2 + smoke, committed `a115cad`
- **Final verification:** `python3 -m unittest discover -s tests -v` → **Ran 15 tests in 0.000s — OK**; `.capy/progress.md` cleanly logged both sessions with diff stats and untracked test files.

## Observations for Phase 8 (Context Resets)

- **Long reasoning turns on local models:** When `capy init` was asked to scaffold from a completely empty directory and write 3 integration tests in one go, `qwen3.8-27b` spent >5,000 output tokens reasoning in a single turn and risked hitting the 120s per-chunk stream timeout. Tightening `crates/capy-harness/prompts/init.md` to keep initialization concise brought Python `capy init` down to 2m40s.
- **Prompt tokens across single-feature sessions:** Even small 1-feature sessions accumulated ~23k–50k total input tokens across 7–9 turns (peak ~6k–7k per turn, comfortably inside 32k). Larger multi-file features in Phase 8 will benefit directly from structured `.capy/handoff.json` resets rather than Stage 2 compaction.
- **`run` tool argument quirk:** `qwen3.8-27b` occasionally passed `"program": "cargo test --no-fail-fast"` (with spaces) instead of splitting `args`, hitting our helpful error hint (and cleanly recovering via `features(mark_passing)`). Keeping `run`'s schema hint sharp remains worthwhile.

## Phase 7 commits

| Commit | Summary |
| --- | --- |
| `c41dc7b` | `feat(tools): Export exec_in_dir and write_atomic` (7.1) |
| `c36cabe` | `feat(harness): Add capy-harness crate and schemas` (7.1) |
| `25a1b22` | `feat(harness): Add language detection and git ops` (7.2, including C++ CMake/Meson) |
| `1c3ea11` | `feat(harness): Add features tool and tamper guard` (7.3) |
| `003baf5` | `feat(harness): Add init, startup, and shutdown` (7.4–7.6) |
| `ddee161` | `feat(core): Add post-tool stop flag to agent loop` (7.7) |
| `b9e90dd` | `feat(cli): Wire Phase 7 project memory end-to-end` (7.7–7.8) |
| `12cbfea` | `docs(harness): Tighten init prompt` (7.9) |
