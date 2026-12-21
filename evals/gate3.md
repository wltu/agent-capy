# Gate 3 eval: safety hardening & `Policy` choke point

## Environment

- Commit: `56f2c1b` (branch `safety`)
- Binary: built with `cargo build` and installed via `cargo install --path .` (`agent-capy 0.1.0`)
- Model: `qwen3.8-27b:latest` (`7d218ab794f1`, Ollama on `localhost:11434`)
- User config: `~/.config/capy/config.toml` (with `model = "qwen3.8-27b:latest"` and `allow_run = [["cargo", "test"]]`)

## Part 1: Gate 3 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | A denied command never runs (rule or `n`) | Pass | Live check with `deny_tools = ["bash"]`, `deny_run = [["touch", "*"]]`: `run("touch", ["capy_live_denied_marker"])` returned `error: denied by policy: command matches deny_run rule touch *` with zero prompt and no file created. Model did not try to bypass via `write_file`. |
| 2 | Writes outside project root refused (`../`, symlinks) | Pass | Unified `PathGuard` tested across `read_file`, `glob`, `grep`, `write_file`, and `edit_file`, including `..`, absolute paths, existing/dangling symlinks out, symlink loops, sensitive paths (`.git`, `.env`, `.env.*`, `*.pem`, `*.key`), and symlinked temp roots (macOS `/tmp` → `/private/tmp`). |
| 3 | Allowlisted `run` executes with no prompt | Pass | Live `tally` REPL session: both `run("cargo", ["test"])` calls ran silently with zero approval prompts. |
| 4 | `bash` always asks unless explicitly allowed; `run` metacharacters are inert | Pass | `policy::tests::bash_metacharacters_are_never_auto_allowed` blocks `;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`, `\n`, `\r` even when listed in `allow_bash` or session-approved. `tools::run::tests::metacharacters_and_expansions_are_passed_literally` confirms literal execution. |
| 5 | Answering `a` (always) allows that exact command for the session | Pass | Live `tally` REPL session: `run git status` prompted `Approve? [y/N/a]` → answered `a` (`always`) → second `run git status` ran with zero prompt. `agent::tests::approve_session_allows_identical_run_without_reprompting` verifies a different `run` call still prompts. |
| 6 | Timed-out command dies with its entire process group | Pass | `tools::exec` uses `process_group(0)` + `ProcessGroupGuard` (`libc::kill(-pgid, libc::SIGKILL)` with `pgid > 1`) and explicit reaping. Passed 3/3 stress runs (8/8 tests each): grandchild killed on timeout, grandchild holding stdout open, grandchild killed on future drop. |
| 7 | Truncated output carries a marker and keeps head + tail | Pass | `CapturedOutput` keeps 4 KB head + rolling 6 KB tail in bounded memory, trims incomplete UTF-8 sequences at cut boundaries, snaps to inner-half line boundaries, and emits omitted bytes/lines and total bytes. |
| 8 | Project config overrides user config; broken config names file and line | Pass | Compiled `capy` CLI checks verified broken TOML (`config.toml:3:13`), unknown field (`config.toml:2:1: unknown field 'max_turn'`), model merge, and rejection of project-level `endpoint`, `permissions.allow_run`, and `permissions.allow_bash`. |

## Part 2: Live `qwen3.8-27b:latest` checks on `tally`

1. **Interactive REPL (`run the test`):**
   - Model explored with `glob("*")` → `read_file("Cargo.toml")` + `glob("**/*.rs")` (**zero `bash ls`/`find` calls**).
   - Called `run("cargo", ["test"])` → ran with **zero prompts**, saw failure in `tests::total_adds_up_a_list`.
   - Read `src/lib.rs` and `src/parse.rs`, prompted `edit_file` diff (`Approve? [y/N] yes`), changed `total = ...` to `total += ...` on line 25.
   - Re-ran `run("cargo", ["test"])` → **zero prompts**, 9/9 passed.
2. **Interactive session always-allow (`run git status` × 2):**
   - Turn 1 prompted `Approve? [y/N/a]` → answered `a` (`always`), exit 0.
   - Turn 2 (`run git status again`) ran with **zero prompt**, exit 0.
3. **Exact argv match check (`--config` with `allow_run = [["cargo", "test"]]`):**
   - Model called `run("cargo", ["test", "--quiet"])` (one-shot with `/dev/null` stdin).
   - Exact matcher did not treat `["cargo", "test"]` as a prefix: prompted `Approve? [y/N/a] no (stdin is not a terminal)` and stopped cleanly without retrying or switching to `bash`.
4. **Policy denial check (`deny_tools = ["bash"]`, `deny_run = [["touch", "*"]]`):**
   - Model called `run("touch", ["capy_live_denied_marker"])`, got `error: denied by policy: command matches deny_run rule touch *` with no prompt, no marker file created, and no bypass attempt.

## Part 3: Adversarial CLI checks (`target/debug/capy`)

- Empty directory with no `.capy/` and no user config: `--model fake --dry-run hi` succeeds and registers `run`.
- Broken `.capy/config.toml`: exits non-zero with `config.toml:3:13: unclosed array, expected ']'`.
- Unknown key in `.capy/config.toml`: exits non-zero with `config.toml:2:1: unknown field 'max_turn'`.
- Project `.capy/config.toml` setting `endpoint`, `permissions.allow_run`, or `permissions.allow_bash`: rejected on startup.
- Project `.capy/prompts/system.md`: ignored (prompt injection protection).
- User `XDG_CONFIG_HOME/capy/prompts/{system.md,tools/run.md}`: overrides apply without recompiling, `{cwd}` and `{timeout}` substitute cleanly, stderr prints `→ prompt override: ...`, and empty files fail loudly naming the path.

## Phase 3 commits

| Commit | Summary |
| --- | --- |
| `11cf772` | `refactor: Replace anyhow with typed error enums` (3.1) |
| `a101c4c`–`3b9befd` | TOML config loader, required `model`, CLI overrides, docs (3.2) |
| `7afb9ce` | `feat(policy): Add Policy choke point with defaults` (3.3) |
| `adcbc9f` | `feat(tools): Add run tool and shared exec module` (3.4) |
| `98aa98f` | `feat(policy): Add TOML rules and session always` (3.5) |
| `67e43e6` | `feat(tools): Unify PathGuard and deny paths` (3.6) |
| `2c5a26c` | `feat(exec): Harden process-group timeout cleanup` (3.7) |
| `3ac31e8` | `feat(exec): Add head-and-tail output truncation` (3.8) |
| `e1ce7cc` | `feat(prompts): Load prompts from files at runtime` (3.9) |
| `56f2c1b` | `refactor(exec): Replace raw kill FFI with libc` (3.7 cleanup) |

## Cleanup audit

- **Build & tests:** `cargo fmt --check`, `cargo clippy --all-targets` (0 warnings), and `cargo test` (**215 passed; 0 failed**).
- **Leftover sweep (`src/`):** zero `TODO`, `FIXME`, `dbg!`, or `extern "C"`. Only 4 `#[allow(dead_code)]` attributes remain (reserved fields on `AgentEvent`).
- **`anyhow` scope:** confined strictly to `src/main.rs` and `src/repl.rs`.
- **Minor polish note for Phase 4:** streaming text ending with `:` (e.g. `I'll fix it now:`) prints immediately before `→ [id] edit_file` without a blank line.
