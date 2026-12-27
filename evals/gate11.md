# Gate 11 eval: OS sandbox (Seatbelt & Landlock)

## Environments Verified Live

- **macOS host:** macOS 27.3 (`aarch64-apple-darwin`), `/usr/bin/sandbox-exec` (Seatbelt)
  - Rust `1.99.1`, Python `3.15.2`, Go `go1.26.5 darwin/arm64`
  - **480 passing tests** across 7 crates (`CAPY_REQUIRE_LIVE_SANDBOX=1 cargo test --workspace`; 0 failed, 1 ignored live Ollama test)
- **Linux VM (Lima `capy-linux`):** Ubuntu 26.04 LTS (`aarch64-unknown-linux-gnu`), kernel `Linux 7.0.0-48-generic`, LSMs `lockdown,capability,landlock,yama,apparmor,bpf,ima,evm` (Landlock ABI v5 with filesystem + TCP network isolation)
  - Rust `1.101.0`, Python 3, Go (`golang-go`)
  - **479 passing tests** across 7 crates (`CAPY_REQUIRE_LIVE_SANDBOX=1 cargo test --workspace`; 0 failed, 1 ignored live Ollama test; 1 macOS-only Seatbelt quoting test skipped via `#[cfg(target_os = "macos")]`)
- **Feature & lint checks (both macOS and Linux):**
  - `cargo fmt --all -- --check`: clean
  - `cargo clippy --workspace --all-targets -- -D warnings`: clean on macOS and Linux
  - `cargo clippy --no-default-features --all-targets -- -D warnings` + `cargo test --no-default-features`: clean on macOS and Linux
  - `cargo clippy --no-default-features --features sandbox --all-targets -- -D warnings` + `CAPY_REQUIRE_LIVE_SANDBOX=1 cargo test --no-default-features --features sandbox`: clean on macOS and Linux

## Gate 11 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Approved commands cannot write outside the project root (`touch /tmp/outside`, sibling dirs, symlinks): OS kernel refuses (`EPERM`/`EACCES`) | **Pass (macOS & Linux live)** | `crates/capy-sandbox/tests/sandbox_enforcement.rs::writes_inside_project_succeed_and_outside_writes_are_blocked` verified with `CAPY_REQUIRE_LIVE_SANDBOX=1` on both macOS Seatbelt and Linux 7.0 Landlock: writes inside project succeed, per-command private `TMPDIR` works and cleans up on exit, while `touch /tmp/capy_outside_escape_*`, sibling-dir writes, and symlink escapes fail at the kernel level and append `[sandbox note: ...]`. |
| 2 | Network access is off by default for `run`, `bash`, and verify checks, and enabled per rule (`[sandbox] allow_network_for`) for structured commands only | **Pass (macOS & Linux live)** | `sandbox_enforcement.rs::network_off_blocks_tcp_and_allow_network_for_enables_run_only` verified live on both macOS Seatbelt and Linux 7.0 Landlock ABI v5: blocks TCP connect to `127.0.0.1:<port>` by default (`Operation not permitted` / `Permission denied` + `[sandbox note: ...]`), blocks `BashTool` even when command text matches `allow_network_for` (preventing shell chaining), and allows matching structured `RunTool` invocations. |
| 3 | `.git/` and `.capy/` are read-only to sandboxed commands (while `git status`/`git diff`/`git log` and `.capy/features.json` reads keep working) | **Pass (macOS & Linux live)** | `sandbox_enforcement.rs::git_and_capy_are_readable_but_read_only_even_via_symlinks` + `tests/project_memory.rs::adversarial_bash_tamper_is_restored_and_adhoc_task_bypasses_project_mode` verified live on both macOS and Linux: `git status`, `git diff`, `git log`, and `cat .capy/features.json` succeed; `touch .git/hooks/pre-commit`, `echo hacked >> .capy/features.json`, `rm .capy/features.json`, `mv .capy .capy_moved`, and symlink writes into `.capy` all fail at the kernel level. Trusted harness `capy-harness::git` continues committing cleanly via unsandboxed `exec_in_dir`. |
| 4 | Works natively on macOS (Seatbelt via `/usr/bin/sandbox-exec`) and on Linux in a VM (Landlock via `landlock` crate) | **Pass (macOS & Linux live)** | Both OSes passed full escape suites plus real offline Rust (`cargo test`), Python (`python3 -m unittest`), and Go (`go test ./...`) builds (`sandbox_enforcement::real_rust_and_python_builds_succeed_inside_sandbox_offline` and `project_memory::end_to_end_works_identically_on_rust_python_and_go_fixtures`), plus full `long_run_integration` and `headless_cli` suites. |
| 5 | If the sandbox cannot initialize, `capy` prints a loud stderr warning and never degrades silently (interactive falls back; headless/`capy run` fail closed unless `--no-sandbox` or `enabled = false`) | **Pass** | Verified in `capy-sandbox::tests::simulated_probe_failure_reports_loud_fallback`, `capy-sandbox::tests::disabled_via_config_or_flag_reports_disabled_warning`, `seatbelt::tests::missing_binary_probe_returns_unavailable`, and `capy::tests::fallback_status_allows_interactive_and_fails_closed_when_requested`. Also observed live when running inside a nested macOS Seatbelt sandbox (`sandbox-exec: sandbox_apply: Operation not permitted`). |

---

## Architecture & Landlock Trade-Offs

- **`crates/capy-core/src/sandbox.rs`:** `Sandbox` trait (`wrap_command`), `SandboxPolicy` (with separate `trusted_cache_paths` vs user `writable_paths`), `SandboxStatus`, `SandboxError`, `PassThroughSandbox`, `SandboxRuntime`, trusted per-language home cache map (`trusted_language_caches`), and `canonicalize_or_normalize`.
- **`crates/capy-core/src/config.rs`:** User-only `[sandbox]` config section (`enabled`, `network`, `allow_network_for`, `extra_writable_paths`, `extra_readable_paths`) — rejected if present in untrusted `.capy/config.toml`.
- **`crates/capy-tools/src/exec.rs`:** Explicit split between `exec_in_dir` (unsandboxed, reserved for trusted harness `capy-harness::git`) and `exec_in_dir_sandboxed` (allocates per-command private `TMPDIR`, invokes `Sandbox::wrap_command`, and appends `[sandbox note: ...]` when stderr matches OS denial heuristics).
- **`crates/capy-sandbox/src/seatbelt.rs`:** Invokes `/usr/bin/sandbox-exec` by absolute path with `-D KEY=VALUE` parameters (eliminating SBPL injection; locked by `insta` snapshots), denies all `file-write*` and IP `network*` (including localhost) by default, allows Unix domain sockets, re-denies `.git` & `.capy`, and denies reading `~/.ssh`, `~/.aws`, `~/.gnupg` unless overridden by `extra_readable_paths`.
- **`crates/capy-sandbox/src/landlock.rs`:** Builds the kernel `Ruleset` + `PathFd` rules in the parent process, extracts `OwnedFd` from `RulesetCreated`, and runs only async-signal-safe `prctl(PR_SET_NO_NEW_PRIVS)` + `SYS_landlock_restrict_self` inside `pre_exec` (zero allocations, zero locks).
  - **Linux Landlock allow-only trade-offs (verified live in Lima):**
    1. Because Landlock has no deny rules, `.git` and `.capy` are kept read-only by granting read-only on `project_root` and read+write on every existing top-level entry inside `project_root` except `.git` and `.capy`. As a result, sandboxed `run`/`bash` commands on Linux cannot create *brand-new* files directly in `project_root` (in-process `write_file`/`edit_file` under `PathGuard` still can, and commands can freely write in subdirectories like `src/`, `tests/`, `target/`).
    2. For freshly cloned Rust repos on Linux, `LandlockSandbox` pre-creates `project_root/target` when invoking `cargo` (empty dirs do not dirty `git status`), and ensures trusted built-in home cache dirs (such as `~/.cache/go-build`) exist on disk before opening their `PathFd` so `go test` works on cold machines without opening all of `~/.cache`. Rust crates on Linux should have a `Cargo.lock` present (or created via `write_file`) so `cargo` can update it in-place.
    3. Landlock TCP restrictions (`AccessNet`) require Linux >= 6.7 (ABI v4); on ABI v1–v3, filesystem isolation stays active and `capy` prints a loud stderr warning that kernel TCP isolation is unavailable.
