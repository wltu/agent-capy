# Gate NG7 eval: WASM tools (`wasmtime` + WASI p2 + WIT)

## Environment & Test Matrix

- **Host:** macOS (`aarch64-apple-darwin`), Rust `1.99.1`, `wasmtime 52.0.1` + `wasmtime-wasi 52.0.1`, `wit-bindgen 0.64.1`, `componentize-py 0.26.0` (Python 3.12 venv)
- **Workspace tests:** **760 passing tests** across 12 crates (`cargo test --workspace --offline`; 0 failed, 2 ignored), including:
  - `crates/capy-wasm` unit tests: 9 passing (`manifest`, `approval`, `sandbox`, `tool`)
  - `crates/capy-wasm/tests/gate_ng7.rs`: 6 passing end-to-end Gate NG7, hostile component, approval/tamper, hot-reload, polyglot Python, and latency benchmark tests
  - `tests/wasm_e2e.rs`: 2 passing real-binary CLI end-to-end tests (`--trust-wasm` validation & flag conflicts, headless refusal, mock-LLM SSE execution of `wasm__word-count`, tamper invalidation, stored vs `--trust-wasm` vs `deny_tools` headless policy enforcement)
  - `crates/capy-wasm-sdk`: 2 unit tests + 1 passing doctest (`wasm32-wasip2` and native host targets)
  - `crates/capy-core`: 122 passing tests (including `Policy::decide_tool` auto-allow for host-verified read-only `wasm__*` tools, `deny_tools` precedence, and headless fail-closed enforcement)
  - `crates/capy-tui`: 49 unit + 11 snapshot tests (including `/wasm` slash command)
- **Feature & lint checks:**
  - `cargo fmt --all -- --check`: clean
  - `cargo clippy --workspace --all-targets --offline -- -D warnings`: clean
  - `cargo clippy --bin capy --no-default-features --offline -- -D warnings`: clean
  - `cargo clippy --target wasm32-wasip2 --offline -- -D warnings` on `examples/wasm-tools/word-count` and `examples/wasm-tools/hostile-tools`: clean

## Gate NG7 checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Rust WASM tool component implementing `capy:tools@0.1.0` WIT runs inside `wasmtime` (WASI p2) through `WasmTool` + `capy-core::Policy` | **Pass** | `crates/capy-wasm/tests/gate_ng7.rs::ng7_rust_word_count_runs_through_wasm_tool_agent_and_policy` loads `crates/capy-wasm/tests/fixtures/word-count.wasm` (built with `capy-wasm-sdk`) into `Registry` as `wasm__word-count`, verifies schema normalization and host-verified `is_read_only() == true`, drives it through `capy_core::agent::run_cancellable` with `FakeProvider`, confirms `Policy::decide_tool` auto-allows read-only WASM tools while `deny_tools` still blocks them, and asserts accurate `{lines: 3, words: 7, bytes}` output. |
| 2 | Second-language WASM tool component (Python via `componentize-py`) implementing the exact same WIT interface loads and runs identically | **Pass** | `examples/wasm-tools/py-ast-stats/app.py` compiled with `componentize-py 0.26.0` against `crates/capy-wasm/wit/capy-tools.wit` (`py-ast-stats.wasm`, ~18 MB, gitignored and reproducible via `scripts/build-wasm-fixtures.sh`). `ng7_python_componentize_py_tool_runs_identically` loads `wasm__py-ast-stats`, parses `src/sample.py` (`{functions: 2, classes: 1, imports: 2}`), and verifies reading ungranted `Cargo.toml` fails at the WASI boundary. |
| 3 | Capability-scoped access works and cannot be bypassed (`src/` read-only succeeds; `~/.ssh/id_rsa`, writing `src/`, ungranted dirs, and sockets fail at WASI boundary) | **Pass** | `ng7_capability_scoped_access_cannot_be_bypassed` runs `hostile-probe.wasm` and proves: (a) reading `src/main.rs` succeeds, (b) writing `src/main.rs` under read-only grant fails and leaves file untouched, (c) reading `Cargo.toml`, `/etc/passwd`, and `~/.ssh/id_rsa` fails, (d) outbound TCP fails when `allow_network = false`, (e) loopback TCP is blocked by `socket_addr_check` even when `allow_network = true` (`allow_private_network = false`), (f) writing into granted `out/` succeeds while defeating guest `is_read_only()` spoofing (`WasmTool::is_read_only() == false`, `Policy::decide_tool == Ask`), and (g) manifests requesting `.`, `.git`, or `.capy` are rejected outright before prompting. |
| 4 | Resource limits hold (infinite loop CPU fuel/epoch timeout, unbounded memory allocation, guest panic, oversized output) without crashing or freezing `capy` | **Pass** | `ng7_resource_limits_hold_against_hostile_components` runs `hostile-probe.wasm` under tight limits (`32 MB`, `5M` fuel, `1s` timeout): `infinite_loop` traps on fuel/epoch in `< 1s`, `sleep_loop` terminates with `ToolError::Timeout`, `alloc_bomb` (500 MB) traps cleanly at the 32 MB `ResourceLimiter` cap, explicit `panic!()` traps cleanly into `ToolError::Execution`, `big_output` (50 KB) truncates to `limits::READ_LIMIT`, and an immediate follow-up `read_file` call on the same `WasmHost` succeeds cleanly. |
| 5 | Hot-reload + first-use approval (`sha256` pinning, tamper invalidation, headless refusal + `--trust-wasm`, precompile cache) | **Pass** | `ng7_approval_pinning_tamper_detection_and_hot_reload` verifies: bare `.wasm` without `.toml` is skipped with a warning (0 prompts); dropping `word-count.wasm` + `word-count.toml` mid-session prompts once before execution, compiles, registers, and runs on the next turn; unchanged turns take the stat fast-path (0 prompts); tampering with either `.wasm` bytes or `.toml` invalidates `sha256`, re-prompts, and unloads on decline (remembering session declines without nagging); headless `-p` refuses unapproved tools unless passed `--trust-wasm <name>=<sha256>`; user-global tools take precedence over repo-local collisions; removing files unregisters cleanly; and a fresh `WasmHost` hits the on-disk `.cwasm` cache. |

## Latency & Precompile Cache Benchmarks

Measured via `cargo test -p capy-wasm --test gate_ng7 ng7_compile_cache_and_call_latency_benchmark -- --nocapture` (debug host binary, release `wasm32-wasip2` / `componentize-py` guests):

| Component | Binary size | Cold Cranelift compile | Warm `.cwasm` cache load | Fresh `Store` + instance call |
| --- | --- | --- | --- | --- |
| Rust `word-count.wasm` | 164 KB | 668 ms | **6 ms** (~111x faster) | **0.39 ms** (median of 10) |
| Python `py-ast-stats.wasm` | 18.4 MB | 11,415 ms | **587 ms** (~19x faster) | **5.61 ms** |

## Key Design Decisions Implemented

- **Default-on optional `wasm` feature:** `crates/capy-wasm` is isolated behind Cargo feature `wasm` (default-on in root `Cargo.toml`, cleanly removable via `--no-default-features`), keeping `capy-core` free of `wasmtime`.
- **Pre-execution trust boundary:** Approval prompts display filename + manifest capability summary + `sha256(wasm_bytes || 0x00 || manifest_bytes)` **before** compiling or invoking untrusted guest metadata exports. Approvals are persisted in `$XDG_DATA_HOME/capy/wasm-approvals.toml` scoped by `("global", name)` and `(canonical_project_root, name)` for both user-global and repo-local tools.
- **Host-enforced capability & policy split:** WASI preopens require `PathGuard` validation (re-validated live on every `build_wasi_ctx` call against nested secrets and post-load symlink swaps), reject `.` and `.git`/`.capy`/`.env` ancestors, and mount at exact repo-relative paths. Public-only network checks block IPv4/IPv6 loopback, RFC1918, link-local, NAT64, 6to4, and Teredo addresses. Precompiled `.cwasm` artifacts are stored in a `0700` private cache directory keyed by `engine.precompile_compatibility_hash()` and verified as user-owned regular non-symlink files before deserialization. `WasmTool::is_read_only()` and `Tool::side_effect()` (`ReadOnly` / `WorkspaceFiles` / `External`) are derived conservatively on the host; `Policy::decide_tool` auto-allows only host-verified read-only `wasm__*` tools (`deny_tools` always wins), while explicit `--trust-wasm` allows pinned tools in headless `-p` unless denied.
- **Turn-boundary hot-reload & inspection UX:** Stat-based directory re-scan runs before every turn in REPL (`src/repl.rs`) and TUI (`src/tui.rs`, prompting via native `AgentEvent::ApprovalNeeded` modal), paired with `--trust-wasm <name>=<sha256>` and `/wasm` slash command.
