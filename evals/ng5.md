# Gate NG5 Verification Report — Real Isolation

Date: 2026-12-28 · Branch: `real-isolation` (from `v1.0.0`)

## Summary

NG5 layers real defense-in-depth on top of Phase 11's Seatbelt/Landlock filesystem sandbox so unattended `--yolo` multi-hour `/run` sessions (`capy -p "/run --yolo ..."`) can execute arbitrary commands without trusting the model or leaving the real checkout exposed.

## Gate NG5 Checklist

| # | Gate Criterion | Implementation | Verification |
| --- | --- | --- | --- |
| 1 | **Written threat model** (`docs/threat-model.md`) & user-only `[sandbox]` config | [docs/threat-model.md](../docs/threat-model.md), `crates/capy-core/src/config.rs`, `crates/capy-core/src/sandbox.rs` | `ng5_sandbox_isolation_config_parses_validates_and_rejects_project_overrides` rejects `.capy/config.toml` overrides for `allowed_hosts`, `isolation_mode`, resource caps, and `[sandbox.microvm]`; `allowed_hosts_forces_proxy_even_when_allow_network_for_matches` passes. |
| 2 | **SSRF-safe HTTP CONNECT egress proxy + kernel network enforcement** | `crates/capy-sandbox/src/proxy.rs`, `crates/capy-sandbox/src/netns.rs`, `crates/capy-sandbox/src/seatbelt.rs`, `crates/capy-sandbox/src/lib.rs` | `init_sandbox_with_detector` starts a live native `EgressProxy` (`ProxyBackedSandbox`) automatically when `allowed_hosts` is configured. Unit + integration tests verify allowlisted `CONNECT`/HTTP succeeds, while unallowlisted hosts, raw/ambiguous IPs (`127.0.0.1`, `169.254.169.254`, `[::1]`, NAT64/6to4/SIIT), disallowed ports, and DNS-rebinding (`93.184.216.34 + 169.254.169.254`, `::ffff:127.0.0.1`) return `403 Forbidden` and write JSONL audit entries. `seatbelt_forces_traffic_through_egress_proxy_and_blocks_direct_bypass` proves raw TCP bypass fails at the macOS Seatbelt kernel boundary; Linux trampoline (`__sandbox-trampoline`) enforces `CLONE_NEWUSER\|CLONE_NEWNET` (`lo`-only) with UDS↔loopback proxy bridging. |
| 3 | **Throwaway CoW workspace & human-gated `capy apply`** | `crates/capy-sandbox/src/workspace.rs`, `src/apply.rs` | `destructive_command_inside_cow_leaves_real_repo_untouched` proves `rm -rf src/` inside an APFS `clonefile` copy leaves the real checkout 100% untouched. `approved_edits_diff_and_apply_cleanly_while_ignoring_git_and_protecting_capy`, `save_handoff_and_apply_commits_replay_cleanly`, and `git_worktree_fallback_copies_dirty_tracked_and_untracked_files` all pass. |
| 4 | **Resource limits (`cgroups v2` on Linux + `RLIMIT_FSIZE` backstop)** | `crates/capy-sandbox/src/cgroup.rs` | `posix_rlimit_fsize_blocks_oversized_file_writes` stops 4 MB/16 MB disk writes under a 1 MiB cap (`EFBIG`/`SIGXFSZ`). Linux `CgroupScope` (`memory.max`, `memory.swap.max=0`, `pids.max`, `cpu.max`, atomic `cgroup.kill=1`) and `systemd-run --user --scope` verified by unit tests and Linux CI `hostile-escape` job. |
| 5 | **Hostile escape eval suite, MicroVMs (Firecracker + Apple VZ), and `--yolo` gate** | `crates/capy-sandbox/tests/hostile_escape.rs`, `crates/capy-vm-agent`, `crates/capy-sandbox/src/{vm_wire,vm_protocol,microvm,firecracker,vz}.rs`, `crates/capy-harness/src/runner.rs`, `src/run.rs` | All 5 hostile escape tests pass locally and in CI (`hostile-escape` job with `CAPY_REQUIRE_LIVE_SANDBOX=1`). Both `Virtualization.framework` (`vz_shim.m` ARC shim linking `-framework Virtualization`) and Firecracker HTTP-over-UDS + hybrid vsock pass unit tests; `microvm_sandbox_exec_and_delta_sync_end_to_end_with_real_vm_agent` passes end-to-end against the real `capy-vm-agent` binary. `validate_run_safety` refuses `--yolo` unless verified MicroVM or full Linux stack + explicit budget is active. |

## Commands Verified (macOS Apple Silicon host)

- `cargo fmt --all -- --check` — pass
- `cargo clippy --workspace --all-targets -- -D warnings` — pass
- `cargo clippy --no-default-features --all-targets -- -D warnings` — pass
- `cargo clippy --no-default-features --features sandbox --all-targets -- -D warnings` — pass
- `cargo clippy --no-default-features --features microvm --all-targets -- -D warnings` — pass
- `cargo clippy --manifest-path crates/capy-vm-agent/Cargo.toml --offline -- -D warnings` — pass
- `cargo test --workspace` — pass
- `cargo test -p capy-sandbox --test hostile_escape -- --nocapture` — 5/5 pass
- `cargo test -p capy-sandbox --features microvm --lib` — all pass (including Apple `Virtualization.framework` link/probe & Firecracker hybrid vsock)
- `cargo test -p capy-sandbox --features microvm --test microvm_agent_e2e -- --nocapture` — pass

## Provisioning MicroVM Images Locally

To run real booted microVM sessions (`capy -p "/run --isolation microvm ..."` or `capy -p "/run --yolo --max-duration 4h ..."`):

1. Build the shared ARM64/x86_64 Linux kernel + read-only ext4 rootfs (with `git`, `rustc`/`cargo`, `python3`, and `capy-vm-agent`):
   ```sh
   scripts/build-vm-image.sh
   ```
2. On **macOS**, build with `--features microvm` and ad-hoc sign with `com.apple.security.virtualization`:
   ```sh
   cargo build --features microvm
   scripts/codesign-macos-vm.sh target/debug/capy
   ```
3. On **Apple Silicon Linux KVM testing** (Firecracker + `cgroups v2` + NetNS), boot a nested-virt Lima VM:
   ```sh
   limactl start --name=capy-linux scripts/lima-dev.yaml
   ```
