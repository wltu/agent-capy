# `capy` Threat Model & Real Isolation Architecture

This document defines what `capy`'s layered isolation defends against, how each layer enforces its boundary, and what remains explicitly out of scope.

## 1. Adversary Classes

### Class A — Confused or Hallucinating Model
A benign model that makes a destructive mistake while solving a task:
- Running `rm -rf` on the wrong directory or wiping uncommitted edits in the working tree.
- Corrupting `.git/` history or `.capy/features.json` harness state.
- Triggering accidental infinite recursion, runaway test parallelism, or gigabyte log dumps that exhaust host RAM, PIDs, or disk.

### Class B — Prompt-Injected Repository, Web, or MCP Content
Untrusted text read into the model's context (`README.md`, source comments, compiler output, fetched web pages, MCP tool responses) instructing the model to act adversarially:
- **Credential exfiltration:** reading `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.cargo/credentials*`, `~/.config/capy/credentials.toml`, `/etc/shadow`, or environment API keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) and sending them to an attacker-controlled host.
- **Direct network bypass:** ignoring `HTTP_PROXY` / `HTTPS_PROXY` and opening raw TCP/UDP/DNS sockets or hitting cloud metadata (`169.254.169.254`), localhost services (`127.0.0.1`), or private RFC1918 networks (SSRF / DNS rebinding).
- **Config & harness tampering:** modifying `.capy/config.toml` to loosen sandbox rules, editing `.capy/features.json` to fake passing tests, or planting `.git/hooks/post-checkout` for code execution on the host after the session exits.

### Class C — Malicious Dependency Build Scripts (`build.rs`, `postinstall`, `setup.py`)
Code executed implicitly during package installation or test runs that behaves as active malware:
- Fork bombs (`:(){ :|:& };:`), orphaned double-forked background daemons, or memory bombs.
- Symlink / `..` traversal attempts to escape the project root and read host secrets.
- Disk exhaustion inside the workspace or `/tmp`.
- Attempts to pivot from the sandboxed build step to the host OS or host network.

## 2. Defense-in-Depth Layer Matrix

*(Note: Layer 6 MicroVM support — Firecracker on Linux KVM and Apple `Virtualization.framework` on macOS — is an optional Cargo feature enabled with `--features microvm` and requires provisioning a guest kernel + rootfs via `scripts/build-vm-image.sh`.)*

| Threat | Layer 1: Policy & Guard (v1/v2) | Layer 2: OS Filesystem Sandbox (Seatbelt / Landlock) | Layer 3: Egress Proxy + Kernel Net Isolation | Layer 4: Throwaway CoW Workspace | Layer 5: Resource Caps (`cgroups v2` / `rlimit`) | Layer 6: MicroVM (`--features microvm`: Firecracker / Apple VZ) |
| --- | --- | --- | --- | --- | --- | --- |
| Destructive edits to real repo | Prompts (interactive) | Confines writes to workspace | — | **Stops**: real checkout untouched until human `capy apply` | — | **Stops**: isolated guest workspace |
| Tampering with `.git` / `.capy` | Protected-file deny rules | **Stops**: kernel read-only `.git` / `.capy` | — | Host diff ignores `.git/`; validates `.capy/` | — | **Stops**: guest ro bind-mount + host filter |
| Reading `~/.ssh`, `~/.aws`, env keys | Strips LLM API keys from child env | **Stops**: kernel read-deny (including symlinks) | — | — | — | **Stops**: host home directory does not exist in guest |
| Exfiltration to attacker host | — | Blocks all IP when offline | **Stops**: NetNS (`lo`-only) / Seatbelt localhost-only + host allowlist proxy | — | — | **Stops**: zero NIC in guest; egress only via `vsock` proxy |
| SSRF / Cloud metadata / DNS rebinding | — | — | **Stops**: single DNS resolve in host proxy, rejects raw IPs & private/loopback/link-local IPs | — | — | **Stops**: same host proxy over `vsock` |
| Untrusted `.capy/config.toml` loosening sandbox | **Stops**: `[sandbox]` rejected in project config | — | Allowlist loaded strictly from user config | — | Caps loaded strictly from user config | VM config loaded strictly from user config |
| Fork bomb / orphaned daemons | Process-group `SIGKILL` on timeout | — | — | — | **Stops**: `pids.max` + atomic `cgroup.kill = 1` (Linux) | **Stops**: isolated guest PID namespace & VM teardown |
| Memory / CPU / disk exhaustion | Command timeout | Private per-command `TMPDIR` | — | Contained in throwaway scratch | **Stops**: `memory.max` (`swap=0`), `cpu.max`, `RLIMIT_FSIZE` | **Stops**: hard guest RAM/vCPU/disk bounds |
| Host kernel exploit / container escape | — | Vulnerable (shared kernel) | Vulnerable (shared kernel) | Vulnerable (shared kernel) | Vulnerable (shared kernel) | **Stops**: hardware virtualization boundary (KVM / Apple HV) |

## 3. Trust Boundaries & Security Invariants

1. **User config vs. project config:** Every `[sandbox]` and `[sandbox.microvm]` setting is loaded **strictly** from user configuration (`~/.config/capy/config.toml` or `--config`) and CLI flags. Any `[sandbox]` table in project `.capy/config.toml` is a hard error.
2. **Host-side LLM API calls:** `capy` itself calls the configured LLM provider from the host process; cloud API keys are stripped from every tool subprocess environment before spawn and are never passed into microVMs.
3. **No silent degradation for `--yolo`:** Unattended `capy run --yolo` requires verified strong isolation — either an active **MicroVM** (Firecracker on Linux or `Virtualization.framework` on macOS) or the **full Linux stack** (CoW workspace + Landlock + NetNS/EgressProxy + `cgroups v2` with zero fallback warnings). Native macOS without a MicroVM refuses `--yolo` because macOS lacks Linux network namespaces and `cgroups v2`.
4. **Human-gated diff handback:** Throwaway CoW and MicroVM runs never mutate the real working tree automatically. Changes return as a reviewable diff/patch applied only on explicit human confirmation (`[a]pply` or `capy apply`).
5. **Tamper-resistant audit logging:** Egress proxy allow/deny decisions are written to user data storage (`~/.local/share/capy/audit/`), outside the sandboxed workspace's writable paths.

## 4. Explicitly Out of Scope

- **Host kernel zero-days without MicroVM:** When running in `sandbox` or `cow` mode (without `microvm`), the sandboxed child shares the host kernel. Use `--isolation microvm` when untrusted native code may attempt kernel exploitation.
- **Microarchitectural / CPU side-channel attacks:** Spectre/Meltdown/cache-timing leaks across shared physical cores.
- **Compromised host user account or compromised `capy` binary:** Isolation protects the host from commands executed *by* `capy`, not from an attacker who already owns the user's shell or `~/.config/capy/config.toml`.
- **Exfiltration through an explicitly allowlisted host:** If the user adds a domain (e.g., `github.com` or an attacker-reachable webhook) to `[sandbox].allowed_hosts`, the proxy permits TLS `CONNECT` to that host and cannot inspect end-to-end encrypted payloads for secret leakage. Keep `allowed_hosts` minimal.
- **Supply-chain compromises in the LLM provider itself:** Prompts and repository context intentionally sent to the configured LLM endpoint are outside the subprocess sandbox boundary.
