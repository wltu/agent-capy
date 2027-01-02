# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `agent-capy` (for example, sandbox escapes, `PathGuard` bypasses, WASM capability leaks, egress proxy SSRF bypasses, credential leaks, or terminal escape injection), please report it privately via GitHub Security Advisories on `wltu/agent-capy` rather than opening a public issue.

## Security Model Summary

- **Single `Policy` choke point**: Every built-in, code-intelligence, WASM (`wasm__*`), and MCP (`mcp__*`) tool call is checked before execution. Unknown tools fail closed to `Ask` interactively and `Deny` in `-p` headless mode. Deny rules always beat allow rules, `--allow-writes`, `--trust-wasm`, `--dangerously-allow-all`, and session approvals.
- **Unified `PathGuard`**: File tools and WASI preopens are confined to the canonicalized project root (blocking `..`, outside symlinks, and symlink loops; relaxable only in headless `-p` disposable containers via `--allow-outside-root`) and block sensitive paths by default (`.git`, `.env`, `.env.*`, `**/*.pem`, `**/*.key`, and `~/.config/capy/credentials.toml`).
- **Layered OS & optional microVM isolation**: Commands run inside macOS Seatbelt (`/usr/bin/sandbox-exec`) or Linux Landlock by default, with read-only `.git`/`.capy/`, default-off network access, SSRF/DNS-rebinding-safe HTTP `CONNECT` egress proxy when `allowed_hosts` is configured, Linux NetNS/`cgroups v2` resource limits, throwaway CoW workspaces with human-gated `capy apply`, and optional hardware-virtualized microVMs (Firecracker / Apple `Virtualization.framework`, enabled via `--features microvm`). See [docs/threat-model.md](docs/threat-model.md).
- **WASM capability sandboxing (`capy-wasm`)**: WASI Preview 2 components require a sidecar capability manifest (`.toml`) and pre-execution `sha256(wasm || 0x00 || manifest)` approval (or explicit `--trust-wasm` in headless mode). Preopens are live-validated through `PathGuard` (rejecting `.`, `.git`, `.capy`, `.env`), outbound sockets block loopback/private/link-local ranges, and execution is bounded by CPU fuel/epoch timeouts and memory limits.
- **Secret isolation**: Environment variables always take precedence. Optional keys saved via `/setup` live only in mode-`0600` `~/.config/capy/credentials.toml` (never in `config.toml`). LLM API keys are stripped from child subprocesses (commands, LSP servers, microVMs), and `Debug` output redacts API keys and MCP env/headers.
- **Local IDE IPC**: The `/ide` bridge binds a same-user mode-`0600` Unix domain socket and filters attached paths through `PathGuard`.
- **Untrusted project configs**: Security- and cost-sensitive settings (`provider`, `model`, `[providers.*]`, `endpoint`, `pricing`, `mcp_servers`, `sandbox`, `checkpoints`, `codeintel`, `profiles`, `roles`, `v2`, `run`, `theme`, `theme_colors`, `permissions.allow_run`, `permissions.allow_bash`, etc.) are rejected in repository-local `.capy/config.toml` files.
