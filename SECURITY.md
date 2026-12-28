# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `agent-capy` (for example, sandbox escapes, `PathGuard` bypasses, credential leaks, or terminal escape injection), please report it privately via GitHub Security Advisories on `wltu/agent-capy` rather than opening a public issue.

## Security Model Summary

- **Single `Policy` choke point**: Every built-in and MCP tool call is checked before execution. Unknown tools fail closed to `Ask` interactively and `Deny` in `-p` headless mode. Deny rules always beat allow rules, `--allow-writes`, and session approvals.
- **Unified `PathGuard`**: File tools are confined to the canonicalized project root and block sensitive paths by default (`.git`, `.env`, `.env.*`, `**/*.pem`, `**/*.key`, and `~/.config/capy/credentials.toml`).
- **OS-level command sandboxing**: Shell and command executions run inside macOS Seatbelt (`/usr/bin/sandbox-exec`) or Linux Landlock by default, with read-only `.git`/`.capy/`, default-off network access, and blocked access to saved credentials.
- **Secret isolation**: Environment variables always take precedence. Optional keys saved via `/setup` live only in mode-`0600` `~/.config/capy/credentials.toml` (never in `config.toml`), and `Debug` output redacts all secrets.
- **Local IDE IPC**: The `/ide` bridge binds a same-user mode-`0600` Unix domain socket and filters attached paths through `PathGuard`.
- **Untrusted project configs**: Security-sensitive settings (`provider`, `endpoint`, `mcp_servers`, `sandbox`, `permissions.allow_run`, `permissions.allow_bash`, `pricing`, `roles`, etc.) are rejected in repository-local `.capy/config.toml` files.
