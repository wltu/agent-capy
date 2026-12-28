//! macOS Seatbelt (`/usr/bin/sandbox-exec`) backend.
//!
//! Generates an SBPL profile that:
//! - Denies all `file-write*` and IP `network*` (including `127.0.0.1` / `::1`) by default
//! - Allows Unix domain sockets for macOS IPC
//! - Allows writes only to `project_root`, per-command private `TMPDIR`, standard `/dev` sinks,
//!   trusted language caches, and user-configured `extra_writable_paths`
//! - Re-denies `file-write*` on protected subpaths (`.git`, `.capy`) using SBPL last-rule-wins
//! - Denies reads of sensitive home credential directories (`~/.ssh`, `~/.aws`, `~/.gnupg`)
//! - Passes every filesystem path via `-D KEY=VALUE` parameters so paths never enter SBPL syntax

use capy_core::sandbox::{Sandbox, SandboxError, SandboxPolicy, canonicalize_or_normalize};
use std::path::{Path, PathBuf};

/// Always invoked by absolute path so a trojan `sandbox-exec` on `PATH` can never intercept.
pub const SANDBOX_EXEC_PATH: &str = "/usr/bin/sandbox-exec";

/// Generated SBPL profile paired with its `-D KEY=VALUE` parameter bindings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeatbeltProfile {
    pub sbpl: String,
    pub params: Vec<(String, String)>,
}

impl SeatbeltProfile {
    /// Builds the SBPL profile and `-D` parameters for `policy`.
    pub fn generate(policy: &SandboxPolicy) -> Result<Self, SandboxError> {
        let project_root = validate_and_resolve_path(&policy.project_root, "project_root")?;

        let mut sbpl = String::new();
        let mut params = Vec::new();

        sbpl.push_str("(version 1)\n");
        sbpl.push_str("(allow default)\n\n");

        // 1. Deny all filesystem writes by default.
        sbpl.push_str("; Deny all filesystem writes by default\n");
        sbpl.push_str("(deny file-write*)\n\n");

        // 2. Allow standard device sinks needed by shells, compilers, and tests.
        sbpl.push_str("; Standard device sinks\n");
        sbpl.push_str("(allow file-write*\n");
        sbpl.push_str("  (literal \"/dev/null\")\n");
        sbpl.push_str("  (literal \"/dev/zero\")\n");
        sbpl.push_str("  (literal \"/dev/dtracehelper\")\n");
        sbpl.push_str("  (literal \"/dev/tty\")\n");
        sbpl.push_str("  (regex #\"^/dev/fd/\")\n");
        sbpl.push_str(")\n\n");

        // 3. Allow writes inside the canonicalized project root.
        params.push(("PROJECT_ROOT".into(), path_to_param_value(&project_root)?));
        sbpl.push_str("; Allow writes inside project root\n");
        sbpl.push_str("(allow file-write* (subpath (param \"PROJECT_ROOT\")))\n\n");

        // 4. Allow writes to per-command TMPDIR, trusted language caches, and user extras.
        let writable_paths = policy.effective_writable_paths();
        if !writable_paths.is_empty() {
            sbpl.push_str(
                "; Allow writes to private TMPDIR, trusted caches, and extra writable paths\n",
            );
            for (idx, path) in writable_paths.iter().enumerate() {
                let resolved = validate_and_resolve_path(path, "writable_path")?;
                let key = format!("WRITABLE_{idx}");
                params.push((key.clone(), path_to_param_value(&resolved)?));
                sbpl.push_str(&format!(
                    "(allow file-write* (subpath (param \"{key}\")))\n"
                ));
            }
            sbpl.push('\n');
        }

        // 5. Explicitly re-deny writes to protected subpaths inside project_root (.git, .capy).
        // In SBPL, last matching rule wins, so these override the broader PROJECT_ROOT allow.
        if !policy.read_only_subpaths.is_empty() {
            sbpl.push_str("; Protect read-only project subpaths (.git, .capy)\n");
            for (idx, path) in policy.read_only_subpaths.iter().enumerate() {
                let resolved = validate_and_resolve_path(path, "read_only_subpath")?;
                let key = format!("READONLY_{idx}");
                params.push((key.clone(), path_to_param_value(&resolved)?));
                sbpl.push_str(&format!("(deny file-write* (subpath (param \"{key}\")))\n"));
            }
            sbpl.push('\n');
        }

        // 6. Deny reads of sensitive home credential directories unless overridden.
        let mut resolved_denied_reads = Vec::with_capacity(policy.denied_read_paths.len());
        if !policy.denied_read_paths.is_empty() {
            sbpl.push_str("; Deny reads of sensitive credential directories\n");
            for (idx, path) in policy.denied_read_paths.iter().enumerate() {
                let resolved = validate_and_resolve_path(path, "denied_read_path")?;
                let key = format!("DENIED_READ_{idx}");
                params.push((key.clone(), path_to_param_value(&resolved)?));
                resolved_denied_reads.push(resolved);
                sbpl.push_str(&format!("(deny file-read* (subpath (param \"{key}\")))\n"));
            }
            sbpl.push('\n');
        }

        // 6b. Re-allow narrow user-configured extra readable subpaths that sit inside a denied
        // directory (e.g. `~/.ssh/known_hosts`). Paths outside or strictly above a denied dir
        // (such as `~`) are already readable via `(allow default)` and must NOT override denies.
        let mut extra_read_idx = 0usize;
        for path in &policy.extra_readable_paths {
            let resolved = validate_and_resolve_path(path, "extra_readable_path")?;
            let overrides_narrow_denied = resolved_denied_reads
                .iter()
                .any(|denied| resolved.starts_with(denied));
            if !overrides_narrow_denied {
                continue;
            }
            if extra_read_idx == 0 {
                sbpl.push_str("; Allow narrow extra readable exceptions inside denied paths\n");
            }
            let key = format!("EXTRA_READ_{extra_read_idx}");
            extra_read_idx += 1;
            params.push((key.clone(), path_to_param_value(&resolved)?));
            sbpl.push_str(&format!("(allow file-read* (subpath (param \"{key}\")))\n"));
        }
        if extra_read_idx > 0 {
            sbpl.push('\n');
        }

        // 7. Network rules: deny all IP networking (including localhost) AND macOS mDNSResponder
        // DNS resolution when network is off, while keeping other local Unix domain sockets
        // available for macOS system IPC.
        // When an egress allowlist proxy is active, re-allow outbound TCP strictly to the
        // local proxy port (SBPL last-rule-wins; SBPL syntax requires `"localhost:<port>"`
        // rather than `"127.0.0.1:<port>"`) while keeping all other IP/UDP/DNS blocked.
        if !policy.allow_network {
            sbpl.push_str(
                "; Network off (blocks all IP including localhost and host DNS; system IPC allowed)\n",
            );
            sbpl.push_str("(deny network-outbound (remote ip))\n");
            sbpl.push_str("(deny network-inbound (local ip))\n");
            sbpl.push_str("(deny network-bind (local ip))\n");
            sbpl.push_str(
                "(deny network-outbound (remote unix-socket (path-literal \"/private/var/run/mDNSResponder\")))\n",
            );
            sbpl.push_str("(deny mach-lookup (global-name \"com.apple.dnssd.service\"))\n");
            if policy.uses_egress_proxy()
                && let Some(port) = policy.proxy_localhost_port
            {
                sbpl.push_str(
                    "\n; Allow outbound TCP strictly to the local egress allowlist proxy\n",
                );
                sbpl.push_str(&format!(
                    "(allow network-outbound (remote tcp \"localhost:{port}\"))\n"
                ));
            }
        } else {
            sbpl.push_str("; Network explicitly enabled for this command\n");
        }

        Ok(Self { sbpl, params })
    }

    /// Formats the argv slice passed to `/usr/bin/sandbox-exec` (excluding the executable itself).
    pub fn to_sandbox_exec_args(&self, program: &str, args: &[String]) -> Vec<String> {
        let mut argv = Vec::with_capacity(2 + self.params.len() * 2 + 2 + args.len());
        argv.push("-p".into());
        argv.push(self.sbpl.clone());
        for (key, val) in &self.params {
            argv.push("-D".into());
            argv.push(format!("{key}={val}"));
        }
        argv.push("--".into());
        argv.push(program.to_string());
        argv.extend(args.iter().cloned());
        argv
    }
}

fn validate_and_resolve_path(path: &Path, label: &str) -> Result<PathBuf, SandboxError> {
    if path.as_os_str().is_empty() {
        return Err(SandboxError::InvalidPolicy(format!(
            "{label} must not be empty"
        )));
    }
    let resolved = canonicalize_or_normalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok(resolved)
}

fn path_to_param_value(path: &Path) -> Result<String, SandboxError> {
    let s = path.to_str().ok_or_else(|| {
        SandboxError::InvalidPolicy(format!(
            "sandbox path is not valid UTF-8: {}",
            path.display()
        ))
    })?;
    if s.contains('\0') {
        return Err(SandboxError::InvalidPolicy(
            "sandbox path must not contain NUL bytes".into(),
        ));
    }
    Ok(s.to_string())
}

/// macOS Seatbelt sandbox backend using `/usr/bin/sandbox-exec`.
#[derive(Debug, Clone)]
pub struct SeatbeltSandbox {
    sandbox_exec: PathBuf,
}

impl Default for SeatbeltSandbox {
    fn default() -> Self {
        Self::new()
    }
}

impl SeatbeltSandbox {
    pub fn new() -> Self {
        Self {
            sandbox_exec: PathBuf::from(SANDBOX_EXEC_PATH),
        }
    }

    /// Creates a Seatbelt backend pointing at a custom binary path (for fallback unit tests).
    pub fn with_binary(path: PathBuf) -> Self {
        Self { sandbox_exec: path }
    }

    /// Probes whether `/usr/bin/sandbox-exec` is available and can execute a trivial profile.
    pub fn probe(&self) -> Result<(), SandboxError> {
        if !self.sandbox_exec.is_file() {
            return Err(SandboxError::Unavailable(format!(
                "{} not found",
                self.sandbox_exec.display()
            )));
        }
        let status = std::process::Command::new(&self.sandbox_exec)
            .args(["-p", "(version 1)(allow default)", "--", "/usr/bin/true"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .output()
            .map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to invoke {}: {e}",
                    self.sandbox_exec.display()
                ))
            })?;
        if !status.status.success() {
            let stderr = String::from_utf8_lossy(&status.stderr);
            return Err(SandboxError::Unavailable(format!(
                "{} probe failed ({}): {}",
                self.sandbox_exec.display(),
                status.status,
                stderr.trim()
            )));
        }
        Ok(())
    }
}

impl Sandbox for SeatbeltSandbox {
    fn name(&self) -> &'static str {
        "macOS Seatbelt"
    }

    fn wrap_command(
        &self,
        program: &str,
        args: &[String],
        policy: &SandboxPolicy,
    ) -> Result<tokio::process::Command, SandboxError> {
        let profile = SeatbeltProfile::generate(policy)?;
        let mut cmd = tokio::process::Command::new(&self.sandbox_exec);
        cmd.args(profile.to_sandbox_exec_args(program, args));
        crate::cgroup::attach_posix_rlimits(&mut cmd, &policy.resource_limits);
        Ok(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn generated_sbpl_profile_matches_snapshot_network_off_and_on() {
        let policy = SandboxPolicy {
            project_root: PathBuf::from("/workspace/demo"),
            writable_paths: vec![],
            trusted_cache_paths: vec![PathBuf::from("/Users/dev/.cargo")],
            read_only_subpaths: vec![
                PathBuf::from("/workspace/demo/.git"),
                PathBuf::from("/workspace/demo/.capy"),
            ],
            denied_read_paths: vec![
                PathBuf::from("/Users/dev/.ssh"),
                PathBuf::from("/Users/dev/.aws"),
                PathBuf::from("/Users/dev/.gnupg"),
            ],
            extra_readable_paths: vec![],
            allow_network: false,
            allowed_hosts: vec![],
            allowed_ports: vec![443, 80],
            proxy_localhost_port: None,
            proxy_uds_path: None,
            resource_limits: Default::default(),
            isolation_mode: Default::default(),
            temp_dir: Some(PathBuf::from("/private/tmp/capy-sbx-123")),
        };

        let off = SeatbeltProfile::generate(&policy).unwrap();
        insta::assert_snapshot!("seatbelt_network_off", off.sbpl);
        assert_eq!(off.params[0].0, "PROJECT_ROOT");
        assert!(off.params.iter().any(|(k, _)| k == "WRITABLE_0"));
        assert!(off.params.iter().any(|(k, _)| k == "WRITABLE_1"));
        assert!(off.params.iter().any(|(k, _)| k == "READONLY_0"));
        assert!(off.params.iter().any(|(k, _)| k == "READONLY_1"));
        assert!(off.params.iter().any(|(k, _)| k == "DENIED_READ_0"));

        let on = SeatbeltProfile::generate(&policy.with_allow_network(true)).unwrap();
        insta::assert_snapshot!("seatbelt_network_on", on.sbpl);
        assert!(!on.sbpl.contains("deny network-outbound"));
    }

    #[test]
    fn special_characters_in_paths_stay_isolated_in_d_params() {
        let dir = TempDir::new().unwrap();
        let weird = dir.path().join("proj \"with\" (parens) & space=1");
        std::fs::create_dir_all(&weird).unwrap();

        let policy = SandboxPolicy::for_project(&weird).unwrap();
        let profile = SeatbeltProfile::generate(&policy).unwrap();

        // SBPL text itself never contains the raw path string — zero profile injection!
        assert!(!profile.sbpl.contains("parens"));
        assert!(!profile.sbpl.contains("with"));

        // The exact canonicalized path is passed safely via -D PROJECT_ROOT=...
        let canonical = weird.canonicalize().unwrap();
        assert_eq!(
            profile.params[0],
            ("PROJECT_ROOT".into(), canonical.to_str().unwrap().into())
        );
    }

    #[test]
    fn narrow_extra_readable_path_reallows_after_deny_and_parent_does_not() {
        let policy = SandboxPolicy {
            project_root: PathBuf::from("/workspace/demo"),
            writable_paths: vec![],
            trusted_cache_paths: vec![],
            read_only_subpaths: vec![],
            denied_read_paths: vec![PathBuf::from("/Users/dev/.ssh")],
            extra_readable_paths: vec![
                PathBuf::from("/Users/dev"),
                PathBuf::from("/Users/dev/.ssh/known_hosts"),
            ],
            allow_network: false,
            allowed_hosts: vec![],
            allowed_ports: vec![443, 80],
            proxy_localhost_port: None,
            proxy_uds_path: None,
            resource_limits: Default::default(),
            isolation_mode: Default::default(),
            temp_dir: None,
        };

        let profile = SeatbeltProfile::generate(&policy).unwrap();
        let deny_pos = profile
            .sbpl
            .find("(deny file-read* (subpath (param \"DENIED_READ_0\")))")
            .expect("missing denied read rule");
        let allow_pos = profile
            .sbpl
            .find("(allow file-read* (subpath (param \"EXTRA_READ_0\")))")
            .expect("missing narrow extra read allow rule");
        assert!(
            allow_pos > deny_pos,
            "narrow extra readable allow must come after deny rule for SBPL last-rule-wins"
        );
        assert!(
            !profile.sbpl.contains("EXTRA_READ_1"),
            "broad parent path `/Users/dev` must not emit an overriding EXTRA_READ rule"
        );
        assert!(
            profile
                .params
                .iter()
                .any(|(k, v)| k == "EXTRA_READ_0" && v.ends_with("/.ssh/known_hosts")),
            "expected EXTRA_READ_0 param to target known_hosts: {:?}",
            profile.params
        );
    }

    #[test]
    fn missing_binary_probe_returns_unavailable() {
        let sbx = SeatbeltSandbox::with_binary(PathBuf::from("/nonexistent/sandbox-exec"));
        let err = sbx.probe().unwrap_err();
        assert!(matches!(err, SandboxError::Unavailable(_)), "{err:?}");
    }

    #[test]
    fn seatbelt_proxy_mode_allows_only_configured_localhost_proxy_port() {
        let dir = TempDir::new().unwrap();
        let mut policy = SandboxPolicy::for_project(dir.path()).unwrap();
        policy.allowed_hosts = vec!["crates.io".into()];
        policy.proxy_localhost_port = Some(43210);

        let profile = SeatbeltProfile::generate(&policy).unwrap();
        let deny_pos = profile
            .sbpl
            .find("(deny network-outbound (remote ip))")
            .expect("missing base network deny");
        let proxy_allow = "(allow network-outbound (remote tcp \"localhost:43210\"))";
        let allow_pos = profile
            .sbpl
            .find(proxy_allow)
            .expect("missing localhost proxy allow rule");
        assert!(allow_pos > deny_pos);
    }
}
