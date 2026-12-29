//! OS-kernel sandbox backends for `agent-capy`:
//! - macOS Seatbelt (`/usr/bin/sandbox-exec`)
//! - Linux Landlock (`landlock` crate + async-signal-safe `pre_exec`)
//! - Explicit detection and fallback diagnostics (never silent degradation)

pub mod cgroup;
pub mod netns;
pub mod proxy;
pub mod seatbelt;
pub mod vm_protocol;
pub mod workspace;

#[cfg(feature = "microvm")]
pub mod firecracker;
#[cfg(feature = "microvm")]
pub mod microvm;
#[cfg(all(target_os = "macos", feature = "microvm"))]
pub mod vz;

#[cfg(target_os = "linux")]
pub mod landlock;

use capy_core::config::SandboxConfig;
use capy_core::sandbox::{
    IsolationCapabilities, PassThroughSandbox, Sandbox, SandboxError, SandboxPolicy,
    SandboxRuntime, SandboxStatus,
};
use std::path::Path;
use std::sync::Arc;

#[cfg(target_os = "macos")]
pub use seatbelt::SeatbeltSandbox;

#[cfg(target_os = "linux")]
pub use landlock::{DetectedLandlockAbi, LandlockSandbox, probe_landlock_abi};

/// Outcome of probing the host OS for a working kernel sandbox backend.
pub struct DetectedBackend {
    pub sandbox: Arc<dyn Sandbox>,
    pub status: SandboxStatus,
    pub capabilities: IsolationCapabilities,
}

/// Initializes a `SandboxRuntime` for `project_root` from user `[sandbox]` config.
///
/// - If `disable_reason` is `Some` (e.g. `--no-sandbox`) or `!config.enabled`, returns a
///   `PassThroughSandbox` with `SandboxStatus::Disabled` (never silent).
/// - Otherwise probes the native OS backend; if unavailable, returns a `PassThroughSandbox`
///   with `SandboxStatus::Fallback` so callers can either warn + fall back (interactive)
///   or fail closed (headless / `capy run`).
pub fn init_sandbox(
    project_root: &Path,
    config: &SandboxConfig,
    language: Option<&str>,
    disable_reason: Option<&str>,
) -> Result<SandboxRuntime, SandboxError> {
    init_sandbox_with_detector(
        project_root,
        config,
        language,
        disable_reason,
        detect_native,
    )
}

/// Keeps a native [`proxy::EgressProxy`] alive for the lifetime of the enclosing `SandboxRuntime`.
struct ProxyBackedSandbox {
    inner: Arc<dyn Sandbox>,
    _proxy: Arc<proxy::EgressProxy>,
}

impl Sandbox for ProxyBackedSandbox {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn is_enforcing(&self) -> bool {
        self.inner.is_enforcing()
    }

    fn wrap_command(
        &self,
        program: &str,
        args: &[String],
        policy: &SandboxPolicy,
    ) -> Result<tokio::process::Command, SandboxError> {
        self.inner.wrap_command(program, args, policy)
    }

    fn execute_direct<'a>(
        &'a self,
        req: capy_core::sandbox::SandboxExecRequest,
    ) -> Option<capy_core::sandbox::SandboxExecFuture<'a>> {
        self.inner.execute_direct(req)
    }
}

/// Same as `init_sandbox`, accepting a custom backend detector for unit testing fallback paths.
pub fn init_sandbox_with_detector<F>(
    project_root: &Path,
    config: &SandboxConfig,
    language: Option<&str>,
    disable_reason: Option<&str>,
    detector: F,
) -> Result<SandboxRuntime, SandboxError>
where
    F: FnOnce(&SandboxPolicy) -> DetectedBackend,
{
    if let Some(reason) = disable_reason {
        return SandboxRuntime::passthrough(
            project_root,
            SandboxStatus::Disabled {
                reason: reason.to_string(),
            },
        );
    }
    if !config.enabled {
        return SandboxRuntime::passthrough(
            project_root,
            SandboxStatus::Disabled {
                reason: "[sandbox] enabled = false in user config".into(),
            },
        );
    }

    let mut policy = SandboxPolicy::from_config(project_root, config, language)?;
    let mut detected = detector(&policy);

    // If `allow_network_for` is configured without an allowlist proxy, matching commands can
    // open unrestricted host sockets, so egress is NOT strictly enforced (required for --yolo).
    if !config.allow_network_for.is_empty() && config.allowed_hosts.is_empty() {
        detected.capabilities.egress_enforced = false;
    }

    // Start and attach the native egress allowlist proxy whenever `[sandbox].allowed_hosts`
    // is configured on an enforcing native runtime.
    if detected.sandbox.is_enforcing()
        && policy.uses_egress_proxy()
        && policy.proxy_localhost_port.is_none()
        && policy.proxy_uds_path.is_none()
    {
        let proxy_cfg = proxy::EgressProxyConfig::new(
            policy.allowed_hosts.clone(),
            policy.allowed_ports.clone(),
        );
        #[cfg(target_os = "macos")]
        {
            match proxy::EgressProxy::start_tcp_sync(proxy_cfg) {
                Ok(p) => {
                    policy.proxy_localhost_port = p.local_addr().map(|a| a.port());
                    detected.sandbox = Arc::new(ProxyBackedSandbox {
                        inner: detected.sandbox,
                        _proxy: Arc::new(p),
                    });
                }
                Err(err) => {
                    detected.capabilities.egress_enforced = false;
                    if let SandboxStatus::Active { warnings, .. } = &mut detected.status {
                        warnings.push(format!(
                            "failed to start native egress proxy (commands remain offline): {err}"
                        ));
                    }
                }
            }
        }
        #[cfg(target_os = "linux")]
        {
            if detected.capabilities.egress_enforced {
                let short_id = &uuid::Uuid::now_v7().simple().to_string()[..16];
                let sock_path = std::path::PathBuf::from(format!("/tmp/capy-p-{short_id}.sock"));
                match proxy::EgressProxy::start_uds_sync(sock_path.clone(), proxy_cfg) {
                    Ok(p) => {
                        policy.proxy_uds_path = Some(sock_path);
                        detected.sandbox = Arc::new(ProxyBackedSandbox {
                            inner: detected.sandbox,
                            _proxy: Arc::new(p),
                        });
                    }
                    Err(err) => {
                        detected.capabilities.egress_enforced = false;
                        if let SandboxStatus::Active { warnings, .. } = &mut detected.status {
                            warnings.push(format!(
                                "failed to start native UDS egress proxy (commands remain offline): {err}"
                            ));
                        }
                    }
                }
            }
        }
    }

    Ok(SandboxRuntime::new(
        detected.sandbox,
        policy,
        config.allow_network_for.clone(),
        detected.status,
    )
    .with_capabilities(detected.capabilities))
}

/// Probes the current OS for a working sandbox backend.
pub fn detect_native(policy: &SandboxPolicy) -> DetectedBackend {
    #[cfg(target_os = "macos")]
    {
        let sbx = seatbelt::SeatbeltSandbox::new();
        match sbx.probe() {
            Ok(()) => {
                let detail = if policy.allow_network {
                    "network on".into()
                } else if policy.uses_egress_proxy() {
                    "egress proxy allowlist only".into()
                } else {
                    "network off".into()
                };
                DetectedBackend {
                    sandbox: Arc::new(sbx),
                    status: SandboxStatus::Active {
                        backend: "macOS Seatbelt",
                        detail,
                        warnings: Vec::new(),
                    },
                    capabilities: IsolationCapabilities {
                        filesystem_sandbox: true,
                        egress_enforced: !policy.allow_network,
                        cow_workspace: false,
                        // macOS lacks Linux cgroups v2 (RLIMIT_FSIZE is best-effort only).
                        resource_limits_enforced: false,
                        microvm: false,
                    },
                }
            }
            Err(err) => DetectedBackend {
                sandbox: Arc::new(PassThroughSandbox),
                status: SandboxStatus::Fallback {
                    reason: unwrap_unavailable_reason(err),
                },
                capabilities: IsolationCapabilities::default(),
            },
        }
    }

    #[cfg(target_os = "linux")]
    {
        match landlock::probe_landlock_abi() {
            Ok(abi) => {
                let current_exe = std::env::current_exe().ok();
                let trampoline_ok = current_exe
                    .as_deref()
                    .is_some_and(netns::probe_trampoline_binary);
                let netns_ok = !policy.allow_network && netns::probe_user_netns().is_ok();
                let use_netns = netns_ok && trampoline_ok;

                let mut cg_enforcement = cgroup::detect_resource_enforcement();
                // `SystemdUserScope` cannot preserve `pre_exec` Landlock closures without
                // routing through `__sandbox-trampoline`; downgrade rather than dropping Landlock.
                if matches!(
                    cg_enforcement,
                    cgroup::ResourceEnforcement::SystemdUserScope
                ) && !trampoline_ok
                {
                    cg_enforcement = cgroup::ResourceEnforcement::RlimitOnly {
                        reason: "systemd user scope requires trampoline-capable capy binary to preserve Landlock".into(),
                    };
                }

                let base_sandbox: Arc<dyn Sandbox> = if trampoline_ok
                    && (use_netns
                        || matches!(
                            cg_enforcement,
                            cgroup::ResourceEnforcement::SystemdUserScope
                        )) {
                    Arc::new(netns::NetNsSandbox::new_with_network(
                        abi,
                        current_exe.unwrap(),
                        use_netns,
                    ))
                } else {
                    Arc::new(landlock::LandlockSandbox::new(abi))
                };

                let cgroups_ok = cg_enforcement.enforces_kernel_cgroups();
                let sandbox: Arc<dyn Sandbox> = if cgroups_ok {
                    Arc::new(cgroup::CgroupWrappedSandbox::new(
                        base_sandbox,
                        cg_enforcement.clone(),
                    ))
                } else {
                    base_sandbox
                };

                let mut warnings = Vec::new();
                let detail = if policy.allow_network {
                    "network on".into()
                } else if use_netns && policy.uses_egress_proxy() {
                    format!("netns + egress proxy; {}", cg_enforcement.label())
                } else if use_netns {
                    format!("netns offline; {}", cg_enforcement.label())
                } else if abi.supports_tcp_network() {
                    "TCP off; UDP/DNS not blocked (unprivileged netns unavailable)".into()
                } else {
                    warnings.push(format!(
                        "{} does not support TCP network isolation (requires Linux >= 6.7 / ABI v4) and unprivileged netns is unavailable; network access is NOT blocked",
                        abi.label()
                    ));
                    "filesystem only (no kernel network isolation)".into()
                };

                let backend_label = if use_netns {
                    "Linux Landlock + NetNS"
                } else {
                    abi.label()
                };

                DetectedBackend {
                    sandbox,
                    status: SandboxStatus::Active {
                        backend: backend_label,
                        detail,
                        warnings,
                    },
                    capabilities: IsolationCapabilities {
                        filesystem_sandbox: true,
                        egress_enforced: !policy.allow_network && use_netns,
                        cow_workspace: false,
                        resource_limits_enforced: cgroups_ok,
                        microvm: false,
                    },
                }
            }
            Err(err) => DetectedBackend {
                sandbox: Arc::new(PassThroughSandbox),
                status: SandboxStatus::Fallback {
                    reason: unwrap_unavailable_reason(err),
                },
                capabilities: IsolationCapabilities::default(),
            },
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = policy;
        DetectedBackend {
            sandbox: Arc::new(PassThroughSandbox),
            status: SandboxStatus::Fallback {
                reason: format!("no OS sandbox backend for {}", std::env::consts::OS),
            },
            capabilities: IsolationCapabilities::default(),
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn unwrap_unavailable_reason(err: SandboxError) -> String {
    match err {
        SandboxError::Unavailable(msg) => msg,
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn simulated_probe_failure_reports_loud_fallback() {
        let dir = TempDir::new().unwrap();
        let rt = init_sandbox_with_detector(
            dir.path(),
            &SandboxConfig::default(),
            Some("rust"),
            None,
            |_| DetectedBackend {
                sandbox: Arc::new(PassThroughSandbox),
                status: SandboxStatus::Fallback {
                    reason: "simulated kernel missing Landlock".into(),
                },
                capabilities: IsolationCapabilities::default(),
            },
        )
        .unwrap();

        assert!(!rt.is_enforcing());
        assert!(!rt.status().is_active());
        assert!(rt.status().startup_line().is_none());
        let warnings = rt.status().warnings();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("simulated kernel missing Landlock"));
        assert!(warnings[0].contains("falling back"));
    }

    #[test]
    fn disabled_via_config_or_flag_reports_disabled_warning() {
        let dir = TempDir::new().unwrap();
        let disabled_cfg = SandboxConfig {
            enabled: false,
            ..SandboxConfig::default()
        };
        let rt_cfg = init_sandbox(dir.path(), &disabled_cfg, None, None).unwrap();
        assert!(!rt_cfg.is_enforcing());
        assert!(matches!(rt_cfg.status(), SandboxStatus::Disabled { .. }));
        assert!(rt_cfg.status().warnings()[0].contains("enabled = false"));

        let rt_flag = init_sandbox(
            dir.path(),
            &SandboxConfig::default(),
            None,
            Some("--no-sandbox"),
        )
        .unwrap();
        assert!(!rt_flag.is_enforcing());
        assert!(matches!(rt_flag.status(), SandboxStatus::Disabled { .. }));
        assert!(rt_flag.status().warnings()[0].contains("--no-sandbox"));
    }
}
