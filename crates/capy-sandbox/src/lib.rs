//! OS-kernel sandbox backends for `agent-capy`:
//! - macOS Seatbelt (`/usr/bin/sandbox-exec`)
//! - Linux Landlock (`landlock` crate + async-signal-safe `pre_exec`)
//! - Explicit detection and fallback diagnostics (never silent degradation)

pub mod netns;
pub mod proxy;
pub mod seatbelt;
pub mod workspace;

#[cfg(target_os = "linux")]
pub mod landlock;

use capy_core::config::SandboxConfig;
use capy_core::sandbox::{
    PassThroughSandbox, Sandbox, SandboxError, SandboxPolicy, SandboxRuntime, SandboxStatus,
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

    let policy = SandboxPolicy::from_config(project_root, config, language)?;
    let detected = detector(&policy);
    Ok(SandboxRuntime::new(
        detected.sandbox,
        policy,
        config.allow_network_for.clone(),
        detected.status,
    ))
}

/// Probes the current OS for a working sandbox backend.
pub fn detect_native(policy: &SandboxPolicy) -> DetectedBackend {
    #[cfg(target_os = "macos")]
    {
        let sbx = seatbelt::SeatbeltSandbox::new();
        match sbx.probe() {
            Ok(()) => DetectedBackend {
                sandbox: Arc::new(sbx),
                status: SandboxStatus::Active {
                    backend: "macOS Seatbelt",
                    detail: if policy.allow_network {
                        "network on".into()
                    } else {
                        "network off".into()
                    },
                    warnings: Vec::new(),
                },
            },
            Err(err) => DetectedBackend {
                sandbox: Arc::new(PassThroughSandbox),
                status: SandboxStatus::Fallback {
                    reason: unwrap_unavailable_reason(err),
                },
            },
        }
    }

    #[cfg(target_os = "linux")]
    {
        match landlock::probe_landlock_abi() {
            Ok(abi) => {
                let sbx = landlock::LandlockSandbox::new(abi);
                let mut warnings = Vec::new();
                let detail = if policy.allow_network {
                    "network on".into()
                } else if abi.supports_tcp_network() {
                    "TCP off; UDP/DNS not blocked by Landlock".into()
                } else {
                    warnings.push(format!(
                        "{} does not support TCP network isolation (requires Linux >= 6.7 / ABI v4); filesystem isolation is active, but network access is NOT blocked",
                        abi.label()
                    ));
                    "filesystem only (no kernel TCP isolation)".into()
                };
                DetectedBackend {
                    sandbox: Arc::new(sbx),
                    status: SandboxStatus::Active {
                        backend: abi.label(),
                        detail,
                        warnings,
                    },
                }
            }
            Err(err) => DetectedBackend {
                sandbox: Arc::new(PassThroughSandbox),
                status: SandboxStatus::Fallback {
                    reason: unwrap_unavailable_reason(err),
                },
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
