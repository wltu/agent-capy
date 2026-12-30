//! Linux Landlock backend (`#[cfg(target_os = "linux")]`).
//!
//! Builds the kernel Landlock ruleset FD completely in the **parent** process before `spawn()`,
//! then applies `PR_SET_NO_NEW_PRIVS` + `SYS_landlock_restrict_self` inside `pre_exec` using
//! only async-signal-safe raw syscalls (zero heap allocations, zero locks).
//!
//! Because Landlock is allow-only (no deny rules), `.git` and `.capy` inside `project_root`
//! are kept read-only by granting read-only access on `project_root` itself and read+write
//! access on every existing top-level entry inside `project_root` except protected subpaths.

#![cfg(target_os = "linux")]

use capy_core::sandbox::{
    DEFAULT_DENIED_READ_HOME_SUBPATHS, Sandbox, SandboxError, SandboxPolicy,
    canonicalize_or_normalize, user_home_dir,
};
use landlock::{
    ABI, Access, AccessFs, AccessNet, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset,
    RulesetAttr, RulesetCreated, RulesetCreatedAttr,
};
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::{Path, PathBuf};

/// System paths granted read-only access on Linux so standard compilers, linkers,
/// shells, and dynamic libraries work inside the sandbox.
const SYSTEM_READ_ONLY_PATHS: &[&str] = &[
    "/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/opt", "/proc", "/sys", "/dev", "/run",
    "/var",
];

/// Device nodes granted file-write access inside the sandbox.
const DEVICE_WRITABLE_FILES: &[&str] = &["/dev/null", "/dev/zero", "/dev/tty"];

/// Landlock ABI version supported by the running Linux kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DetectedLandlockAbi {
    V1,
    V2,
    V3,
    V4,
    V5,
}

impl DetectedLandlockAbi {
    pub fn to_crate_abi(self) -> ABI {
        match self {
            Self::V1 => ABI::V1,
            Self::V2 => ABI::V2,
            Self::V3 => ABI::V3,
            Self::V4 => ABI::V4,
            Self::V5 => ABI::V5,
        }
    }

    pub fn supports_tcp_network(self) -> bool {
        self >= Self::V4
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::V1 => "Linux Landlock ABI v1",
            Self::V2 => "Linux Landlock ABI v2",
            Self::V3 => "Linux Landlock ABI v3",
            Self::V4 => "Linux Landlock ABI v4",
            Self::V5 => "Linux Landlock ABI v5",
        }
    }
}

/// Probes the running Linux kernel for Landlock LSM support and returns the highest
/// ABI version supported by both the kernel and the `landlock` crate.
pub fn probe_landlock_abi() -> Result<DetectedLandlockAbi, SandboxError> {
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    let raw = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            std::ptr::null::<libc::c_void>(),
            0usize,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    };
    if raw < 0 {
        let err = std::io::Error::last_os_error();
        return Err(SandboxError::Unavailable(format!(
            "Linux Landlock LSM unavailable on this kernel: {err}"
        )));
    }
    let abi = match raw {
        1 => DetectedLandlockAbi::V1,
        2 => DetectedLandlockAbi::V2,
        3 => DetectedLandlockAbi::V3,
        4 => DetectedLandlockAbi::V4,
        _ => DetectedLandlockAbi::V5,
    };
    Ok(abi)
}

/// Linux Landlock sandbox backend.
#[derive(Debug, Clone, Copy)]
pub struct LandlockSandbox {
    abi: DetectedLandlockAbi,
}

impl LandlockSandbox {
    pub fn new(abi: DetectedLandlockAbi) -> Self {
        Self { abi }
    }

    pub fn abi(&self) -> DetectedLandlockAbi {
        self.abi
    }

    /// Builds the kernel Landlock ruleset completely in the parent process and returns
    /// an `OwnedFd` ready for async-signal-safe `landlock_restrict_self` in `pre_exec`.
    pub(crate) fn build_ruleset_fd(
        &self,
        program: &str,
        policy: &SandboxPolicy,
    ) -> Result<OwnedFd, SandboxError> {
        let abi = self.abi.to_crate_abi();
        let all_fs = AccessFs::from_all(abi);
        let read_fs = AccessFs::from_read(abi);
        let file_write_fs = all_fs & AccessFs::from_file(abi);
        let file_read_fs = read_fs & AccessFs::from_file(abi);

        let mut ruleset = Ruleset::default()
            .set_compatibility(CompatLevel::BestEffort)
            .handle_access(all_fs)
            .map_err(|e| SandboxError::Unavailable(format!("landlock fs handle_access: {e}")))?;

        // Uniform network-off behavior on ABI >= v4: handle AccessNet and add zero port allows
        // so all TCP bind & connect attempts are refused by the kernel.
        if !policy.allow_network && self.abi.supports_tcp_network() {
            ruleset = ruleset
                .handle_access(AccessNet::from_all(abi))
                .map_err(|e| {
                    SandboxError::Unavailable(format!("landlock net handle_access: {e}"))
                })?;
        }

        let mut created: RulesetCreated = ruleset
            .create()
            .map_err(|e| SandboxError::Unavailable(format!("landlock ruleset create: {e}")))?;

        let add_path = |created: &mut RulesetCreated, path: &Path, dir_access, file_access| {
            let Ok(meta) = std::fs::metadata(path) else {
                return;
            };
            let access = if meta.is_dir() {
                dir_access
            } else {
                file_access
            };
            if let Ok(fd) = PathFd::new(path) {
                let _ = created.add_rule(PathBeneath::new(fd, access));
            }
        };

        // 1. Standard system paths (read-only).
        for sys in SYSTEM_READ_ONLY_PATHS {
            add_path(&mut created, Path::new(sys), read_fs, file_read_fs);
        }

        // 2. Standard device sinks (writable).
        for dev in DEVICE_WRITABLE_FILES {
            add_path(&mut created, Path::new(dev), all_fs, file_write_fs);
        }

        // 3. Home directory read-only entries, excluding denied credential dirs/files
        //    (descends into dirs that contain nested denied files like `~/.cargo/credentials*`).
        let home_canon = user_home_dir().map(|h| canonicalize_or_normalize(&h).unwrap_or(h));
        if let Some(ref home_dir) = home_canon {
            add_read_only_excluding_denied(&mut created, home_dir, policy, home_dir, abi);
        }

        // 4. Extra user-configured readable paths (without overriding unrelated denied children
        //    if the user configured a broad parent like `~`).
        let home_for_extra = home_canon.unwrap_or_default();
        for extra_r in &policy.extra_readable_paths {
            let extra_canon =
                canonicalize_or_normalize(extra_r).unwrap_or_else(|_| extra_r.clone());
            if has_nested_denied_read(&extra_canon, &policy.denied_read_paths) {
                add_read_only_excluding_denied(
                    &mut created,
                    &extra_canon,
                    policy,
                    &home_for_extra,
                    abi,
                );
            } else {
                add_path(&mut created, &extra_canon, read_fs, file_read_fs);
            }
        }

        // 5. Project root read-only + top-level entry allowlist (read+write on everything
        //    except protected read-only subpaths like `.git` and `.capy`).
        let project_root = canonicalize_or_normalize(&policy.project_root)
            .unwrap_or_else(|_| policy.project_root.clone());

        // For freshly cloned Rust repos on Linux, `target/` may not exist yet even though
        // `cargo` needs to write there (empty dirs do not dirty `git status`).
        if is_cargo_program(program)
            && project_root.join("Cargo.toml").is_file()
            && !project_root.join("target").exists()
        {
            let _ = std::fs::create_dir(project_root.join("target"));
        }

        let protected: Vec<PathBuf> = policy
            .read_only_subpaths
            .iter()
            .map(|p| canonicalize_or_normalize(p).unwrap_or_else(|_| p.clone()))
            .collect();

        let root_has_denied = has_nested_denied_read(&project_root, &policy.denied_read_paths);
        let root_has_protected = has_nested_path(&project_root, &protected);

        if root_has_denied {
            if let Ok(fd) = PathFd::new(&project_root) {
                let _ = created.add_rule(PathBeneath::new(fd, AccessFs::ReadDir));
            }
        } else {
            add_path(&mut created, &project_root, read_fs, file_read_fs);
        }

        if let Ok(entries) = std::fs::read_dir(&project_root) {
            for entry in entries.flatten() {
                let path = entry.path();
                // Skip all top-level symlinks: any real in-repo directory already receives its own
                // write rule, while a symlink pointing to `.`, outside project_root, or into
                // `.git`/`.capy` would otherwise bypass read-only protection.
                if let Ok(sym_meta) = std::fs::symlink_metadata(&path)
                    && sym_meta.file_type().is_symlink()
                {
                    continue;
                }
                let resolved = canonicalize_or_normalize(&path).unwrap_or_else(|_| path.clone());
                if is_denied_read(&resolved, &policy.denied_read_paths, &home_for_extra) {
                    continue;
                }
                if protected
                    .iter()
                    .any(|p| resolved == *p || resolved.starts_with(p))
                {
                    if root_has_denied {
                        if has_nested_denied_read(&resolved, &policy.denied_read_paths) {
                            if let Ok(fd) = PathFd::new(&resolved) {
                                let _ = created.add_rule(PathBeneath::new(fd, AccessFs::ReadDir));
                            }
                            add_read_only_excluding_denied(
                                &mut created,
                                &resolved,
                                policy,
                                &home_for_extra,
                                abi,
                            );
                        } else {
                            add_path(&mut created, &resolved, read_fs, file_read_fs);
                        }
                    }
                    continue;
                }
                let has_nested_restricted = has_nested_path(&resolved, &policy.denied_read_paths)
                    || (root_has_protected && has_nested_path(&resolved, &protected));
                if has_nested_restricted {
                    if let Ok(fd) = PathFd::new(&resolved) {
                        let _ = created.add_rule(PathBeneath::new(fd, AccessFs::ReadDir));
                    }
                    add_writable_excluding_restricted(
                        &mut created,
                        &resolved,
                        policy,
                        &protected,
                        &home_for_extra,
                        abi,
                    );
                    continue;
                }
                add_path(&mut created, &resolved, all_fs, file_write_fs);
            }
        }

        // 6. Ensure built-in trusted language caches (e.g. `~/.cache/go-build`,
        //    `~/.cargo/registry`, `~/.cargo/.package-cache`) exist on disk so Landlock can open
        //    a `PathFd` for them even on a fresh machine or CI runner, then grant write access
        //    to all trusted caches, per-command TMPDIR, and user extras.
        for cache_path in &policy.trusted_cache_paths {
            if !cache_path.exists() {
                if is_cache_lock_file(cache_path) {
                    if let Some(parent) = cache_path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let _ = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(cache_path);
                } else {
                    let _ = std::fs::create_dir_all(cache_path);
                }
            }
        }
        for writable in policy.effective_writable_paths() {
            let w_canon = canonicalize_or_normalize(&writable).unwrap_or(writable);
            let overlaps_restricted = has_nested_path(&w_canon, &policy.denied_read_paths)
                || has_nested_path(&w_canon, &protected)
                || is_denied_read(&w_canon, &policy.denied_read_paths, &home_for_extra)
                || protected
                    .iter()
                    .any(|p| w_canon == *p || w_canon.starts_with(p));
            if overlaps_restricted {
                add_writable_excluding_restricted(
                    &mut created,
                    &w_canon,
                    policy,
                    &protected,
                    &home_for_extra,
                    abi,
                );
            } else {
                add_path(&mut created, &w_canon, all_fs, file_write_fs);
            }
        }

        // Extract the OwnedFd from `RulesetCreated` so `pre_exec` holds it alive until
        // after `spawn()` and performs only async-signal-safe syscalls in the child.
        let owned_fd: OwnedFd = Option::<OwnedFd>::from(created).ok_or_else(|| {
            SandboxError::Unavailable("landlock kernel did not allocate a ruleset fd".into())
        })?;
        Ok(owned_fd)
    }
}

fn is_cargo_program(program: &str) -> bool {
    Path::new(program)
        .file_name()
        .is_some_and(|name| name == "cargo")
}

fn is_cache_lock_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name == ".package-cache" || name == ".package-cache-mutate")
}

fn has_nested_path(dir: &Path, targets: &[PathBuf]) -> bool {
    let resolved = canonicalize_or_normalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    targets
        .iter()
        .any(|t| t != &resolved && t.starts_with(&resolved))
}

fn has_nested_denied_read(dir: &Path, denied_paths: &[PathBuf]) -> bool {
    has_nested_path(dir, denied_paths)
}

fn add_writable_excluding_restricted(
    created: &mut RulesetCreated,
    dir: &Path,
    policy: &SandboxPolicy,
    protected: &[PathBuf],
    home: &Path,
    abi: ABI,
) {
    let all_fs = AccessFs::from_all(abi);
    let file_write_fs = all_fs & AccessFs::from_file(abi);
    if is_denied_read(dir, &policy.denied_read_paths, home)
        || protected.iter().any(|p| dir == p || dir.starts_with(p))
    {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if std::fs::symlink_metadata(&path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            continue;
        }
        let resolved = canonicalize_or_normalize(&path).unwrap_or_else(|_| path.clone());
        if is_denied_read(&resolved, &policy.denied_read_paths, home)
            || protected
                .iter()
                .any(|p| resolved == *p || resolved.starts_with(p))
        {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&resolved) else {
            continue;
        };
        if meta.is_dir()
            && (has_nested_path(&resolved, &policy.denied_read_paths)
                || has_nested_path(&resolved, protected))
        {
            add_writable_excluding_restricted(created, &resolved, policy, protected, home, abi);
            continue;
        }
        let access = if meta.is_dir() { all_fs } else { file_write_fs };
        if let Ok(fd) = PathFd::new(&resolved) {
            let _ = created.add_rule(PathBeneath::new(fd, access));
        }
    }
}

fn add_read_only_excluding_denied(
    created: &mut RulesetCreated,
    dir: &Path,
    policy: &SandboxPolicy,
    home: &Path,
    abi: ABI,
) {
    let dir_access = AccessFs::from_read(abi);
    let file_access = dir_access & AccessFs::from_file(abi);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == policy.project_root {
            continue;
        }
        if is_denied_read(&path, &policy.denied_read_paths, home) {
            continue;
        }
        let is_symlink = std::fs::symlink_metadata(&path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false);
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() && has_nested_denied_read(&path, &policy.denied_read_paths) {
            // Never recurse through symlinks (avoids cycles like `~/loop -> .`) and never
            // grant wholesale read access to a symlink whose target contains denied creds.
            if !is_symlink {
                add_read_only_excluding_denied(created, &path, policy, home, abi);
            }
            continue;
        }
        let access = if meta.is_dir() {
            dir_access
        } else {
            file_access
        };
        if let Ok(fd) = PathFd::new(&path) {
            let _ = created.add_rule(PathBeneath::new(fd, access));
        }
    }
}

fn is_denied_read(candidate: &Path, denied_paths: &[PathBuf], home: &Path) -> bool {
    let resolved = canonicalize_or_normalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
    if denied_paths
        .iter()
        .any(|d| resolved == *d || resolved.starts_with(d))
    {
        return true;
    }
    // Also check direct home relative match if candidate wasn't canonicalized identically.
    for rel in DEFAULT_DENIED_READ_HOME_SUBPATHS {
        let p = home.join(rel);
        if candidate == p && denied_paths.iter().any(|d| d.ends_with(rel)) {
            return true;
        }
    }
    false
}

impl Sandbox for LandlockSandbox {
    fn name(&self) -> &'static str {
        self.abi.label()
    }

    fn wrap_command(
        &self,
        program: &str,
        args: &[String],
        policy: &SandboxPolicy,
    ) -> Result<tokio::process::Command, SandboxError> {
        let ruleset_fd = self.build_ruleset_fd(program, policy)?;
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args);
        crate::cgroup::attach_posix_rlimits(&mut cmd, &policy.resource_limits);

        // SAFETY: The closure runs in the child after fork() and before exec() in a
        // multi-threaded Tokio process. It performs ONLY async-signal-safe raw syscalls
        // (`prctl` + `landlock_restrict_self`) with zero heap allocations, zero locks,
        // and zero logging. `ruleset_fd` is moved into the closure so it stays open
        // until the parent drops `Command` after `spawn()` returns, and is O_CLOEXEC.
        unsafe {
            cmd.pre_exec(move || {
                let raw_fd = ruleset_fd.as_raw_fd();
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::syscall(libc::SYS_landlock_restrict_self, raw_fd, 0u32) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        Ok(cmd)
    }
}
