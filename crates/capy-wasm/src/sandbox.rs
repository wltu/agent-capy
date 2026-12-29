use crate::manifest::WasmManifest;
use capy_tools::PathGuard;
use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use wasmtime_wasi::p2::pipe::MemoryOutputPipe;
use wasmtime_wasi::{FsPerms, WasiCtx, WasiCtxBuilder};

const STDIO_CAPTURE_BYTES: usize = 64 * 1024;
const MAX_PREOPEN_SCAN_ENTRIES: usize = 50_000;

#[derive(Debug, thiserror::Error)]
pub enum SandboxError {
    #[error("invalid capability path `{path}`: {reason}")]
    InvalidPath { path: String, reason: String },
    #[error("failed to preopen `{guest_path}` ({host_path}): {message}")]
    Preopen {
        guest_path: String,
        host_path: PathBuf,
        message: String,
    },
}

#[derive(Debug, Clone)]
pub struct ValidatedPreopen {
    pub raw_path: String,
    pub host_path: PathBuf,
    pub guest_path: String,
    pub perms: FsPerms,
}

/// Validated, capability-scoped WASI p2 execution environment derived from a `WasmManifest`.
#[derive(Debug, Clone)]
pub struct WasmCapabilities {
    pub preopens: Vec<ValidatedPreopen>,
    pub allow_network: bool,
    pub allow_private_network: bool,
    pub max_memory_bytes: usize,
    pub max_fuel: u64,
    pub timeout: Duration,
    pub manifest_allows_read_only: bool,
    guard: PathGuard,
}

impl WasmCapabilities {
    /// Validates every manifest path against `PathGuard`, symlink resolution,
    /// and WASI directory-inheritance protections (forbidding `.`, `.git`, `.capy`, `.env`).
    pub fn from_manifest(manifest: &WasmManifest, guard: &PathGuard) -> Result<Self, SandboxError> {
        let mut preopens =
            Vec::with_capacity(manifest.read_paths.len() + manifest.write_paths.len());
        let mut seen_guests = HashSet::new();

        for raw in &manifest.read_paths {
            let preopen = validate_preopen_dir(raw, guard, FsPerms::ReadOnly)?;
            if !seen_guests.insert(preopen.guest_path.clone()) {
                return Err(SandboxError::InvalidPath {
                    path: raw.clone(),
                    reason: format!("duplicate preopen path `{}`", preopen.guest_path),
                });
            }
            preopens.push(preopen);
        }

        for raw in &manifest.write_paths {
            let preopen = validate_preopen_dir(raw, guard, FsPerms::ReadWrite)?;
            if !seen_guests.insert(preopen.guest_path.clone()) {
                return Err(SandboxError::InvalidPath {
                    path: raw.clone(),
                    reason: format!(
                        "path `{}` appears in both read_paths and write_paths (or is duplicated)",
                        preopen.guest_path
                    ),
                });
            }
            preopens.push(preopen);
        }

        let max_memory_bytes = usize::try_from(manifest.max_memory_mb.saturating_mul(1024 * 1024))
            .unwrap_or(usize::MAX);

        Ok(Self {
            preopens,
            allow_network: manifest.allow_network,
            allow_private_network: manifest.allow_private_network,
            max_memory_bytes,
            max_fuel: manifest.max_fuel,
            timeout: Duration::from_secs(manifest.timeout_secs),
            manifest_allows_read_only: manifest.allows_read_only_classification(),
            guard: guard.clone(),
        })
    }

    pub fn is_read_only(&self) -> bool {
        self.manifest_allows_read_only
            && !self.allow_network
            && self
                .preopens
                .iter()
                .all(|p| matches!(p.perms, FsPerms::ReadOnly))
    }

    /// Constructs a fresh `WasiCtx` strictly bounded to these capabilities.
    ///
    /// Defaults enforced:
    /// - Zero host env vars (`inherit_env` OFF)
    /// - Zero host CLI args (`inherit_args` OFF)
    /// - Zero raw stdio access (stdout/stderr captured into bounded memory pipes)
    /// - Zero network sockets unless `allow_network = true`
    pub fn build_wasi_ctx(
        &self,
    ) -> Result<(WasiCtx, MemoryOutputPipe, MemoryOutputPipe), SandboxError> {
        let mut builder = WasiCtxBuilder::new();
        let stdout = MemoryOutputPipe::new(STDIO_CAPTURE_BYTES);
        let stderr = MemoryOutputPipe::new(STDIO_CAPTURE_BYTES);
        builder.stdout(stdout.clone());
        builder.stderr(stderr.clone());

        for preopen in &self.preopens {
            // Re-validate immediately before opening so a symlink swap or newly dropped
            // secret (e.g. `.env`, `*.key`) between load and execution cannot escape.
            let live = validate_preopen_dir(&preopen.raw_path, &self.guard, preopen.perms)?;
            if live.host_path != preopen.host_path {
                return Err(SandboxError::InvalidPath {
                    path: preopen.raw_path.clone(),
                    reason: format!(
                        "preopen target changed since approval (expected {}, resolved {})",
                        preopen.host_path.display(),
                        live.host_path.display()
                    ),
                });
            }
            builder
                .preopened_dir(&live.host_path, &live.guest_path, live.perms)
                .map_err(|e| SandboxError::Preopen {
                    guest_path: live.guest_path.clone(),
                    host_path: live.host_path.clone(),
                    message: e.to_string(),
                })?;
        }

        if self.allow_network {
            builder.inherit_network();
            builder.allow_ip_name_lookup(true);
            if !self.allow_private_network {
                builder.socket_addr_check(|addr, _use_kind| {
                    let allowed = is_public_ip(addr.ip());
                    Box::pin(async move { allowed })
                });
            }
        } else {
            builder.allow_ip_name_lookup(false);
        }

        Ok((builder.build(), stdout, stderr))
    }
}

fn validate_preopen_dir(
    raw: &str,
    guard: &PathGuard,
    perms: FsPerms,
) -> Result<ValidatedPreopen, SandboxError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: "path must not be empty".into(),
        });
    }
    let raw_path = Path::new(trimmed);
    if raw_path.is_absolute() {
        return Err(SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: "manifest paths must be relative to the project root".into(),
        });
    }
    for comp in raw_path.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(SandboxError::InvalidPath {
                path: raw.to_string(),
                reason: "path must not escape project root or contain `..`".into(),
            });
        }
    }

    // Resolve through PathGuard (canonicalizes symlinks, checks project boundary + deny globs).
    let canon = guard
        .resolve_existing(trimmed)
        .map_err(|e| SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: e.to_string(),
        })?;

    if canon == guard.root() {
        return Err(SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: "preopening the project root (`.`) is forbidden because WASI directory inheritance would expose `.git`, `.capy`, and `.env`".into(),
        });
    }

    let meta = std::fs::metadata(&canon).map_err(|e| SandboxError::InvalidPath {
        path: raw.to_string(),
        reason: format!("cannot stat directory: {e}"),
    })?;
    if !meta.is_dir() {
        return Err(SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: "WASI preopen targets must be existing directories".into(),
        });
    }

    let rel = canon
        .strip_prefix(guard.root())
        .map_err(|_| SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: "resolved path escapes project root".into(),
        })?;

    // Reject `.git` or `.capy` (and anything inside them) for writes, and `.git`/`.capy` generally.
    if let Some(first) = rel.components().next() {
        let seg = first.as_os_str().to_string_lossy();
        if seg.eq_ignore_ascii_case(".git") {
            return Err(SandboxError::InvalidPath {
                path: raw.to_string(),
                reason: "access to `.git` is forbidden".into(),
            });
        }
        if seg.eq_ignore_ascii_case(".capy") {
            return Err(SandboxError::InvalidPath {
                path: raw.to_string(),
                reason: "preopening `.capy` is forbidden".into(),
            });
        }
    }

    if matches!(perms, FsPerms::ReadWrite) && guard.is_write_denied(&canon) {
        return Err(SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: "directory is protected by write-deny rules".into(),
        });
    }

    // Reject any directory subtree containing protected/denied entries (`.git`, `.capy`,
    // `.env*`, `*.key`, `*.pem`, custom `[permissions].deny_paths`, or escaping symlinks)
    // because WASI preopens cannot filter children once the parent directory handle is granted.
    ensure_subtree_free_of_denied_paths(raw, &canon, guard, perms)?;

    let guest_path = normalize_guest_path(rel)?;
    Ok(ValidatedPreopen {
        raw_path: trimmed.to_string(),
        host_path: canon,
        guest_path,
        perms,
    })
}

fn ensure_subtree_free_of_denied_paths(
    raw: &str,
    root: &Path,
    guard: &PathGuard,
    perms: FsPerms,
) -> Result<(), SandboxError> {
    let mut stack = vec![root.to_path_buf()];
    let mut scanned = 0usize;

    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|e| SandboxError::InvalidPath {
            path: raw.to_string(),
            reason: format!("failed to scan directory `{}`: {e}", dir.display()),
        })?;
        for entry in entries {
            let entry = entry.map_err(|e| SandboxError::InvalidPath {
                path: raw.to_string(),
                reason: format!("failed to inspect entry in `{}`: {e}", dir.display()),
            })?;
            scanned += 1;
            if scanned > MAX_PREOPEN_SCAN_ENTRIES {
                return Err(SandboxError::InvalidPath {
                    path: raw.to_string(),
                    reason: format!(
                        "directory exceeds {MAX_PREOPEN_SCAN_ENTRIES} entries; grant a narrower subdirectory so deny rules can be verified"
                    ),
                });
            }

            let path = entry.path();
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            if name_str.eq_ignore_ascii_case(".git") || name_str.eq_ignore_ascii_case(".capy") {
                return Err(SandboxError::InvalidPath {
                    path: raw.to_string(),
                    reason: format!(
                        "directory contains protected `{}` (`{name_str}`); grant a narrower subdirectory instead",
                        guard.rel_display(&path, &name_str)
                    ),
                });
            }

            if guard.is_denied(&path) {
                return Err(SandboxError::InvalidPath {
                    path: raw.to_string(),
                    reason: format!(
                        "directory contains path-denied entry `{}`; grant a narrower subdirectory instead",
                        guard.rel_display(&path, &name_str)
                    ),
                });
            }

            if matches!(perms, FsPerms::ReadWrite) && guard.is_write_denied(&path) {
                return Err(SandboxError::InvalidPath {
                    path: raw.to_string(),
                    reason: format!(
                        "directory contains write-denied entry `{}`; grant a narrower subdirectory instead",
                        guard.rel_display(&path, &name_str)
                    ),
                });
            }

            let ft = entry.file_type().map_err(|e| SandboxError::InvalidPath {
                path: raw.to_string(),
                reason: format!("failed to stat `{}`: {e}", path.display()),
            })?;
            if ft.is_symlink() {
                if let Ok(target) = std::fs::canonicalize(&path)
                    && (!target.starts_with(root) || guard.is_denied(&target))
                {
                    return Err(SandboxError::InvalidPath {
                        path: raw.to_string(),
                        reason: format!(
                            "directory contains symlink `{}` pointing outside the granted directory or to a denied path",
                            guard.rel_display(&path, &name_str)
                        ),
                    });
                }
            } else if ft.is_dir() {
                stack.push(path);
            }
        }
    }

    Ok(())
}

fn normalize_guest_path(rel: &Path) -> Result<String, SandboxError> {
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => parts.push(seg.to_string_lossy().into_owned()),
            Component::CurDir => {}
            _ => {
                return Err(SandboxError::InvalidPath {
                    path: rel.display().to_string(),
                    reason: "unexpected path component in canonical relative path".into(),
                });
            }
        }
    }
    if parts.is_empty() {
        return Err(SandboxError::InvalidPath {
            path: rel.display().to_string(),
            reason: "preopening project root is forbidden".into(),
        });
    }
    Ok(parts.join("/"))
}

/// Returns `true` iff `ip` is a globally routable public IP (blocking loopback,
/// RFC1918 private networks, link-local, CGNAT, multicast, unspecified, and IPv4-mapped equivalents).
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => is_public_ipv6(v6),
    }
}

fn is_public_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    let is_cgnat = a == 100 && (64..=127).contains(&b);
    let is_benchmark = a == 198 && (18..=19).contains(&b);
    let is_reserved = a >= 240;
    !ip.is_private()
        && !ip.is_loopback()
        && !ip.is_link_local()
        && !ip.is_broadcast()
        && !ip.is_documentation()
        && !ip.is_unspecified()
        && !ip.is_multicast()
        && a != 0
        && !is_cgnat
        && !is_benchmark
        && !is_reserved
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_ipv4(v4);
    }
    let segs = ip.segments();
    // Allow only globally routable unicast (2000::/3), excluding special-purpose prefixes:
    // 2001::/23 (IETF protocol assignments / Teredo), 2001:db8::/32 (documentation),
    // 2002::/16 (6to4), and 3fff::/20 (RFC 9637 documentation).
    let is_global_unicast = (segs[0] & 0xe000) == 0x2000;
    let is_ietf_proto = segs[0] == 0x2001 && (segs[1] & 0xfe00) == 0x0000;
    let is_documentation = segs[0] == 0x2001 && segs[1] == 0x0db8;
    let is_6to4 = segs[0] == 0x2002;
    let is_doc_3fff = segs[0] == 0x3fff && (segs[1] & 0xf000) == 0x0000;
    is_global_unicast && !is_ietf_proto && !is_documentation && !is_6to4 && !is_doc_3fff
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn rejects_root_git_capy_env_and_escape_paths() {
        let tmp = TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::create_dir_all(tmp.path().join(".git")).unwrap();
        fs::create_dir_all(tmp.path().join(".capy/tools")).unwrap();
        fs::create_dir_all(tmp.path().join("has_env")).unwrap();
        fs::write(tmp.path().join("has_env/.env"), "SECRET=1").unwrap();
        fs::create_dir_all(tmp.path().join("nested_env/sub")).unwrap();
        fs::write(tmp.path().join("nested_env/sub/.env.local"), "SECRET=2").unwrap();
        fs::create_dir_all(tmp.path().join("has_key/tls")).unwrap();
        fs::write(tmp.path().join("has_key/tls/server.key"), "KEY").unwrap();
        fs::create_dir_all(tmp.path().join("custom_secret/inner")).unwrap();
        fs::write(tmp.path().join("custom_secret/inner/token.txt"), "TOK").unwrap();
        fs::write(tmp.path().join("src/lib.rs"), "fn main() {}").unwrap();

        let guard =
            PathGuard::with_extra_denies(tmp.path(), &["custom_secret/**".to_string()]).unwrap();

        for bad in [
            ".",
            "./",
            ".git",
            ".capy",
            ".capy/tools",
            "../etc",
            "/etc",
            "has_env",
            "nested_env",
            "has_key",
            "custom_secret",
            "src/lib.rs",
        ] {
            let m = WasmManifest {
                read_paths: vec![bad.to_string()],
                ..WasmManifest::default()
            };
            assert!(
                WasmCapabilities::from_manifest(&m, &guard).is_err(),
                "expected `{bad}` to be rejected"
            );
        }

        let good = WasmManifest {
            read_paths: vec!["src/".to_string()],
            ..WasmManifest::default()
        };
        let caps = WasmCapabilities::from_manifest(&good, &guard).unwrap();
        assert_eq!(caps.preopens.len(), 1);
        assert_eq!(caps.preopens[0].guest_path, "src");
        assert!(caps.is_read_only());

        // Post-load secret drop must fail live re-validation in build_wasi_ctx.
        fs::write(tmp.path().join("src/.env.local"), "LEAK=1").unwrap();
        assert!(caps.build_wasi_ctx().is_err());
        fs::remove_file(tmp.path().join("src/.env.local")).unwrap();

        // Post-load symlink swap outside the project must also fail live re-validation.
        #[cfg(unix)]
        {
            let outside = TempDir::new().unwrap();
            fs::remove_dir_all(tmp.path().join("src")).unwrap();
            std::os::unix::fs::symlink(outside.path(), tmp.path().join("src")).unwrap();
            assert!(caps.build_wasi_ctx().is_err());
        }
    }

    #[test]
    fn public_ip_filter_blocks_loopback_private_and_link_local() {
        assert!(!is_public_ip("127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("10.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("172.16.5.1".parse().unwrap()));
        assert!(!is_public_ip("192.168.1.1".parse().unwrap()));
        assert!(!is_public_ip("169.254.169.254".parse().unwrap()));
        assert!(!is_public_ip("::1".parse().unwrap()));
        assert!(!is_public_ip("fc00::1".parse().unwrap()));
        assert!(!is_public_ip("fe80::1".parse().unwrap()));
        assert!(!is_public_ip("fec0::1".parse().unwrap()));
        assert!(!is_public_ip("::ffff:127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("::127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("64:ff9b::169.254.169.254".parse().unwrap()));
        assert!(!is_public_ip("2002:7f00:0001::1".parse().unwrap()));
        assert!(!is_public_ip("2001:0::1".parse().unwrap()));
        assert!(!is_public_ip("2001:db8::1".parse().unwrap()));
        assert!(!is_public_ip("3fff::1".parse().unwrap()));
        assert!(is_public_ip("1.1.1.1".parse().unwrap()));
        assert!(is_public_ip("8.8.8.8".parse().unwrap()));
        assert!(is_public_ip("2606:4700:4700::1111".parse().unwrap()));
    }
}
