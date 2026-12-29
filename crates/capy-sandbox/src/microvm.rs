//! Shared MicroVM controller, image discovery, host↔guest delta sync, and `Sandbox` adapter.
//!
//! Works identically across:
//! - **Linux Firecracker** (`firecracker.rs`, `virtio-blk` + `vsock` delta sync)
//! - **macOS Apple Virtualization.framework** (`vz.rs`, zero-copy `virtiofs` + `vsock`)
//! - **Local `capy-vm-agent --unix-sock`** (for hermetic testing without KVM/entitlements)

use crate::proxy::{EgressProxy, EgressProxyConfig};
use crate::vm_protocol::{
    FileDelta, PROTOCOL_VERSION, VmRequest, VmResponse, is_safe_sync_rel_path, read_frame,
    write_frame,
};
use capy_core::config::{MicroVmConfig, SandboxConfig, user_data_dir};
use capy_core::sandbox::{
    Sandbox, SandboxError, SandboxExecFuture, SandboxExecOutput, SandboxExecRequest, SandboxPolicy,
    canonicalize_or_normalize,
};
use std::collections::BTreeMap;
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::UnixStream;

const MAX_PULL_FILES: usize = 4_096;
const MAX_PULL_TOTAL_BYTES: usize = 24 * 1024 * 1024;
const PING_RPC_TIMEOUT: Duration = Duration::from_secs(2);
const SYNC_RPC_TIMEOUT: Duration = Duration::from_secs(30);
const EXEC_RPC_GRACE: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, PartialEq, Eq)]
struct SyncFileEntry {
    bytes: Vec<u8>,
    mode: Option<u32>,
}

pub type TransportFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, SandboxError>> + Send + 'a>>;

/// Resolved guest kernel and rootfs paths on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroVmImagePaths {
    pub kernel_path: PathBuf,
    pub rootfs_path: PathBuf,
}

impl MicroVmImagePaths {
    /// Resolves kernel + rootfs from `[sandbox.microvm]`, `CAPY_VM_KERNEL`/`CAPY_VM_ROOTFS`,
    /// or default `~/.local/share/capy/vm/{vmlinux,rootfs.ext4}`.
    pub fn resolve(cfg: &MicroVmConfig) -> Result<Self, SandboxError> {
        let default_dir = user_data_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("vm");

        let kernel_path = cfg
            .kernel_path
            .as_deref()
            .map(expand_tilde)
            .or_else(|| std::env::var_os("CAPY_VM_KERNEL").map(PathBuf::from))
            .unwrap_or_else(|| default_dir.join("vmlinux"));

        let rootfs_path = cfg
            .rootfs_path
            .as_deref()
            .map(expand_tilde)
            .or_else(|| std::env::var_os("CAPY_VM_ROOTFS").map(PathBuf::from))
            .unwrap_or_else(|| default_dir.join("rootfs.ext4"));

        Ok(Self {
            kernel_path,
            rootfs_path,
        })
    }

    pub fn verify_present(&self) -> Result<(), SandboxError> {
        if !self.kernel_path.is_file() {
            return Err(SandboxError::Unavailable(format!(
                "microVM kernel not found at `{}` (build guest images with `scripts/build-vm-image.sh`)",
                self.kernel_path.display()
            )));
        }
        if !self.rootfs_path.is_file() {
            return Err(SandboxError::Unavailable(format!(
                "microVM rootfs not found at `{}` (build guest images with `scripts/build-vm-image.sh`)",
                self.rootfs_path.display()
            )));
        }
        Ok(())
    }
}

/// Hardware sizing and launch parameters for a single warm microVM session.
#[derive(Debug, Clone)]
pub struct MicroVmLaunchSpec {
    pub images: MicroVmImagePaths,
    pub workspace_dir: PathBuf,
    pub vcpus: u8,
    pub memory_mb: u64,
    pub firecracker_bin: PathBuf,
    pub proxy_uds_path: Option<PathBuf>,
}

impl MicroVmLaunchSpec {
    pub fn from_config(
        cfg: &SandboxConfig,
        workspace_dir: PathBuf,
        proxy_uds_path: Option<PathBuf>,
    ) -> Result<Self, SandboxError> {
        let images = MicroVmImagePaths::resolve(&cfg.microvm)?;
        let vcpus = cfg.microvm.vcpus.unwrap_or(2);
        let memory_mb = cfg
            .microvm
            .memory_mb
            .or(cfg.memory_mb)
            .unwrap_or(1024)
            .max(256);
        let firecracker_bin = cfg
            .microvm
            .firecracker_bin
            .as_deref()
            .map(expand_tilde)
            .unwrap_or_else(|| PathBuf::from("firecracker"));
        Ok(Self {
            images,
            workspace_dir,
            vcpus,
            memory_mb,
            firecracker_bin,
            proxy_uds_path,
        })
    }
}

/// Hypervisor-agnostic transport speaking [`VmRequest`]/[`VmResponse`] to `capy-vm-agent`.
pub trait MicroVmTransport: Send + Sync {
    fn backend_name(&self) -> &'static str;

    /// True when host and guest share the throwaway workspace live (e.g. Apple VZ `virtiofs`),
    /// avoiding `SyncPush`/`SyncPull` delta copies around every command.
    fn uses_shared_virtiofs(&self) -> bool;

    /// Sends one [`VmRequest`] and awaits the corresponding [`VmResponse`].
    fn rpc<'a>(&'a self, req: VmRequest) -> TransportFuture<'a, VmResponse>;

    /// Gracefully shuts down the guest VM.
    fn shutdown(&self);
}

/// Unix domain socket transport speaking directly to `capy-vm-agent --unix-sock` (used for
/// hermetic host integration tests without requiring KVM or macOS VM entitlements).
#[derive(Debug, Clone)]
pub struct UnixSocketVmTransport {
    sock_path: PathBuf,
    shared_fs: bool,
}

impl UnixSocketVmTransport {
    pub fn new(sock_path: PathBuf, shared_fs: bool) -> Self {
        Self {
            sock_path,
            shared_fs,
        }
    }
}

impl MicroVmTransport for UnixSocketVmTransport {
    fn backend_name(&self) -> &'static str {
        "MicroVM (vsock/UDS test transport)"
    }

    fn uses_shared_virtiofs(&self) -> bool {
        self.shared_fs
    }

    fn rpc<'a>(&'a self, req: VmRequest) -> TransportFuture<'a, VmResponse> {
        let path = self.sock_path.clone();
        Box::pin(async move {
            let mut stream = UnixStream::connect(&path).await.map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to connect to vm-agent socket `{}`: {e}",
                    path.display()
                ))
            })?;
            write_frame(&mut stream, &req)
                .await
                .map_err(|e| SandboxError::Unavailable(format!("vm-agent write failed: {e}")))?;
            read_frame(&mut stream)
                .await
                .map_err(|e| SandboxError::Unavailable(format!("vm-agent read failed: {e}")))
        })
    }

    fn shutdown(&self) {}
}

/// Host-side `Sandbox` implementation backed by one warm microVM per session.
pub struct MicroVmSandbox {
    transport: Arc<dyn MicroVmTransport>,
    workspace_root: PathBuf,
    /// Serializes `push_host_deltas -> Exec -> pull_guest_deltas` across concurrent tool calls.
    exec_lock: tokio::sync::Mutex<()>,
    /// Snapshot of host workspace files from the last sync (used only when `!uses_shared_virtiofs()`).
    last_snapshot: Mutex<BTreeMap<String, SyncFileEntry>>,
    /// Guest timestamp watermark for incremental `SyncPull`.
    last_guest_mtime_nanos: Mutex<u64>,
    /// Optional host-side egress allowlist proxy kept alive for the VM session.
    _egress_proxy: Option<EgressProxy>,
}

impl MicroVmSandbox {
    pub fn new(
        transport: Arc<dyn MicroVmTransport>,
        workspace_root: PathBuf,
        egress_proxy: Option<EgressProxy>,
    ) -> Result<Self, SandboxError> {
        let canonical = canonicalize_or_normalize(&workspace_root).unwrap_or(workspace_root);
        let initial_snapshot = if transport.uses_shared_virtiofs() {
            BTreeMap::new()
        } else {
            snapshot_syncable_files(&canonical).unwrap_or_default()
        };
        Ok(Self {
            transport,
            workspace_root: canonical,
            exec_lock: tokio::sync::Mutex::new(()),
            last_snapshot: Mutex::new(initial_snapshot),
            last_guest_mtime_nanos: Mutex::new(0),
            _egress_proxy: egress_proxy,
        })
    }

    async fn rpc_with_timeout(
        &self,
        req: VmRequest,
        timeout: Duration,
    ) -> Result<VmResponse, SandboxError> {
        tokio::time::timeout(timeout, self.transport.rpc(req))
            .await
            .map_err(|_| {
                SandboxError::Unavailable(format!(
                    "capy-vm-agent RPC timed out after {}s",
                    timeout.as_secs()
                ))
            })?
    }

    /// Verifies the guest agent is reachable and protocol versions match.
    pub async fn ping(&self) -> Result<bool, SandboxError> {
        match self
            .rpc_with_timeout(VmRequest::Ping, PING_RPC_TIMEOUT)
            .await?
        {
            VmResponse::Pong {
                version,
                workspace_mounted,
                guest_now_nanos,
            } => {
                if version != PROTOCOL_VERSION {
                    return Err(SandboxError::Unavailable(format!(
                        "capy-vm-agent protocol version mismatch (guest={version}, host={PROTOCOL_VERSION})"
                    )));
                }
                if guest_now_nanos > 0 {
                    let mut watermark = self.last_guest_mtime_nanos.lock().unwrap();
                    if *watermark == 0 {
                        *watermark = guest_now_nanos;
                    }
                }
                Ok(workspace_mounted)
            }
            VmResponse::Error { message } => Err(SandboxError::Unavailable(message)),
            other => Err(SandboxError::Unavailable(format!(
                "unexpected Ping response from capy-vm-agent: {other:?}"
            ))),
        }
    }

    /// Pushes host-side workspace file edits into the guest before an `exec` (Firecracker).
    async fn push_host_deltas(&self) -> Result<(), SandboxError> {
        if self.transport.uses_shared_virtiofs() {
            return Ok(());
        }
        let current = snapshot_syncable_files(&self.workspace_root)?;
        let deltas = {
            let prev = self.last_snapshot.lock().unwrap();
            compute_deltas(&prev, &current)
        };
        if deltas.is_empty() {
            return Ok(());
        }
        match self
            .rpc_with_timeout(VmRequest::SyncPush { files: deltas }, SYNC_RPC_TIMEOUT)
            .await?
        {
            VmResponse::Ack => {
                *self.last_snapshot.lock().unwrap() = current;
                Ok(())
            }
            VmResponse::Error { message } => Err(SandboxError::Unavailable(format!(
                "guest SyncPush failed: {message}"
            ))),
            other => Err(SandboxError::Unavailable(format!(
                "unexpected SyncPush response: {other:?}"
            ))),
        }
    }

    /// Pulls guest-modified workspace files back to the host throwaway CoW workspace (Firecracker).
    async fn pull_guest_deltas(&self) -> Result<(), SandboxError> {
        if self.transport.uses_shared_virtiofs() {
            return Ok(());
        }
        let since = *self.last_guest_mtime_nanos.lock().unwrap();
        let known_files: Vec<String> = self.last_snapshot.lock().unwrap().keys().cloned().collect();
        match self
            .rpc_with_timeout(
                VmRequest::SyncPull {
                    since_mtime_nanos: since,
                    known_files,
                },
                SYNC_RPC_TIMEOUT,
            )
            .await?
        {
            VmResponse::SyncFiles {
                files,
                guest_now_nanos,
            } => {
                if files.len() > MAX_PULL_FILES {
                    return Err(SandboxError::Unavailable(format!(
                        "guest SyncPull exceeded max file count ({} > {MAX_PULL_FILES})",
                        files.len()
                    )));
                }
                let mut total_bytes = 0usize;
                for delta in files {
                    if !is_safe_sync_rel_path(&delta.rel_path) {
                        continue;
                    }
                    let dst = ensure_no_host_symlink(&self.workspace_root, &delta.rel_path)?;
                    match delta.content {
                        Some(bytes) => {
                            total_bytes = total_bytes.saturating_add(bytes.len());
                            if total_bytes > MAX_PULL_TOTAL_BYTES {
                                return Err(SandboxError::Unavailable(format!(
                                    "guest SyncPull exceeded max total size ({MAX_PULL_TOTAL_BYTES} bytes)"
                                )));
                            }
                            if let Some(parent) = dst.parent() {
                                fs::create_dir_all(parent).map_err(|e| {
                                    SandboxError::Unavailable(format!(
                                        "SyncPull create_dir_all `{}` failed: {e}",
                                        parent.display()
                                    ))
                                })?;
                            }
                            write_no_follow(&dst, &bytes)?;
                            #[cfg(unix)]
                            if let Some(mode) = delta.mode {
                                use std::os::unix::fs::PermissionsExt;
                                // Mask strictly to permission bits (never setuid/setgid/sticky).
                                let safe_mode = (mode & 0o777) | 0o600;
                                fs::set_permissions(&dst, fs::Permissions::from_mode(safe_mode))
                                    .map_err(|e| {
                                        SandboxError::Unavailable(format!(
                                            "SyncPull chmod `{}` failed: {e}",
                                            dst.display()
                                        ))
                                    })?;
                            }
                        }
                        None => {
                            if dst.exists() {
                                fs::remove_file(&dst).map_err(|e| {
                                    SandboxError::Unavailable(format!(
                                        "SyncPull remove `{}` failed: {e}",
                                        dst.display()
                                    ))
                                })?;
                            }
                        }
                    }
                }
                *self.last_guest_mtime_nanos.lock().unwrap() = guest_now_nanos;
                *self.last_snapshot.lock().unwrap() =
                    snapshot_syncable_files(&self.workspace_root).unwrap_or_default();
                Ok(())
            }
            VmResponse::Error { message } => Err(SandboxError::Unavailable(format!(
                "guest SyncPull failed: {message}"
            ))),
            other => Err(SandboxError::Unavailable(format!(
                "unexpected SyncPull response: {other:?}"
            ))),
        }
    }
}

impl Drop for MicroVmSandbox {
    fn drop(&mut self) {
        self.transport.shutdown();
    }
}

impl Sandbox for MicroVmSandbox {
    fn name(&self) -> &'static str {
        self.transport.backend_name()
    }

    fn wrap_command(
        &self,
        _program: &str,
        _args: &[String],
        _policy: &SandboxPolicy,
    ) -> Result<tokio::process::Command, SandboxError> {
        Err(SandboxError::Unavailable(
            "MicroVmSandbox executes directly over vsock (use execute_direct)".into(),
        ))
    }

    fn execute_direct<'a>(&'a self, req: SandboxExecRequest) -> Option<SandboxExecFuture<'a>> {
        Some(Box::pin(async move {
            let _exec_guard = self.exec_lock.lock().await;
            self.push_host_deltas().await?;

            let cwd_rel = req
                .cwd
                .as_deref()
                .and_then(|c| {
                    let canon = canonicalize_or_normalize(c).ok()?;
                    canon
                        .strip_prefix(&self.workspace_root)
                        .ok()
                        .map(|p| p.to_string_lossy().replace('\\', "/"))
                })
                .unwrap_or_else(|| ".".to_string());

            let rpc_timeout = req.timeout.saturating_add(EXEC_RPC_GRACE);
            let vm_req = VmRequest::Exec {
                program: req.program,
                args: req.args,
                cwd_rel,
                env: req.env_overrides,
                timeout_secs: req.timeout.as_secs().max(1),
                enable_egress_proxy: req.policy.uses_egress_proxy(),
            };

            let resp = self.rpc_with_timeout(vm_req, rpc_timeout).await?;
            self.pull_guest_deltas().await?;

            match resp {
                VmResponse::ExecResult {
                    exit_code,
                    signal,
                    stdout,
                    stderr,
                    timed_out,
                } => Ok(SandboxExecOutput {
                    exit_code,
                    signal,
                    stdout,
                    stderr,
                    timed_out,
                }),
                VmResponse::Error { message } => Err(SandboxError::Unavailable(message)),
                other => Err(SandboxError::Unavailable(format!(
                    "unexpected Exec response from capy-vm-agent: {other:?}"
                ))),
            }
        }))
    }
}

/// Boots the native microVM hypervisor for the current platform (Apple `Virtualization.framework`
/// on macOS, Firecracker KVM on Linux) and wraps it in a warm [`MicroVmSandbox`].
pub async fn boot_native_microvm(
    cfg: &SandboxConfig,
    workspace_dir: &Path,
) -> Result<MicroVmSandbox, SandboxError> {
    let mut proxy_handle = None;
    let mut proxy_uds_path = None;

    if !cfg.network && !cfg.allowed_hosts.is_empty() {
        // Keep the Unix socket path short (< 40 bytes) so it never exceeds macOS's
        // 103-byte `sockaddr_un.sun_path` limit (standard macOS `$TMPDIR` is 49 bytes).
        let short_id = &uuid::Uuid::now_v7().simple().to_string()[..16];
        let sock_path = PathBuf::from(format!("/tmp/capy-p-{short_id}.sock"));
        let proxy_cfg =
            EgressProxyConfig::new(cfg.allowed_hosts.clone(), cfg.allowed_ports.clone());
        let proxy = EgressProxy::start_uds(sock_path.clone(), proxy_cfg).await?;
        proxy_uds_path = Some(sock_path);
        proxy_handle = Some(proxy);
    }

    let spec = MicroVmLaunchSpec::from_config(cfg, workspace_dir.to_path_buf(), proxy_uds_path)?;
    spec.images.verify_present()?;

    #[cfg(target_os = "macos")]
    let transport: Arc<dyn MicroVmTransport> = {
        let vm = crate::vz::VzMicroVm::boot(&spec)?;
        Arc::new(vm)
    };

    #[cfg(target_os = "linux")]
    let transport: Arc<dyn MicroVmTransport> = {
        let vm = crate::firecracker::FirecrackerMicroVm::boot(&spec).await?;
        Arc::new(vm)
    };

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let transport: Arc<dyn MicroVmTransport> = {
        let _ = spec;
        return Err(SandboxError::Unavailable(format!(
            "microVM backend is not supported on {}",
            std::env::consts::OS
        )));
    };

    let sandbox = MicroVmSandbox::new(transport, workspace_dir.to_path_buf(), proxy_handle)?;

    // Wait briefly for guest PID 1 (`capy-vm-agent`) to boot and answer `Ping`.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        match sandbox.ping().await {
            Ok(_) => break,
            Err(err) => {
                if tokio::time::Instant::now() >= deadline {
                    return Err(SandboxError::Unavailable(format!(
                        "microVM guest agent did not answer Ping within 10s: {err}"
                    )));
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        }
    }

    Ok(sandbox)
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = capy_core::config::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

fn ensure_no_host_symlink(workspace_root: &Path, rel: &str) -> Result<PathBuf, SandboxError> {
    let mut cur = workspace_root.to_path_buf();
    for part in rel.split('/') {
        cur.push(part);
        if let Ok(meta) = fs::symlink_metadata(&cur)
            && meta.file_type().is_symlink()
        {
            return Err(SandboxError::InvalidPolicy(format!(
                "refusing SyncPull write through host symlink `{rel}`"
            )));
        }
    }
    Ok(cur)
}

fn write_no_follow(dst: &Path, bytes: &[u8]) -> Result<(), SandboxError> {
    use std::io::Write;
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut f = opts.open(dst).map_err(|e| {
        SandboxError::Unavailable(format!("SyncPull open `{}` failed: {e}", dst.display()))
    })?;
    f.write_all(bytes).map_err(|e| {
        SandboxError::Unavailable(format!("SyncPull write `{}` failed: {e}", dst.display()))
    })
}

fn snapshot_syncable_files(root: &Path) -> Result<BTreeMap<String, SyncFileEntry>, SandboxError> {
    let mut map = BTreeMap::new();
    walk_syncable(root, root, &mut map)?;
    Ok(map)
}

fn walk_syncable(
    base: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, SyncFileEntry>,
) -> Result<(), SandboxError> {
    let entries = fs::read_dir(dir).map_err(|e| {
        SandboxError::Unavailable(format!("failed to scan `{}`: {e}", dir.display()))
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        let rel = path.strip_prefix(base).unwrap_or(&path);
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let first = rel_str.split('/').next().unwrap_or("");
        if first.eq_ignore_ascii_case(".git")
            || first.eq_ignore_ascii_case(".capy")
            || first.eq_ignore_ascii_case("target")
            || first.eq_ignore_ascii_case("node_modules")
        {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            walk_syncable(base, &path, out)?;
        } else if meta.is_file()
            && meta.len() <= 8 * 1024 * 1024
            && let Ok(bytes) = fs::read(&path)
        {
            #[cfg(unix)]
            let mode = {
                use std::os::unix::fs::PermissionsExt;
                Some(meta.permissions().mode() & 0o777)
            };
            #[cfg(not(unix))]
            let mode = None;
            out.insert(rel_str, SyncFileEntry { bytes, mode });
        }
    }
    Ok(())
}

fn compute_deltas(
    prev: &BTreeMap<String, SyncFileEntry>,
    curr: &BTreeMap<String, SyncFileEntry>,
) -> Vec<FileDelta> {
    let mut deltas = Vec::new();
    for (k, v) in curr {
        if prev.get(k) != Some(v) && is_safe_sync_rel_path(k) {
            deltas.push(FileDelta {
                rel_path: k.clone(),
                content: Some(v.bytes.clone()),
                mode: v.mode,
            });
        }
    }
    for k in prev.keys() {
        if !curr.contains_key(k) && is_safe_sync_rel_path(k) {
            deltas.push(FileDelta {
                rel_path: k.clone(),
                content: None,
                mode: None,
            });
        }
    }
    deltas
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_computation_detects_creates_modifies_and_deletes() {
        let prev = BTreeMap::from([
            (
                "a.rs".into(),
                SyncFileEntry {
                    bytes: b"v1".to_vec(),
                    mode: Some(0o644),
                },
            ),
            (
                "old.rs".into(),
                SyncFileEntry {
                    bytes: b"del".to_vec(),
                    mode: Some(0o644),
                },
            ),
        ]);
        let curr = BTreeMap::from([
            (
                "a.rs".into(),
                SyncFileEntry {
                    bytes: b"v2".to_vec(),
                    mode: Some(0o755),
                },
            ),
            (
                "new.rs".into(),
                SyncFileEntry {
                    bytes: b"add".to_vec(),
                    mode: Some(0o644),
                },
            ),
        ]);
        let deltas = compute_deltas(&prev, &curr);
        assert_eq!(deltas.len(), 3);
        assert!(deltas.iter().any(|d| d.rel_path == "a.rs"
            && d.content.as_deref() == Some(b"v2")
            && d.mode == Some(0o755)));
        assert!(
            deltas
                .iter()
                .any(|d| d.rel_path == "new.rs" && d.content.as_deref() == Some(b"add"))
        );
        assert!(
            deltas
                .iter()
                .any(|d| d.rel_path == "old.rs" && d.content.is_none())
        );
    }

    #[cfg(unix)]
    #[test]
    fn host_sync_pull_rejects_symlinks_in_workspace() {
        let ws = tempfile::TempDir::new().unwrap();
        let outside = tempfile::TempDir::new().unwrap();
        let target = outside.path().join("secret.txt");
        fs::write(&target, "original").unwrap();
        std::os::unix::fs::symlink(&target, ws.path().join("escape.txt")).unwrap();

        let err = ensure_no_host_symlink(ws.path(), "escape.txt").unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");
    }

    #[test]
    fn image_paths_missing_report_actionable_builder_hint() {
        let cfg = MicroVmConfig {
            kernel_path: Some("/nonexistent/capy-vmlinux".into()),
            rootfs_path: Some("/nonexistent/capy-rootfs.ext4".into()),
            ..MicroVmConfig::default()
        };
        let resolved = MicroVmImagePaths::resolve(&cfg).unwrap();
        let err = resolved.verify_present().unwrap_err();
        assert!(
            err.to_string().contains("scripts/build-vm-image.sh"),
            "{err}"
        );
    }
}
