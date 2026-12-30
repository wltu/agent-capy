//! Minimal hypervisor-agnostic Linux guest agent (`capy-vm-agent`) for `capy` microVMs.
//!
//! Runs inside both Firecracker (Linux KVM) and Apple `Virtualization.framework` (macOS)
//! guests:
//! - When launched as PID 1, mounts `/proc`, `/sys`, `/dev`, `/tmp`, and `/workspace`
//!   (`virtiofs` tag `"workspace"` or `/dev/vdb` ext4) and remounts `.git` and `.capy`
//!   read-only (`MS_BIND | MS_RDONLY | MS_REMOUNT`) for in-guest tamper defense.
//! - Drops untrusted child commands to unprivileged UID/GID (`65534:65534`) with
//!   `PR_SET_NO_NEW_PRIVS` when running as root so commands cannot `umount`/`remount`
//!   read-only mounts or `ptrace`/`kill` PID 1.
//! - Starts a local `127.0.0.1:3128` ↔ `AF_VSOCK(CID=2, port=5001)` proxy tunnel so the
//!   guest needs ZERO network interfaces (`virtio-net` omitted completely!).
//! - Listens on `AF_VSOCK(VMADDR_CID_ANY, port=5000)` (or `--unix-sock <path>` for tests)
//!   and executes length-prefixed JSON `VmRequest`s in isolated process groups with timeout
//!   and `SIGKILL` cleanup.

#[path = "../../capy-sandbox/src/vm_wire.rs"]
mod vm_wire;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
#[cfg(target_os = "linux")]
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use vm_wire::{
    FileDelta, MAX_FRAME_BYTES, PROTOCOL_VERSION, VM_AGENT_VSOCK_PORT, VM_EGRESS_PROXY_VSOCK_PORT,
    VmRequest, VmResponse, is_safe_sync_rel_path,
};

const GUEST_PROXY_LOOPBACK_PORT: u16 = 3128;
const DEFAULT_WORKSPACE_MOUNT: &str = "/workspace";
const MAX_EXEC_CAPTURE_HEAD: usize = 256 * 1024;
const MAX_EXEC_CAPTURE_TAIL: usize = 256 * 1024;
const MAX_SYNC_FILE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_SYNC_TOTAL_BYTES: usize = 20 * 1024 * 1024;
const FRAME_READ_CHUNK: usize = 64 * 1024;
const STRIPPED_VARS: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "SSH_AUTH_SOCK",
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut unix_sock: Option<PathBuf> = None;
    let mut workspace = PathBuf::from(DEFAULT_WORKSPACE_MOUNT);
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--unix-sock" if idx + 1 < args.len() => {
                unix_sock = Some(PathBuf::from(&args[idx + 1]));
                idx += 2;
            }
            "--workspace" if idx + 1 < args.len() => {
                workspace = PathBuf::from(&args[idx + 1]);
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    let workspace_mounted = if unix_sock.is_none() {
        #[cfg(target_os = "linux")]
        {
            linux_guest::bootstrap_guest(&workspace)
        }
        #[cfg(not(target_os = "linux"))]
        {
            workspace.is_dir()
        }
    } else {
        workspace.is_dir()
    };

    if let Some(sock_path) = unix_sock {
        if sock_path.exists() {
            let _ = fs::remove_file(&sock_path);
        }
        let listener = UnixListener::bind(&sock_path).expect("bind --unix-sock");
        for conn in listener.incoming().flatten() {
            if handle_connection(conn, &workspace, workspace_mounted) {
                break;
            }
        }
        let _ = fs::remove_file(&sock_path);
        return;
    }

    #[cfg(target_os = "linux")]
    {
        linux_guest::spawn_proxy_bridge();
        linux_guest::serve_vsock(&workspace, workspace_mounted);
        if std::process::id() == 1 {
            unsafe {
                libc::sync();
                libc::reboot(libc::LINUX_REBOOT_CMD_POWER_OFF);
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (
            VM_AGENT_VSOCK_PORT,
            VM_EGRESS_PROXY_VSOCK_PORT,
            GUEST_PROXY_LOOPBACK_PORT,
        );
        eprintln!(
            "capy-vm-agent AF_VSOCK server requires Linux (pass --unix-sock for local tests)"
        );
        std::process::exit(1);
    }
}

/// Returns `true` when `Shutdown` was requested.
fn handle_connection<S: Read + Write>(
    mut stream: S,
    workspace: &Path,
    workspace_mounted: bool,
) -> bool {
    loop {
        let req: VmRequest = match read_frame(&mut stream) {
            Ok(r) => r,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return false,
            Err(e) => {
                let _ = write_frame(
                    &mut stream,
                    &VmResponse::Error {
                        message: format!("frame error: {e}"),
                    },
                );
                return false;
            }
        };

        let mut shutdown = false;
        let resp = match req {
            VmRequest::Ping => VmResponse::Pong {
                version: PROTOCOL_VERSION,
                workspace_mounted,
                guest_now_nanos: now_nanos(),
            },
            VmRequest::Exec {
                program,
                args,
                cwd_rel,
                env,
                timeout_secs,
                enable_egress_proxy,
            } => {
                let res = run_exec(
                    workspace,
                    &program,
                    &args,
                    &cwd_rel,
                    &env,
                    Duration::from_secs(timeout_secs.max(1)),
                    enable_egress_proxy,
                );
                reap_zombies();
                res
            }
            VmRequest::SyncPush { files } => match apply_sync_push(workspace, &files) {
                Ok(()) => VmResponse::Ack,
                Err(msg) => VmResponse::Error { message: msg },
            },
            VmRequest::SyncPull {
                since_mtime_nanos,
                known_files,
            } => match collect_sync_pull(workspace, since_mtime_nanos, &known_files) {
                Ok(files) => VmResponse::SyncFiles {
                    files,
                    guest_now_nanos: now_nanos(),
                },
                Err(msg) => VmResponse::Error { message: msg },
            },
            VmRequest::Shutdown => {
                shutdown = true;
                VmResponse::Ack
            }
        };

        if write_frame(&mut stream, &resp).is_err() || shutdown {
            return shutdown;
        }
    }
}

fn reap_zombies() {
    if std::process::id() == 1 {
        loop {
            let mut status: libc::c_int = 0;
            let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
            if pid <= 0 {
                break;
            }
        }
    }
}

fn read_capped_sync<R: Read>(mut reader: R) -> Vec<u8> {
    let mut head = Vec::new();
    let mut tail: VecDeque<u8> = VecDeque::new();
    let mut omitted = 0usize;
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                for &b in &buf[..n] {
                    if head.len() < MAX_EXEC_CAPTURE_HEAD {
                        head.push(b);
                    } else {
                        if tail.len() == MAX_EXEC_CAPTURE_TAIL {
                            tail.pop_front();
                            omitted += 1;
                        }
                        tail.push_back(b);
                    }
                }
            }
        }
    }
    if omitted == 0 {
        head.extend(tail);
        return head;
    }
    head.extend_from_slice(format!("\n[... {omitted} bytes omitted ...]\n").as_bytes());
    head.extend(tail);
    head
}

fn run_exec(
    workspace: &Path,
    program: &str,
    args: &[String],
    cwd_rel: &str,
    env: &[(String, String)],
    timeout: Duration,
    enable_egress_proxy: bool,
) -> VmResponse {
    let cwd = resolve_workspace_cwd(workspace, cwd_rel);
    let mut cmd = Command::new(program);
    cmd.args(args)
        .current_dir(&cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Apply caller env first (filtering stripped secrets), then enforce stripped vars and
    // guest proxy overrides LAST so host HTTP_PROXY ports never clobber 127.0.0.1:3128.
    for (k, v) in env {
        if !STRIPPED_VARS.iter().any(|s| s.eq_ignore_ascii_case(k)) {
            cmd.env(k, v);
        }
    }
    for var in STRIPPED_VARS {
        cmd.env_remove(var);
    }
    if enable_egress_proxy {
        let url = format!("http://127.0.0.1:{GUEST_PROXY_LOOPBACK_PORT}");
        for k in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ] {
            cmd.env(k, &url);
        }
        cmd.env("NO_PROXY", "").env("no_proxy", "");
    }

    let drop_root = unsafe { libc::geteuid() == 0 };

    // Isolate each command in its own process group so timeout kills all descendants.
    // When running as root (PID 1 in microVM), drop to unprivileged `65534:65534` with
    // `PR_SET_NO_NEW_PRIVS` so commands cannot `umount`/remount `.git`/`.capy` or signal PID 1.
    unsafe {
        cmd.pre_exec(move || {
            libc::setpgid(0, 0);
            if drop_root {
                #[cfg(target_os = "linux")]
                {
                    if libc::setgroups(0, std::ptr::null()) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
                if libc::setgid(65534) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::setuid(65534) != 0 {
                    return Err(io::Error::last_os_error());
                }
                #[cfg(target_os = "linux")]
                {
                    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
            }
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return VmResponse::Error {
                message: format!("failed to spawn `{program}`: {e}"),
            };
        }
    };
    let pgid = child.id() as libc::pid_t;
    let out_pipe = child.stdout.take().expect("piped");
    let err_pipe = child.stderr.take().expect("piped");

    let (out_tx, out_rx) = mpsc::channel();
    let (err_tx, err_rx) = mpsc::channel();
    let _out_thread = std::thread::spawn(move || {
        let _ = out_tx.send(read_capped_sync(out_pipe));
    });
    let _err_thread = std::thread::spawn(move || {
        let _ = err_tx.send(read_capped_sync(err_pipe));
    });

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    if pgid > 1 {
                        unsafe {
                            libc::kill(-pgid, libc::SIGKILL);
                        }
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => break None,
        }
    };

    // Wait briefly on readers even if a `setsid()` grandchild held pipes open so the guest
    // agent loop never wedges permanently.
    let wait_cap = if timed_out {
        Duration::from_millis(250)
    } else {
        Duration::from_secs(5)
    };
    let stdout = out_rx.recv_timeout(wait_cap).unwrap_or_default();
    let stderr = err_rx.recv_timeout(wait_cap).unwrap_or_default();

    VmResponse::ExecResult {
        exit_code: status.and_then(|s| s.code()),
        signal: status.and_then(|s| s.signal()),
        stdout,
        stderr,
        timed_out,
    }
}

fn resolve_workspace_cwd(workspace: &Path, cwd_rel: &str) -> PathBuf {
    let trimmed = cwd_rel.trim();
    if trimmed.is_empty() || trimmed == "." {
        return workspace.to_path_buf();
    }
    let rel = Path::new(trimmed);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return workspace.to_path_buf();
    }
    let candidate = workspace.join(rel);
    if candidate.is_dir() {
        candidate
    } else {
        workspace.to_path_buf()
    }
}

fn ensure_no_symlink(base: &Path, rel: &str) -> Result<PathBuf, String> {
    let mut cur = base.to_path_buf();
    for part in rel.split('/') {
        cur.push(part);
        if let Ok(meta) = fs::symlink_metadata(&cur)
            && meta.file_type().is_symlink()
        {
            return Err(format!("refusing to follow symlink `{rel}`"));
        }
    }
    Ok(cur)
}

fn lchown_path_if_root(path: &Path) {
    if unsafe { libc::geteuid() } != 0 {
        return;
    }
    if let Ok(c_path) = std::ffi::CString::new(path.to_string_lossy().as_bytes()) {
        unsafe {
            libc::lchown(c_path.as_ptr(), 65534, 65534);
        }
    }
}

fn create_dirs_owned(workspace: &Path, parent: &Path) -> Result<(), String> {
    let Ok(rel) = parent.strip_prefix(workspace) else {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        return Ok(());
    };
    let mut cur = workspace.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        if fs::symlink_metadata(&cur).is_err() {
            fs::create_dir(&cur).map_err(|e| e.to_string())?;
            lchown_path_if_root(&cur);
        }
    }
    Ok(())
}

fn apply_sync_push(workspace: &Path, files: &[FileDelta]) -> Result<(), String> {
    for delta in files {
        if !is_safe_sync_rel_path(&delta.rel_path) {
            return Err(format!("unsafe sync path `{}`", delta.rel_path));
        }
        let dst = ensure_no_symlink(workspace, &delta.rel_path)?;
        match &delta.content {
            Some(bytes) => {
                if let Some(parent) = dst.parent() {
                    create_dirs_owned(workspace, parent)?;
                }
                fs::write(&dst, bytes).map_err(|e| e.to_string())?;
                if let Some(mode) = delta.mode {
                    let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(mode & 0o777));
                }
                lchown_path_if_root(&dst);
            }
            None => {
                if dst.exists() {
                    let _ = fs::remove_file(&dst);
                }
            }
        }
    }
    Ok(())
}

/// Margin subtracted from `since_mtime_nanos` to absorb Linux ext4 `CLOCK_REALTIME_COARSE`
/// lag relative to `SystemTime::now()` (`CLOCK_REALTIME`).
const COARSE_MTIME_MARGIN_NANOS: u64 = 50_000_000;

fn collect_sync_pull(
    workspace: &Path,
    since_mtime_nanos: u64,
    known_files: &[String],
) -> Result<Vec<FileDelta>, String> {
    let mut out = Vec::new();
    let mut existing = BTreeSet::new();
    let mut total_bytes = 0usize;
    let known_set: BTreeSet<&str> = known_files.iter().map(String::as_str).collect();
    let cutoff_nanos = since_mtime_nanos.saturating_sub(COARSE_MTIME_MARGIN_NANOS);
    walk_modified(
        workspace,
        workspace,
        cutoff_nanos,
        &known_set,
        &mut existing,
        &mut total_bytes,
        &mut out,
    )?;
    // Emit deletions for any previously synced host file that no longer exists in the guest.
    for rel in known_files {
        if is_safe_sync_rel_path(rel) && !existing.contains(rel) {
            out.push(FileDelta {
                rel_path: rel.clone(),
                content: None,
                mode: None,
            });
        }
    }
    Ok(out)
}

fn walk_modified(
    base: &Path,
    dir: &Path,
    cutoff_nanos: u64,
    known_set: &BTreeSet<&str>,
    existing: &mut BTreeSet<String>,
    total_bytes: &mut usize,
    out: &mut Vec<FileDelta>,
) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;

    let entries = fs::read_dir(dir).map_err(|e| e.to_string())?;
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
            walk_modified(
                base,
                &path,
                cutoff_nanos,
                known_set,
                existing,
                total_bytes,
                out,
            )?;
        } else if meta.is_file() {
            if !is_safe_sync_rel_path(&rel_str) {
                continue;
            }
            existing.insert(rel_str.clone());
            if meta.len() > MAX_SYNC_FILE_BYTES {
                continue;
            }
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                .unwrap_or(0);
            let ctime = u64::try_from(meta.ctime())
                .ok()
                .and_then(|s| s.checked_mul(1_000_000_000))
                .and_then(|ns| {
                    u64::try_from(meta.ctime_nsec())
                        .ok()
                        .and_then(|sub| ns.checked_add(sub))
                })
                .unwrap_or(0);
            let is_new = !known_set.contains(rel_str.as_str());
            if is_new || mtime.max(ctime) >= cutoff_nanos {
                let bytes = fs::read(&path).map_err(|e| e.to_string())?;
                if total_bytes.saturating_add(bytes.len()) > MAX_SYNC_TOTAL_BYTES {
                    return Err(format!(
                        "sync pull exceeded {} MiB transfer limit at `{rel_str}`",
                        MAX_SYNC_TOTAL_BYTES / (1024 * 1024)
                    ));
                }
                *total_bytes += bytes.len();
                out.push(FileDelta {
                    rel_path: rel_str,
                    content: Some(bytes),
                    mode: Some(meta.permissions().mode() & 0o777),
                });
            }
        }
    }
    Ok(())
}

fn now_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<T> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid frame length {len}"),
        ));
    }
    let mut payload = Vec::with_capacity(len.min(FRAME_READ_CHUNK));
    let mut remaining = len;
    let mut chunk = [0u8; FRAME_READ_CHUNK];
    while remaining > 0 {
        let want = remaining.min(chunk.len());
        let n = reader.read(&mut chunk[..want])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated RPC frame",
            ));
        }
        payload.extend_from_slice(&chunk[..n]);
        remaining -= n;
    }
    serde_json::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> io::Result<()> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "response frame exceeds limit",
        ));
    }
    writer.write_all(&(payload.len() as u32).to_be_bytes())?;
    writer.write_all(&payload)?;
    writer.flush()
}

#[cfg(target_os = "linux")]
mod linux_guest {
    use super::*;
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const AF_VSOCK: libc::c_int = 40;
    const VMADDR_CID_ANY: u32 = u32::MAX;
    const VMADDR_CID_HOST: u32 = 2;
    const MAX_GUEST_PROXY_CONNS: usize = 32;

    #[repr(C)]
    struct SockAddrVm {
        svm_family: libc::sa_family_t,
        svm_reserved1: u16,
        svm_port: u32,
        svm_cid: u32,
        svm_flags: u8,
        svm_zero: [u8; 3],
    }

    pub fn bootstrap_guest(workspace: &Path) -> bool {
        if std::process::id() == 1 {
            mount_basic("proc", "/proc", "proc", 0);
            mount_basic("sysfs", "/sys", "sysfs", 0);
            mount_basic("devtmpfs", "/dev", "devtmpfs", 0);
            mount_basic("tmpfs", "/tmp", "tmpfs", 0);
            let _ = fs::set_permissions("/tmp", fs::Permissions::from_mode(0o1777));
            bring_up_lo();
        }

        let _ = fs::create_dir_all(workspace);
        // Try virtiofs (Apple Virtualization.framework) first, then /dev/vdb ext4 (Firecracker).
        let virtiofs_ok = mount_basic("workspace", &workspace.to_string_lossy(), "virtiofs", 0);
        let blk_ok =
            !virtiofs_ok && mount_basic("/dev/vdb", &workspace.to_string_lossy(), "ext4", 0);
        let mounted = virtiofs_ok || blk_ok;

        if blk_ok {
            // Make Firecracker scratch ext4 writable by unprivileged guest UID 65534.
            chown_recursive(workspace, 65534, 65534);
        }

        // Enforce `.git` and `.capy` read-only inside the guest via ro bind mounts
        // (never following symlinks so a repo with `.capy -> /etc` cannot redirect mounts).
        for protected in [".git", ".capy"] {
            let sub = workspace.join(protected);
            if let Ok(meta) = fs::symlink_metadata(&sub)
                && !meta.file_type().is_symlink()
                && meta.is_dir()
            {
                bind_mount_readonly(&sub);
            }
        }
        mounted
    }

    fn chown_recursive(dir: &Path, uid: libc::uid_t, gid: libc::gid_t) {
        if let Ok(c_path) = CString::new(dir.to_string_lossy().as_bytes()) {
            unsafe {
                libc::lchown(c_path.as_ptr(), uid, gid);
            }
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if meta.is_dir() {
                    chown_recursive(&p, uid, gid);
                } else if let Ok(c_path) = CString::new(p.to_string_lossy().as_bytes()) {
                    unsafe {
                        libc::lchown(c_path.as_ptr(), uid, gid);
                    }
                }
            }
        }
    }

    fn mount_basic(src: &str, target: &str, fstype: &str, flags: libc::c_ulong) -> bool {
        let _ = fs::create_dir_all(target);
        let Ok(c_src) = CString::new(src) else {
            return false;
        };
        let Ok(c_tgt) = CString::new(target) else {
            return false;
        };
        let Ok(c_fs) = CString::new(fstype) else {
            return false;
        };
        unsafe {
            libc::mount(
                c_src.as_ptr(),
                c_tgt.as_ptr(),
                c_fs.as_ptr(),
                flags,
                std::ptr::null(),
            ) == 0
        }
    }

    fn bind_mount_readonly(path: &Path) {
        let s = path.to_string_lossy();
        let Ok(c_path) = CString::new(s.as_bytes()) else {
            return;
        };
        unsafe {
            if libc::mount(
                c_path.as_ptr(),
                c_path.as_ptr(),
                std::ptr::null(),
                libc::MS_BIND,
                std::ptr::null(),
            ) == 0
            {
                let _ = libc::mount(
                    std::ptr::null(),
                    c_path.as_ptr(),
                    std::ptr::null(),
                    libc::MS_BIND | libc::MS_REMOUNT | libc::MS_RDONLY,
                    std::ptr::null(),
                );
            }
        }
    }

    fn bring_up_lo() {
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0) };
        if fd < 0 {
            return;
        }
        let mut ifr: libc::ifreq = unsafe { std::mem::zeroed() };
        ifr.ifr_name[0] = b'l' as libc::c_char;
        ifr.ifr_name[1] = b'o' as libc::c_char;
        unsafe {
            if libc::ioctl(fd, libc::SIOCGIFFLAGS as _, &mut ifr) == 0 {
                ifr.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
                let _ = libc::ioctl(fd, libc::SIOCSIFFLAGS as _, &ifr);
            }
            libc::close(fd);
        }
    }

    fn connect_host_vsock(port: u32) -> io::Result<std::fs::File> {
        let fd = unsafe { libc::socket(AF_VSOCK, libc::SOCK_STREAM, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let addr = SockAddrVm {
            svm_family: AF_VSOCK as libc::sa_family_t,
            svm_reserved1: 0,
            svm_port: port,
            svm_cid: VMADDR_CID_HOST,
            svm_flags: 0,
            svm_zero: [0; 3],
        };
        let rc = unsafe {
            libc::connect(
                fd,
                (&addr as *const SockAddrVm).cast::<libc::sockaddr>(),
                std::mem::size_of::<SockAddrVm>() as libc::socklen_t,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        Ok(std::fs::File::from(owned))
    }

    struct ActiveGuard(Arc<AtomicUsize>);
    impl Drop for ActiveGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }

    pub fn spawn_proxy_bridge() {
        std::thread::spawn(|| {
            let Ok(listener) = TcpListener::bind(("127.0.0.1", GUEST_PROXY_LOOPBACK_PORT)) else {
                return;
            };
            let active = Arc::new(AtomicUsize::new(0));
            for conn in listener.incoming().flatten() {
                if active.load(Ordering::Relaxed) >= MAX_GUEST_PROXY_CONNS {
                    drop(conn);
                    continue;
                }
                active.fetch_add(1, Ordering::Relaxed);
                let active_bg = Arc::clone(&active);
                let spawned = std::thread::Builder::new()
                    .name("capy-guest-proxy".into())
                    .spawn(move || {
                        let _g = ActiveGuard(active_bg);
                        bridge_tcp_to_vsock(conn);
                    });
                if spawned.is_err() {
                    active.fetch_sub(1, Ordering::Relaxed);
                }
            }
        });
    }

    fn set_fd_io_timeout(fd: libc::c_int, secs: libc::time_t) {
        let tv = libc::timeval {
            tv_sec: secs,
            tv_usec: 0,
        };
        unsafe {
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_RCVTIMEO,
                (&tv as *const libc::timeval).cast(),
                std::mem::size_of::<libc::timeval>() as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDTIMEO,
                (&tv as *const libc::timeval).cast(),
                std::mem::size_of::<libc::timeval>() as libc::socklen_t,
            );
        }
    }

    fn bridge_tcp_to_vsock(tcp: TcpStream) {
        const PROXY_IO_TIMEOUT_SECS: u64 = 120;
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(PROXY_IO_TIMEOUT_SECS)));
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(PROXY_IO_TIMEOUT_SECS)));
        let Ok(vsock) = connect_host_vsock(VM_EGRESS_PROXY_VSOCK_PORT) else {
            return;
        };
        set_fd_io_timeout(vsock.as_raw_fd(), PROXY_IO_TIMEOUT_SECS as libc::time_t);
        let Ok(mut tcp_r) = tcp.try_clone() else {
            return;
        };
        let mut tcp_w = tcp;
        let Ok(mut vs_r) = vsock.try_clone() else {
            return;
        };
        let mut vs_w = vsock;

        let t1 = std::thread::Builder::new()
            .name("capy-guest-proxy-tx".into())
            .spawn(move || {
                let _ = io::copy(&mut tcp_r, &mut vs_w);
                unsafe {
                    libc::shutdown(vs_w.as_raw_fd(), libc::SHUT_WR);
                }
            });
        if let Ok(handle) = t1 {
            let _ = io::copy(&mut vs_r, &mut tcp_w);
            let _ = tcp_w.shutdown(std::net::Shutdown::Both);
            let _ = handle.join();
        }
    }

    pub fn serve_vsock(workspace: &Path, workspace_mounted: bool) {
        let fd = unsafe { libc::socket(AF_VSOCK, libc::SOCK_STREAM, 0) };
        if fd < 0 {
            eprintln!("AF_VSOCK socket failed: {}", io::Error::last_os_error());
            std::process::exit(1);
        }
        let addr = SockAddrVm {
            svm_family: AF_VSOCK as libc::sa_family_t,
            svm_reserved1: 0,
            svm_port: VM_AGENT_VSOCK_PORT,
            svm_cid: VMADDR_CID_ANY,
            svm_flags: 0,
            svm_zero: [0; 3],
        };
        unsafe {
            if libc::bind(
                fd,
                (&addr as *const SockAddrVm).cast::<libc::sockaddr>(),
                std::mem::size_of::<SockAddrVm>() as libc::socklen_t,
            ) != 0
            {
                eprintln!("AF_VSOCK bind failed: {}", io::Error::last_os_error());
                libc::close(fd);
                std::process::exit(1);
            }
            if libc::listen(fd, 16) != 0 {
                eprintln!("AF_VSOCK listen failed: {}", io::Error::last_os_error());
                libc::close(fd);
                std::process::exit(1);
            }
        }

        loop {
            let client_fd = unsafe { libc::accept(fd, std::ptr::null_mut(), std::ptr::null_mut()) };
            if client_fd < 0 {
                continue;
            }
            let file = unsafe { std::fs::File::from(OwnedFd::from_raw_fd(client_fd)) };
            if handle_connection(file, workspace, workspace_mounted) {
                break;
            }
        }
        unsafe { libc::close(fd) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_sync_pull_captures_new_files_with_old_mtime_and_coarse_tick_lag() {
        let dir = std::env::temp_dir().join(format!("capy-vm-sync-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let new_file = dir.join("unpacked.txt");
        fs::write(&new_file, b"from-tar\n").unwrap();
        // Even if `since_mtime_nanos` is far in the future (simulating `tar -xf` / `cp -p`
        // preserving an old mtime), a brand-new file absent from `known_files` must be synced.
        let future_ns = now_nanos().saturating_add(10_000_000_000);
        let deltas = collect_sync_pull(&dir, future_ns, &[]).unwrap();
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].rel_path, "unpacked.txt");
        assert_eq!(deltas[0].content.as_deref(), Some(&b"from-tar\n"[..]));

        // A known file whose mtime/ctime lags `since_mtime_nanos` by 10ms (ext4 coarse tick)
        // is still captured within COARSE_MTIME_MARGIN_NANOS.
        let slight_future = now_nanos().saturating_add(10_000_000);
        let deltas2 = collect_sync_pull(&dir, slight_future, &["unpacked.txt".into()]).unwrap();
        assert_eq!(deltas2.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
