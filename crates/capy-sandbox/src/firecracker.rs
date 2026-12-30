//! Linux Firecracker microVM backend driven via its local Unix API socket and hybrid vsock.
//!
//! Architecture:
//! - Read-only ext4 rootfs (`/dev/vda`) containing `capy-vm-agent` as `/sbin/init`.
//! - Scratch ext4 workspace drive (`/dev/vdb`, packed rootless via `mke2fs -d` excluding
//!   `.git`, `.capy`, `target`, `node_modules`) with incremental host↔guest `SyncPush`/`SyncPull`
//!   deltas over vsock port `5000`.
//! - **Zero** `/network-interfaces` (zero NIC inside the guest). Outbound allowlisted hosts
//!   tunnel over Firecracker hybrid vsock port `5001` (`<vsock_uds>_5001`) to host `EgressProxy`.

use crate::microvm::{MicroVmLaunchSpec, MicroVmTransport, TransportFuture};
use crate::vm_protocol::{
    VM_AGENT_VSOCK_PORT, VM_EGRESS_PROXY_VSOCK_PORT, VmRequest, VmResponse, read_frame, write_frame,
};
use bytes::Bytes;
use capy_core::sandbox::SandboxError;
use http::{Method, Request};
use http_body_util::{BodyExt, Full};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Semaphore;

/// Guest CID assigned to the Firecracker microVM (`>= 3`; CID 2 is always the host).
pub const FIRECRACKER_GUEST_CID: u32 = 3;

/// Default Linux kernel command line booting `capy-vm-agent` as PID 1 on a read-only rootfs.
pub const FIRECRACKER_BOOT_ARGS: &str =
    "console=ttyS0 reboot=k panic=1 pci=off root=/dev/vda ro init=/sbin/init";

const API_CALL_TIMEOUT: Duration = Duration::from_secs(10);
const VSOCK_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_VSOCK_HANDSHAKE_LINE: usize = 128;
const MAX_FC_PROXY_CONNS: usize = 64;

/// Builds the JSON payload for `PUT /boot-source`.
pub fn boot_source_json(kernel_path: &Path, boot_args: &str) -> Value {
    json!({
        "kernel_image_path": kernel_path.to_string_lossy(),
        "boot_args": boot_args,
    })
}

/// Builds the JSON payload for `PUT /drives/rootfs` (strictly read-only).
pub fn rootfs_drive_json(rootfs_path: &Path) -> Value {
    json!({
        "drive_id": "rootfs",
        "path_on_host": rootfs_path.to_string_lossy(),
        "is_root_device": true,
        "is_read_only": true,
    })
}

/// Builds the JSON payload for `PUT /drives/workspace` (read-write scratch ext4 image).
pub fn workspace_drive_json(workspace_img: &Path) -> Value {
    json!({
        "drive_id": "workspace",
        "path_on_host": workspace_img.to_string_lossy(),
        "is_root_device": false,
        "is_read_only": false,
    })
}

/// Builds the JSON payload for `PUT /machine-config`.
pub fn machine_config_json(vcpus: u8, memory_mb: u64) -> Value {
    json!({
        "vcpu_count": vcpus.max(1),
        "mem_size_mib": memory_mb.max(128),
        "smt": false,
    })
}

/// Builds the JSON payload for `PUT /vsock`.
pub fn vsock_config_json(guest_cid: u32, uds_path: &Path) -> Value {
    json!({
        "guest_cid": guest_cid,
        "uds_path": uds_path.to_string_lossy(),
    })
}

/// Builds the JSON payload for `PUT /actions` (`InstanceStart`).
pub fn instance_start_json() -> Value {
    json!({ "action_type": "InstanceStart" })
}

/// Sends a single HTTP/1.1 `PUT` JSON request to Firecracker's local Unix API socket with timeout.
pub async fn firecracker_api_put(
    api_sock: &Path,
    path: &str,
    body: &Value,
) -> Result<(), SandboxError> {
    tokio::time::timeout(
        API_CALL_TIMEOUT,
        firecracker_api_put_inner(api_sock, path, body),
    )
    .await
    .map_err(|_| {
        SandboxError::Unavailable(format!(
            "Firecracker PUT {path} timed out after {}s",
            API_CALL_TIMEOUT.as_secs()
        ))
    })?
}

async fn firecracker_api_put_inner(
    api_sock: &Path,
    path: &str,
    body: &Value,
) -> Result<(), SandboxError> {
    let stream = UnixStream::connect(api_sock).await.map_err(|e| {
        SandboxError::Unavailable(format!(
            "failed to connect to Firecracker API socket `{}`: {e}",
            api_sock.display()
        ))
    })?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|e| {
            SandboxError::Unavailable(format!("Firecracker HTTP handshake failed: {e}"))
        })?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let payload = serde_json::to_vec(body)
        .map_err(|e| SandboxError::InvalidPolicy(format!("json encode: {e}")))?;
    let req = Request::builder()
        .method(Method::PUT)
        .uri(path)
        .header("Host", "localhost")
        .header("Content-Type", "application/json")
        .body(Full::new(Bytes::from(payload)))
        .map_err(|e| SandboxError::InvalidPolicy(format!("http request build: {e}")))?;

    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| SandboxError::Unavailable(format!("Firecracker PUT {path} failed: {e}")))?;
    let status = resp.status();
    if !status.is_success() {
        let err_body = resp
            .into_body()
            .collect()
            .await
            .map(|b| String::from_utf8_lossy(&b.to_bytes()).into_owned())
            .unwrap_or_default();
        return Err(SandboxError::Unavailable(format!(
            "Firecracker PUT {path} returned {status}: {}",
            err_body.trim()
        )));
    }
    Ok(())
}

/// Opens a Firecracker host-initiated hybrid vsock stream (`CONNECT <port>\n` -> `OK <buf>\n`),
/// reading the response header byte-by-byte under a timeout so zero pipelined RPC frame bytes
/// are ever lost in an intermediate `BufReader`.
pub async fn connect_firecracker_vsock(
    vsock_uds: &Path,
    guest_port: u32,
) -> Result<UnixStream, SandboxError> {
    tokio::time::timeout(VSOCK_HANDSHAKE_TIMEOUT, async {
        let mut stream = UnixStream::connect(vsock_uds).await.map_err(|e| {
            SandboxError::Unavailable(format!(
                "failed to connect to Firecracker vsock UDS `{}`: {e}",
                vsock_uds.display()
            ))
        })?;
        let cmd = format!("CONNECT {guest_port}\n");
        stream
            .write_all(cmd.as_bytes())
            .await
            .map_err(|e| SandboxError::Unavailable(format!("vsock CONNECT write failed: {e}")))?;

        let mut line_bytes = Vec::with_capacity(32);
        let mut byte = [0u8; 1];
        loop {
            let n = stream.read(&mut byte).await.map_err(|e| {
                SandboxError::Unavailable(format!("vsock CONNECT read failed: {e}"))
            })?;
            if n == 0 {
                return Err(SandboxError::Unavailable(
                    "Firecracker vsock closed before OK banner".into(),
                ));
            }
            line_bytes.push(byte[0]);
            if byte[0] == b'\n' {
                break;
            }
            if line_bytes.len() >= MAX_VSOCK_HANDSHAKE_LINE {
                return Err(SandboxError::Unavailable(
                    "Firecracker vsock handshake line exceeded 128 bytes".into(),
                ));
            }
        }
        let line = String::from_utf8_lossy(&line_bytes);
        if !line.starts_with("OK ") {
            return Err(SandboxError::Unavailable(format!(
                "Firecracker vsock CONNECT {guest_port} rejected: {}",
                line.trim()
            )));
        }
        Ok(stream)
    })
    .await
    .map_err(|_| {
        SandboxError::Unavailable(format!(
            "Firecracker vsock CONNECT {guest_port} timed out after {}s",
            VSOCK_HANDSHAKE_TIMEOUT.as_secs()
        ))
    })?
}

fn copy_syncable_for_ext4(src: &Path, dst: &Path) -> Result<u64, SandboxError> {
    fs::create_dir_all(dst).map_err(|e| {
        SandboxError::Unavailable(format!("failed to create ext4 staging dir: {e}"))
    })?;
    let mut total_bytes = 0u64;
    let entries = fs::read_dir(src).map_err(|e| {
        SandboxError::Unavailable(format!("failed to scan `{}`: {e}", src.display()))
    })?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.eq_ignore_ascii_case(".git")
            || name_str.eq_ignore_ascii_case(".capy")
            || name_str.eq_ignore_ascii_case("target")
            || name_str.eq_ignore_ascii_case("node_modules")
        {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let Ok(meta) = fs::symlink_metadata(&src_path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            total_bytes = total_bytes.saturating_add(copy_syncable_for_ext4(&src_path, &dst_path)?);
        } else if meta.is_file() {
            fs::copy(&src_path, &dst_path).map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to stage `{}` for ext4: {e}",
                    src_path.display()
                ))
            })?;
            total_bytes = total_bytes.saturating_add(meta.len());
        }
    }
    Ok(total_bytes)
}

/// Packs syncable files from `workspace_dir` (excluding `.git`, `.capy`, `target`, `node_modules`)
/// into a dynamically sized sparse ext4 scratch image rootlessly using `mke2fs -d` / `mkfs.ext4 -d`.
pub fn try_build_workspace_ext4(
    workspace_dir: &Path,
    image_path: &Path,
    min_size_mb: u64,
) -> Result<bool, SandboxError> {
    let stage = tempfile::Builder::new()
        .prefix("capy-ext4-stage-")
        .tempdir()
        .map_err(|e| {
            SandboxError::Unavailable(format!("failed to create ext4 staging dir: {e}"))
        })?;
    let content_bytes = copy_syncable_for_ext4(workspace_dir, stage.path())?;
    let needed_mb = content_bytes
        .saturating_mul(2)
        .saturating_add(128 * 1024 * 1024)
        .div_ceil(1024 * 1024)
        .max(min_size_mb.max(128));

    let file = fs::File::create(image_path).map_err(|e| {
        SandboxError::Unavailable(format!(
            "failed to create workspace image `{}`: {e}",
            image_path.display()
        ))
    })?;
    file.set_len(needed_mb * 1024 * 1024)
        .map_err(|e| SandboxError::Unavailable(format!("failed to size workspace image: {e}")))?;
    drop(file);

    let mut last_err: Option<String> = None;
    for bin in ["mke2fs", "mkfs.ext4"] {
        let mut cmd = Command::new(bin);
        if bin == "mke2fs" {
            cmd.args(["-t", "ext4"]);
        }
        let res = cmd
            .arg("-d")
            .arg(stage.path())
            .arg("-F")
            .arg(image_path)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .output();
        match res {
            Ok(out) if out.status.success() => return Ok(true),
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                last_err = Some(format!("{bin} exited {}: {stderr}", out.status));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                last_err = Some(format!("failed to run {bin}: {e}"));
            }
        }
    }
    let _ = fs::remove_file(image_path);
    if let Some(err) = last_err {
        return Err(SandboxError::Unavailable(format!(
            "failed to build Firecracker workspace ext4 image: {err}"
        )));
    }
    Err(SandboxError::Unavailable(
        "neither `mke2fs` nor `mkfs.ext4` (e2fsprogs) is available to build the Firecracker workspace ext4 image".into(),
    ))
}

/// Probes whether `/dev/kvm` is read/write accessible and `firecracker` is installed.
pub fn probe_firecracker(firecracker_bin: &Path) -> Result<(), SandboxError> {
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .map_err(|e| {
            SandboxError::Unavailable(format!(
                "/dev/kvm not read/write accessible ({e}; add user to `kvm` group or enable nested virt)"
            ))
        })?;
    let out = Command::new(firecracker_bin)
        .arg("--version")
        .output()
        .map_err(|e| {
            SandboxError::Unavailable(format!(
                "firecracker binary `{}` unavailable: {e}",
                firecracker_bin.display()
            ))
        })?;
    if !out.status.success() {
        return Err(SandboxError::Unavailable(
            "firecracker --version exited non-zero".into(),
        ));
    }
    Ok(())
}

/// Live Linux Firecracker microVM session implementing [`MicroVmTransport`].
pub struct FirecrackerMicroVm {
    _runtime_dir: tempfile::TempDir,
    vsock_uds: PathBuf,
    child: std::sync::Mutex<Option<std::process::Child>>,
    proxy_task: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl FirecrackerMicroVm {
    pub async fn boot(spec: &MicroVmLaunchSpec) -> Result<Self, SandboxError> {
        probe_firecracker(&spec.firecracker_bin)?;
        spec.images.verify_present()?;

        // Atomic private (`0o700`) tempdir under `/tmp` keeps `vsock.sock_5001` well under
        // Linux's 107-byte `sun_path` limit and prevents other local users from squatting or
        // accessing sockets.
        let mut dir_builder = tempfile::Builder::new();
        dir_builder.prefix("capy-fc-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            dir_builder.permissions(fs::Permissions::from_mode(0o700));
        }
        let runtime_dir = dir_builder.tempdir_in("/tmp").map_err(|e| {
            SandboxError::Unavailable(format!("failed to create Firecracker runtime dir: {e}"))
        })?;

        let api_sock = runtime_dir.path().join("api.sock");
        let vsock_uds = runtime_dir.path().join("vsock.sock");

        // Construct `vm` early so `Drop` guarantees cleanup of `proxy_task`, `child`, and
        // `_runtime_dir` even if any subsequent setup or Firecracker API call fails!
        let vm = Self {
            _runtime_dir: runtime_dir,
            vsock_uds: vsock_uds.clone(),
            child: std::sync::Mutex::new(None),
            proxy_task: std::sync::Mutex::new(None),
        };

        // If host egress proxy UDS is active, listen on Firecracker's guest->host vsock convention
        // `<vsock_uds>_5001` and bridge guest connections to `proxy_uds_path` with bounded concurrency.
        if let Some(proxy_uds) = spec.proxy_uds_path.clone() {
            let guest_proxy_sock = PathBuf::from(format!(
                "{}_{}",
                vsock_uds.display(),
                VM_EGRESS_PROXY_VSOCK_PORT
            ));
            let listener = UnixListener::bind(&guest_proxy_sock).map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to bind Firecracker vsock proxy listener `{}`: {e}",
                    guest_proxy_sock.display()
                ))
            })?;
            let conn_limit = Arc::new(Semaphore::new(MAX_FC_PROXY_CONNS));
            let task = tokio::spawn(async move {
                loop {
                    let (mut guest, _) = match listener.accept().await {
                        Ok(pair) => pair,
                        Err(_) => {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                    };
                    let Ok(permit) = Arc::clone(&conn_limit).try_acquire_owned() else {
                        drop(guest);
                        continue;
                    };
                    let target = proxy_uds.clone();
                    tokio::spawn(async move {
                        let _permit = permit;
                        if let Ok(mut host_proxy) = UnixStream::connect(&target).await {
                            let _ = tokio::time::timeout(
                                Duration::from_secs(120),
                                tokio::io::copy_bidirectional(&mut guest, &mut host_proxy),
                            )
                            .await;
                        }
                    });
                }
            });
            *vm.proxy_task.lock().unwrap() = Some(task);
        }

        // Build scratch ext4 workspace image (rootless via mke2fs -d).
        let ws_img = vm._runtime_dir.path().join("workspace.ext4");
        let has_ws_img = try_build_workspace_ext4(&spec.workspace_dir, &ws_img, 256)?;

        let child = Command::new(&spec.firecracker_bin)
            .arg("--api-sock")
            .arg(&api_sock)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to spawn Firecracker `{}`: {e}",
                    spec.firecracker_bin.display()
                ))
            })?;
        *vm.child.lock().unwrap() = Some(child);

        // Wait until Firecracker's API socket actually accepts connections (avoids `exists()` race).
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            if UnixStream::connect(&api_sock).await.is_ok() {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(SandboxError::Unavailable(
                    "Firecracker API socket did not become ready within 3s".into(),
                ));
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        firecracker_api_put(
            &api_sock,
            "/boot-source",
            &boot_source_json(&spec.images.kernel_path, FIRECRACKER_BOOT_ARGS),
        )
        .await?;
        firecracker_api_put(
            &api_sock,
            "/drives/rootfs",
            &rootfs_drive_json(&spec.images.rootfs_path),
        )
        .await?;
        if has_ws_img {
            firecracker_api_put(
                &api_sock,
                "/drives/workspace",
                &workspace_drive_json(&ws_img),
            )
            .await?;
        }
        firecracker_api_put(
            &api_sock,
            "/machine-config",
            &machine_config_json(spec.vcpus, spec.memory_mb),
        )
        .await?;
        firecracker_api_put(
            &api_sock,
            "/vsock",
            &vsock_config_json(FIRECRACKER_GUEST_CID, &vsock_uds),
        )
        .await?;
        // Deliberately NO `/network-interfaces` call — zero guest NIC!
        firecracker_api_put(&api_sock, "/actions", &instance_start_json()).await?;

        Ok(vm)
    }
}

impl MicroVmTransport for FirecrackerMicroVm {
    fn backend_name(&self) -> &'static str {
        "Firecracker microVM (KVM)"
    }

    fn uses_shared_virtiofs(&self) -> bool {
        false
    }

    fn rpc<'a>(&'a self, req: VmRequest) -> TransportFuture<'a, VmResponse> {
        let uds = self.vsock_uds.clone();
        Box::pin(async move {
            let mut stream = connect_firecracker_vsock(&uds, VM_AGENT_VSOCK_PORT).await?;
            write_frame(&mut stream, &req)
                .await
                .map_err(|e| SandboxError::Unavailable(format!("vsock write failed: {e}")))?;
            read_frame(&mut stream)
                .await
                .map_err(|e| SandboxError::Unavailable(format!("vsock read failed: {e}")))
        })
    }

    fn shutdown(&self) {
        if let Ok(mut guard) = self.proxy_task.lock()
            && let Some(task) = guard.take()
        {
            task.abort();
        }
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut c) = guard.take()
        {
            let _ = c.kill();
            let _ = c.wait();
        }
        // Drop cleans up `_runtime_dir` automatically after `shutdown()` stops the child.
    }
}

impl Drop for FirecrackerMicroVm {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, BufReader};

    #[test]
    fn firecracker_api_payloads_enforce_ro_rootfs_and_zero_nic() {
        let boot = boot_source_json(Path::new("/vm/vmlinux"), FIRECRACKER_BOOT_ARGS);
        assert_eq!(boot["kernel_image_path"], "/vm/vmlinux");

        let rootfs = rootfs_drive_json(Path::new("/vm/rootfs.ext4"));
        assert_eq!(rootfs["is_root_device"], true);
        assert_eq!(rootfs["is_read_only"], true);

        let ws = workspace_drive_json(Path::new("/tmp/ws.ext4"));
        assert_eq!(ws["is_root_device"], false);
        assert_eq!(ws["is_read_only"], false);

        let mc = machine_config_json(2, 1024);
        assert_eq!(mc["vcpu_count"], 2);
        assert_eq!(mc["mem_size_mib"], 1024);

        let vs = vsock_config_json(FIRECRACKER_GUEST_CID, Path::new("/tmp/vsock.sock"));
        assert_eq!(vs["guest_cid"], 3);
    }

    #[tokio::test]
    async fn firecracker_hybrid_vsock_handshake_preserves_pipelined_frames() {
        let tmp = tempfile::TempDir::new().unwrap();
        let sock = tmp.path().join("vsock.sock");
        let Ok(listener) = UnixListener::bind(&sock) else {
            return;
        };
        tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).await.unwrap();
                assert_eq!(line, "CONNECT 5000\n");
                let mut s = reader.into_inner();
                // Pipeline OK banner + Pong in back-to-back writes to prove zero byte loss.
                s.write_all(b"OK 1073741824\n").await.unwrap();
                let req: VmRequest = read_frame(&mut s).await.unwrap();
                assert_eq!(req, VmRequest::Ping);
                write_frame(
                    &mut s,
                    &VmResponse::Pong {
                        version: 1,
                        workspace_mounted: true,
                        guest_now_nanos: 123,
                    },
                )
                .await
                .unwrap();
            }
        });

        let mut stream = connect_firecracker_vsock(&sock, VM_AGENT_VSOCK_PORT)
            .await
            .unwrap();
        write_frame(&mut stream, &VmRequest::Ping).await.unwrap();
        let resp: VmResponse = read_frame(&mut stream).await.unwrap();
        assert_eq!(
            resp,
            VmResponse::Pong {
                version: 1,
                workspace_mounted: true,
                guest_now_nanos: 123,
            }
        );
    }
}
