//! Native macOS Apple `Virtualization.framework` (`VZVirtualMachine`) microVM backend.
//!
//! Boots the exact same ARM64 Linux kernel + read-only `rootfs.ext4` + `capy-vm-agent`
//! used by Firecracker, sharing the host APFS `clonefile` throwaway workspace live via
//! `VZVirtioFileSystem` (`virtiofs`, zero-copy) and tunneling outbound allowlisted hosts
//! over `VZVirtioSocket` port `5001` to the host `EgressProxy` (zero NIC!).

use crate::microvm::{MicroVmLaunchSpec, MicroVmTransport, TransportFuture};
use crate::vm_protocol::{
    MAX_FRAME_BYTES, VM_AGENT_VSOCK_PORT, VM_EGRESS_PROXY_VSOCK_PORT, VmRequest, VmResponse,
};
use capy_core::sandbox::SandboxError;
use std::ffi::{CStr, CString};
use std::io;
use std::os::raw::{c_char, c_int, c_void};
use std::sync::{Arc, RwLock};

/// Kernel command line for Apple Virtualization.framework Linux guest.
pub const VZ_BOOT_ARGS: &str = "console=hvc0 root=/dev/vda ro init=/sbin/init";

const FRAME_READ_CHUNK: usize = 64 * 1024;

unsafe extern "C" {
    fn capy_vz_is_supported() -> c_int;
    fn capy_vz_boot(
        kernel_path: *const c_char,
        rootfs_path: *const c_char,
        workspace_dir: *const c_char,
        cmdline: *const c_char,
        vcpus: u32,
        memory_bytes: u64,
        proxy_uds_path: *const c_char,
        proxy_vsock_port: u32,
        err_buf: *mut c_char,
        err_len: usize,
    ) -> *mut c_void;
    fn capy_vz_connect_vsock(
        handle: *mut c_void,
        port: u32,
        err_buf: *mut c_char,
        err_len: usize,
    ) -> *mut c_void;
    fn capy_vz_conn_fd(conn: *mut c_void) -> c_int;
    fn capy_vz_conn_close(conn: *mut c_void);
    fn capy_vz_stop(handle: *mut c_void);
}

/// Checks whether Apple `Virtualization.framework` is supported on this macOS host.
pub fn is_vz_supported() -> bool {
    unsafe { capy_vz_is_supported() != 0 }
}

/// Wrapper keeping the opaque Objective-C `CapyVzHandle*` Send + Sync safely.
struct SendHandle(*mut c_void);
unsafe impl Send for SendHandle {}
unsafe impl Sync for SendHandle {}

/// RAII guard retaining the Objective-C `VZVirtioSocketConnection` for the entire RPC.
struct VzConnGuard(*mut c_void);
unsafe impl Send for VzConnGuard {}

impl VzConnGuard {
    fn raw_fd(&self) -> c_int {
        unsafe { capy_vz_conn_fd(self.0) }
    }
}

impl Drop for VzConnGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { capy_vz_conn_close(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

/// Live macOS Apple `Virtualization.framework` microVM session implementing [`MicroVmTransport`].
pub struct VzMicroVm {
    handle: Arc<RwLock<Option<SendHandle>>>,
}

impl VzMicroVm {
    pub fn boot(spec: &MicroVmLaunchSpec) -> Result<Self, SandboxError> {
        if !is_vz_supported() {
            return Err(SandboxError::Unavailable(
                "Apple Virtualization.framework is not supported on this macOS host".into(),
            ));
        }
        spec.images.verify_present()?;

        let c_kernel = path_to_cstring(&spec.images.kernel_path)?;
        let c_rootfs = path_to_cstring(&spec.images.rootfs_path)?;
        let c_workspace = path_to_cstring(&spec.workspace_dir)?;
        let c_cmdline = CString::new(VZ_BOOT_ARGS).expect("static cmdline");
        let c_proxy = match &spec.proxy_uds_path {
            Some(p) => Some(path_to_cstring(p)?),
            None => None,
        };

        let mut err_buf = [0 as c_char; 512];
        let mem_bytes = spec.memory_mb.saturating_mul(1024 * 1024);

        let raw = unsafe {
            capy_vz_boot(
                c_kernel.as_ptr(),
                c_rootfs.as_ptr(),
                c_workspace.as_ptr(),
                c_cmdline.as_ptr(),
                u32::from(spec.vcpus.max(1)),
                mem_bytes,
                c_proxy.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                VM_EGRESS_PROXY_VSOCK_PORT,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if raw.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(SandboxError::Unavailable(format!(
                "failed to boot Apple Virtualization.framework microVM: {msg}"
            )));
        }

        Ok(Self {
            handle: Arc::new(std::sync::RwLock::new(Some(SendHandle(raw)))),
        })
    }
}

fn connect_vsock_blocking(
    handle: &std::sync::RwLock<Option<SendHandle>>,
    port: u32,
) -> Result<VzConnGuard, SandboxError> {
    let guard = handle.read().unwrap();
    let Some(ref h) = *guard else {
        return Err(SandboxError::Unavailable(
            "VZ microVM already stopped".into(),
        ));
    };
    let mut err_buf = [0 as c_char; 512];
    let raw_conn = unsafe { capy_vz_connect_vsock(h.0, port, err_buf.as_mut_ptr(), err_buf.len()) };
    if raw_conn.is_null() {
        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(SandboxError::Unavailable(format!(
            "VZ vsock connect(port={port}) failed: {msg}"
        )));
    }
    Ok(VzConnGuard(raw_conn))
}

impl MicroVmTransport for VzMicroVm {
    fn backend_name(&self) -> &'static str {
        "Apple Virtualization.framework microVM"
    }

    fn uses_shared_virtiofs(&self) -> bool {
        true
    }

    fn rpc<'a>(&'a self, req: VmRequest) -> TransportFuture<'a, VmResponse> {
        let handle = Arc::clone(&self.handle);
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let conn = connect_vsock_blocking(&handle, VM_AGENT_VSOCK_PORT)?;
                sync_rpc_over_conn(&conn, &req)
            })
            .await
            .map_err(|e| SandboxError::Unavailable(format!("VZ vsock task panicked: {e}")))?
        })
    }

    fn shutdown(&self) {
        if let Ok(mut guard) = self.handle.write()
            && let Some(h) = guard.take()
        {
            unsafe { capy_vz_stop(h.0) };
        }
    }
}

impl Drop for VzMicroVm {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn write_all_fd(fd: c_int, mut data: &[u8]) -> io::Result<()> {
    while !data.is_empty() {
        let n = unsafe { libc::write(fd, data.as_ptr().cast(), data.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "vsock write returned 0",
            ));
        }
        data = &data[n as usize..];
    }
    Ok(())
}

fn read_exact_fd(fd: c_int, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF on VZ vsock",
            ));
        }
        buf = &mut buf[n as usize..];
    }
    Ok(())
}

fn set_vsock_io_timeout(fd: c_int, secs: libc::time_t) {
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

fn sync_rpc_over_conn(conn: &VzConnGuard, req: &VmRequest) -> Result<VmResponse, SandboxError> {
    let fd = conn.raw_fd();
    if fd < 0 {
        return Err(SandboxError::Unavailable("invalid VZ vsock fd".into()));
    }
    let timeout_secs: libc::time_t = match req {
        VmRequest::Ping => 2,
        VmRequest::Exec { timeout_secs, .. } => (*timeout_secs as libc::time_t).saturating_add(15),
        _ => 30,
    };
    set_vsock_io_timeout(fd, timeout_secs);
    let payload = serde_json::to_vec(req)
        .map_err(|e| SandboxError::InvalidPolicy(format!("vm request json encode: {e}")))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(SandboxError::InvalidPolicy(format!(
            "VZ vsock request exceeds MAX_FRAME_BYTES ({} > {MAX_FRAME_BYTES})",
            payload.len()
        )));
    }
    write_all_fd(fd, &(payload.len() as u32).to_be_bytes())
        .and_then(|_| write_all_fd(fd, &payload))
        .map_err(|e| SandboxError::Unavailable(format!("VZ vsock write failed: {e}")))?;

    let mut len_buf = [0u8; 4];
    read_exact_fd(fd, &mut len_buf)
        .map_err(|e| SandboxError::Unavailable(format!("VZ vsock read len failed: {e}")))?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(SandboxError::Unavailable(format!(
            "invalid VZ vsock response frame length {len}"
        )));
    }
    let mut resp_bytes = Vec::with_capacity(len.min(FRAME_READ_CHUNK));
    let mut remaining = len;
    let mut chunk = [0u8; FRAME_READ_CHUNK];
    while remaining > 0 {
        let want = remaining.min(chunk.len());
        read_exact_fd(fd, &mut chunk[..want])
            .map_err(|e| SandboxError::Unavailable(format!("VZ vsock read body failed: {e}")))?;
        resp_bytes.extend_from_slice(&chunk[..want]);
        remaining -= want;
    }
    serde_json::from_slice(&resp_bytes)
        .map_err(|e| SandboxError::Unavailable(format!("VZ vsock decode failed: {e}")))
}

fn path_to_cstring(p: &std::path::Path) -> Result<CString, SandboxError> {
    use std::os::unix::ffi::OsStrExt;
    CString::new(p.as_os_str().as_bytes())
        .map_err(|e| SandboxError::InvalidPolicy(format!("invalid path `{}`: {e}", p.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_virtualization_framework_links_and_probes_cleanly() {
        // Calling into Virtualization.framework's `VZVirtualMachine.supported` verifies the
        // Objective-C ARC shim compiles, links, and executes on Apple Silicon macOS!
        let _supported = is_vz_supported();
    }
}
