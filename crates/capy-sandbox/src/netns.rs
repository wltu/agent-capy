//! Pure-Rust Linux user/network/mount namespace isolation and UDS↔TCP proxy trampoline.
//!
//! Because `unshare(CLONE_NEWUSER | CLONE_NEWNET)` requires a single-threaded process,
//! `capy` re-executes itself with [`TRAMPOLINE_ARG`] (`__sandbox-trampoline`) before the
//! Tokio runtime starts. Inside the isolated child namespace:
//! - Only loopback (`lo`) is brought up — zero external network interfaces exist, making raw
//!   TCP/UDP/DNS bypasses impossible at the kernel level.
//! - When an allowlist [`crate::proxy::EgressProxy`] is listening on a host Unix domain socket,
//!   the trampoline binds an ephemeral `127.0.0.1:<port>` inside the isolated `lo`, forwards
//!   connections to the host UDS, injects `HTTP_PROXY`/`HTTPS_PROXY`, and runs the target
//!   command under Landlock + `setrlimit`.

use capy_core::sandbox::{ResourceLimits, SandboxError, SandboxPolicy};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Internal argv[1] sentinel triggering single-threaded sandbox setup before Tokio boots.
pub const TRAMPOLINE_ARG: &str = "__sandbox-trampoline";

/// Internal argv[2] probe flag used to verify the current executable dispatches `TRAMPOLINE_ARG`.
pub const TRAMPOLINE_PROBE_ARG: &str = "--probe";

/// Stdout sentinel printed by `TRAMPOLINE_ARG --probe`.
pub const TRAMPOLINE_PROBE_SENTINEL: &str = "capy-trampoline-ok";

/// Environment variable carrying serialized [`TrampolineSpec`] into the helper process.
/// Removed immediately before executing the user/model command.
pub const TRAMPOLINE_ENV: &str = "CAPY_SANDBOX_TRAMPOLINE_SPEC";

/// Serializable resource limit caps forwarded to the trampoline process.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrampolineLimits {
    pub max_file_size_mb: Option<u64>,
}

impl From<&ResourceLimits> for TrampolineLimits {
    fn from(r: &ResourceLimits) -> Self {
        Self {
            max_file_size_mb: r.max_file_size_mb,
        }
    }
}

/// Serializable subset of [`SandboxPolicy`] needed to enforce Landlock inside the trampoline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrampolineLandlockSpec {
    pub project_root: PathBuf,
    pub writable_paths: Vec<PathBuf>,
    pub trusted_cache_paths: Vec<PathBuf>,
    pub read_only_subpaths: Vec<PathBuf>,
    pub denied_read_paths: Vec<PathBuf>,
    pub extra_readable_paths: Vec<PathBuf>,
    pub allow_network: bool,
    pub temp_dir: Option<PathBuf>,
}

impl From<&SandboxPolicy> for TrampolineLandlockSpec {
    fn from(p: &SandboxPolicy) -> Self {
        Self {
            project_root: p.project_root.clone(),
            writable_paths: p.writable_paths.clone(),
            trusted_cache_paths: p.trusted_cache_paths.clone(),
            read_only_subpaths: p.read_only_subpaths.clone(),
            denied_read_paths: p.denied_read_paths.clone(),
            extra_readable_paths: p.extra_readable_paths.clone(),
            allow_network: p.allow_network,
            temp_dir: p.temp_dir.clone(),
        }
    }
}

/// Complete instruction packet sent to `capy __sandbox-trampoline`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrampolineSpec {
    pub program: String,
    pub args: Vec<String>,
    pub isolate_network: bool,
    pub proxy_uds_path: Option<PathBuf>,
    pub limits: TrampolineLimits,
    pub landlock: Option<TrampolineLandlockSpec>,
}

/// Builds a `tokio::process::Command` that re-executes `trampoline_bin` with
/// [`TRAMPOLINE_ARG`] and the serialized [`TrampolineSpec`].
pub fn build_trampoline_command(
    trampoline_bin: &std::path::Path,
    spec: &TrampolineSpec,
) -> Result<tokio::process::Command, SandboxError> {
    let encoded = serde_json::to_string(spec).map_err(|e| {
        SandboxError::InvalidPolicy(format!("failed to encode trampoline spec: {e}"))
    })?;
    let mut cmd = tokio::process::Command::new(trampoline_bin);
    cmd.arg(TRAMPOLINE_ARG);
    cmd.env(TRAMPOLINE_ENV, encoded);
    Ok(cmd)
}

/// Entrypoint called synchronously from `fn main()` (before Tokio starts) when
/// `argv[1] == TRAMPOLINE_ARG`. Never returns on Linux when exec succeeds.
#[cfg(not(target_os = "linux"))]
pub fn run_trampoline_from_env() -> i32 {
    eprintln!("capy: {TRAMPOLINE_ARG} is only supported on Linux");
    126
}

#[cfg(target_os = "linux")]
pub use linux_impl::{
    NetNsSandbox, probe_trampoline_binary, probe_user_netns, run_trampoline_from_env,
};

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use crate::landlock::{DetectedLandlockAbi, LandlockSandbox};
    use capy_core::sandbox::{Sandbox, proxy_env_vars};
    use std::io;
    use std::net::TcpListener;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::{CommandExt, ExitStatusExt};
    use std::path::Path;
    use std::process::Command;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    const MAX_BRIDGE_CONNS: usize = 32;
    const BRIDGE_IO_TIMEOUT: Duration = Duration::from_secs(60);

    /// Verifies that `bin` implements `TRAMPOLINE_ARG` (so `cargo test` binaries and
    /// downstream library consumers never mistakenly invoke themselves as a trampoline).
    pub fn probe_trampoline_binary(bin: &Path) -> bool {
        Command::new(bin)
            .args([TRAMPOLINE_ARG, TRAMPOLINE_PROBE_ARG])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()
            .is_some_and(|out| {
                out.status.success()
                    && String::from_utf8_lossy(&out.stdout).trim() == TRAMPOLINE_PROBE_SENTINEL
            })
    }

    /// Probes whether unprivileged `CLONE_NEWUSER | CLONE_NEWNET` is **fully** usable by this
    /// kernel (including `/proc/self/uid_map`, `/proc/self/gid_map`, and `SIOCSIFFLAGS(lo)`).
    ///
    /// Testing only `unshare()` is insufficient on Ubuntu 24.04+ with
    /// `kernel.apparmor_restrict_unprivileged_userns=1`, where `unshare(CLONE_NEWUSER)` can
    /// succeed and then strip capabilities inside the new user namespace, causing `uid_map` or
    /// `SIOCSIFFLAGS(lo)` to fail with `EPERM`/`EACCES` at runtime.
    pub fn probe_user_netns() -> Result<(), SandboxError> {
        // Pre-format all buffers BEFORE fork() so the child performs zero heap allocations.
        let uid = unsafe { libc::geteuid() };
        let gid = unsafe { libc::getegid() };
        let uid_map = format!("{uid} {uid} 1\n");
        let gid_map = format!("{gid} {gid} 1\n");
        let deny = b"deny\n";

        let pid = unsafe { libc::fork() };
        if pid < 0 {
            return Err(SandboxError::Unavailable(format!(
                "fork failed while probing user/net namespaces: {}",
                io::Error::last_os_error()
            )));
        }
        if pid == 0 {
            let ok = unsafe { libc::unshare(libc::CLONE_NEWUSER | libc::CLONE_NEWNET) } == 0 && {
                // Denying setgroups may fail on older kernels; ignore its return value
                // just like `write_user_ns_id_maps`, then require uid_map & gid_map writes.
                let _ = raw_write_proc(c"/proc/self/setgroups", deny);
                raw_write_proc(c"/proc/self/uid_map", uid_map.as_bytes())
                    && raw_write_proc(c"/proc/self/gid_map", gid_map.as_bytes())
                    && raw_bring_up_loopback()
            };
            unsafe { libc::_exit(if ok { 0 } else { 1 }) };
        }
        let mut status: libc::c_int = 0;
        loop {
            let waited = unsafe { libc::waitpid(pid, &mut status, 0) };
            if waited < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(SandboxError::Unavailable(format!(
                    "waitpid failed while probing user/net namespaces: {err}"
                )));
            }
            break;
        }
        if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0 {
            Ok(())
        } else {
            Err(SandboxError::Unavailable(
                "unprivileged CLONE_NEWUSER|CLONE_NEWNET (uid_map/lo setup) denied by kernel/AppArmor"
                    .into(),
            ))
        }
    }

    fn raw_write_proc(path: &std::ffi::CStr, data: &[u8]) -> bool {
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_WRONLY) };
        if fd < 0 {
            return false;
        }
        let written = unsafe { libc::write(fd, data.as_ptr().cast(), data.len()) };
        unsafe { libc::close(fd) };
        written == data.len() as isize
    }

    fn raw_bring_up_loopback() -> bool {
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0) };
        if fd < 0 {
            return false;
        }
        let mut ifr: libc::ifreq = unsafe { std::mem::zeroed() };
        ifr.ifr_name[0] = b'l' as libc::c_char;
        ifr.ifr_name[1] = b'o' as libc::c_char;

        let ok = unsafe {
            if libc::ioctl(fd, libc::SIOCGIFFLAGS as _, &mut ifr) != 0 {
                false
            } else {
                ifr.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
                libc::ioctl(fd, libc::SIOCSIFFLAGS as _, &ifr) == 0
            }
        };
        unsafe { libc::close(fd) };
        ok
    }

    /// Linux sandbox composing unprivileged network namespaces (`lo`-only), UDS proxy bridging,
    /// `setrlimit`, and Landlock filesystem confinement via `capy __sandbox-trampoline`.
    #[derive(Debug, Clone)]
    pub struct NetNsSandbox {
        abi: DetectedLandlockAbi,
        trampoline_bin: PathBuf,
        isolate_network: bool,
    }

    impl NetNsSandbox {
        pub fn new(abi: DetectedLandlockAbi, trampoline_bin: PathBuf) -> Self {
            Self {
                abi,
                trampoline_bin,
                isolate_network: true,
            }
        }

        pub fn new_with_network(
            abi: DetectedLandlockAbi,
            trampoline_bin: PathBuf,
            isolate_network: bool,
        ) -> Self {
            Self {
                abi,
                trampoline_bin,
                isolate_network,
            }
        }

        pub fn abi(&self) -> DetectedLandlockAbi {
            self.abi
        }
    }

    impl Sandbox for NetNsSandbox {
        fn name(&self) -> &'static str {
            if self.isolate_network {
                "Linux Landlock + NetNS"
            } else {
                self.abi.label()
            }
        }

        fn wrap_command(
            &self,
            program: &str,
            args: &[String],
            policy: &SandboxPolicy,
        ) -> Result<tokio::process::Command, SandboxError> {
            // Always invoke via trampoline so outer wrappers (like `systemd-run --user --scope`)
            // never drop Landlock `pre_exec` closures when `allow_network` is true or NetNS is off.
            let isolate_net = self.isolate_network && !policy.allow_network;
            let spec = TrampolineSpec {
                program: program.to_string(),
                args: args.to_vec(),
                isolate_network: isolate_net,
                proxy_uds_path: if isolate_net && policy.uses_egress_proxy() {
                    policy.proxy_uds_path.clone()
                } else {
                    None
                },
                limits: TrampolineLimits::from(&policy.resource_limits),
                landlock: Some(TrampolineLandlockSpec::from(policy)),
            };
            build_trampoline_command(&self.trampoline_bin, &spec)
        }
    }

    /// Executes the single-threaded Linux namespace + Landlock + proxy-bridge trampoline.
    pub fn run_trampoline_from_env() -> i32 {
        if std::env::args_os()
            .nth(2)
            .is_some_and(|arg| arg == TRAMPOLINE_PROBE_ARG)
        {
            println!("{TRAMPOLINE_PROBE_SENTINEL}");
            return 0;
        }
        let raw = match std::env::var(TRAMPOLINE_ENV) {
            Ok(v) => v,
            Err(_) => {
                eprintln!("capy: missing {TRAMPOLINE_ENV}");
                return 126;
            }
        };
        // Immediately strip the internal spec env var so the child never sees it.
        // SAFETY: We are still single-threaded before Tokio or helper threads start.
        unsafe { std::env::remove_var(TRAMPOLINE_ENV) };

        let spec: TrampolineSpec = match serde_json::from_str(&raw) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("capy: invalid trampoline spec: {e}");
                return 126;
            }
        };

        match execute_trampoline(spec) {
            Ok(code) => code,
            Err(msg) => {
                eprintln!("capy sandbox trampoline error: {msg}");
                126
            }
        }
    }

    fn execute_trampoline(spec: TrampolineSpec) -> Result<i32, String> {
        let orig_uid = unsafe { libc::geteuid() };
        let orig_gid = unsafe { libc::getegid() };

        if spec.isolate_network {
            if unsafe { libc::unshare(libc::CLONE_NEWUSER | libc::CLONE_NEWNET) } != 0 {
                return Err(format!(
                    "unshare(CLONE_NEWUSER | CLONE_NEWNET) failed: {}",
                    io::Error::last_os_error()
                ));
            }
            write_user_ns_id_maps(orig_uid, orig_gid)?;
            bring_up_loopback()?;
        }

        // If an egress proxy UDS is provided, bind an ephemeral TCP listener on our isolated `lo`
        // and forward accepted connections to the host UDS while the target child runs.
        if let Some(uds_path) = spec.proxy_uds_path.clone() {
            // Prevent the Landlock-confined child from attaching to this unconfined trampoline
            // parent via `ptrace(PTRACE_ATTACH, getppid())` on systems with yama.ptrace_scope=0.
            unsafe {
                libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0);
            }

            let listener = TcpListener::bind("127.0.0.1:0")
                .map_err(|e| format!("failed to bind in-netns loopback proxy bridge: {e}"))?;
            let local_port = listener
                .local_addr()
                .map_err(|e| format!("failed to inspect loopback bridge addr: {e}"))?
                .port();
            let proxy_url = format!("http://127.0.0.1:{local_port}");

            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let _ = listener.set_nonblocking(true);
            let bridge_thread = std::thread::Builder::new()
                .name("capy-netns-bridge".into())
                .spawn(move || {
                    run_tcp_to_uds_bridge(listener, &uds_path, &stop_bg);
                })
                .map_err(|e| format!("failed to spawn netns proxy bridge thread: {e}"))?;

            let mut cmd = build_target_command(&spec, Some(&proxy_url))?;
            let status = cmd
                .status()
                .map_err(|e| format!("failed to spawn `{}`: {e}", spec.program))?;
            stop.store(true, Ordering::Relaxed);
            let _ = bridge_thread.join();
            return Ok(exit_status_to_code(status));
        }

        // No proxy forwarder needed: apply rlimits + Landlock directly and exec in-place.
        let mut cmd = build_target_command(&spec, None)?;
        let err = cmd.exec();
        Err(format!("exec `{}` failed: {err}", spec.program))
    }

    fn build_target_command(
        spec: &TrampolineSpec,
        proxy_url: Option<&str>,
    ) -> Result<Command, String> {
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args);
        if let Some(url) = proxy_url {
            for (k, v) in proxy_env_vars(url) {
                cmd.env(k, v);
            }
        }

        let ruleset_fd = if let Some(ll) = &spec.landlock {
            let abi = crate::landlock::probe_landlock_abi().map_err(|e| e.to_string())?;
            let mut policy = SandboxPolicy {
                project_root: ll.project_root.clone(),
                writable_paths: ll.writable_paths.clone(),
                trusted_cache_paths: ll.trusted_cache_paths.clone(),
                read_only_subpaths: ll.read_only_subpaths.clone(),
                denied_read_paths: ll.denied_read_paths.clone(),
                extra_readable_paths: ll.extra_readable_paths.clone(),
                // Inside isolated netns, TCP loopback connects to our local proxy bridge, so
                // Landlock network rules don't need to block `lo` when netns isolates all other IPs.
                allow_network: true,
                allowed_hosts: Vec::new(),
                allowed_ports: Vec::new(),
                proxy_localhost_port: None,
                proxy_uds_path: None,
                resource_limits: ResourceLimits::default(),
                isolation_mode: Default::default(),
                temp_dir: ll.temp_dir.clone(),
            };
            if !spec.isolate_network {
                policy.allow_network = ll.allow_network;
            }
            let sbx = LandlockSandbox::new(abi);
            Some(
                sbx.build_ruleset_fd(&spec.program, &policy)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };

        let limits = spec.limits.clone();
        // SAFETY: closure performs only async-signal-safe syscalls (getrlimit, setrlimit, prctl, landlock).
        unsafe {
            cmd.pre_exec(move || {
                apply_rlimits(&limits)?;
                // When running as UID 0 (e.g. inside Docker/CI), drop root capabilities across
                // `execve` via `SECBIT_NOROOT | SECBIT_NOROOT_LOCKED` (0x3) so the Landlock-confined
                // child never retains `CAP_SYS_PTRACE` to attach to the unconfined trampoline parent.
                if libc::geteuid() == 0 {
                    const SECBIT_NOROOT_LOCKED_MASK: libc::c_ulong = 0x3;
                    let _ =
                        libc::prctl(libc::PR_SET_SECUREBITS, SECBIT_NOROOT_LOCKED_MASK, 0, 0, 0);
                }
                if let Some(ref fd) = ruleset_fd {
                    let raw_fd = fd.as_raw_fd();
                    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::syscall(libc::SYS_landlock_restrict_self, raw_fd, 0u32) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
        Ok(cmd)
    }

    fn apply_rlimits(limits: &TrampolineLimits) -> io::Result<()> {
        if let Some(mb) = limits.max_file_size_mb {
            let bytes = mb.saturating_mul(1024 * 1024) as libc::rlim_t;
            let mut cur = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            if unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut cur) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let new_max = bytes.min(cur.rlim_max);
            let new_cur = new_max.min(cur.rlim_cur);
            let lim = libc::rlimit {
                rlim_cur: new_cur,
                rlim_max: new_max,
            };
            if unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &lim) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    fn write_user_ns_id_maps(uid: libc::uid_t, gid: libc::gid_t) -> Result<(), String> {
        // Must deny setgroups before writing gid_map in unprivileged user namespaces.
        let _ = std::fs::write("/proc/self/setgroups", "deny\n");
        std::fs::write("/proc/self/uid_map", format!("{uid} {uid} 1\n"))
            .map_err(|e| format!("failed to write /proc/self/uid_map: {e}"))?;
        std::fs::write("/proc/self/gid_map", format!("{gid} {gid} 1\n"))
            .map_err(|e| format!("failed to write /proc/self/gid_map: {e}"))?;
        Ok(())
    }

    fn bring_up_loopback() -> Result<(), String> {
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0) };
        if fd < 0 {
            return Err(format!(
                "socket(AF_INET) for lo bringup failed: {}",
                io::Error::last_os_error()
            ));
        }
        let mut ifr: libc::ifreq = unsafe { std::mem::zeroed() };
        ifr.ifr_name[0] = b'l' as libc::c_char;
        ifr.ifr_name[1] = b'o' as libc::c_char;

        let get_rc = unsafe { libc::ioctl(fd, libc::SIOCGIFFLAGS as _, &mut ifr) };
        if get_rc != 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(format!("SIOCGIFFLAGS(lo) failed: {err}"));
        }
        unsafe {
            ifr.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
        }
        let set_rc = unsafe { libc::ioctl(fd, libc::SIOCSIFFLAGS as _, &ifr) };
        let err = io::Error::last_os_error();
        unsafe { libc::close(fd) };
        if set_rc != 0 {
            return Err(format!("SIOCSIFFLAGS(lo) failed: {err}"));
        }
        Ok(())
    }

    struct ActiveGuard(Arc<AtomicUsize>);
    impl Drop for ActiveGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn run_tcp_to_uds_bridge(listener: TcpListener, uds_path: &Path, stop: &AtomicBool) {
        let active = Arc::new(AtomicUsize::new(0));
        while !stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((tcp, _)) => {
                    if active.load(Ordering::Relaxed) >= MAX_BRIDGE_CONNS {
                        drop(tcp);
                        continue;
                    }
                    active.fetch_add(1, Ordering::Relaxed);
                    let active_bg = Arc::clone(&active);
                    let uds_target = uds_path.to_path_buf();
                    let spawn_res = std::thread::Builder::new()
                        .name("capy-netns-conn".into())
                        .spawn(move || {
                            let _guard = ActiveGuard(active_bg);
                            let _ = tcp.set_nonblocking(false);
                            let _ = tcp.set_read_timeout(Some(BRIDGE_IO_TIMEOUT));
                            let _ = tcp.set_write_timeout(Some(BRIDGE_IO_TIMEOUT));
                            let Ok(uds) = UnixStream::connect(&uds_target) else {
                                return;
                            };
                            let _ = uds.set_read_timeout(Some(BRIDGE_IO_TIMEOUT));
                            let _ = uds.set_write_timeout(Some(BRIDGE_IO_TIMEOUT));
                            let Ok(mut tcp_r) = tcp.try_clone() else {
                                return;
                            };
                            let mut tcp_w = tcp;
                            let Ok(mut uds_r) = uds.try_clone() else {
                                return;
                            };
                            let mut uds_w = uds;

                            let t1 = std::thread::Builder::new()
                                .name("capy-netns-tx".into())
                                .spawn(move || {
                                    let _ = io::copy(&mut tcp_r, &mut uds_w);
                                    let _ = uds_w.shutdown(std::net::Shutdown::Write);
                                });
                            if let Ok(handle) = t1 {
                                let _ = io::copy(&mut uds_r, &mut tcp_w);
                                let _ = tcp_w.shutdown(std::net::Shutdown::Write);
                                let _ = handle.join();
                            }
                        });
                    if spawn_res.is_err() {
                        active.fetch_sub(1, Ordering::Relaxed);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    }

    fn exit_status_to_code(status: std::process::ExitStatus) -> i32 {
        if let Some(code) = status.code() {
            code
        } else if let Some(sig) = status.signal() {
            128 + sig
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trampoline_spec_roundtrips_json() {
        let spec = TrampolineSpec {
            program: "/bin/echo".into(),
            args: vec!["hello".into()],
            isolate_network: true,
            proxy_uds_path: Some(PathBuf::from("/tmp/proxy.sock")),
            limits: TrampolineLimits {
                max_file_size_mb: Some(128),
            },
            landlock: None,
        };
        let encoded = serde_json::to_string(&spec).unwrap();
        let decoded: TrampolineSpec = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, spec);
    }
}
