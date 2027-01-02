//! Resource isolation via Linux `cgroups v2` (direct delegation or `systemd-run --user --scope`)
//! and POSIX `setrlimit` (`RLIMIT_FSIZE`, `RLIMIT_CPU`) backstop.
//!
//! Never degrades silently: [`detect_resource_enforcement`] reports whether true kernel
//! cgroup v2 isolation is active so `--yolo` refuses to run on best-effort `rlimit` alone.

use capy_core::sandbox::ResourceLimits;
#[cfg(target_os = "linux")]
use capy_core::sandbox::SandboxError;
use std::path::PathBuf;

/// Detected kernel resource-limit enforcement capability on the current host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceEnforcement {
    /// Direct writes to a delegated cgroup v2 directory (supports atomic `cgroup.kill = 1`).
    CgroupsV2Direct { root: PathBuf },
    /// User-slice cgroup v2 enforcement via `systemd-run --user --scope`.
    SystemdUserScope,
    /// Best-effort POSIX `setrlimit` only (macOS or Linux without cgroup delegation).
    RlimitOnly { reason: String },
}

impl ResourceEnforcement {
    /// True only when real kernel cgroups v2 enforcement is active (required for Linux `--yolo`).
    pub fn enforces_kernel_cgroups(&self) -> bool {
        matches!(self, Self::CgroupsV2Direct { .. } | Self::SystemdUserScope)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::CgroupsV2Direct { .. } => "cgroups v2 (delegated)",
            Self::SystemdUserScope => "cgroups v2 (systemd user scope)",
            Self::RlimitOnly { .. } => "setrlimit only",
        }
    }
}

/// Formats a `cpu.max` value for cgroup v2 (`"<quota_us> 100000"`).
/// For example, `200` (200% = 2 cores) produces `"200000 100000"`.
pub fn format_cpu_max(cpu_quota_pct: u32) -> String {
    let period_us: u64 = 100_000;
    let quota_us = u64::from(cpu_quota_pct.max(1)).saturating_mul(1_000);
    format!("{quota_us} {period_us}")
}

/// Formats `memory.max` in bytes from megabytes.
pub fn memory_mb_to_bytes(memory_mb: u64) -> u64 {
    memory_mb.saturating_mul(1024 * 1024)
}

/// Builds `systemd-run --user --scope` prefix arguments for `limits` and optional `--unit`.
pub fn systemd_scope_args(limits: &ResourceLimits) -> Vec<String> {
    systemd_scope_args_with_unit(limits, None)
}

pub fn systemd_scope_args_with_unit(
    limits: &ResourceLimits,
    unit_name: Option<&str>,
) -> Vec<String> {
    let mut args = vec!["--user".into(), "--scope".into(), "--quiet".into()];
    if let Some(unit) = unit_name {
        args.push(format!("--unit={unit}"));
    }
    args.push("-p".into());
    args.push("MemorySwapMax=0".into());
    if let Some(mb) = limits.memory_mb {
        args.push("-p".into());
        args.push(format!("MemoryMax={mb}M"));
    }
    if let Some(pids) = limits.max_pids {
        args.push("-p".into());
        args.push(format!("TasksMax={pids}"));
    }
    if let Some(pct) = limits.cpu_quota_pct {
        args.push("-p".into());
        args.push(format!("CPUQuota={pct}%"));
    }
    args.push("--".into());
    args
}

/// Applies async-signal-safe `RLIMIT_FSIZE` inside `pre_exec`, clamping to the process's
/// current hard limit so stricter caller/container `ulimit -f` caps never fail with `EPERM`.
#[cfg(unix)]
pub fn attach_posix_rlimits(cmd: &mut tokio::process::Command, limits: &ResourceLimits) {
    let max_file_bytes = limits
        .max_file_size_mb
        .map(|mb| mb.saturating_mul(1024 * 1024));
    if max_file_bytes.is_none() {
        return;
    }
    // SAFETY: closure executes only async-signal-safe `getrlimit`/`setrlimit` after fork.
    unsafe {
        cmd.pre_exec(move || {
            if let Some(bytes) = max_file_bytes {
                let mut cur = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                if libc::getrlimit(libc::RLIMIT_FSIZE, &mut cur) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                let req = bytes as libc::rlim_t;
                let new_max = req.min(cur.rlim_max);
                let new_cur = new_max.min(cur.rlim_cur);
                let lim = libc::rlimit {
                    rlim_cur: new_cur,
                    rlim_max: new_max,
                };
                if libc::setrlimit(libc::RLIMIT_FSIZE, &lim) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
}

/// Probes the host OS for real kernel resource-limit enforcement.
pub fn detect_resource_enforcement() -> ResourceEnforcement {
    #[cfg(target_os = "linux")]
    {
        linux_impl::detect_linux_cgroups()
    }
    #[cfg(not(target_os = "linux"))]
    {
        ResourceEnforcement::RlimitOnly {
            reason: format!(
                "{} does not provide Linux cgroups v2 (using best-effort RLIMIT_FSIZE; use --isolation microvm for hard memory/PID caps)",
                std::env::consts::OS
            ),
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{CgroupScope, CgroupWrappedSandbox};

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use capy_core::sandbox::{
        Sandbox, SandboxExecFuture, SandboxExecOutput, SandboxExecRequest, SandboxPolicy,
    };
    use std::collections::VecDeque;
    use std::fs::{self, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::path::Path;
    use std::process::Command;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::io::{AsyncRead, AsyncReadExt};
    use uuid::Uuid;

    const MAX_CAPTURE_HEAD: usize = 32 * 1024;
    const MAX_CAPTURE_TAIL: usize = 32 * 1024;
    const STRIPPED_VARS: &[&str] = &[
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "SSH_AUTH_SOCK",
    ];

    pub fn detect_linux_cgroups() -> ResourceEnforcement {
        if let Some(root) = find_writable_cgroup_v2_root() {
            return ResourceEnforcement::CgroupsV2Direct { root };
        }
        if probe_systemd_user_scope() {
            return ResourceEnforcement::SystemdUserScope;
        }
        ResourceEnforcement::RlimitOnly {
            reason: "no writable delegated cgroup v2 subtree and `systemd-run --user --scope` unavailable".into(),
        }
    }

    fn find_writable_cgroup_v2_root() -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(explicit) = std::env::var("CAPY_CGROUP_ROOT")
            && !explicit.trim().is_empty()
        {
            candidates.push(PathBuf::from(explicit));
        }
        if let Ok(proc_cg) = fs::read_to_string("/proc/self/cgroup") {
            for line in proc_cg.lines() {
                if let Some(rel) = line.strip_prefix("0::") {
                    let trimmed = rel.trim().trim_start_matches('/');
                    let path = PathBuf::from("/sys/fs/cgroup").join(trimmed);
                    candidates.push(path);
                }
            }
        }

        for dir in candidates {
            if !dir.join("cgroup.controllers").is_file() {
                continue;
            }
            let probe = dir.join(format!("capy-probe-{}", Uuid::now_v7()));
            if fs::create_dir(&probe).is_ok() {
                let writable = OpenOptions::new()
                    .write(true)
                    .open(probe.join("memory.max"))
                    .is_ok()
                    && OpenOptions::new()
                        .write(true)
                        .open(probe.join("pids.max"))
                        .is_ok()
                    && OpenOptions::new()
                        .write(true)
                        .open(probe.join("cgroup.procs"))
                        .is_ok();
                let _ = fs::remove_dir(&probe);
                if writable {
                    return Some(dir);
                }
            }
        }
        None
    }

    fn probe_systemd_user_scope() -> bool {
        // Verify systemd actually delegates memory + pids controllers to user@.service by
        // checking that MemoryMax and TasksMax are non-"max" inside the transient scope.
        let check_script = r#"
cg=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup | head -n1)
[ -n "$cg" ] || exit 1
mem=$(cat "/sys/fs/cgroup${cg}/memory.max" 2>/dev/null || echo max)
pids=$(cat "/sys/fs/cgroup${cg}/pids.max" 2>/dev/null || echo max)
[ "$mem" != "max" ] && [ "$pids" != "max" ]
"#;
        Command::new("systemd-run")
            .args([
                "--user",
                "--scope",
                "--quiet",
                "-p",
                "MemoryMax=64M",
                "-p",
                "TasksMax=32",
                "--",
                "/bin/sh",
                "-c",
                check_script,
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    /// Delegated Linux cgroup v2 leaf scope. Atomically kills all descendant processes on
    /// [`CgroupScope::kill_and_cleanup`] or [`Drop`].
    #[derive(Debug)]
    pub struct CgroupScope {
        dir: PathBuf,
    }

    impl CgroupScope {
        pub fn create(parent_root: &Path, limits: &ResourceLimits) -> Result<Self, SandboxError> {
            let dir = parent_root.join(format!("capy-{}", Uuid::now_v7()));
            fs::create_dir(&dir).map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to create cgroup v2 scope `{}`: {e}",
                    dir.display()
                ))
            })?;

            let scope = Self { dir };
            scope.apply_limits(limits)?;
            Ok(scope)
        }

        fn apply_limits(&self, limits: &ResourceLimits) -> Result<(), SandboxError> {
            if let Some(mb) = limits.memory_mb {
                let bytes = memory_mb_to_bytes(mb);
                fs::write(self.dir.join("memory.max"), format!("{bytes}\n")).map_err(|e| {
                    SandboxError::Unavailable(format!("failed to write memory.max: {e}"))
                })?;
                // Disable swap inside the child cgroup so memory hogs OOM-kill cleanly.
                let _ = fs::write(self.dir.join("memory.swap.max"), "0\n");
            }
            if let Some(pids) = limits.max_pids {
                fs::write(self.dir.join("pids.max"), format!("{pids}\n")).map_err(|e| {
                    SandboxError::Unavailable(format!("failed to write pids.max: {e}"))
                })?;
            }
            if let Some(pct) = limits.cpu_quota_pct {
                let val = format_cpu_max(pct);
                let _ = fs::write(self.dir.join("cpu.max"), format!("{val}\n"));
            }
            Ok(())
        }

        /// Opens `cgroup.procs` (`O_WRONLY | O_CLOEXEC`) so the child can atomically attach
        /// itself (`write(fd, "0\n", 2)`) inside `pre_exec` before `exec` or any `fork`.
        pub fn open_procs_for_pre_exec(&self) -> Result<std::fs::File, SandboxError> {
            OpenOptions::new()
                .write(true)
                .open(self.dir.join("cgroup.procs"))
                .map_err(|e| {
                    SandboxError::Unavailable(format!(
                        "failed to open `{}/cgroup.procs`: {e}",
                        self.dir.display()
                    ))
                })
        }

        pub fn signal_kill(&self) {
            let kill_file = self.dir.join("cgroup.kill");
            if kill_file.exists() {
                let _ = fs::write(&kill_file, "1\n");
            } else if let Ok(procs) = fs::read_to_string(self.dir.join("cgroup.procs")) {
                for line in procs.lines() {
                    if let Ok(pid) = line.trim().parse::<libc::pid_t>()
                        && pid > 1
                    {
                        unsafe {
                            libc::kill(pid, libc::SIGKILL);
                        }
                    }
                }
            }
        }

        pub fn kill_and_cleanup(&self) {
            self.signal_kill();
            // Briefly wait for the kernel to mark the cgroup unpopulated before rmdir so
            // asynchronous `cgroup.kill` teardown does not leak EBUSY directories.
            for _ in 0..20 {
                if fs::remove_dir(&self.dir).is_ok() {
                    return;
                }
                let populated = fs::read_to_string(self.dir.join("cgroup.events"))
                    .ok()
                    .is_some_and(|s| s.lines().any(|l| l.trim() == "populated 1"));
                if !populated {
                    let _ = fs::remove_dir(&self.dir);
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            let _ = fs::remove_dir(&self.dir);
        }
    }

    struct SystemdScopeGuard(Option<String>);

    impl SystemdScopeGuard {
        fn disarm(&mut self) -> Option<String> {
            self.0.take()
        }
    }

    impl Drop for SystemdScopeGuard {
        fn drop(&mut self) {
            if let Some(unit) = self.0.take() {
                // Best-effort non-blocking teardown so cancelled futures or orphaned grandchildren
                // never linger in a systemd user scope.
                let _ = std::process::Command::new("systemctl")
                    .args(["--user", "stop", &format!("{unit}.scope")])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn();
            }
        }
    }

    impl Drop for CgroupScope {
        fn drop(&mut self) {
            self.kill_and_cleanup();
        }
    }

    /// Decorates any local Linux [`Sandbox`] with `cgroups v2` resource limits and atomic
    /// descendant teardown on exit or timeout.
    pub struct CgroupWrappedSandbox {
        inner: Arc<dyn Sandbox>,
        enforcement: ResourceEnforcement,
    }

    impl CgroupWrappedSandbox {
        pub fn new(inner: Arc<dyn Sandbox>, enforcement: ResourceEnforcement) -> Self {
            Self { inner, enforcement }
        }
    }

    impl Sandbox for CgroupWrappedSandbox {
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
            if self.enforcement.enforces_kernel_cgroups() {
                return Err(SandboxError::Unavailable(
                    "CgroupWrappedSandbox executes directly under kernel cgroups (use execute_direct)"
                        .into(),
                ));
            }
            let mut cmd = self.inner.wrap_command(program, args, policy)?;
            attach_posix_rlimits(&mut cmd, &policy.resource_limits);
            Ok(cmd)
        }

        fn execute_direct<'a>(&'a self, req: SandboxExecRequest) -> Option<SandboxExecFuture<'a>> {
            let enforcement = self.enforcement.clone();
            if !enforcement.enforces_kernel_cgroups() {
                return None;
            }
            let inner = Arc::clone(&self.inner);
            Some(Box::pin(async move {
                run_with_cgroup(inner.as_ref(), &enforcement, req).await
            }))
        }
    }

    #[derive(Default)]
    struct CappedBuffer {
        head: Vec<u8>,
        tail: VecDeque<u8>,
        omitted: usize,
    }

    impl CappedBuffer {
        fn push_slice(&mut self, data: &[u8]) {
            for &b in data {
                if self.head.len() < MAX_CAPTURE_HEAD {
                    self.head.push(b);
                } else {
                    if self.tail.len() == MAX_CAPTURE_TAIL {
                        self.tail.pop_front();
                        self.omitted += 1;
                    }
                    self.tail.push_back(b);
                }
            }
        }

        fn snapshot(&self) -> Vec<u8> {
            let mut out = self.head.clone();
            if self.omitted > 0 {
                out.extend_from_slice(
                    format!("\n[... {} bytes omitted ...]\n", self.omitted).as_bytes(),
                );
            }
            out.extend(self.tail.iter().copied());
            out
        }
    }

    fn spawn_capped_reader<R: AsyncRead + Unpin + Send + 'static>(
        mut reader: R,
        dest: Arc<std::sync::Mutex<CappedBuffer>>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let mut buf = [0u8; 8192];
            while let Ok(n) = reader.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                if let Ok(mut guard) = dest.lock() {
                    guard.push_slice(&buf[..n]);
                }
            }
        })
    }

    async fn run_with_cgroup(
        inner: &dyn Sandbox,
        enforcement: &ResourceEnforcement,
        req: SandboxExecRequest,
    ) -> Result<SandboxExecOutput, SandboxError> {
        use std::os::unix::process::ExitStatusExt;

        let mut systemd_unit: Option<String> = None;
        let mut cmd = match enforcement {
            ResourceEnforcement::CgroupsV2Direct { .. } => {
                inner.wrap_command(&req.program, &req.args, &req.policy)?
            }
            ResourceEnforcement::SystemdUserScope => {
                let inner_cmd = inner.wrap_command(&req.program, &req.args, &req.policy)?;
                let std_inner = inner_cmd.as_std();
                // Refuse to unwrap commands that rely on `pre_exec` hooks (e.g. raw
                // `LandlockSandbox`); `systemd-run` only preserves Landlock when `inner_cmd`
                // delegates through `__sandbox-trampoline`.
                let is_trampoline = std_inner
                    .get_args()
                    .next()
                    .is_some_and(|a| a == crate::netns::TRAMPOLINE_ARG);
                if !is_trampoline {
                    return Err(SandboxError::Unavailable(
                        "SystemdUserScope requires trampoline-wrapped Landlock to avoid dropping pre_exec confinement".into(),
                    ));
                }
                let unit = format!("capy-{}", Uuid::now_v7().simple());
                let mut wrapped = tokio::process::Command::new("systemd-run");
                wrapped.args(systemd_scope_args_with_unit(
                    &req.policy.resource_limits,
                    Some(&unit),
                ));
                wrapped.arg(std_inner.get_program());
                for a in std_inner.get_args() {
                    wrapped.arg(a);
                }
                for (k, v) in std_inner.get_envs() {
                    match v {
                        Some(val) => {
                            wrapped.env(k, val);
                        }
                        None => {
                            wrapped.env_remove(k);
                        }
                    }
                }
                systemd_unit = Some(unit);
                wrapped
            }
            ResourceEnforcement::RlimitOnly { .. } => {
                inner.wrap_command(&req.program, &req.args, &req.policy)?
            }
        };

        attach_posix_rlimits(&mut cmd, &req.policy.resource_limits);
        for var in STRIPPED_VARS {
            cmd.env_remove(var);
        }
        for (k, v) in &req.env_overrides {
            if !STRIPPED_VARS.iter().any(|s| s.eq_ignore_ascii_case(k)) {
                cmd.env(k, v);
            }
        }
        // Apply private TMPDIR after env_overrides so extra_env cannot bypass sandbox isolation.
        if let Some(tmp) = &req.policy.temp_dir {
            cmd.env("TMPDIR", tmp).env("TMP", tmp).env("TEMP", tmp);
        }
        if let Some(cwd) = &req.cwd {
            cmd.current_dir(cwd);
        }
        cmd.kill_on_drop(true)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let scope = match enforcement {
            ResourceEnforcement::CgroupsV2Direct { root } => {
                let sc = CgroupScope::create(root, &req.policy.resource_limits)?;
                let procs_file = sc.open_procs_for_pre_exec()?;
                // SAFETY: `libc::write` on an `O_CLOEXEC` fd with `"0\n"` is async-signal-safe
                // and attaches the child to the cgroup before `exec` or any child `fork`.
                unsafe {
                    cmd.pre_exec(move || {
                        let fd = procs_file.as_raw_fd();
                        let data = b"0\n";
                        let n = libc::write(fd, data.as_ptr().cast(), data.len());
                        if n != data.len() as isize {
                            return Err(std::io::Error::last_os_error());
                        }
                        Ok(())
                    });
                }
                Some(sc)
            }
            _ => None,
        };

        let mut systemd_guard = SystemdScopeGuard(systemd_unit);
        let mut child = cmd
            .spawn()
            .map_err(|e| SandboxError::Unavailable(format!("failed to spawn command: {e}")))?;

        let out_pipe = child.stdout.take().expect("piped");
        let err_pipe = child.stderr.take().expect("piped");

        let out_buf = Arc::new(std::sync::Mutex::new(CappedBuffer::default()));
        let err_buf = Arc::new(std::sync::Mutex::new(CappedBuffer::default()));
        let out_task = spawn_capped_reader(out_pipe, Arc::clone(&out_buf));
        let err_task = spawn_capped_reader(err_pipe, Arc::clone(&err_buf));

        let cleanup_scope_async = |sc: Option<CgroupScope>| async move {
            if let Some(sc) = sc {
                let _ = tokio::task::spawn_blocking(move || {
                    sc.kill_and_cleanup();
                    std::mem::forget(sc);
                })
                .await;
            }
        };

        let drain_pipes = |out_task: tokio::task::JoinHandle<()>,
                           err_task: tokio::task::JoinHandle<()>| async move {
            let mut out_task = out_task;
            let mut err_task = err_task;
            let _ = tokio::time::timeout(Duration::from_millis(250), async {
                let _ = (&mut out_task).await;
                let _ = (&mut err_task).await;
            })
            .await;
            out_task.abort();
            err_task.abort();
        };

        match tokio::time::timeout(req.timeout, child.wait()).await {
            Ok(Ok(status)) => {
                cleanup_scope_async(scope).await;
                if let Some(unit) = systemd_guard.disarm() {
                    let _ = tokio::process::Command::new("systemctl")
                        .args(["--user", "stop", &format!("{unit}.scope")])
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status()
                        .await;
                }
                drain_pipes(out_task, err_task).await;
                let stdout = out_buf.lock().map(|g| g.snapshot()).unwrap_or_default();
                let stderr = err_buf.lock().map(|g| g.snapshot()).unwrap_or_default();
                Ok(SandboxExecOutput {
                    exit_code: status.code(),
                    signal: status.signal(),
                    stdout,
                    stderr,
                    timed_out: false,
                })
            }
            Ok(Err(e)) => {
                cleanup_scope_async(scope).await;
                drop(systemd_guard);
                out_task.abort();
                err_task.abort();
                Err(SandboxError::Unavailable(format!("command I/O error: {e}")))
            }
            Err(_) => {
                if let Some(ref sc) = scope {
                    sc.signal_kill();
                }
                if let Some(unit) = systemd_guard.disarm() {
                    let _ = tokio::process::Command::new("systemctl")
                        .args(["--user", "stop", &format!("{unit}.scope")])
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status()
                        .await;
                }
                let _ = child.start_kill();
                let _ = child.wait().await;
                cleanup_scope_async(scope).await;
                drain_pipes(out_task, err_task).await;
                let stdout = out_buf.lock().map(|g| g.snapshot()).unwrap_or_default();
                let stderr = err_buf.lock().map(|g| g.snapshot()).unwrap_or_default();
                Ok(SandboxExecOutput {
                    exit_code: None,
                    signal: Some(libc::SIGKILL),
                    stdout,
                    stderr,
                    timed_out: true,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_max_and_systemd_scope_args_format_correctly() {
        assert_eq!(format_cpu_max(200), "200000 100000");
        assert_eq!(format_cpu_max(50), "50000 100000");
        assert_eq!(memory_mb_to_bytes(64), 64 * 1024 * 1024);

        let limits = ResourceLimits {
            memory_mb: Some(512),
            max_pids: Some(64),
            cpu_quota_pct: Some(150),
            max_file_size_mb: Some(128),
        };
        let args = systemd_scope_args(&limits);
        assert!(args.contains(&"MemoryMax=512M".to_string()));
        assert!(args.contains(&"MemorySwapMax=0".to_string()));
        assert!(args.contains(&"TasksMax=64".to_string()));
        assert!(args.contains(&"CPUQuota=150%".to_string()));
        assert_eq!(args.last().map(String::as_str), Some("--"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn posix_rlimit_fsize_blocks_oversized_file_writes() {
        let dir = tempfile::TempDir::new().unwrap();
        let target = dir.path().join("huge.bin");
        let limits = ResourceLimits {
            max_file_size_mb: Some(1),
            ..ResourceLimits::default()
        };

        let mut cmd = tokio::process::Command::new("python3");
        cmd.args([
            "-c",
            &format!(
                "f=open({:?},'wb')\nf.write(b'x'*(4*1024*1024))\nf.close()\n",
                target.to_string_lossy()
            ),
        ]);
        attach_posix_rlimits(&mut cmd, &limits);
        let status = cmd.status().await.unwrap();
        assert!(
            !status.success(),
            "4 MB write under 1 MB RLIMIT_FSIZE must fail cleanly"
        );
        let written = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
        assert!(
            written <= 1024 * 1024,
            "file size must stay capped at 1 MiB, got {written}"
        );
    }
}
