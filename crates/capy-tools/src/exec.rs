use super::ToolError;
use capy_core::sandbox::{Sandbox, SandboxExecRequest, SandboxPolicy, SandboxRuntime};
use std::collections::VecDeque;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};

const HEAD_BYTES: usize = 12_000;
const TAIL_BYTES: usize = 20_000;
/// Grace window to finish draining stdout/stderr after the direct child exits.
/// If a detached background daemon still holds the pipe open past this window,
/// we stop waiting and disarm the process-group guard so the daemon stays alive.
const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(500);
/// Brief drain after SIGKILL on timeout to pick up bytes already buffered in the pipe.
const TIMEOUT_KILL_DRAIN_GRACE: Duration = Duration::from_millis(100);

struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub(crate) struct ProcessGroupGuard {
    #[cfg(unix)]
    pgid: Option<libc::pid_t>,
}

impl ProcessGroupGuard {
    pub(crate) fn new(#[cfg_attr(not(unix), allow(unused_variables))] pid: Option<u32>) -> Self {
        #[cfg(unix)]
        let pgid = pid
            .and_then(|p| libc::pid_t::try_from(p).ok())
            .filter(|&p| p > 1);
        Self {
            #[cfg(unix)]
            pgid,
        }
    }

    pub(crate) fn kill_now(&mut self) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            // Double-check `pgid > 1`: kill(0) hits our own group and kill(-1) hits all user procs.
            if pgid > 1 {
                // ESRCH (process already exited) is expected and safely ignored.
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
        }
    }

    pub(crate) fn disarm(&mut self) {
        #[cfg(unix)]
        {
            self.pgid = None;
        }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Cloud LLM API keys and host agent sockets stripped from tool subprocesses so
/// commands run in untrusted repositories cannot read credentials exported for `capy`.
pub(crate) const STRIPPED_ENV_VARS: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "SSH_AUTH_SOCK",
];

fn configure_command(command: &mut tokio::process::Command) {
    for var in STRIPPED_ENV_VARS {
        command.env_remove(var);
    }
    command
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
}

fn apply_extra_env(command: &mut tokio::process::Command, extra_env: &[(String, String)]) {
    for (k, v) in extra_env {
        if !STRIPPED_ENV_VARS.iter().any(|s| s.eq_ignore_ascii_case(k)) {
            command.env(k, v);
        }
    }
}

fn build_command(
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(program);
    command.args(args);
    configure_command(&mut command);
    apply_extra_env(&mut command, extra_env);
    command
}

/// Structured output from a shell-free command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecOutput {
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub status_display: String,
    pub stdout: String,
    pub stderr: String,
    pub sandbox_note: Option<String>,
}

impl ExecOutput {
    pub fn success(&self) -> bool {
        self.exit_code == Some(0) && self.signal.is_none()
    }

    /// Formats the result in the same layout used by `run` and `bash` tools.
    pub fn format_for_tool(&self) -> String {
        // stdout first and each stream capped on its own, so a flood of
        // compiler warnings on stderr can't push the results out
        let mut text = format!("{}\n", self.status_display);
        for (label, stream) in [("stdout", &self.stdout), ("stderr", &self.stderr)] {
            let s = stream.trim_end(); // trim_end, not trim: leading indentation matters
            if !s.is_empty() {
                text.push_str(&format!("{label}:\n{s}\n"));
            }
        }
        if let Some(note) = &self.sandbox_note {
            text.push_str(note);
            text.push('\n');
        }
        text
    }
}

/// Runs `program` with `args` (no shell) inside `cwd` **without** OS sandboxing.
///
/// Reserved for trusted harness-internal operations (such as `capy-harness::git`,
/// which must write to `.git/`). Untrusted model commands and verification checks
/// must use `exec_in_dir_sandboxed` instead.
pub async fn exec_in_dir(
    cwd: &Path,
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<ExecOutput, ToolError> {
    exec_with_cwd(Some(cwd), program, args, &[], timeout).await
}

/// Like [`exec_in_dir`], injecting `extra_env` pairs (excluding stripped API keys).
pub async fn exec_in_dir_with_env(
    cwd: &Path,
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
    timeout: Duration,
) -> Result<ExecOutput, ToolError> {
    exec_with_cwd(Some(cwd), program, args, extra_env, timeout).await
}

/// Runs `program` with `args` (no shell) inside `cwd` under `sandbox` and `policy`.
///
/// When `sandbox.is_enforcing()` is true, allocates a fresh per-command private
/// temporary directory, exposes it via `TMPDIR`, and appends a concise
/// `[sandbox note: ...]` when stderr indicates a kernel sandbox denial.
pub async fn exec_in_dir_sandboxed(
    cwd: &Path,
    program: &str,
    args: &[String],
    timeout: Duration,
    sandbox: &dyn Sandbox,
    policy: &SandboxPolicy,
) -> Result<ExecOutput, ToolError> {
    exec_with_sandbox(Some(cwd), program, args, &[], timeout, sandbox, policy).await
}

/// Like [`exec_in_dir_sandboxed`], injecting `extra_env` pairs (excluding stripped API keys).
pub async fn exec_in_dir_sandboxed_with_env(
    cwd: &Path,
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
    timeout: Duration,
    sandbox: &dyn Sandbox,
    policy: &SandboxPolicy,
) -> Result<ExecOutput, ToolError> {
    exec_with_sandbox(
        Some(cwd),
        program,
        args,
        extra_env,
        timeout,
        sandbox,
        policy,
    )
    .await
}

#[cfg(test)]
pub(super) async fn exec_command(
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<String, ToolError> {
    exec_command_in(None, program, args, timeout).await
}

#[cfg(test)]
pub(super) async fn exec_command_in(
    cwd: Option<&Path>,
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<String, ToolError> {
    exec_with_cwd(cwd, program, args, &[], timeout)
        .await
        .map(|out| out.format_for_tool())
}

pub(super) async fn exec_command_sandboxed(
    cwd: Option<&Path>,
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
    timeout: Duration,
    runtime: Option<&SandboxRuntime>,
    allow_network_rules: bool,
) -> Result<String, ToolError> {
    let out = match runtime {
        Some(rt) => {
            let policy = rt.policy_for_command(program, args, allow_network_rules);
            exec_with_sandbox(
                cwd,
                program,
                args,
                extra_env,
                timeout,
                rt.sandbox(),
                &policy,
            )
            .await?
        }
        None => exec_with_cwd(cwd, program, args, extra_env, timeout).await?,
    };
    Ok(out.format_for_tool())
}

async fn exec_with_cwd(
    cwd: Option<&Path>,
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
    timeout: Duration,
) -> Result<ExecOutput, ToolError> {
    let command = build_command(program, args, extra_env);
    spawn_and_collect(command, cwd, program, timeout, None).await
}

pub(crate) enum SandboxedLaunch {
    Direct {
        req: SandboxExecRequest,
        private_tmp: tempfile::TempDir,
    },
    Command {
        command: tokio::process::Command,
        policy: Option<SandboxPolicy>,
        private_tmp: Option<tempfile::TempDir>,
    },
}

/// Shared sandbox/env preparation for both foreground (`exec.rs`) and background (`bg_jobs.rs`)
/// commands so `STRIPPED_ENV_VARS`, private `TMPDIR`, egress proxy vars, and `execute_direct`
/// stay in sync.
pub(crate) fn prepare_sandboxed_launch(
    cwd: Option<&Path>,
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
    timeout: Duration,
    sandbox: &dyn Sandbox,
    policy: &SandboxPolicy,
) -> Result<SandboxedLaunch, ToolError> {
    if !sandbox.is_enforcing() {
        let mut command = sandbox
            .wrap_command(program, args, policy)
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        configure_command(&mut command);
        apply_extra_env(&mut command, extra_env);
        return Ok(SandboxedLaunch::Command {
            command,
            policy: None,
            private_tmp: None,
        });
    }

    // Per-command private TMPDIR: gives compilers scratch space while keeping /tmp blocked.
    let private_tmp = tempfile::Builder::new()
        .prefix("capy-sbx-")
        .tempdir()
        .map_err(|e| ToolError::io("failed to create sandbox temp directory", e))?;
    let effective_policy = policy.with_temp_dir(private_tmp.path().to_path_buf());
    let resolved_tmp = effective_policy
        .temp_dir
        .as_deref()
        .unwrap_or(private_tmp.path())
        .to_path_buf();

    let proxy_envs: Vec<(String, String)> = if effective_policy.uses_egress_proxy()
        && let Some(port) = effective_policy.proxy_localhost_port
    {
        capy_core::sandbox::proxy_env_vars(&format!("http://127.0.0.1:{port}"))
    } else {
        Vec::new()
    };

    let mut direct_envs: Vec<(String, String)> = extra_env
        .iter()
        .filter(|(k, _)| !STRIPPED_ENV_VARS.iter().any(|s| s.eq_ignore_ascii_case(k)))
        .cloned()
        .collect();
    direct_envs.extend(proxy_envs.iter().cloned());

    let direct_req = SandboxExecRequest {
        program: program.to_string(),
        args: args.to_vec(),
        cwd: cwd.map(Path::to_path_buf),
        timeout,
        policy: effective_policy.clone(),
        env_overrides: direct_envs,
    };

    // Probe whether this backend uses `execute_direct` (MicroVMs or kernel cgroups v2).
    if sandbox.execute_direct(direct_req.clone()).is_some() {
        return Ok(SandboxedLaunch::Direct {
            req: direct_req,
            private_tmp,
        });
    }

    let mut command = sandbox
        .wrap_command(program, args, &effective_policy)
        .map_err(|e| ToolError::Execution(e.to_string()))?;
    configure_command(&mut command);
    apply_extra_env(&mut command, extra_env);
    command
        .env("TMPDIR", &resolved_tmp)
        .env("TMP", &resolved_tmp)
        .env("TEMP", &resolved_tmp);
    for (k, v) in &proxy_envs {
        command.env(k, v);
    }

    Ok(SandboxedLaunch::Command {
        command,
        policy: Some(effective_policy),
        private_tmp: Some(private_tmp),
    })
}

async fn exec_with_sandbox(
    cwd: Option<&Path>,
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
    timeout: Duration,
    sandbox: &dyn Sandbox,
    policy: &SandboxPolicy,
) -> Result<ExecOutput, ToolError> {
    match prepare_sandboxed_launch(cwd, program, args, extra_env, timeout, sandbox, policy)? {
        SandboxedLaunch::Direct { req, private_tmp } => {
            let effective_policy = req.policy.clone();
            let fut = sandbox
                .execute_direct(req)
                .ok_or_else(|| ToolError::Execution("direct sandbox backend unavailable".into()))?;
            let raw = fut.await.map_err(|e| ToolError::Execution(e.to_string()))?;
            drop(private_tmp);
            let stdout = cap_bytes_head_tail(&raw.stdout);
            let stderr = cap_bytes_head_tail(&raw.stderr);
            if raw.timed_out {
                return Err(ToolError::timeout_with_output(timeout, stdout, stderr));
            }
            let status_display = match (raw.exit_code, raw.signal) {
                (Some(code), _) => format!("exit status: {code}"),
                (None, Some(sig)) => format!("terminated by signal {sig}"),
                (None, None) => "terminated".into(),
            };
            let sandbox_note = if raw.exit_code != Some(0)
                && looks_like_sandbox_denial(&stderr, effective_policy.allow_network)
            {
                Some(format_sandbox_note(&effective_policy))
            } else {
                None
            };
            Ok(ExecOutput {
                exit_code: raw.exit_code,
                signal: raw.signal,
                status_display,
                stdout,
                stderr,
                sandbox_note,
            })
        }
        SandboxedLaunch::Command {
            command,
            policy,
            private_tmp,
        } => {
            // Keep `private_tmp` alive until after the child process exits.
            let result = spawn_and_collect(command, cwd, program, timeout, policy.as_ref()).await;
            drop(private_tmp);
            result
        }
    }
}

async fn spawn_and_collect(
    mut command: tokio::process::Command,
    cwd: Option<&Path>,
    program: &str,
    timeout: Duration,
    enforcing_policy: Option<&SandboxPolicy>,
) -> Result<ExecOutput, ToolError> {
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }

    let mut child = command.spawn().map_err(|e| {
        let context = if program.chars().any(char::is_whitespace) {
            format!(
                "failed to start `{program}` (pass the binary in \"program\" and each flag/word in \"args\")"
            )
        } else {
            format!("failed to start `{program}`")
        };
        ToolError::io(context, e)
    })?;
    let mut group = ProcessGroupGuard::new(child.id());

    // Both streams are set to piped() above, so take() can't return None.
    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");
    let stdout_buf = Arc::new(Mutex::new(CapturedOutput::default()));
    let stderr_buf = Arc::new(Mutex::new(CapturedOutput::default()));
    let mut stdout_task = AbortOnDrop(tokio::spawn(read_capped_into(
        stdout,
        Arc::clone(&stdout_buf),
    )));
    let mut stderr_task = AbortOnDrop(tokio::spawn(read_capped_into(
        stderr,
        Arc::clone(&stderr_buf),
    )));

    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => status,
        Ok(Err(e)) => {
            group.kill_now();
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(ToolError::io("failed to wait for command", e));
        }
        Err(_) => {
            group.kill_now();
            let _ = child.start_kill();
            let _ = child.wait().await;
            let _ = tokio::time::timeout(TIMEOUT_KILL_DRAIN_GRACE, async {
                let _ = (&mut stdout_task.0).await;
                let _ = (&mut stderr_task.0).await;
            })
            .await;
            stdout_task.0.abort();
            stderr_task.0.abort();
            let partial_out = take_captured(&stdout_buf);
            let partial_err = take_captured(&stderr_buf);
            return Err(ToolError::timeout_with_output(
                timeout,
                partial_out,
                partial_err,
            ));
        }
    };

    // Direct child exited cleanly before the command timeout. Disarm the group guard
    // so any intentionally detached background daemon (e.g. `nohup srv &`, `setsid ...`)
    // is NOT killed when we finish draining pipes.
    group.disarm();
    let drain_window = PIPE_DRAIN_GRACE.min(timeout.max(Duration::from_millis(50)));
    if let Ok((r_out, r_err)) = tokio::time::timeout(drain_window, async {
        tokio::join!(&mut stdout_task.0, &mut stderr_task.0)
    })
    .await
    {
        if let Ok(Err(e)) = r_out {
            return Err(ToolError::io("failed to read command output", e));
        }
        if let Ok(Err(e)) = r_err {
            return Err(ToolError::io("failed to read command output", e));
        }
    } else {
        // A background descendant still holds stdout/stderr open; close our read ends
        // and return the shell's exit status + captured output immediately.
        stdout_task.0.abort();
        stderr_task.0.abort();
    }

    #[cfg(unix)]
    let signal = status.signal();
    #[cfg(not(unix))]
    let signal = None;

    let stdout_str = take_captured(&stdout_buf);
    let stderr_str = take_captured(&stderr_buf);
    let success = status.code() == Some(0) && signal.is_none();
    let sandbox_note = enforcing_policy.and_then(|policy| {
        if !success && looks_like_sandbox_denial(&stderr_str, policy.allow_network) {
            Some(format_sandbox_note(policy))
        } else {
            None
        }
    });

    Ok(ExecOutput {
        exit_code: status.code(),
        signal,
        status_display: status.to_string(),
        stdout: stdout_str,
        stderr: stderr_str,
        sandbox_note,
    })
}

pub(crate) fn looks_like_sandbox_denial(stderr: &str, allow_network: bool) -> bool {
    let lower = stderr.to_ascii_lowercase();
    const FS_DENIAL_PATTERNS: &[&str] = &[
        "operation not permitted",
        "permission denied",
        "read-only file system",
        "eperm",
        "eacces",
        "erofs",
    ];
    if FS_DENIAL_PATTERNS.iter().any(|pat| lower.contains(pat)) {
        return true;
    }
    if !allow_network {
        const NET_DENIAL_PATTERNS: &[&str] = &[
            "network is unreachable",
            "could not resolve host",
            "temporary failure in name resolution",
            "nodename nor servname provided",
            "connection refused",
            "failed to connect",
            "couldn't connect",
            "cannot assign requested address",
            "name or service not known",
            "failed to lookup address information",
        ];
        if NET_DENIAL_PATTERNS.iter().any(|pat| lower.contains(pat)) {
            return true;
        }
    }
    false
}

pub(crate) fn format_sandbox_note(policy: &SandboxPolicy) -> String {
    let net = if policy.allow_network {
        "network allowed for this command"
    } else if policy.uses_egress_proxy() {
        "egress allowlist proxy only"
    } else {
        "network off"
    };
    format!(
        "[sandbox note: command ran inside OS sandbox (writes confined to project + private $TMPDIR, .git/.capy read-only, {net})]"
    )
}

fn cap_bytes_head_tail(bytes: &[u8]) -> String {
    let mut cap = CapturedOutput::default();
    cap.push(bytes);
    cap.into_string()
}

/// Bounded collector that preserves the first `HEAD_BYTES` and rolling last `TAIL_BYTES`
/// of a stream in O(`HEAD_BYTES + TAIL_BYTES`) memory while draining to EOF.
#[derive(Debug, Default)]
struct CapturedOutput {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total: u64,
    omitted_bytes: u64,
    omitted_lines: u64,
}

impl CapturedOutput {
    fn push(&mut self, slice: &[u8]) {
        self.total += slice.len() as u64;
        let head_room = HEAD_BYTES.saturating_sub(self.head.len());
        let (to_head, rest) = slice.split_at(slice.len().min(head_room));
        self.head.extend_from_slice(to_head);
        if rest.is_empty() {
            return;
        }

        if rest.len() >= TAIL_BYTES {
            let skip = rest.len() - TAIL_BYTES;
            self.omitted_bytes += (self.tail.len() + skip) as u64;
            self.omitted_lines += self.tail.iter().filter(|&&b| b == b'\n').count() as u64;
            self.omitted_lines += rest[..skip].iter().filter(|&&b| b == b'\n').count() as u64;
            self.tail.clear();
            self.tail.extend(&rest[skip..]);
        } else {
            let overflow = (self.tail.len() + rest.len()).saturating_sub(TAIL_BYTES);
            for _ in 0..overflow {
                if let Some(b) = self.tail.pop_front() {
                    self.omitted_bytes += 1;
                    if b == b'\n' {
                        self.omitted_lines += 1;
                    }
                }
            }
            self.tail.extend(rest);
        }
    }

    fn into_string(mut self) -> String {
        if self.omitted_bytes == 0 {
            // Concatenate before decoding so a UTF-8 char straddling HEAD_BYTES stays intact.
            self.head.extend(self.tail);
            return String::from_utf8_lossy(&self.head).into_owned();
        }

        self.omitted_bytes += trim_incomplete_utf8_tail(&mut self.head) as u64;
        while let Some(&b) = self.tail.front() {
            if (b & 0b1100_0000) == 0b1000_0000 {
                self.tail.pop_front();
                self.omitted_bytes += 1;
            } else {
                break;
            }
        }

        // Snap cuts to line boundaries when a newline sits in the inner half of a segment.
        if let Some(pos) = self.head.iter().rposition(|&b| b == b'\n')
            && pos >= self.head.len() / 2
        {
            let trimmed = self.head.len() - (pos + 1);
            self.head.truncate(pos + 1);
            self.omitted_bytes += trimmed as u64;
        }
        let tail_slice = self.tail.make_contiguous();
        let tail_start = if let Some(pos) = tail_slice.iter().position(|&b| b == b'\n')
            && pos < tail_slice.len() / 2
        {
            self.omitted_bytes += (pos + 1) as u64;
            self.omitted_lines += 1;
            pos + 1
        } else {
            0
        };

        let head_str = String::from_utf8_lossy(&self.head);
        let tail_str = String::from_utf8_lossy(&tail_slice[tail_start..]);
        let head_trim = head_str.strip_suffix('\n').unwrap_or(&head_str);
        let tail_trim = tail_str.strip_prefix('\n').unwrap_or(&tail_str);
        format!(
            "{head_trim}\n... [truncated: omitted {} bytes ({} lines) from the middle; {} bytes total] ...\n{tail_trim}",
            self.omitted_bytes, self.omitted_lines, self.total
        )
    }
}

fn trim_incomplete_utf8_tail(bytes: &mut Vec<u8>) -> usize {
    let len = bytes.len();
    let start = len.saturating_sub(3);
    for i in (start..len).rev() {
        let b = bytes[i];
        if (b & 0b1100_0000) == 0b1000_0000 {
            continue;
        }
        let expected = if b < 0x80 {
            1
        } else if (b & 0b1110_0000) == 0b1100_0000 {
            2
        } else if (b & 0b1111_0000) == 0b1110_0000 {
            3
        } else if (b & 0b1111_1000) == 0b1111_0000 {
            4
        } else {
            return 0;
        };
        let available = len - i;
        if available < expected {
            bytes.truncate(i);
            return available;
        }
        return 0;
    }
    0
}

// Keeps draining past the cap so the child never blocks on a full pipe,
// recording chunks incrementally so partial output survives a timeout kill.
async fn read_capped_into(
    mut r: impl AsyncRead + Unpin,
    buf: Arc<Mutex<CapturedOutput>>,
) -> std::io::Result<()> {
    let mut chunk = [0u8; 8192];
    loop {
        let n = r.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        if let Ok(mut guard) = buf.lock() {
            guard.push(&chunk[..n]);
        }
    }
}

fn take_captured(buf: &Arc<Mutex<CapturedOutput>>) -> String {
    let mut guard = buf.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut *guard).into_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn happy_path_echo_disarms_guard() {
        let out = exec_command("echo", &["hi".into()], Duration::from_secs(5))
            .await
            .unwrap();
        assert!(out.contains("exit status: 0"), "{out}");
        assert!(out.contains("hi"), "{out}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grandchild_killed_on_timeout() {
        let tree = crate::tests::TempTree::new("pg_timeout");
        let marker = tree.root.join("marker");
        let cmd = format!("(sleep 0.5; touch '{}') & sleep 5", marker.display());
        let start = std::time::Instant::now();
        let err = exec_command("bash", &["-c".into(), cmd], Duration::from_millis(150))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
        assert!(start.elapsed() < Duration::from_secs(2));

        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(!marker.exists(), "background grandchild survived timeout");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grandchild_holding_stdout_returns_promptly_without_killing_daemon() {
        let tree = crate::tests::TempTree::new("pg_daemon");
        let marker = tree.root.join("marker");
        let start = std::time::Instant::now();
        let cmd = format!("(sleep 0.8; touch '{}') & echo started", marker.display());
        let out = exec_command("bash", &["-c".into(), cmd], Duration::from_secs(5))
            .await
            .expect("detached background process should not hang until timeout");
        assert!(out.contains("exit status: 0"), "{out}");
        assert!(out.contains("started"), "{out}");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "hung waiting for background grandchild stdout pipe"
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !marker.exists() && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            marker.exists(),
            "background daemon should survive normal shell exit"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_preserves_partial_stdout_and_stderr() {
        let err = exec_command(
            "bash",
            &[
                "-c".into(),
                "echo partial-out; echo partial-err >&2; sleep 5".into(),
            ],
            Duration::from_millis(250),
        )
        .await
        .unwrap_err();
        assert!(err.is_timeout(), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("timed out"), "{msg}");
        assert!(msg.contains("partial-out"), "{msg}");
        assert!(msg.contains("partial-err"), "{msg}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grandchild_killed_on_future_drop() {
        let tree = crate::tests::TempTree::new("pg_drop");
        let marker = tree.root.join("marker");
        let cmd = format!("(sleep 0.5; touch '{}') & sleep 5", marker.display());
        let args = ["-c".into(), cmd];
        let fut = exec_command("bash", &args, Duration::from_secs(10));
        tokio::select! {
            _ = fut => panic!("command finished before drop timer"),
            _ = tokio::time::sleep(Duration::from_millis(150)) => {}
        }

        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(
            !marker.exists(),
            "background grandchild survived future drop"
        );
    }

    #[test]
    fn captured_output_under_and_exact_limit_has_no_marker() {
        for len in [0, 10, HEAD_BYTES, HEAD_BYTES + 100, HEAD_BYTES + TAIL_BYTES] {
            let input = "x".repeat(len);
            let mut cap = CapturedOutput::default();
            cap.push(input.as_bytes());
            let out = cap.into_string();
            assert_eq!(out, input, "len={len}");
            assert!(!out.contains("[truncated"), "len={len}");
        }
    }

    #[test]
    fn captured_output_one_byte_over_limit_keeps_head_and_tail() {
        let mut input = "a".repeat(HEAD_BYTES + TAIL_BYTES + 1);
        input.replace_range(0..5, "START");
        let end = input.len();
        input.replace_range(end - 3..end, "END");

        let mut cap = CapturedOutput::default();
        cap.push(input.as_bytes());
        let out = cap.into_string();
        assert!(out.starts_with("START"), "{out}");
        assert!(out.ends_with("END"), "{out}");
        assert!(out.contains("[truncated: omitted 1 bytes"), "{out}");
        assert!(
            out.contains(&format!("{} bytes total", input.len())),
            "{out}"
        );
    }

    #[test]
    fn captured_output_preserves_header_and_failure_summary() {
        let mut input = String::from("HEADER_START\n");
        for i in 0..5_000 {
            input.push_str(&format!("warning[{i}]: unused variable x\n"));
        }
        input.push_str("FAIL: expected 5400, got 1800\n");

        let mut cap = CapturedOutput::default();
        for chunk in input.as_bytes().chunks(8192) {
            cap.push(chunk);
        }
        let out = cap.into_string();
        assert!(out.contains("HEADER_START"), "{out}");
        assert!(out.contains("FAIL: expected 5400, got 1800"), "{out}");
        assert!(out.contains("[truncated: omitted "), "{out}");
        assert!(out.contains("lines) from the middle"), "{out}");
        assert!(
            out.contains(&format!("{} bytes total", input.len())),
            "{out}"
        );
        assert!(out.len() < HEAD_BYTES + TAIL_BYTES + 200, "{}", out.len());
    }

    #[test]
    fn captured_output_handles_multibyte_utf8_across_cut_boundaries() {
        for prefix in ["", "a"] {
            let input = format!("{prefix}{}", "é".repeat(20_000));
            let mut cap = CapturedOutput::default();
            for chunk in input.as_bytes().chunks(7) {
                cap.push(chunk);
            }
            let out = cap.into_string();
            assert!(!out.contains('\u{FFFD}'), "replacement char in output");
            assert!(out.contains("[truncated: omitted "), "{out}");
            assert!(out.ends_with('é'));
        }
    }

    #[test]
    fn build_command_strips_cloud_api_keys() {
        let cmd = build_command("echo", &["hi".into()], &[]);
        let envs: std::collections::BTreeMap<&std::ffi::OsStr, Option<&std::ffi::OsStr>> =
            cmd.as_std().get_envs().collect();
        for var in STRIPPED_ENV_VARS {
            assert_eq!(
                envs.get(std::ffi::OsStr::new(var)),
                Some(&None),
                "{var} should be stripped from subprocess environment"
            );
        }
    }

    #[tokio::test]
    async fn exec_in_dir_runs_in_target_dir_and_separates_streams() {
        let tree = crate::tests::TempTree::new("exec_in_dir");
        let pwd = exec_in_dir(&tree.root, "pwd", &[], Duration::from_secs(5))
            .await
            .unwrap();
        assert!(pwd.success(), "{pwd:?}");
        assert_eq!(pwd.exit_code, Some(0));
        assert_eq!(pwd.signal, None);
        assert_eq!(
            Path::new(pwd.stdout.trim()).canonicalize().unwrap(),
            tree.root
        );
        assert!(pwd.stderr.is_empty(), "{pwd:?}");

        let fail = exec_in_dir(
            &tree.root,
            "sh",
            &["-c".into(), "echo out_msg; echo err_msg >&2; exit 7".into()],
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        assert!(!fail.success());
        assert_eq!(fail.exit_code, Some(7));
        assert_eq!(fail.stdout, "out_msg\n");
        assert_eq!(fail.stderr, "err_msg\n");
        let formatted = fail.format_for_tool();
        assert!(formatted.contains("stdout:\nout_msg\n"), "{formatted}");
        assert!(formatted.contains("stderr:\nerr_msg\n"), "{formatted}");
    }

    #[test]
    fn sandbox_denial_heuristic_detects_fs_and_network_errors() {
        assert!(looks_like_sandbox_denial(
            "touch: /tmp/foo: Operation not permitted\n",
            false
        ));
        assert!(looks_like_sandbox_denial("Permission denied", true));
        assert!(looks_like_sandbox_denial("Read-only file system", true));
        assert!(!looks_like_sandbox_denial(
            "error[E0425]: cannot find value",
            false
        ));

        // Network errors only flag when network is disabled.
        assert!(looks_like_sandbox_denial(
            "curl: (6) Could not resolve host: example.com",
            false
        ));
        assert!(!looks_like_sandbox_denial(
            "curl: (6) Could not resolve host: example.com",
            true
        ));
    }

    struct FakeEnforcingSandbox;

    impl Sandbox for FakeEnforcingSandbox {
        fn name(&self) -> &'static str {
            "fake"
        }

        fn wrap_command(
            &self,
            program: &str,
            args: &[String],
            _policy: &SandboxPolicy,
        ) -> Result<tokio::process::Command, capy_core::sandbox::SandboxError> {
            let mut cmd = tokio::process::Command::new(program);
            cmd.args(args);
            Ok(cmd)
        }
    }

    #[tokio::test]
    async fn exec_in_dir_sandboxed_sets_private_tmpdir_and_appends_denial_note() {
        let tree = crate::tests::TempTree::new("exec_sandboxed");
        let policy = SandboxPolicy::for_project(&tree.root).unwrap();

        // Enforcing sandbox provides a private TMPDIR that exists while running and is cleaned up after.
        let out = exec_in_dir_sandboxed(
            &tree.root,
            "sh",
            &["-c".into(), "printf '%s' \"$TMPDIR\"".into()],
            Duration::from_secs(5),
            &FakeEnforcingSandbox,
            &policy,
        )
        .await
        .unwrap();
        assert!(out.success(), "{out:?}");
        let tmp_used = std::path::PathBuf::from(out.stdout.trim());
        assert!(
            tmp_used
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("capy-sbx-")),
            "expected private capy-sbx-* TMPDIR, got: {}",
            tmp_used.display()
        );
        assert!(
            !tmp_used.exists(),
            "per-command private TMPDIR should be cleaned up after exit"
        );
        assert!(out.sandbox_note.is_none());

        // Simulated OS denial appends [sandbox note: ...].
        let denied = exec_in_dir_sandboxed(
            &tree.root,
            "sh",
            &[
                "-c".into(),
                "echo 'touch: /tmp/x: Operation not permitted' >&2; exit 1".into(),
            ],
            Duration::from_secs(5),
            &FakeEnforcingSandbox,
            &policy,
        )
        .await
        .unwrap();
        assert!(!denied.success());
        let formatted = denied.format_for_tool();
        assert!(formatted.contains("[sandbox note:"), "{formatted}");
        assert!(formatted.contains("network off"), "{formatted}");
    }

    #[tokio::test]
    async fn execute_direct_forwards_filtered_extra_env_and_formats_exit_status() {
        use capy_core::sandbox::{SandboxExecFuture, SandboxExecOutput};
        use std::sync::{Arc, Mutex};

        struct CapturingDirectSandbox {
            captured_env: Arc<Mutex<Vec<(String, String)>>>,
        }

        impl Sandbox for CapturingDirectSandbox {
            fn name(&self) -> &'static str {
                "direct-test"
            }

            fn wrap_command(
                &self,
                _program: &str,
                _args: &[String],
                _policy: &SandboxPolicy,
            ) -> Result<tokio::process::Command, capy_core::sandbox::SandboxError> {
                unreachable!("execute_direct should be called")
            }

            fn execute_direct<'a>(
                &'a self,
                req: SandboxExecRequest,
            ) -> Option<SandboxExecFuture<'a>> {
                *self.captured_env.lock().unwrap() = req.env_overrides;
                Some(Box::pin(async {
                    Ok(SandboxExecOutput {
                        exit_code: Some(0),
                        signal: None,
                        stdout: b"ok\n".to_vec(),
                        stderr: Vec::new(),
                        timed_out: false,
                    })
                }))
            }
        }

        let tree = crate::tests::TempTree::new("exec_direct");
        let policy = SandboxPolicy::for_project(&tree.root).unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sbx = CapturingDirectSandbox {
            captured_env: Arc::clone(&captured),
        };
        let extra = vec![
            ("CARGO_TARGET_DIR".to_string(), "/tmp/target".to_string()),
            ("OPENAI_API_KEY".to_string(), "sk-secret".to_string()),
            ("SSH_AUTH_SOCK".to_string(), "/tmp/agent.sock".to_string()),
        ];

        let out = exec_in_dir_sandboxed_with_env(
            &tree.root,
            "echo",
            &["hi".into()],
            &extra,
            Duration::from_secs(5),
            &sbx,
            &policy,
        )
        .await
        .unwrap();

        assert_eq!(out.status_display, "exit status: 0");
        {
            let env = captured.lock().unwrap();
            assert!(
                env.iter()
                    .any(|(k, v)| k == "CARGO_TARGET_DIR" && v == "/tmp/target")
            );
            assert!(!env.iter().any(|(k, _)| k == "OPENAI_API_KEY"));
            assert!(!env.iter().any(|(k, _)| k == "SSH_AUTH_SOCK"));
        }

        // Direct sandbox timeouts preserve partial stdout/stderr via `TimeoutWithOutput`.
        struct TimeoutDirectSandbox;
        impl Sandbox for TimeoutDirectSandbox {
            fn name(&self) -> &'static str {
                "direct-timeout"
            }
            fn wrap_command(
                &self,
                _program: &str,
                _args: &[String],
                _policy: &SandboxPolicy,
            ) -> Result<tokio::process::Command, capy_core::sandbox::SandboxError> {
                unreachable!()
            }
            fn execute_direct<'a>(
                &'a self,
                _req: SandboxExecRequest,
            ) -> Option<SandboxExecFuture<'a>> {
                Some(Box::pin(async {
                    Ok(SandboxExecOutput {
                        exit_code: None,
                        signal: Some(9),
                        stdout: b"running tests...\n".to_vec(),
                        stderr: b"still waiting\n".to_vec(),
                        timed_out: true,
                    })
                }))
            }
        }
        let err = exec_in_dir_sandboxed_with_env(
            &tree.root,
            "pytest",
            &[],
            &[],
            Duration::from_secs(5),
            &TimeoutDirectSandbox,
            &policy,
        )
        .await
        .unwrap_err();
        assert!(err.is_timeout(), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("running tests..."), "{msg}");
        assert!(msg.contains("still waiting"), "{msg}");
    }
}
