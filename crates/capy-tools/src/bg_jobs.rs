use super::exec::{ProcessGroupGuard, STRIPPED_ENV_VARS};
use super::{READ_LIMIT, Tool, ToolError, ToolFuture, Typed, TypedTool};
use capy_core::sandbox::SandboxRuntime;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Upper bound for per-call `timeout_secs` overrides on `bash` and `run` (10 minutes).
pub const MAX_COMMAND_TIMEOUT_SECS: u64 = 600;
/// Maximum number of concurrent running background jobs per session.
const MAX_RUNNING_BG_JOBS: usize = 16;
const DEFAULT_WAIT_SECS: u64 = 30;
const MAX_WAIT_SECS: u64 = 300;
const DEFAULT_TAIL_BYTES: usize = 16_000;
const STATUS_TAIL_BYTES: usize = 4_000;

/// Resolves an optional per-call `timeout_secs` override against the tool's default timeout.
pub(crate) fn resolve_command_timeout(
    default: Duration,
    requested_secs: Option<u64>,
) -> Result<Duration, ToolError> {
    match requested_secs {
        None => Ok(default),
        Some(0) => Err(ToolError::InvalidInput(
            "timeout_secs must be at least 1".into(),
        )),
        Some(secs) => {
            let cap = MAX_COMMAND_TIMEOUT_SECS.max(default.as_secs());
            Ok(Duration::from_secs(secs.min(cap)))
        }
    }
}

struct BgJobState {
    seq: u64,
    id: String,
    command: String,
    pid: u32,
    started_at: Instant,
    child: tokio::process::Child,
    group: ProcessGroupGuard,
    exit_status: Option<ExitStatus>,
    log_file: tempfile::NamedTempFile,
    _private_tmp: Option<tempfile::TempDir>,
}

impl BgJobState {
    fn poll_status(&mut self) -> Option<ExitStatus> {
        if let Some(st) = self.exit_status {
            return Some(st);
        }
        if let Ok(Some(st)) = self.child.try_wait() {
            self.exit_status = Some(st);
            self.group.disarm();
            return Some(st);
        }
        None
    }

    fn status_label(&mut self) -> String {
        match self.poll_status() {
            Some(st) => format_exit_status(st),
            None => "running".to_string(),
        }
    }

    fn log_path(&self) -> &Path {
        self.log_file.path()
    }
}

#[derive(Default)]
struct BgManagerInner {
    next_id: AtomicU64,
    jobs: Mutex<HashMap<String, Arc<tokio::sync::Mutex<BgJobState>>>>,
}

impl Drop for BgManagerInner {
    fn drop(&mut self) {
        if let Ok(mut map) = self.jobs.lock() {
            for (_, job_arc) in map.drain() {
                if let Ok(mut state) = job_arc.try_lock() {
                    state.group.kill_now();
                    let _ = state.child.start_kill();
                }
            }
        }
    }
}

/// Manages session-scoped background shell jobs launched via `bash(background=true)`.
#[derive(Clone, Default)]
pub struct BackgroundJobManager {
    inner: Arc<BgManagerInner>,
}

impl BackgroundJobManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn spawn_bash(
        &self,
        cwd: Option<&Path>,
        cmd: &str,
        extra_env: &[(String, String)],
        sandbox: Option<&SandboxRuntime>,
    ) -> Result<String, ToolError> {
        if cmd.trim().is_empty() {
            return Err(ToolError::InvalidInput(
                "bash needs a non-empty command".into(),
            ));
        }

        // Count currently running jobs before spawning a new one.
        let snapshot: Vec<Arc<tokio::sync::Mutex<BgJobState>>> = {
            let map = self.inner.jobs.lock().expect("bg jobs lock");
            map.values().cloned().collect()
        };
        let mut running = 0usize;
        for job in snapshot {
            let mut st = job.lock().await;
            if st.poll_status().is_none() {
                running += 1;
            }
        }
        if running >= MAX_RUNNING_BG_JOBS {
            return Err(ToolError::InvalidInput(format!(
                "too many running background jobs ({running}/{MAX_RUNNING_BG_JOBS}); \
                 wait for or kill an existing job with `bash_job` first"
            )));
        }

        let log_file = tempfile::Builder::new()
            .prefix("capy-bg-")
            .suffix(".log")
            .tempfile()
            .map_err(|e| ToolError::io("failed to create background job log file", e))?;
        let stdout_handle = log_file
            .reopen()
            .map_err(|e| ToolError::io("failed to open background job log for stdout", e))?;
        let stderr_handle = log_file
            .reopen()
            .map_err(|e| ToolError::io("failed to open background job log for stderr", e))?;

        let args = vec!["-c".to_string(), cmd.to_string()];
        let (mut command, private_tmp) = build_bg_command("bash", &args, extra_env, sandbox)?;
        if let Some(dir) = cwd {
            command.current_dir(dir);
        }
        command
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout_handle))
            .stderr(Stdio::from(stderr_handle))
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);

        let child = command
            .spawn()
            .map_err(|e| ToolError::io("failed to start background bash command", e))?;
        let pid = child.id().unwrap_or(0);
        let group = ProcessGroupGuard::new(child.id());

        let seq = self.inner.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("bg-{seq}");
        let log_path_display = log_file.path().display().to_string();

        let state = BgJobState {
            seq,
            id: id.clone(),
            command: cmd.to_string(),
            pid,
            started_at: Instant::now(),
            child,
            group,
            exit_status: None,
            log_file,
            _private_tmp: private_tmp,
        };
        self.inner
            .jobs
            .lock()
            .expect("bg jobs lock")
            .insert(id.clone(), Arc::new(tokio::sync::Mutex::new(state)));

        Ok(format!(
            "Started background job {id} (pid {pid}).\n\
             log: {log_path_display}\n\
             Use `bash_job` with job_id=\"{id}\" and action=\"wait\", \"output\", \"status\", or \"kill\" to monitor or stop it."
        ))
    }

    fn get_job(&self, job_id: &str) -> Result<Arc<tokio::sync::Mutex<BgJobState>>, ToolError> {
        let map = self.inner.jobs.lock().expect("bg jobs lock");
        map.get(job_id).cloned().ok_or_else(|| {
            let mut known: Vec<&str> = map.keys().map(String::as_str).collect();
            known.sort_unstable();
            if known.is_empty() {
                ToolError::NotFound(format!(
                    "unknown background job `{job_id}` (no background jobs started in this session)"
                ))
            } else {
                ToolError::NotFound(format!(
                    "unknown background job `{job_id}` (known jobs: {})",
                    known.join(", ")
                ))
            }
        })
    }

    async fn list_jobs(&self) -> String {
        let entries: Vec<Arc<tokio::sync::Mutex<BgJobState>>> = {
            let map = self.inner.jobs.lock().expect("bg jobs lock");
            map.values().cloned().collect()
        };
        if entries.is_empty() {
            return "No background jobs in this session.".into();
        }
        let mut rows = Vec::with_capacity(entries.len());
        for job_arc in entries {
            let mut st = job_arc.lock().await;
            let status = st.status_label();
            let elapsed = st.started_at.elapsed().as_secs();
            let bytes = std::fs::metadata(st.log_path()).map_or(0, |m| m.len());
            let cmd_preview = truncate_single_line(&st.command, 80);
            rows.push((
                st.seq,
                format!(
                    "{} | pid={} | {} | {}s | {} bytes | {}",
                    st.id, st.pid, status, elapsed, bytes, cmd_preview
                ),
            ));
        }
        rows.sort_by_key(|(seq, _)| *seq);
        rows.into_iter()
            .map(|(_, line)| line)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn build_bg_command(
    program: &str,
    args: &[String],
    extra_env: &[(String, String)],
    sandbox: Option<&SandboxRuntime>,
) -> Result<(tokio::process::Command, Option<tempfile::TempDir>), ToolError> {
    let mut private_tmp = None;
    let mut sandbox_overrides: Vec<(String, String)> = Vec::new();
    let mut command = match sandbox {
        Some(rt) => {
            let policy = rt.policy_for_command(program, args, false);
            if !rt.sandbox().is_enforcing() {
                rt.sandbox()
                    .wrap_command(program, args, &policy)
                    .map_err(|e| ToolError::Execution(e.to_string()))?
            } else {
                let tmp = tempfile::Builder::new()
                    .prefix("capy-sbx-bg-")
                    .tempdir()
                    .map_err(|e| ToolError::io("failed to create sandbox temp directory", e))?;
                let effective = policy.with_temp_dir(tmp.path().to_path_buf());
                let resolved_tmp: PathBuf = effective
                    .temp_dir
                    .clone()
                    .unwrap_or_else(|| tmp.path().to_path_buf());
                let cmd = rt
                    .sandbox()
                    .wrap_command(program, args, &effective)
                    .map_err(|e| ToolError::Execution(e.to_string()))?;
                let tmp_str = resolved_tmp.to_string_lossy().into_owned();
                sandbox_overrides.push(("TMPDIR".into(), tmp_str.clone()));
                sandbox_overrides.push(("TMP".into(), tmp_str.clone()));
                sandbox_overrides.push(("TEMP".into(), tmp_str));
                if effective.uses_egress_proxy()
                    && let Some(port) = effective.proxy_localhost_port
                {
                    sandbox_overrides.extend(capy_core::sandbox::proxy_env_vars(&format!(
                        "http://127.0.0.1:{port}"
                    )));
                }
                private_tmp = Some(tmp);
                cmd
            }
        }
        None => {
            let mut cmd = tokio::process::Command::new(program);
            cmd.args(args);
            cmd
        }
    };
    for var in STRIPPED_ENV_VARS {
        command.env_remove(var);
    }
    for (k, v) in extra_env {
        if !STRIPPED_ENV_VARS.iter().any(|s| s.eq_ignore_ascii_case(k)) {
            command.env(k, v);
        }
    }
    // Apply sandbox TMPDIR and egress proxy env vars last so extra_env cannot override them.
    for (k, v) in sandbox_overrides {
        command.env(k, v);
    }
    Ok((command, private_tmp))
}

fn format_exit_status(status: ExitStatus) -> String {
    if let Some(code) = status.code() {
        format!("exit status: {code}")
    } else {
        #[cfg(unix)]
        if let Some(sig) = status.signal() {
            return format!("terminated by signal {sig}");
        }
        "terminated".to_string()
    }
}

fn truncate_single_line(s: &str, max_chars: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| {
            if c == '\n' || c == '\r' || c == '\t' {
                ' '
            } else {
                c
            }
        })
        .take(max_chars + 1)
        .collect();
    if clean.chars().count() > max_chars {
        let head: String = clean.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{head}...")
    } else {
        clean
    }
}

fn read_log_tail(path: &Path, max_bytes: usize) -> String {
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let Ok(meta) = file.metadata() else {
        return String::new();
    };
    let total_len = meta.len();
    if total_len == 0 {
        return String::new();
    }
    let cap = max_bytes.clamp(256, READ_LIMIT) as u64;
    let omitted = total_len.saturating_sub(cap);
    if omitted > 0 && file.seek(SeekFrom::Start(omitted)).is_err() {
        return String::new();
    }
    let mut bytes = Vec::with_capacity(cap.min(total_len) as usize);
    if file.take(cap).read_to_end(&mut bytes).is_err() || bytes.is_empty() {
        return String::new();
    }
    if omitted == 0 {
        return String::from_utf8_lossy(&bytes).into_owned();
    }
    // Skip any leading UTF-8 continuation bytes so slicing mid-character doesn't emit U+FFFD.
    let mut skip = 0usize;
    while skip < bytes.len() && skip < 3 && (bytes[skip] & 0xC0) == 0x80 {
        skip += 1;
    }
    let total_omitted = omitted.saturating_add(skip as u64);
    let text = String::from_utf8_lossy(&bytes[skip..]);
    format!("[{total_omitted} earlier bytes omitted]\n{text}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BgJobAction {
    Status,
    Output,
    Wait,
    Kill,
    List,
}

#[derive(Deserialize, JsonSchema)]
pub struct BashJobArgs {
    /// Action: "status", "output", "wait", "kill", or "list"
    action: BgJobAction,
    /// Job ID from `bash(background=true)` (required except "list")
    job_id: Option<String>,
    /// Seconds to wait for action="wait" (default 30, max 300)
    #[schemars(range(min = 1, max = 300))]
    wait_secs: Option<u64>,
    /// Max tail bytes to return (default 16000, max 32000)
    #[schemars(range(min = 256, max = 32000))]
    tail_bytes: Option<usize>,
}

pub struct BashJobTool {
    manager: BackgroundJobManager,
}

impl BashJobTool {
    pub fn boxed(manager: BackgroundJobManager) -> Box<dyn Tool> {
        Self::boxed_with_description(
            manager,
            capy_core::prompts::render_default_tool("bash_job", super::DEFAULT_TIMEOUT.as_secs()),
        )
    }

    pub fn boxed_with_description(
        manager: BackgroundJobManager,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new("bash_job", description, BashJobTool { manager }))
    }
}

impl TypedTool for BashJobTool {
    type Input = BashJobArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let manager = self.manager.clone();
        Box::pin(async move {
            if input.action == BgJobAction::List {
                return Ok(manager.list_jobs().await);
            }
            let job_id = input
                .job_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ToolError::InvalidInput(
                        "job_id is required for status, output, wait, and kill".into(),
                    )
                })?;
            let job_arc = manager.get_job(job_id)?;
            let mut st = job_arc.lock().await;

            match input.action {
                BgJobAction::List => unreachable!(),
                BgJobAction::Status => {
                    let status = st.status_label();
                    let elapsed = st.started_at.elapsed().as_secs();
                    let tail_cap = input.tail_bytes.unwrap_or(STATUS_TAIL_BYTES);
                    let tail = read_log_tail(st.log_path(), tail_cap);
                    Ok(format_job_report(
                        &st.id,
                        st.pid,
                        &status,
                        elapsed,
                        st.log_path(),
                        &tail,
                    ))
                }
                BgJobAction::Output => {
                    let status = st.status_label();
                    let elapsed = st.started_at.elapsed().as_secs();
                    let tail_cap = input.tail_bytes.unwrap_or(DEFAULT_TAIL_BYTES);
                    let tail = read_log_tail(st.log_path(), tail_cap);
                    Ok(format_job_report(
                        &st.id,
                        st.pid,
                        &status,
                        elapsed,
                        st.log_path(),
                        &tail,
                    ))
                }
                BgJobAction::Wait => {
                    let wait_secs = input
                        .wait_secs
                        .unwrap_or(DEFAULT_WAIT_SECS)
                        .clamp(1, MAX_WAIT_SECS);
                    if st.poll_status().is_none()
                        && let Ok(Ok(exit)) =
                            tokio::time::timeout(Duration::from_secs(wait_secs), st.child.wait())
                                .await
                    {
                        st.exit_status = Some(exit);
                        st.group.disarm();
                    }
                    let status = match st.exit_status {
                        Some(exit) => format_exit_status(exit),
                        None => format!("still running after waiting {wait_secs}s"),
                    };
                    let elapsed = st.started_at.elapsed().as_secs();
                    let tail_cap = input.tail_bytes.unwrap_or(DEFAULT_TAIL_BYTES);
                    let tail = read_log_tail(st.log_path(), tail_cap);
                    Ok(format_job_report(
                        &st.id,
                        st.pid,
                        &status,
                        elapsed,
                        st.log_path(),
                        &tail,
                    ))
                }
                BgJobAction::Kill => {
                    if st.poll_status().is_none() {
                        st.group.kill_now();
                        let _ = st.child.start_kill();
                        if let Ok(Ok(exit)) =
                            tokio::time::timeout(Duration::from_secs(2), st.child.wait()).await
                        {
                            st.exit_status = Some(exit);
                        }
                    }
                    let status = st
                        .exit_status
                        .map(format_exit_status)
                        .unwrap_or_else(|| "killed".into());
                    let elapsed = st.started_at.elapsed().as_secs();
                    let tail_cap = input.tail_bytes.unwrap_or(DEFAULT_TAIL_BYTES);
                    let tail = read_log_tail(st.log_path(), tail_cap);
                    Ok(format_job_report(
                        &st.id,
                        st.pid,
                        &status,
                        elapsed,
                        st.log_path(),
                        &tail,
                    ))
                }
            }
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        let act = match input.action {
            BgJobAction::Status => "status",
            BgJobAction::Output => "output",
            BgJobAction::Wait => "wait",
            BgJobAction::Kill => "kill",
            BgJobAction::List => "list",
        };
        match &input.job_id {
            Some(id) if !id.trim().is_empty() => Ok(format!("bash_job {act} {}", id.trim())),
            _ => Ok(format!("bash_job {act}")),
        }
    }
}

fn format_job_report(
    id: &str,
    pid: u32,
    status: &str,
    elapsed_secs: u64,
    log_path: &Path,
    tail: &str,
) -> String {
    let mut out = format!(
        "job {id} (pid {pid}): {status} (elapsed: {elapsed_secs}s)\nlog: {}",
        log_path.display()
    );
    if tail.trim().is_empty() {
        out.push_str("\noutput: (none yet)");
    } else {
        out.push_str("\noutput:\n");
        out.push_str(tail);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resolve_command_timeout_validates_and_caps() {
        let def = Duration::from_secs(30);
        assert_eq!(resolve_command_timeout(def, None).unwrap(), def);
        assert_eq!(
            resolve_command_timeout(def, Some(180)).unwrap(),
            Duration::from_secs(180)
        );
        assert_eq!(
            resolve_command_timeout(def, Some(9999)).unwrap(),
            Duration::from_secs(MAX_COMMAND_TIMEOUT_SECS)
        );
        assert!(resolve_command_timeout(def, Some(0)).is_err());
    }

    #[tokio::test]
    async fn background_job_lifecycle_wait_output_list_and_kill() {
        let mgr = BackgroundJobManager::new();
        let tool = BashJobTool::boxed(mgr.clone());

        let started = mgr
            .spawn_bash(None, "echo step1; sleep 0.2; echo step2", &[], None)
            .await
            .unwrap();
        assert!(started.contains("bg-1"), "{started}");

        let waited = tool
            .run(json!({ "action": "wait", "job_id": "bg-1", "wait_secs": 5 }))
            .await
            .unwrap();
        assert!(waited.contains("exit status: 0"), "{waited}");
        assert!(
            waited.contains("step1") && waited.contains("step2"),
            "{waited}"
        );

        let listed = tool.run(json!({ "action": "list" })).await.unwrap();
        assert!(
            listed.contains("bg-1") && listed.contains("exit status: 0"),
            "{listed}"
        );

        // Long-running job can be inspected while running and killed cleanly.
        let started2 = mgr
            .spawn_bash(None, "echo alive; sleep 30", &[], None)
            .await
            .unwrap();
        assert!(started2.contains("bg-2"), "{started2}");

        tokio::time::sleep(Duration::from_millis(150)).await;
        let status = tool
            .run(json!({ "action": "status", "job_id": "bg-2" }))
            .await
            .unwrap();
        assert!(
            status.contains("running") && status.contains("alive"),
            "{status}"
        );

        let killed = tool
            .run(json!({ "action": "kill", "job_id": "bg-2" }))
            .await
            .unwrap();
        assert!(
            killed.contains("signal") || killed.contains("killed"),
            "{killed}"
        );

        // Blank commands are rejected in background mode just like foreground bash.
        let blank_err = mgr.spawn_bash(None, "   ", &[], None).await.unwrap_err();
        assert!(
            matches!(blank_err, ToolError::InvalidInput(_)),
            "{blank_err:?}"
        );
    }

    #[test]
    fn read_log_tail_seeks_bounded_tail_without_splitting_utf8() {
        use std::io::Write;
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        // Prefix 1 ASCII byte so `total - 256` lands mid-character inside a 4-byte emoji.
        let chunk = format!("a{}", "🦫".repeat(500)); // 2001 bytes
        tmp.write_all(chunk.as_bytes()).unwrap();
        tmp.flush().unwrap();

        let tail = read_log_tail(tmp.path(), 256);
        assert!(tail.starts_with('['), "{tail}");
        assert!(tail.contains("earlier bytes omitted]"), "{tail}");
        assert!(
            !tail.contains('\u{FFFD}'),
            "must not corrupt UTF-8 boundary: {tail}"
        );
        assert!(tail.ends_with("🦫"), "{tail}");
    }

    #[tokio::test]
    async fn list_jobs_orders_numerically_past_ten() {
        let mgr = BackgroundJobManager::new();
        for i in 1..=10 {
            mgr.spawn_bash(None, &format!("echo job-{i}"), &[], None)
                .await
                .unwrap();
        }
        let tool = BashJobTool::boxed(mgr);
        let listed = tool.run(json!({ "action": "list" })).await.unwrap();
        let bg2_pos = listed.find("bg-2 ").expect("bg-2 in list");
        let bg10_pos = listed.find("bg-10 ").expect("bg-10 in list");
        assert!(
            bg2_pos < bg10_pos,
            "bg-2 must sort before bg-10, got:\n{listed}"
        );
    }
}
