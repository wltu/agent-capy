use super::exec::{
    ProcessGroupGuard, STRIPPED_ENV_VARS, SandboxedLaunch, prepare_sandboxed_launch,
};
use super::{READ_LIMIT, Tool, ToolError, ToolFuture, Typed, TypedTool};
use capy_core::sandbox::SandboxRuntime;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Upper bound for per-call `timeout_secs` overrides on `bash` and `run` (10 minutes).
pub const MAX_COMMAND_TIMEOUT_SECS: u64 = 600;
/// Maximum number of concurrent running background jobs per session.
const MAX_RUNNING_BG_JOBS: usize = 16;
/// Maximum total jobs retained in memory (oldest finished jobs are evicted beyond this cap).
const MAX_RETAINED_BG_JOBS: usize = 32;
/// Hard ceiling for `execute_direct`-backed background jobs (cgroups / MicroVM).
const MAX_DIRECT_BG_TIMEOUT: Duration = Duration::from_secs(3600);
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

enum BgRunner {
    Child {
        child: tokio::process::Child,
        group: ProcessGroupGuard,
    },
    Direct {
        handle: tokio::task::JoinHandle<String>,
        done_label: Arc<Mutex<Option<String>>>,
    },
}

struct BgJobState {
    seq: u64,
    id: String,
    command: String,
    pid: u32,
    started_at: Instant,
    runner: BgRunner,
    finished_status: Option<String>,
    log_file: tempfile::NamedTempFile,
    _private_tmp: Option<tempfile::TempDir>,
}

impl BgJobState {
    fn record_finished(&mut self, label: String) {
        self.finished_status = Some(label);
        self._private_tmp = None;
        if let BgRunner::Child { group, .. } = &mut self.runner {
            group.disarm();
        }
    }

    fn poll_status(&mut self) -> Option<&str> {
        if self.finished_status.is_some() {
            return self.finished_status.as_deref();
        }
        let finished = match &mut self.runner {
            BgRunner::Child { child, .. } => {
                child.try_wait().ok().flatten().map(format_exit_status)
            }
            BgRunner::Direct { handle, done_label } => {
                let recorded = done_label.lock().ok().and_then(|g| g.clone());
                recorded.or_else(|| handle.is_finished().then(|| "terminated".to_string()))
            }
        };
        if let Some(label) = finished {
            self.record_finished(label);
        }
        self.finished_status.as_deref()
    }

    fn status_label(&mut self) -> String {
        self.poll_status().unwrap_or("running").to_string()
    }

    fn kill_sync(&mut self) {
        match &mut self.runner {
            BgRunner::Child { child, group } => {
                group.kill_now();
                let _ = child.start_kill();
            }
            BgRunner::Direct { handle, .. } => {
                handle.abort();
            }
        }
        self._private_tmp = None;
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
                    state.kill_sync();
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

    /// Terminates all active background jobs tracked by this manager (used when a
    /// sub-agent finishes or a session resets).
    pub async fn kill_all(&self) {
        let jobs: Vec<Arc<tokio::sync::Mutex<BgJobState>>> = {
            let mut map = self.inner.jobs.lock().expect("bg jobs lock");
            map.drain().map(|(_, v)| v).collect()
        };
        for job_arc in jobs {
            let mut st = job_arc.lock().await;
            if st.poll_status().is_none() {
                st.kill_sync();
                if let BgRunner::Child { child, .. } = &mut st.runner {
                    let _ = tokio::time::timeout(Duration::from_secs(1), child.wait()).await;
                }
            }
        }
    }

    pub async fn spawn_bash(
        &self,
        cwd: Option<&Path>,
        cmd: &str,
        extra_env: &[(String, String)],
        sandbox: Option<Arc<SandboxRuntime>>,
    ) -> Result<String, ToolError> {
        if cmd.trim().is_empty() {
            return Err(ToolError::InvalidInput(
                "bash needs a non-empty command".into(),
            ));
        }

        // Count running jobs and collect finished ones for bounded retention eviction.
        let snapshot: Vec<(String, Arc<tokio::sync::Mutex<BgJobState>>)> = {
            let map = self.inner.jobs.lock().expect("bg jobs lock");
            map.iter()
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect()
        };
        let mut running = 0usize;
        let mut finished: Vec<(u64, String)> = Vec::new();
        for (id, job) in snapshot {
            let mut st = job.lock().await;
            if st.poll_status().is_none() {
                running += 1;
            } else {
                finished.push((st.seq, id));
            }
        }
        if running >= MAX_RUNNING_BG_JOBS {
            return Err(ToolError::InvalidInput(format!(
                "too many running background jobs ({running}/{MAX_RUNNING_BG_JOBS}); \
                 wait for or kill an existing job with `bash_job` first"
            )));
        }
        if running + finished.len() >= MAX_RETAINED_BG_JOBS && !finished.is_empty() {
            finished.sort_by_key(|(seq, _)| *seq);
            let to_evict = (running + finished.len() + 1).saturating_sub(MAX_RETAINED_BG_JOBS);
            let mut map = self.inner.jobs.lock().expect("bg jobs lock");
            for (_, id) in finished.into_iter().take(to_evict) {
                map.remove(&id);
            }
        }

        let log_file = tempfile::Builder::new()
            .prefix("capy-bg-")
            .suffix(".log")
            .tempfile()
            .map_err(|e| ToolError::io("failed to create background job log file", e))?;
        let log_path_display = log_file.path().display().to_string();

        let args = vec!["-c".to_string(), cmd.to_string()];
        let (pid, runner, private_tmp) = match sandbox {
            Some(rt) => {
                let policy = rt.policy_for_command("bash", &args, false);
                match prepare_sandboxed_launch(
                    cwd,
                    "bash",
                    &args,
                    extra_env,
                    MAX_DIRECT_BG_TIMEOUT,
                    rt.sandbox(),
                    &policy,
                )? {
                    SandboxedLaunch::Direct { req, private_tmp } => {
                        let done_label = Arc::new(Mutex::new(None));
                        let done_clone = Arc::clone(&done_label);
                        let mut writer = log_file.as_file().try_clone().map_err(|e| {
                            ToolError::io("failed to clone background job log handle", e)
                        })?;
                        let handle = tokio::spawn(async move {
                            let label = match rt.sandbox().execute_direct(req) {
                                Some(fut) => match fut.await {
                                    Ok(raw) => {
                                        let _ = writer.write_all(&raw.stdout);
                                        if !raw.stderr.is_empty() {
                                            if !raw.stdout.is_empty()
                                                && !raw.stdout.ends_with(b"\n")
                                            {
                                                let _ = writer.write_all(b"\n");
                                            }
                                            let _ = writer.write_all(&raw.stderr);
                                        }
                                        let _ = writer.flush();
                                        if raw.timed_out {
                                            "timed out".to_string()
                                        } else if let Some(code) = raw.exit_code {
                                            format!("exit status: {code}")
                                        } else if let Some(sig) = raw.signal {
                                            format!("terminated by signal {sig}")
                                        } else {
                                            "terminated".to_string()
                                        }
                                    }
                                    Err(err) => {
                                        let _ = writeln!(writer, "sandbox error: {err}");
                                        let _ = writer.flush();
                                        format!("sandbox error: {err}")
                                    }
                                },
                                None => "sandbox unavailable".to_string(),
                            };
                            if let Ok(mut guard) = done_clone.lock() {
                                *guard = Some(label.clone());
                            }
                            label
                        });
                        (
                            0u32,
                            BgRunner::Direct { handle, done_label },
                            Some(private_tmp),
                        )
                    }
                    SandboxedLaunch::Command {
                        mut command,
                        private_tmp,
                        ..
                    } => {
                        // Clone one shared file handle so stdout and stderr share a single offset.
                        let stdout_handle = log_file.as_file().try_clone().map_err(|e| {
                            ToolError::io("failed to clone background job log for stdout", e)
                        })?;
                        let stderr_handle = stdout_handle.try_clone().map_err(|e| {
                            ToolError::io("failed to clone background job log for stderr", e)
                        })?;
                        if let Some(dir) = cwd {
                            command.current_dir(dir);
                        }
                        command
                            .stdin(Stdio::null())
                            .stdout(Stdio::from(stdout_handle))
                            .stderr(Stdio::from(stderr_handle))
                            .kill_on_drop(true);
                        let child = command.spawn().map_err(|e| {
                            ToolError::io("failed to start background bash command", e)
                        })?;
                        let pid = child.id().unwrap_or(0);
                        let group = ProcessGroupGuard::new(child.id());
                        (pid, BgRunner::Child { child, group }, private_tmp)
                    }
                }
            }
            None => {
                let mut command = tokio::process::Command::new("bash");
                command.args(&args);
                for var in STRIPPED_ENV_VARS {
                    command.env_remove(var);
                }
                for (k, v) in extra_env {
                    if !STRIPPED_ENV_VARS.iter().any(|s| s.eq_ignore_ascii_case(k)) {
                        command.env(k, v);
                    }
                }
                // Clone one shared file handle so stdout and stderr share a single offset.
                let stdout_handle = log_file.as_file().try_clone().map_err(|e| {
                    ToolError::io("failed to clone background job log for stdout", e)
                })?;
                let stderr_handle = stdout_handle.try_clone().map_err(|e| {
                    ToolError::io("failed to clone background job log for stderr", e)
                })?;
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
                (pid, BgRunner::Child { child, group }, None)
            }
        };

        let seq = self.inner.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("bg-{seq}");

        let state = BgJobState {
            seq,
            id: id.clone(),
            command: cmd.to_string(),
            pid,
            started_at: Instant::now(),
            runner,
            finished_status: None,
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
                    if st.poll_status().is_none() {
                        match &mut st.runner {
                            BgRunner::Child { child, .. } => {
                                if let Ok(Ok(exit)) = tokio::time::timeout(
                                    Duration::from_secs(wait_secs),
                                    child.wait(),
                                )
                                .await
                                {
                                    st.record_finished(format_exit_status(exit));
                                }
                            }
                            BgRunner::Direct { handle, .. } => {
                                if let Ok(res) =
                                    tokio::time::timeout(Duration::from_secs(wait_secs), handle)
                                        .await
                                {
                                    let label = res.unwrap_or_else(|_| "terminated".to_string());
                                    st.record_finished(label);
                                }
                            }
                        }
                    }
                    let status = match &st.finished_status {
                        Some(label) => label.clone(),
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
                        st.kill_sync();
                        if let BgRunner::Child { child, .. } = &mut st.runner
                            && let Ok(Ok(exit)) =
                                tokio::time::timeout(Duration::from_secs(2), child.wait()).await
                        {
                            st.record_finished(format_exit_status(exit));
                        } else {
                            st.record_finished("killed".into());
                        }
                    }
                    let status = st
                        .finished_status
                        .clone()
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

    #[tokio::test]
    async fn background_job_preserves_stdout_and_stderr_without_overwriting() {
        let mgr = BackgroundJobManager::new();
        let tool = BashJobTool::boxed(mgr.clone());

        mgr.spawn_bash(
            None,
            "echo STDOUT_LINE_12345; echo ERR_LINE >&2; echo AFTER_ERR",
            &[],
            None,
        )
        .await
        .unwrap();
        let waited = tool
            .run(json!({ "action": "wait", "job_id": "bg-1", "wait_secs": 5 }))
            .await
            .unwrap();
        assert!(waited.contains("STDOUT_LINE_12345"), "{waited}");
        assert!(waited.contains("ERR_LINE"), "{waited}");
        assert!(waited.contains("AFTER_ERR"), "{waited}");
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
