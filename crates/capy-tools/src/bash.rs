use super::bg_jobs::{BackgroundJobManager, resolve_command_timeout};
use super::exec::exec_command_sandboxed;
use super::{Tool, ToolError, ToolFuture, Typed, TypedTool};
use capy_core::sandbox::SandboxRuntime;
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

pub struct BashTool {
    timeout: Duration,
    cwd: Option<PathBuf>,
    sandbox: Option<Arc<SandboxRuntime>>,
    extra_env: Vec<(String, String)>,
    bg_jobs: BackgroundJobManager,
}

impl BashTool {
    pub fn boxed(timeout: Duration) -> Box<dyn Tool> {
        Self::boxed_with_description(
            timeout,
            capy_core::prompts::render_default_tool("bash", timeout.as_secs()),
        )
    }

    pub fn boxed_with_description(
        timeout: Duration,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "bash",
            description,
            BashTool {
                timeout,
                cwd: None,
                sandbox: None,
                extra_env: Vec::new(),
                bg_jobs: BackgroundJobManager::new(),
            },
        ))
    }

    pub fn boxed_in_dir(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Self::boxed_in_dir_with_bg(cwd, timeout, description, BackgroundJobManager::new())
    }

    pub fn boxed_in_dir_with_bg(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
        bg_jobs: BackgroundJobManager,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "bash",
            description,
            BashTool {
                timeout,
                cwd: Some(cwd),
                sandbox: None,
                extra_env: Vec::new(),
                bg_jobs,
            },
        ))
    }

    pub fn boxed_in_dir_sandboxed(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
        sandbox: Arc<SandboxRuntime>,
    ) -> Box<dyn Tool> {
        Self::boxed_in_dir_sandboxed_with_env(cwd, timeout, description, sandbox, Vec::new())
    }

    pub fn boxed_in_dir_sandboxed_with_env(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
        sandbox: Arc<SandboxRuntime>,
        extra_env: Vec<(String, String)>,
    ) -> Box<dyn Tool> {
        Self::boxed_in_dir_sandboxed_with_env_and_bg(
            cwd,
            timeout,
            description,
            sandbox,
            extra_env,
            BackgroundJobManager::new(),
        )
    }

    pub fn boxed_in_dir_sandboxed_with_env_and_bg(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
        sandbox: Arc<SandboxRuntime>,
        extra_env: Vec<(String, String)>,
        bg_jobs: BackgroundJobManager,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "bash",
            description,
            BashTool {
                timeout,
                cwd: Some(cwd),
                sandbox: Some(sandbox),
                extra_env,
                bg_jobs,
            },
        ))
    }
}

impl TypedTool for BashTool {
    type Input = BashArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            if input.background.unwrap_or(false) {
                return self
                    .bg_jobs
                    .spawn_bash(
                        self.cwd.as_deref(),
                        &input.command,
                        &self.extra_env,
                        self.sandbox.as_deref(),
                    )
                    .await;
            }
            let timeout = resolve_command_timeout(self.timeout, input.timeout_secs)?;
            run_command_in(
                self.cwd.as_deref(),
                &input.command,
                &self.extra_env,
                timeout,
                self.sandbox.as_deref(),
            )
            .await
        })
    }

    // The command itself is what the user approves.
    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        // never ask the user to approve a blank command
        if input.command.trim().is_empty() {
            return Err(ToolError::InvalidInput(
                "bash needs a non-empty command".into(),
            ));
        }
        if input.background.unwrap_or(false) {
            Ok(format!("[background] {}", input.command))
        } else {
            Ok(input.command.clone())
        }
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct BashArgs {
    /// Command to run in the project root
    command: String,
    /// Optional per-command timeout in seconds (default: tool timeout; max 600)
    #[schemars(range(min = 1, max = 600))]
    timeout_secs: Option<u64>,
    /// Set true to launch in the background and monitor/stop via `bash_job`
    background: Option<bool>,
}

#[cfg(test)]
async fn run_command(cmd: &str, timeout: Duration) -> Result<String, ToolError> {
    run_command_in(None, cmd, &[], timeout, None).await
}

async fn run_command_in(
    cwd: Option<&Path>,
    cmd: &str,
    extra_env: &[(String, String)],
    timeout: Duration,
    sandbox: Option<&SandboxRuntime>,
) -> Result<String, ToolError> {
    let args = ["-c".to_string(), cmd.to_string()];
    // Freeform `bash` commands never match `allow_network_for` rules (prevents shell chaining).
    exec_command_sandboxed(cwd, "bash", &args, extra_env, timeout, sandbox, false).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{bash, model_sees};
    use serde_json::json;

    #[test]
    fn bash_description_reports_its_timeout() {
        let spec = BashTool::boxed(Duration::from_secs(7)).spec();
        assert!(
            spec.description.contains("after 7 seconds"),
            "{}",
            spec.description
        );
    }

    #[tokio::test]
    async fn run_command_echo_hi() {
        let out = model_sees(&*bash(), json!({ "command": "echo hi" })).await;
        assert!(out.contains("exit status: 0"), "{out}");
        assert!(out.contains("hi"), "stdout missing hi: {out}");
    }

    #[tokio::test]
    async fn run_command_exit_3() {
        let out = model_sees(&*bash(), json!({ "command": "exit 3" })).await;
        assert!(out.contains("exit status: 3"), "{out}");
    }

    // generous: bash can be slow to start when many tests spawn it at once
    const ENOUGH: Duration = Duration::from_secs(5);

    #[tokio::test]
    async fn failing_command_shows_stdout_stderr_and_code() {
        let out = run_command("echo partial; echo oops >&2; exit 3", ENOUGH)
            .await
            .unwrap();
        assert!(out.contains("exit status: 3"), "{out}");
        assert!(out.contains("partial"), "stdout lost on failure: {out}");
        assert!(out.contains("oops"), "stderr lost: {out}");
    }

    #[tokio::test]
    async fn signal_killed_command_is_reported() {
        // code() is None here; the model still needs to see something
        let out = run_command("kill -9 $$", ENOUGH).await.unwrap();
        assert!(out.contains("signal"), "{out}");
    }

    #[tokio::test]
    async fn slow_command_times_out_quickly() {
        let start = std::time::Instant::now();
        let err = run_command("sleep 5", Duration::from_millis(200))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("timed out") && msg.contains("200ms"), "{msg}");
        assert!(msg.contains("partly run"), "{msg}");
        assert!(start.elapsed() < Duration::from_secs(2), "waited for sleep");
    }

    // kill_on_drop: without it, bash keeps running after the timeout and touches the file.
    #[tokio::test]
    async fn timed_out_command_is_killed() {
        let marker = format!("target/capy_killed_{}", std::process::id());
        let cmd = format!("sleep 0.5; touch {marker}");
        assert!(run_command(&cmd, Duration::from_millis(100)).await.is_err());
        tokio::time::sleep(Duration::from_millis(800)).await;
        let survived = std::path::Path::new(&marker).exists();
        std::fs::remove_file(&marker).ok();
        assert!(!survived, "command kept running after the timeout");
    }

    // Process-group kill: without it, nested subshells survive after bash is killed.
    #[tokio::test]
    async fn timed_out_command_kills_nested_subshells() {
        let marker = format!("target/capy_killed_subshell_{}", std::process::id());
        std::fs::remove_file(&marker).ok();
        let cmd = format!("sh -c 'sleep 0.5; touch {marker}'");
        assert!(run_command(&cmd, Duration::from_millis(100)).await.is_err());
        tokio::time::sleep(Duration::from_millis(800)).await;
        let survived = std::path::Path::new(&marker).exists();
        std::fs::remove_file(&marker).ok();
        assert!(!survived, "nested subshell survived after the timeout");
    }

    // Stdio::null: `cat` with no file reads stdin; inherited stdin would hang to the timeout.
    #[tokio::test]
    async fn command_gets_no_stdin() {
        let out = run_command("cat", ENOUGH).await.unwrap();
        assert!(out.contains("exit status: 0"), "{out}");
    }

    #[tokio::test]
    async fn runs_in_the_project_root() {
        let out = run_command("pwd", ENOUGH).await.unwrap();
        assert!(out.contains(env!("CARGO_MANIFEST_DIR")), "{out}");
    }

    #[tokio::test]
    async fn non_utf8_output_is_not_an_error() {
        let out = run_command(r"printf '\xff\xfe'", ENOUGH).await.unwrap();
        assert!(out.contains("exit status: 0"), "{out}");
    }

    #[test]
    fn blank_command_is_err_in_preview() {
        for cmd in ["", "   ", "\n\t"] {
            let res = bash().preview(&json!({ "command": cmd }));
            assert!(res.is_err(), "{cmd:?}: {res:?}");
        }
    }

    #[tokio::test]
    async fn huge_output_is_truncated() {
        // 200 KB is past both the cap and the pipe buffer: finishing at all
        // proves read_capped keeps draining
        let out = run_command("head -c 200000 /dev/zero | tr '\\0' a", ENOUGH)
            .await
            .unwrap();
        assert!(out.len() < 40_000, "not truncated: {}", out.len());
        assert!(
            out.contains("200000 bytes total"),
            "{}",
            &out[out.len() - 80..]
        );
        assert!(out.contains("[truncated"), "{}", &out[out.len() - 80..]);
        assert!(out.starts_with("exit status: 0"), "exit code cut off");
    }

    #[tokio::test]
    async fn big_stderr_does_not_hide_stdout() {
        let cmd = "head -c 200000 /dev/zero | tr '\\0' w >&2; echo RESULT";
        let out = run_command(cmd, ENOUGH).await.unwrap();
        assert!(out.contains("RESULT"), "stdout lost behind stderr");
    }

    #[tokio::test]
    async fn leading_indentation_is_kept() {
        let out = run_command("printf '    indented\\n'", ENOUGH)
            .await
            .unwrap();
        assert!(out.contains("\n    indented"), "{out:?}");
    }

    #[tokio::test]
    async fn boxed_in_dir_runs_command_inside_target_directory() {
        let tree = crate::tests::TempTree::new("bash_boxed_in_dir");
        let tool = BashTool::boxed_in_dir(tree.root.clone(), ENOUGH, "bash");
        let out = tool.run(json!({ "command": "pwd" })).await.unwrap();
        let expected = tree.root.to_string_lossy();
        assert!(
            out.contains(expected.as_ref()),
            "expected pwd in {expected}, got: {out}"
        );
    }

    #[tokio::test]
    async fn timeout_secs_override_extends_default_timeout() {
        let short = BashTool::boxed(Duration::from_millis(150));
        let err = short
            .run(json!({ "command": "sleep 0.4; echo done" }))
            .await;
        assert!(err.is_err(), "default 150ms timeout should kill sleep 0.4");

        let ok = short
            .run(json!({ "command": "sleep 0.4; echo done", "timeout_secs": 3 }))
            .await
            .expect("timeout_secs=3 should allow sleep 0.4 to finish");
        assert!(ok.contains("done"), "{ok}");
    }

    #[tokio::test]
    async fn background_flag_spawns_job_accessible_via_bash_job() {
        let mgr = BackgroundJobManager::new();
        let tree = crate::tests::TempTree::new("bash_bg");
        let sandbox = Arc::new(
            capy_core::sandbox::SandboxRuntime::passthrough(
                &tree.root,
                capy_core::sandbox::SandboxStatus::Disabled {
                    reason: "test".into(),
                },
            )
            .unwrap(),
        );
        let bash_tool = BashTool::boxed_in_dir_sandboxed_with_env_and_bg(
            tree.root.clone(),
            ENOUGH,
            "bash",
            sandbox,
            Vec::new(),
            mgr.clone(),
        );
        let job_tool = crate::BashJobTool::boxed(mgr);

        let started = bash_tool
            .run(json!({ "command": "echo bg_ok", "background": true }))
            .await
            .unwrap();
        assert!(started.contains("bg-1"), "{started}");

        let waited = job_tool
            .run(json!({ "action": "wait", "job_id": "bg-1", "wait_secs": 5 }))
            .await
            .unwrap();
        assert!(waited.contains("exit status: 0"), "{waited}");
        assert!(waited.contains("bg_ok"), "{waited}");
    }
}
