use capy_core::tool::ToolError;
use std::ffi::OsStr;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

pub const DEFAULT_GIT_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug)]
pub struct GitOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

impl GitOutput {
    pub fn success(&self) -> bool {
        self.status.success()
    }

    pub fn stdout_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }
}

/// Runs a git command without `exec_in_dir`'s 10 KB output truncation,
/// enforcing `timeout` and killing the child on drop.
pub async fn run_git_untruncated(
    root: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<GitOutput, ToolError> {
    run_git_with_env(root, args, &[], timeout).await
}

/// Runs a git command with extra environment variables (such as `GIT_INDEX_FILE`),
/// accepting raw `OsStr` arguments (safe for non-UTF-8 paths) without output truncation.
pub async fn run_git_with_env_os<S: AsRef<OsStr>>(
    root: &Path,
    args: &[S],
    envs: &[(&str, &OsStr)],
    timeout: Duration,
) -> Result<GitOutput, ToolError> {
    let mut cmd = Command::new("git");
    cmd.current_dir(root)
        .args(args)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let output = tokio::time::timeout(timeout, cmd.output())
        .await
        .map_err(|_| ToolError::Timeout(timeout))?
        .map_err(|e| ToolError::io("failed to run git", e))?;
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    Ok(GitOutput {
        status: output.status,
        stdout: output.stdout,
        stderr,
    })
}

/// Runs a git command with extra environment variables (such as `GIT_INDEX_FILE`),
/// without output truncation, enforcing `timeout`.
pub async fn run_git_with_env(
    root: &Path,
    args: &[&str],
    envs: &[(&str, &OsStr)],
    timeout: Duration,
) -> Result<GitOutput, ToolError> {
    run_git_with_env_os(root, args, envs, timeout).await
}

/// Runs a git command piping `stdin_bytes` concurrently with draining stdout/stderr
/// inside `timeout`, ignoring `BrokenPipe` if git exits early (e.g. `git apply --check`).
pub async fn run_git_with_stdin(
    root: &Path,
    args: &[&str],
    stdin_bytes: &[u8],
    timeout: Duration,
) -> Result<GitOutput, ToolError> {
    let mut cmd = Command::new("git");
    cmd.current_dir(root)
        .args(args)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| ToolError::io(format!("failed to spawn git {}", args.join(" ")), e))?;
    let mut stdin = child.stdin.take();
    let io_fut = async move {
        let write_fut = async {
            if let Some(mut s) = stdin.take() {
                if let Err(e) = s.write_all(stdin_bytes).await
                    && e.kind() != std::io::ErrorKind::BrokenPipe
                {
                    return Err(e);
                }
                let _ = s.shutdown().await;
            }
            Ok(())
        };
        let (write_res, out_res) = tokio::join!(write_fut, child.wait_with_output());
        let output = out_res?;
        // Only propagate non-BrokenPipe write error if git itself claimed success.
        if output.status.success() {
            write_res?;
        }
        Ok::<_, std::io::Error>(output)
    };
    let output = tokio::time::timeout(timeout, io_fut)
        .await
        .map_err(|_| ToolError::Timeout(timeout))?
        .map_err(|e| ToolError::io(format!("failed to run git {}", args.join(" ")), e))?;
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    Ok(GitOutput {
        status: output.status,
        stdout: output.stdout,
        stderr,
    })
}

/// Returns true if `root` is inside a git working tree.
pub async fn is_git_repo(root: &Path) -> Result<bool, ToolError> {
    let out = run_git_untruncated(
        root,
        &["rev-parse", "--is-inside-work-tree"],
        DEFAULT_GIT_TIMEOUT,
    )
    .await?;
    Ok(out.success() && out.stdout_lossy().trim() == "true")
}
