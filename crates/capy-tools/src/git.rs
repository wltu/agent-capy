use crate::exec::{ProcessGroupGuard, STRIPPED_ENV_VARS};
use capy_core::tool::ToolError;
use std::ffi::OsStr;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

pub const DEFAULT_GIT_TIMEOUT: Duration = Duration::from_secs(15);

/// Ephemeral `.capy/` runtime paths excluded from commits, diffs, fingerprints, and checkpoints.
pub const EPHEMERAL_CAPY_REL_PATHS: &[&str] = &[
    ".capy/handoff.json",
    ".capy/sprints",
    ".capy/run.json",
    ".capy/reports",
    ".capy/checkpoints",
];

/// Git `:(exclude)<path>` pathspecs for [`EPHEMERAL_CAPY_REL_PATHS`].
pub const EPHEMERAL_CAPY_GIT_EXCLUDES: &[&str] = &[
    ":(exclude).capy/handoff.json",
    ":(exclude).capy/sprints",
    ":(exclude).capy/run.json",
    ":(exclude).capy/reports",
    ":(exclude).capy/checkpoints",
];

/// Returns true if a relative path matches or lies inside [`EPHEMERAL_CAPY_REL_PATHS`].
pub fn is_ephemeral_capy_path(rel: &str) -> bool {
    let norm = rel.replace('\\', "/");
    EPHEMERAL_CAPY_REL_PATHS.iter().any(|p| {
        norm == *p
            || norm
                .strip_prefix(p)
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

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

pub fn configure_git_command(cmd: &mut Command, root: &Path, stdin: Stdio) {
    for var in STRIPPED_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.current_dir(root)
        .env("GIT_TERMINAL_PROMPT", "0")
        .kill_on_drop(true)
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    cmd.process_group(0);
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
    configure_git_command(&mut cmd, root, Stdio::null());
    cmd.args(args);
    for &(k, v) in envs {
        if !STRIPPED_ENV_VARS.iter().any(|s| s.eq_ignore_ascii_case(k)) {
            cmd.env(k, v);
        }
    }
    let child = cmd
        .spawn()
        .map_err(|e| ToolError::io("failed to run git", e))?;
    let mut pgid_guard = ProcessGroupGuard::new(child.id());
    let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(res) => {
            pgid_guard.disarm();
            res.map_err(|e| ToolError::io("failed to run git", e))?
        }
        Err(_) => {
            pgid_guard.kill_now();
            return Err(ToolError::Timeout(timeout));
        }
    };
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
    configure_git_command(&mut cmd, root, Stdio::piped());
    cmd.args(args);
    let mut child = cmd
        .spawn()
        .map_err(|e| ToolError::io(format!("failed to spawn git {}", args.join(" ")), e))?;
    let mut pgid_guard = ProcessGroupGuard::new(child.id());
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
    let output = match tokio::time::timeout(timeout, io_fut).await {
        Ok(res) => {
            pgid_guard.disarm();
            res.map_err(|e| ToolError::io(format!("failed to run git {}", args.join(" ")), e))?
        }
        Err(_) => {
            pgid_guard.kill_now();
            return Err(ToolError::Timeout(timeout));
        }
    };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn git_strips_sensitive_env_vars_and_sets_non_interactive_prompt() {
        let dir = tempfile::TempDir::new().unwrap();
        // Attempt to pass a sensitive env var via `envs` and verify it is stripped
        // while GIT_TERMINAL_PROMPT=0 is enforced.
        let out = run_git_with_env(
            dir.path(),
            &[
                "-c",
                "alias.envcheck=!sh -c 'printf \"%s|%s|%s\" \"${ANTHROPIC_API_KEY:-unset}\" \"${SSH_AUTH_SOCK:-unset}\" \"${GIT_TERMINAL_PROMPT:-unset}\"'",
                "envcheck",
            ],
            &[("ANTHROPIC_API_KEY", OsStr::new("sk-ant-leak"))],
            DEFAULT_GIT_TIMEOUT,
        )
        .await
        .unwrap();
        assert!(out.success(), "stderr={}", out.stderr);
        assert_eq!(out.stdout_lossy(), "unset|unset|0");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn git_timeout_kills_spawned_process_group() {
        let dir = tempfile::TempDir::new().unwrap();
        let pid_file = dir.path().join("child.pid");
        let alias = format!(
            "alias.hang=!sh -c 'sleep 30 & echo $! > \"{}\"; wait'",
            pid_file.display()
        );
        let err = run_git_with_env(
            dir.path(),
            &["-c", &alias, "hang"],
            &[],
            Duration::from_millis(250),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");

        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(raw) = std::fs::read_to_string(&pid_file)
            && let Ok(pid) = raw.trim().parse::<libc::pid_t>()
        {
            let alive = unsafe { libc::kill(pid, 0) == 0 };
            assert!(
                !alive,
                "expected timed-out git grandchild {pid} to be killed"
            );
        }
    }
}
