use super::{READ_LIMIT, Tool, ToolFuture, Typed, TypedTool, truncate};
use anyhow::Context;
use schemars::JsonSchema;
use serde::Deserialize;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

pub struct BashTool {
    timeout: Duration,
}

impl BashTool {
    pub fn boxed(timeout: Duration) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "bash",
            format!(
                "Run a command with `bash -c` in the project root (for builds, tests, git, etc.; \
                 use `glob`, `grep`, and `read_file` for finding or reading files, and `edit_file` \
                 or `write_file` for editing or writing files). The user \
                 approves each command first; a declined command is a normal result. There is no terminal \
             and no stdin, so interactive programs fail: use non-interactive flags such as \
             `git commit -m`, `git --no-pager` and `-y`. Commands are killed after {} \
             seconds. Returns the exit status, then stdout, then stderr; each stream is cut \
             after its first {} KB.",
                timeout.as_secs(),
                READ_LIMIT / 1000,
            ),
            BashTool { timeout },
        ))
    }
}

impl TypedTool for BashTool {
    type Input = BashArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move { run_command(&input.command, self.timeout).await })
    }

    // The command itself is what the user approves.
    fn preview(&self, input: &Self::Input) -> anyhow::Result<Option<String>> {
        // never ask the user to approve a blank command
        if input.command.trim().is_empty() {
            anyhow::bail!("bash needs a non-empty command");
        }
        Ok(Some(input.command.clone()))
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct BashArgs {
    /// Command to run in the project root
    command: String,
}

#[cfg(unix)]
struct KillGroupOnDrop(Option<u32>);

#[cfg(unix)]
impl Drop for KillGroupOnDrop {
    fn drop(&mut self) {
        if let Some(pid) = self.0.take() {
            unsafe extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            const SIGKILL: i32 = 9;
            if let Ok(pgid) = i32::try_from(pid) {
                // Negative PID targets the whole process group started by process_group(0).
                unsafe {
                    kill(-pgid, SIGKILL);
                }
            }
        }
    }
}

async fn run_command(cmd: &str, timeout: Duration) -> anyhow::Result<String> {
    let mut command = tokio::process::Command::new("bash");
    command
        .arg("-c")
        .arg(cmd)
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn().context("failed to start bash")?;
    // Declared after `child` so drop kills the whole process group before `child` is reaped.
    #[cfg(unix)]
    let mut group = KillGroupOnDrop(child.id());

    // Both streams are set to piped() above, so take() can't return None.
    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");
    let run = async { tokio::try_join!(read_capped(stdout), read_capped(stderr), child.wait()) };
    // On timeout or cancel `group` drops first (killing the process group) and then `child`.
    let ((out, out_total), (err, err_total), status) = tokio::time::timeout(timeout, run)
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "command timed out and was killed after {timeout:?}. It may have partly run \
                 (check for changes it made); its output is not shown. Try a faster command, \
                 limit its work (e.g. one test, `head`), or run it in the background."
            )
        })?
        .context("failed to read command output")?;
    #[cfg(unix)]
    {
        group.0 = None;
    }

    // stdout first and each stream capped on its own, so a flood of
    // compiler warnings on stderr can't push the results out
    let mut text = format!("{status}\n");
    for (label, bytes, total) in [("stdout", out, out_total), ("stderr", err, err_total)] {
        let s = truncate(String::from_utf8_lossy(&bytes).into_owned(), total);
        let s = s.trim_end(); // trim_end, not trim: leading indentation matters
        if !s.is_empty() {
            text.push_str(&format!("{label}:\n{s}\n"));
        }
    }
    Ok(text)
}

// Keeps the first READ_LIMIT + 4 bytes (past the cap, so truncate sees the cut) and returns the full
// byte count. It keeps reading past the cap and throws the rest away: if it
// stopped, the child would block on a full pipe and never exit.
async fn read_capped(mut r: impl AsyncRead + Unpin) -> std::io::Result<(Vec<u8>, u64)> {
    let mut kept = Vec::new();
    let mut total: u64 = 0; // u64, not usize: a 32-bit usize overflows at 4 GB
    let mut chunk = [0u8; 8192];
    loop {
        let n = r.read(&mut chunk).await?;
        if n == 0 {
            return Ok((kept, total));
        }
        total += n as u64;
        let room = (READ_LIMIT + 4).saturating_sub(kept.len());
        kept.extend_from_slice(&chunk[..n.min(room)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::tests::{bash, model_sees};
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
        let msg = format!("{err:#}");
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
        assert!(out.len() < 30_000, "not truncated: {}", out.len());
        assert!(
            out.contains("of 200000 bytes"),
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
}
