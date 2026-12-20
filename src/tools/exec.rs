use super::{READ_LIMIT, ToolError, truncate};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

struct ProcessGroupGuard {
    #[cfg(unix)]
    pgid: Option<i32>,
}

impl ProcessGroupGuard {
    fn new(#[cfg_attr(not(unix), allow(unused_variables))] pid: Option<u32>) -> Self {
        #[cfg(unix)]
        let pgid = pid.and_then(|p| i32::try_from(p).ok()).filter(|&p| p > 1);
        Self {
            #[cfg(unix)]
            pgid,
        }
    }

    fn kill_now(&mut self) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            unsafe extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            const SIGKILL: i32 = 9;
            // Double-check `pgid > 1`: kill(0) hits our own group and kill(-1) hits all user procs.
            if pgid > 1 {
                // ESRCH (process already exited) is expected and safely ignored.
                unsafe {
                    kill(-pgid, SIGKILL);
                }
            }
        }
    }

    fn disarm(&mut self) {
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

pub(super) async fn exec_command(
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<String, ToolError> {
    let mut command = tokio::process::Command::new(program);
    command
        .args(args)
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);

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
    let outcome = tokio::time::timeout(timeout, async {
        tokio::try_join!(read_capped(stdout), read_capped(stderr), child.wait())
    })
    .await;

    let ((out, out_total), (err, err_total), status) = match outcome {
        Ok(Ok(res)) => {
            group.disarm();
            res
        }
        Ok(Err(e)) => {
            group.kill_now();
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(ToolError::io("failed to read command output", e));
        }
        Err(_) => {
            group.kill_now();
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(ToolError::Timeout(timeout));
        }
    };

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
        let marker = format!("target/capy_pg_timeout_{}", std::process::id());
        let _ = std::fs::remove_file(&marker);
        let cmd = format!("(sleep 0.5; touch {marker}) & sleep 5");
        let start = std::time::Instant::now();
        let err = exec_command("bash", &["-c".into(), cmd], Duration::from_millis(150))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
        assert!(start.elapsed() < Duration::from_secs(2));

        tokio::time::sleep(Duration::from_millis(700)).await;
        let survived = std::path::Path::new(&marker).exists();
        let _ = std::fs::remove_file(&marker);
        assert!(!survived, "background grandchild survived timeout");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grandchild_holding_stdout_does_not_hang_timeout() {
        let start = std::time::Instant::now();
        let err = exec_command(
            "bash",
            &["-c".into(), "sleep 30 & echo started".into()],
            Duration::from_millis(200),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "hung waiting for grandchild stdout pipe"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grandchild_killed_on_future_drop() {
        let marker = format!("target/capy_pg_drop_{}", std::process::id());
        let _ = std::fs::remove_file(&marker);
        let cmd = format!("(sleep 0.5; touch {marker}) & sleep 5");
        let args = ["-c".into(), cmd];
        let fut = exec_command("bash", &args, Duration::from_secs(10));
        tokio::select! {
            _ = fut => panic!("command finished before drop timer"),
            _ = tokio::time::sleep(Duration::from_millis(150)) => {}
        }

        tokio::time::sleep(Duration::from_millis(700)).await;
        let survived = std::path::Path::new(&marker).exists();
        let _ = std::fs::remove_file(&marker);
        assert!(!survived, "background grandchild survived future drop");
    }
}
