use super::{READ_LIMIT, ToolError, truncate};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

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
            if let Ok(pgid) = i32::try_from(pid)
                && pgid > 0
            {
                // Negative PID targets the whole process group started by process_group(0).
                unsafe {
                    kill(-pgid, SIGKILL);
                }
            }
        }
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
        .map_err(|_| ToolError::Timeout(timeout))?
        .map_err(|e| ToolError::io("failed to read command output", e))?;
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
