use super::ToolError;
use std::collections::VecDeque;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};

const HEAD_BYTES: usize = 4_000;
const TAIL_BYTES: usize = 6_000;

struct ProcessGroupGuard {
    #[cfg(unix)]
    pgid: Option<libc::pid_t>,
}

impl ProcessGroupGuard {
    fn new(#[cfg_attr(not(unix), allow(unused_variables))] pid: Option<u32>) -> Self {
        #[cfg(unix)]
        let pgid = pid
            .and_then(|p| libc::pid_t::try_from(p).ok())
            .filter(|&p| p > 1);
        Self {
            #[cfg(unix)]
            pgid,
        }
    }

    fn kill_now(&mut self) {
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

/// Cloud LLM API keys stripped from tool subprocesses so commands run in
/// untrusted repositories cannot read credentials exported for `capy`.
const STRIPPED_ENV_VARS: &[&str] = &["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"];

fn build_command(program: &str, args: &[String]) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(program);
    for var in STRIPPED_ENV_VARS {
        command.env_remove(var);
    }
    command
        .args(args)
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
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
        text
    }
}

/// Runs `program` with `args` (no shell) inside `cwd`, enforcing process-group
/// timeout kill, secret env stripping, and head-and-tail output truncation.
pub async fn exec_in_dir(
    cwd: &Path,
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<ExecOutput, ToolError> {
    exec_with_cwd(Some(cwd), program, args, timeout).await
}

#[cfg(test)]
pub(super) async fn exec_command(
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<String, ToolError> {
    exec_command_in(None, program, args, timeout).await
}

pub(super) async fn exec_command_in(
    cwd: Option<&Path>,
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<String, ToolError> {
    exec_with_cwd(cwd, program, args, timeout)
        .await
        .map(|out| out.format_for_tool())
}

async fn exec_with_cwd(
    cwd: Option<&Path>,
    program: &str,
    args: &[String],
    timeout: Duration,
) -> Result<ExecOutput, ToolError> {
    let mut command = build_command(program, args);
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
    let outcome = tokio::time::timeout(timeout, async {
        tokio::try_join!(read_capped(stdout), read_capped(stderr), child.wait())
    })
    .await;

    let (out, err, status) = match outcome {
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

    #[cfg(unix)]
    let signal = status.signal();
    #[cfg(not(unix))]
    let signal = None;

    Ok(ExecOutput {
        exit_code: status.code(),
        signal,
        status_display: status.to_string(),
        stdout: out.into_string(),
        stderr: err.into_string(),
    })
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

// Keeps draining past the cap so the child never blocks on a full pipe.
async fn read_capped(mut r: impl AsyncRead + Unpin) -> std::io::Result<CapturedOutput> {
    let mut captured = CapturedOutput::default();
    let mut chunk = [0u8; 8192];
    loop {
        let n = r.read(&mut chunk).await?;
        if n == 0 {
            return Ok(captured);
        }
        captured.push(&chunk[..n]);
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
        let cmd = build_command("echo", &["hi".into()]);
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
}
