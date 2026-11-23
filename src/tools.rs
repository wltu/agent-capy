use anyhow::Context;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fmt, time::Duration};
use tokio::io::{AsyncRead, AsyncReadExt};

// Fixed cap (~5k tokens worst case); size from the model's context in Phase 4.
const READ_LIMIT: usize = 10_000;
// read_file loads the whole file, so it refuses anything bigger than this.
const MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

pub struct Registry {
    tools: Vec<Box<dyn Tool>>,
}

impl Registry {
    pub fn new() -> Self {
        Registry { tools: vec![] }
    }

    /// Adds a tool. Order of registration = order in the request's `tools` array.
    pub fn register(&mut self, tool: Box<dyn Tool>) {
        self.tools.push(tool);
    }

    /// The tool whose spec has this name, or None.
    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.name() == name)
            .map(|v| v.as_ref())
    }

    /// Every tool's spec, in registration order (what ollama::build_request takes).
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    /// Tool names, for the "unknown tool" error.
    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name().into()).collect()
    }
}

// What the model sees when its arguments don't fit: the tool, its schema, what it sent.
fn bad_args(spec: &ToolSpec, got: impl fmt::Display) -> String {
    format!("{} expected {}: got {got}", spec.name, spec.parameters)
}

/// The model's raw arguments string as JSON, for `tool`.
pub fn parse_input(tool: &dyn Tool, raw: &str) -> anyhow::Result<Value> {
    serde_json::from_str(raw).with_context(|| bad_args(&tool.spec(), raw))
}

// The input as a tool's args struct.
fn parse_args<T: DeserializeOwned>(spec: &ToolSpec, input: &Value) -> anyhow::Result<T> {
    T::deserialize(input).with_context(|| bad_args(spec, input))
}

pub trait Tool: Send + Sync {
    /// The name the model calls it by. `spec().name` uses it, so it's written once.
    fn name(&self) -> &str;
    fn spec(&self) -> ToolSpec;
    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a>;
    /// What the user is asked to approve, or None to run without asking.
    /// An Err here means the input is unusable (nothing to ask about).
    fn preview(&self, input: &Value) -> anyhow::Result<Option<String>>;
}

type ToolFuture<'a> = std::pin::Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send + 'a>>;

pub struct ReadFileTool;

impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name().into(),
            description: "Read a UTF-8 text file from the project and return its contents. \
                          Paths are relative to the project root. Each line starts with its \
                          line number and a tab, which are not part of the file. Output stops \
                          at 10 KB or `limit` lines; when it's cut, it ends with the offset to \
                          continue from."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path relative to the project root" },
                    "offset": { "type": "integer", "minimum": 1, "description": "First line to read, 1-based. Default 1." },
                    "limit": { "type": "integer", "minimum": 1, "description": "Most lines to return. Default: up to the 10 KB cap." }
                },
                "required": ["path"],
            }),
        }
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let args: ReadFileArgs = parse_args(&self.spec(), &input)?;
            read_file(&args.path, args.offset, args.limit).await
        })
    }

    fn preview(&self, _: &Value) -> anyhow::Result<Option<String>> {
        Ok(None)
    }
}

pub struct BashTool {
    timeout: Duration,
}

impl BashTool {
    pub fn new(timeout: Duration) -> Self {
        Self { timeout }
    }
}

impl Tool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name().into(),
            description: format!(
                "Run a command with `bash -c` in the project root. The user approves each \
             command first; a declined command is a normal result. There is no terminal \
             and no stdin, so interactive programs fail: use non-interactive flags such as \
             `git commit -m`, `git --no-pager` and `-y`. Commands are killed after {} \
             seconds. Returns the exit status, then stdout, then stderr; each stream is cut \
             after its first {} KB.",
                self.timeout.as_secs(),
                READ_LIMIT / 1000,
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Command to run in the project root" },
                },
                "required": ["command"]
            }),
        }
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let args: BashArgs = parse_args(&self.spec(), &input)?;
            run_command(&args.command, self.timeout).await
        })
    }

    // The command itself is what the user approves.
    fn preview(&self, input: &Value) -> anyhow::Result<Option<String>> {
        let args: BashArgs = parse_args(&self.spec(), input)?;
        // never ask the user to approve a blank command
        if args.command.trim().is_empty() {
            anyhow::bail!("bash needs a non-empty command");
        }
        Ok(Some(args.command))
    }
}

#[derive(Deserialize)]
struct ReadFileArgs {
    path: String,
    offset: Option<u64>,
    limit: Option<u64>,
}

#[derive(Deserialize)]
struct BashArgs {
    command: String,
}

async fn run_command(cmd: &str, timeout: Duration) -> anyhow::Result<String> {
    let mut child = tokio::process::Command::new("bash")
        .arg("-c")
        .arg(cmd)
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .context("failed to start bash")?;
    // Both streams are set to piped() above, so take() can't return None.
    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");
    let run = async { tokio::try_join!(read_capped(stdout), read_capped(stderr), child.wait()) };
    // on timeout `child` is dropped at return, and kill_on_drop kills bash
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

    // stdout first and each stream capped on its own, so a flood of
    // compiler warnings on stderr can't push the results out
    let mut text = format!("{status}\n");
    for (label, bytes, total) in [("stdout", out, out_total), ("stderr", err, err_total)] {
        let s = truncate(String::from_utf8_lossy(&bytes).into_owned(), total, None);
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

// Returns whole lines from `offset` (1-based), up to `limit` lines or READ_LIMIT
// bytes, from a file inside the project (the cwd).
//
// Design:
// - offset is 1-based, like editors, compiler errors and `grep -n`; 0 is an error.
// - limit counts lines; the byte cap applies too, and whichever hits first wins.
// - Each line is prefixed `N\t` (unpadded, the fewest tokens), so the model can
//   cite lines and pick the next offset. The prefixes count toward the byte cap.
//   An edit tool's old_string must leave them out; its description has to say so.
// - A cut ends with the offset of the first line not shown whole.
// - Past the end is an error that gives the exact line count, which is free
//   because the whole file is in memory.
async fn read_file(path: &str, offset: Option<u64>, limit: Option<u64>) -> anyhow::Result<String> {
    // canonicalize resolves `..` and symlinks, so the prefix check can't be dodged
    let full = tokio::fs::canonicalize(path)
        .await
        .with_context(|| format!("can't open {path}"))?;
    let root = std::env::current_dir()?.canonicalize()?;
    if !full.starts_with(&root) {
        anyhow::bail!(
            "{path} is outside the project; only files under {} can be read",
            root.display()
        );
    }

    // read_file slices lines in memory, so check the size before loading anything
    let size = tokio::fs::metadata(&full)
        .await
        .with_context(|| format!("failed to read file {path}"))?
        .len();
    anyhow::ensure!(
        size <= MAX_FILE_BYTES,
        "{path} is {size} bytes, over read_file's {} MB limit; use bash (head, tail, grep) to look inside it",
        MAX_FILE_BYTES / (1024 * 1024)
    );
    let bytes = tokio::fs::read(&full)
        .await
        .with_context(|| format!("failed to read file {path}"))?;
    let total = bytes.len() as u64;
    let text = String::from_utf8(bytes).map_err(|_| anyhow::anyhow!("{path} is not UTF-8 text"))?;
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let n = lines.len() as u64;

    let start = offset.unwrap_or(1);
    anyhow::ensure!(
        start >= 1,
        "offset must be 1 or more: lines are numbered from 1"
    );
    // an empty file read from line 1 is fine; any other start past the last line isn't
    if start > n && !(start == 1 && n == 0) {
        anyhow::bail!("offset {start} is past the end of {path}, which has {n} lines");
    }
    let end = limit.map_or(n, |l| (start - 1 + l).min(n));

    let mut out = String::new();
    let mut next = (end < n).then_some(end + 1);
    for (i, line) in lines[(start - 1) as usize..end as usize].iter().enumerate() {
        let line = format!("{}\t{line}", start + i as u64);
        if out.len() + line.len() > READ_LIMIT {
            // A single line over the cap is kept cut (truncate trims it), else it
            // would come back empty forever. Either way, continue after what's shown.
            let long = out.is_empty();
            if long {
                out.push_str(&line);
            }
            let after = start + i as u64 + long as u64;
            next = (after <= n).then_some(after);
            break;
        }
        out.push_str(&line);
    }
    Ok(truncate(out, total, next))
}

// Cuts `contents` to READ_LIMIT and appends the notices: what was cut, and the
// `next` line to continue from.
fn truncate(mut contents: String, total: u64, next: Option<u64>) -> String {
    if contents.len() > READ_LIMIT {
        let keep = contents.floor_char_boundary(READ_LIMIT);
        contents.truncate(keep);
        contents.push_str(&format!(
            "\n[truncated: showing the first {keep} of {total} bytes]."
        ));
    }

    if let Some(next) = next {
        contents.push_str(&format!("\n[more: call again with offset={next}]"));
    }

    contents
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bash() -> BashTool {
        BashTool::new(DEFAULT_TIMEOUT)
    }

    // What the model would see from running `tool`: Ok text as-is, Err as its message chain.
    async fn model_sees(tool: &dyn Tool, input: Value) -> String {
        match tool.run(input).await {
            Ok(text) => text,
            Err(e) => format!("{e:#}"),
        }
    }

    #[test]
    fn specs_are_valid_object_schemas() {
        for spec in [ReadFileTool.spec(), bash().spec()] {
            let p = &spec.parameters;
            assert_eq!(p["type"], "object", "{}", spec.name);
            for key in p["required"].as_array().expect("required list") {
                let key = key.as_str().unwrap();
                assert!(
                    p["properties"].get(key).is_some(),
                    "{}: required `{key}` missing from properties",
                    spec.name
                );
            }
        }
    }

    #[test]
    fn bash_description_reports_its_timeout() {
        let spec = BashTool::new(Duration::from_secs(7)).spec();
        assert!(
            spec.description.contains("after 7 seconds"),
            "{}",
            spec.description
        );
    }

    #[test]
    fn only_bash_asks_and_it_shows_the_command() {
        let read = ReadFileTool.preview(&json!({ "path": "Cargo.toml" }));
        assert_eq!(read.unwrap(), None);
        let cmd = bash().preview(&json!({ "command": "ls -la" }));
        assert_eq!(cmd.unwrap().as_deref(), Some("ls -la"));
    }

    #[tokio::test]
    async fn read_file_returns_contents() {
        let out = ReadFileTool
            .run(json!({ "path": "Cargo.toml" }))
            .await
            .unwrap();
        assert!(out.contains("[package]"), "{out}");
    }

    #[tokio::test]
    async fn missing_file_is_err_naming_the_path() {
        let err = ReadFileTool
            .run(json!({ "path": "nope.txt" }))
            .await
            .unwrap_err();
        // The model needs to know which path failed, not just "os error 2".
        assert!(format!("{err:#}").contains("nope.txt"), "{err:#}");
    }

    #[tokio::test]
    async fn bad_arguments_are_err() {
        let err = format!("{:#}", parse_input(&ReadFileTool, "{oops").unwrap_err());
        assert!(err.contains("read_file") && err.contains("path"), "{err}");
        for input in [json!({}), json!({ "path": 7 })] {
            let err = model_sees(&ReadFileTool, input).await;
            assert!(err.contains("read_file") && err.contains("path"), "{err}");
        }
        // bash's args are checked in preview, before the user is asked
        for input in [json!({}), json!({ "command": 7 })] {
            let err = format!("{:#}", bash().preview(&input).unwrap_err());
            assert!(err.contains("bash") && err.contains("command"), "{err}");
        }
    }

    #[tokio::test]
    async fn paths_outside_the_project_are_refused() {
        for path in ["/etc/hosts", "../", "src/../../"] {
            let out = model_sees(&ReadFileTool, json!({ "path": path })).await;
            assert!(out.contains("outside the project"), "{path}: {out}");
        }
    }

    // The reason read_file canonicalizes: a link inside the project that points out.
    #[cfg(unix)]
    #[tokio::test]
    async fn symlink_out_of_the_project_is_refused() {
        let link = format!("target/capy_link_{}", std::process::id());
        std::os::unix::fs::symlink("/etc/hosts", &link).unwrap();
        let out = model_sees(&ReadFileTool, json!({ "path": link })).await;
        std::fs::remove_file(&link).ok();
        assert!(out.contains("outside the project"), "{out}");
    }

    #[tokio::test]
    async fn non_utf8_file_is_err() {
        let path = format!("target/capy_bin_{}.bin", std::process::id());
        std::fs::write(&path, [0xff, 0xfe, 0x00]).unwrap();
        let out = model_sees(&ReadFileTool, json!({ "path": path })).await;
        std::fs::remove_file(&path).ok();
        assert!(out.contains("not UTF-8"), "{out}");
    }

    // Two files whose char boundaries fall on even vs odd bytes, so whatever
    // limit you pick, one of them puts the cut inside a 2-byte "é".
    #[tokio::test]
    async fn large_file_is_truncated_without_panic() {
        for (name, prefix) in [("even", ""), ("odd", "a")] {
            // inside the project (cargo runs tests from the crate root); pid avoids clashes
            let path = format!("target/capy_trunc_{}_{name}.txt", std::process::id());
            let body = format!("{prefix}{}", "é".repeat(500_000)); // ~1 MB
            std::fs::write(&path, &body).unwrap();

            let out = ReadFileTool.run(json!({ "path": path })).await.unwrap();

            assert!(
                out.len() < body.len(),
                "{name}: not truncated. {}",
                out.len()
            );
            assert!(
                out.contains(&format!("of {} bytes", body.len())),
                "{name}: {}",
                &out[out.len() - 80..]
            );
            std::fs::remove_file(&path).ok();
        }
    }

    #[tokio::test]
    async fn run_command_echo_hi() {
        let out = model_sees(&bash(), json!({ "command": "echo hi" })).await;
        assert!(out.contains("exit status: 0"), "{out}");
        assert!(out.contains("hi"), "stdout missing hi: {out}");
    }

    #[tokio::test]
    async fn run_command_exit_3() {
        let out = model_sees(&bash(), json!({ "command": "exit 3" })).await;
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

// read_file's offset (1-based line number) and limit (lines).
#[cfg(test)]
mod offset_limit {
    use super::{ReadFileTool, Tool, read_file};
    use serde_json::json;

    // The `offset=N` a notice tells the model to call with next, if any.
    fn next_offset(out: &str) -> Option<u32> {
        let rest = &out[out.rfind("offset=")? + "offset=".len()..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    }

    // The first 80 chars, so a failure message stays readable.
    fn head(s: &str) -> &str {
        &s[..s.floor_char_boundary(80)]
    }

    // `line 0001 xxxxxxxxxxxxxxxxxxxx\n`: 31 bytes, so 2000 lines is ~62 KB, past the 10 KB cap
    fn line(i: u32) -> String {
        format!("line {i:04} {}\n", "x".repeat(20))
    }

    // line(i) as read_file shows it: with its number and a tab in front.
    fn shown(i: u32) -> String {
        format!("{i}\t{}", line(i))
    }

    // Follows the continue notices from `offset` to the end, checking each line's
    // number, and returns the file text it saw (prefixes and notices removed).
    async fn page_all(path: &str, offset: u64) -> String {
        let (mut text, mut at, mut expect) = (String::new(), Some(offset), offset);
        while let Some(offset) = at {
            let out = read_file(path, Some(offset), None).await.unwrap();
            let body = out.find("\n[").map_or(out.as_str(), |i| &out[..i]);
            for l in body.split_inclusive('\n') {
                let (num, rest) = l.split_once('\t').expect("a numbered line");
                assert_eq!(num, expect.to_string(), "line numbers skip or repeat");
                text.push_str(rest);
                expect += 1;
            }
            at = next_offset(&out).map(u64::from);
        }
        text
    }

    // A file of `n` such lines under target/, removed when the guard drops.
    struct Lines(String);
    impl Lines {
        fn new(name: &str, n: u32) -> Self {
            Self::raw(name, &(1..=n).map(line).collect::<String>())
        }

        // A file with exactly `text`, for byte-exact cases.
        fn raw(name: &str, text: &str) -> Self {
            let path = format!("target/capy_lines_{name}_{}.txt", std::process::id());
            std::fs::write(&path, text).unwrap();
            Lines(path)
        }

        // `0001` + 14 x é + \n = 33 bytes per line, 500 lines (~16 KB): two pages.
        fn utf8(name: &str) -> Self {
            let text: String = (1..=500)
                .map(|i| format!("{i:04}{}\n", "é".repeat(14)))
                .collect();
            Self::raw(name, &text)
        }
    }

    // The last 120 bytes, where the notice is.
    fn tail(s: &str) -> &str {
        &s[s.floor_char_boundary(s.len().saturating_sub(120))..]
    }
    impl Drop for Lines {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    #[tokio::test]
    async fn default_call_reads_the_whole_small_file() {
        let f = Lines::new("default", 100);
        let out = read_file(&f.0, None, None).await.unwrap();
        assert_eq!(out, (1..=100).map(shown).collect::<String>());
    }

    #[tokio::test]
    async fn offset_and_limit_select_exactly_those_lines() {
        let f = Lines::new("select", 2000);
        let out = read_file(&f.0, Some(10), Some(2)).await.unwrap();
        assert!(out.starts_with(&(shown(10) + &shown(11))), "{}", head(&out));
        assert!(
            !out.contains("line 0012 "),
            "more than `limit` lines: {out}"
        );
    }

    // Skipping must not use up the 10 KB budget for the lines returned.
    #[tokio::test]
    async fn offset_past_the_first_10_kb_works() {
        let f = Lines::new("far", 2000);
        let out = read_file(&f.0, Some(500), Some(2)).await.unwrap();
        assert!(
            out.starts_with(&(shown(500) + &shown(501))),
            "{}",
            head(&out)
        );
    }

    // What the model sends after a truncation notice: an offset and no limit.
    #[tokio::test]
    async fn offset_alone_reads_on_to_the_end() {
        let f = Lines::new("alone", 2000);
        let out = read_file(&f.0, Some(1999), None).await.unwrap();
        assert!(
            out.starts_with(&(shown(1999) + &shown(2000))),
            "{}",
            head(&out)
        );
    }

    #[tokio::test]
    async fn a_limit_cut_says_where_to_continue() {
        // 100 lines is 3 KB, under the byte cap, so `limit` is what cuts
        let f = Lines::new("cut", 2000);
        let out = read_file(&f.0, Some(1), Some(100)).await.unwrap();
        assert!(
            out.contains(&shown(100)) && !out.contains("line 0101 "),
            "{}",
            head(&out)
        );
        assert!(
            out.contains("offset=101"),
            "no next offset: {}",
            &out[out.len() - 120..]
        );
    }

    #[tokio::test]
    async fn offset_past_the_end_is_err_with_the_line_count() {
        let f = Lines::new("past", 2000);
        let err = match read_file(&f.0, Some(5000), None).await {
            Ok(out) => panic!("expected an error, got: {}", head(&out)),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("5000") && err.contains("2000"), "{err}");
    }

    // ---- 2.1d red tests: each one is a gap the tests above miss ----

    // Models often count from 0. A panic here would crash capy, not just fail the call.
    #[tokio::test]
    async fn offset_zero_is_handled_not_a_panic() {
        let f = Lines::new("zero", 20);
        match read_file(&f.0, Some(0), Some(2)).await {
            // either treat 0 as the first line...
            Ok(out) => assert!(out.starts_with(&shown(1)), "{}", head(&out)),
            // ...or say offsets are 1-based. Both are fine; choose one.
            Err(e) => assert!(format!("{e:#}").contains("offset"), "{e:#}"),
        }
    }

    // The next offset is offset + limit, which only differs from limit + 1 when offset != 1.
    #[tokio::test]
    async fn limit_notice_points_at_the_next_line_from_any_offset() {
        let f = Lines::new("next", 2000);
        let out = read_file(&f.0, Some(10), Some(2)).await.unwrap();
        assert_eq!(next_offset(&out), Some(12), "{out}");
    }

    // The plan's off-by-one check: following the notice returns exactly the next line.
    #[tokio::test]
    async fn following_a_byte_cap_notice_returns_the_next_line() {
        let f = Lines::new("follow", 2000);
        let out = read_file(&f.0, Some(100), None).await.unwrap();
        let next = next_offset(&out).expect("a byte-cap cut must say where to continue");
        // every line before `next` was shown whole, and `next` itself was not
        assert!(
            out.contains(&shown(next - 1)),
            "line {} not shown whole",
            next - 1
        );
        assert!(
            !out.contains(&shown(next)),
            "line {next} was shown whole, so it's not next"
        );
        let again = read_file(&f.0, Some(next.into()), Some(1)).await.unwrap();
        assert!(again.starts_with(&shown(next)), "{}", head(&again));
    }

    // Reaching EOF inside `limit` is the end of the file, not a cut.
    #[tokio::test]
    async fn eof_inside_the_limit_has_no_continue_notice() {
        let f = Lines::new("eof", 2000);
        let out = read_file(&f.0, Some(1999), Some(10)).await.unwrap();

        assert!(
            out.starts_with(&(shown(1999) + &shown(2000))),
            "{}",
            head(&out)
        );
        assert_eq!(next_offset(&out), None, "points past EOF: {out}");
    }

    // The model can only use offset and limit if the schema has them and run passes them.
    #[tokio::test]
    async fn the_model_can_pass_offset_and_limit() {
        let props = &ReadFileTool.spec().parameters["properties"];
        assert!(
            props.get("offset").is_some() && props.get("limit").is_some(),
            "{props}"
        );
        let f = Lines::new("wired", 2000);
        let out = ReadFileTool
            .run(json!({ "path": f.0, "offset": 10, "limit": 2 }))
            .await
            .unwrap();
        assert!(out.starts_with(&shown(10)), "{}", head(&out));
    }

    // With no offset, reading starts at line 1, so the next offset counts from 1 too.
    #[tokio::test]
    async fn no_offset_limit_notice_points_past_what_was_shown() {
        let f = Lines::new("nooff_limit", 100);
        let out = read_file(&f.0, None, Some(2)).await.unwrap();

        assert!(out.starts_with(&(shown(1) + &shown(2))), "{}", head(&out));
        assert_eq!(next_offset(&out), Some(3), "{out}");
    }

    // The same promise as following_a_byte_cap_notice_returns_the_next_line, from the default call.
    #[tokio::test]
    async fn no_offset_byte_cap_notice_returns_the_next_line() {
        let f = Lines::new("nooff_cap", 2000);
        let out = read_file(&f.0, None, None).await.unwrap();
        let next = next_offset(&out).expect("a byte-cap cut must say where to continue");

        assert!(
            out.contains(&shown(next - 1)),
            "line {} not shown whole",
            next - 1
        );
        assert!(
            !out.contains(&shown(next)),
            "line {next} was shown whole, so it's not next"
        );
        let again = read_file(&f.0, Some(next.into()), Some(1)).await.unwrap();
        assert!(again.starts_with(&shown(next)), "{}", head(&again));
    }

    // An empty file is a complete read: no panic, no output, nothing to continue.
    #[tokio::test]
    async fn empty_file_reads_as_empty_without_a_notice() {
        let f = Lines::new("empty", 0);
        let out = read_file(&f.0, None, None).await.unwrap();

        assert_eq!(out, "");
    }

    // Paging a multi-byte file by its notices returns every line once, in order.
    #[tokio::test]
    async fn paging_a_multibyte_file_returns_every_line_once() {
        let f = Lines::utf8("utf8");
        let text = std::fs::read_to_string(&f.0).unwrap();

        assert_eq!(page_all(&f.0, 1).await, text);
    }

    // ---- 2.1d review round 2: each one passed by luck of the inputs above ----

    // The same from offset 10: a next offset counted from 1 instead of the offset
    // repeats or skips lines, and page_all's numbering check catches it.
    #[tokio::test]
    async fn paging_from_an_offset_returns_every_later_line_once() {
        let f = Lines::utf8("utf8_off");
        let text = std::fs::read_to_string(&f.0).unwrap();
        let from_10: String = text.split_inclusive('\n').skip(9).collect();

        assert_eq!(page_all(&f.0, 10).await, from_10);
    }

    // A single line over the cap is cut by bytes, and the cut must land on a char
    // boundary: "1\ta" is 3 bytes, so with é (2 bytes) after it the cap falls mid-char.
    #[tokio::test]
    async fn a_long_multibyte_line_is_cut_on_a_char_boundary() {
        let f = Lines::raw("long_utf8", &format!("a{}\nshort\n", "é".repeat(6_000)));

        let out = read_file(&f.0, None, None).await.unwrap();
        assert!(out.contains("[truncated"), "{}", tail(&out));
        assert_eq!(next_offset(&out), Some(2), "{}", tail(&out));
    }

    // A file just over the cap: its last line has to come back on a later page,
    // not vanish.
    #[tokio::test]
    async fn a_file_just_over_the_cap_loses_nothing() {
        let mut text: String = (0..1000).map(|i| format!("{i:09}\n")).collect();
        text.push_str("x\n");
        let f = Lines::raw("just_over", &text);

        assert_eq!(page_all(&f.0, 1).await, text);
    }

    // A line longer than the cap (minified JS) must not send the model back to itself forever.
    #[tokio::test]
    async fn a_line_over_the_cap_points_past_itself() {
        let f = Lines::raw("long", &format!("{}\nshort\n", "x".repeat(20_000)));

        let out = read_file(&f.0, None, None).await.unwrap();
        assert!(out.contains("[truncated"), "{}", tail(&out));
        assert_eq!(next_offset(&out), Some(2), "{}", tail(&out));
        let again = read_file(&f.0, Some(2), None).await.unwrap();
        assert_eq!(again, "2\tshort\n");
    }

    // One past the last line is past the end, like any larger offset. An empty Ok
    // reads to the model as an empty file.
    #[tokio::test]
    async fn offset_one_past_the_last_line_is_err() {
        let f = Lines::new("one_past", 2000);
        let err = match read_file(&f.0, Some(2001), None).await {
            Ok(out) => panic!("expected an error, got: {:?}", head(&out)),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("2001") && err.contains("2000"), "{err}");
    }

    // A file over MAX_FILE_BYTES is refused before it's loaded, with a way forward.
    #[tokio::test]
    async fn a_file_over_the_size_limit_is_err_before_reading() {
        let f = Lines::raw("huge", "");
        // sparse: set_len makes the file big without writing the bytes
        std::fs::File::options()
            .write(true)
            .open(&f.0)
            .unwrap()
            .set_len(super::MAX_FILE_BYTES + 1)
            .unwrap();
        let err = match read_file(&f.0, None, None).await {
            Ok(out) => panic!("expected an error, got {} bytes", out.len()),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("MB limit") && err.contains("bash"), "{err}");
    }
}
