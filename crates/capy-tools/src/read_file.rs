use super::{
    MAX_FILE_BYTES, PathGuard, READ_LIMIT, Tool, ToolError, ToolFuture, Typed, TypedTool, truncate,
};
use schemars::JsonSchema;
use serde::Deserialize;

pub struct ReadFileTool {
    guard: PathGuard,
}

impl ReadFileTool {
    pub fn boxed(guard: PathGuard) -> Box<dyn Tool> {
        Self::boxed_with_description(
            guard,
            capy_core::prompts::render_default_tool("read_file", super::DEFAULT_TIMEOUT.as_secs()),
        )
    }

    pub fn boxed_with_description(
        guard: PathGuard,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new("read_file", description, ReadFileTool { guard }))
    }
}

impl TypedTool for ReadFileTool {
    type Input = ReadFileArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let guard = self.guard.clone();
        Box::pin(async move { read_file_in(&guard, &input.path, input.offset, input.limit).await })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!("read {}", input.path))
    }

    fn is_read_only(&self) -> bool {
        true
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct ReadFileArgs {
    /// Path relative to the project root
    path: String,
    /// First line to read, 1-based. Default 1.
    #[schemars(range(min = 1))]
    offset: Option<u64>,
    /// Most lines to return. Default: up to the 10 KB cap.
    #[schemars(range(min = 1))]
    limit: Option<u64>,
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
// - A cut ends with the lines shown, the file's line count, and the offset of the
//   first line not shown whole.
// - Past the end is an error that gives the exact line count, which is free
//   because the whole file is in memory.
async fn read_file_in(
    guard: &PathGuard,
    path: &str,
    offset: Option<u64>,
    limit: Option<u64>,
) -> Result<String, ToolError> {
    let full = guard.resolve_existing(path)?;

    // read_file slices lines in memory, so check file type and size before loading anything
    let meta = tokio::fs::metadata(&full)
        .await
        .map_err(|e| ToolError::io(format!("failed to read file {path}"), e))?;
    if !meta.is_file() {
        return Err(ToolError::InvalidInput(format!(
            "{path} is not a regular file"
        )));
    }
    let size = meta.len();
    if size > capy_core::media::MAX_IMAGE_BYTES {
        // Peek magic bytes before loading multi-MB files so oversized images fail
        // immediately with the 5 MiB image hint (even when > MAX_FILE_BYTES).
        use tokio::io::AsyncReadExt;
        let mut header = [0u8; 12];
        let mut file = tokio::fs::File::open(&full)
            .await
            .map_err(|e| ToolError::io(format!("failed to read file {path}"), e))?;
        let n = file
            .read(&mut header)
            .await
            .map_err(|e| ToolError::io(format!("failed to read file {path}"), e))?;
        if capy_core::media::detect_image_mime(&header[..n]).is_some() {
            return Err(ToolError::TooLarge {
                path: path.to_string(),
                size,
                limit_mb: capy_core::media::MAX_IMAGE_BYTES / (1024 * 1024),
                hint: "; resize or crop the image before reading it",
            });
        }
    }
    if size > MAX_FILE_BYTES {
        return Err(ToolError::TooLarge {
            path: path.to_string(),
            size,
            limit_mb: MAX_FILE_BYTES / (1024 * 1024),
            hint: "; use bash (head, tail, grep) to look inside it",
        });
    }
    let bytes = tokio::fs::read(&full)
        .await
        .map_err(|e| ToolError::io(format!("failed to read file {path}"), e))?;
    if let Some(mime) = capy_core::media::detect_image_mime(&bytes) {
        let actual_size = bytes.len() as u64;
        if actual_size > capy_core::media::MAX_IMAGE_BYTES {
            return Err(ToolError::TooLarge {
                path: path.to_string(),
                size: actual_size,
                limit_mb: capy_core::media::MAX_IMAGE_BYTES / (1024 * 1024),
                hint: "; resize or crop the image before reading it",
            });
        }
        return Ok(capy_core::media::encode_image_tool_result(
            path, mime, &bytes,
        ));
    }
    let total = bytes.len() as u64;
    let text = String::from_utf8(bytes).map_err(|_| ToolError::NotUtf8(path.to_string()))?;
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let n = lines.len() as u64;

    let start = offset.unwrap_or(1);
    if start < 1 {
        return Err(ToolError::InvalidInput(
            "offset must be 1 or more: lines are numbered from 1".into(),
        ));
    }
    if let Some(l) = limit
        && l < 1
    {
        return Err(ToolError::InvalidInput("limit must be 1 or more".into()));
    }
    // an empty file read from line 1 is fine; any other start past the last line isn't
    if start > n && !(start == 1 && n == 0) {
        return Err(ToolError::InvalidInput(format!(
            "offset {start} is past the end of {path}, which has {n} lines"
        )));
    }
    let end = limit.map_or(n, |l| (start - 1).saturating_add(l).min(n));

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
    let mut out = truncate(out, total);
    // The line count lets the model jump straight to the part it wants (the end,
    // say) instead of paging through everything before it.
    if let Some(next) = next {
        out.push_str(&format!(
            "\n[showing lines {start}-{} of {n}; call again with offset={next}]",
            next - 1
        ));
    }
    Ok(out)
}

#[cfg(test)]
async fn read_file(
    path: &str,
    offset: Option<u64>,
    limit: Option<u64>,
) -> Result<String, ToolError> {
    let guard = PathGuard::default_for(".")?;
    read_file_in(&guard, path, offset, limit).await
}

#[cfg(test)]
mod tests {
    use crate::tests::{model_sees, read};
    use serde_json::json;

    // Pins what the model sees: the schema derived from ReadFileArgs, flattened.
    // A field or doc-comment change shows up here as a diff to accept or fix.
    #[test]
    fn the_model_sees_a_flat_schema_from_the_args_struct() {
        assert_eq!(
            read().spec().parameters,
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path relative to the project root" },
                    "offset": { "type": "integer", "minimum": 1, "description": "First line to read, 1-based. Default 1." },
                    "limit": { "type": "integer", "minimum": 1, "description": "Most lines to return. Default: up to the 10 KB cap." }
                },
                "required": ["path"]
            })
        );
    }

    #[tokio::test]
    async fn read_file_returns_contents() {
        let out = read().run(json!({ "path": "Cargo.toml" })).await.unwrap();
        assert!(out.contains("[package]"), "{out}");
    }

    #[tokio::test]
    async fn missing_file_is_err_naming_the_path() {
        let err = read().run(json!({ "path": "nope.txt" })).await.unwrap_err();
        // The model needs to know which path failed, not just "os error 2".
        assert!(err.to_string().contains("nope.txt"), "{err}");
    }

    #[tokio::test]
    async fn paths_outside_the_project_are_refused() {
        for path in ["/etc/hosts", "../", "src/../../"] {
            let out = model_sees(&*read(), json!({ "path": path })).await;
            assert!(out.contains("outside the project"), "{path}: {out}");
        }
    }

    // The reason read_file canonicalizes: a link inside the project that points out.
    #[cfg(unix)]
    #[tokio::test]
    async fn symlink_out_of_the_project_is_refused() {
        let tree = crate::tests::TempTree::new("rf_link");
        let tool = crate::ReadFileTool::boxed(crate::PathGuard::default_for(&tree.root).unwrap());
        std::os::unix::fs::symlink("/etc/hosts", tree.root.join("escape")).unwrap();
        let out = model_sees(&*tool, json!({ "path": "escape" })).await;
        assert!(out.contains("outside the project"), "{out}");
    }

    #[tokio::test]
    async fn non_utf8_file_is_err() {
        let tree = crate::tests::TempTree::new("rf_bin");
        tree.write("bin.bin", [0xff, 0xfe, 0x00]);
        let tool = crate::ReadFileTool::boxed(crate::PathGuard::default_for(&tree.root).unwrap());
        let out = model_sees(&*tool, json!({ "path": "bin.bin" })).await;
        assert!(out.contains("not UTF-8"), "{out}");
    }

    #[tokio::test]
    async fn image_file_returns_multimodal_envelope() {
        let tree = crate::tests::TempTree::new("rf_png");
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&320u32.to_be_bytes());
        png.extend_from_slice(&240u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        tree.write("diagram.png", &png);

        let tool = crate::ReadFileTool::boxed(crate::PathGuard::default_for(&tree.root).unwrap());
        let out = tool.run(json!({ "path": "diagram.png" })).await.unwrap();
        let parsed = capy_core::media::parse_image_tool_result(&out)
            .expect("read_file should encode PNGs as multimodal image results");
        assert_eq!(parsed.mime_type, "image/png");
        assert_eq!(parsed.width, Some(320));
        assert_eq!(parsed.height, Some(240));
        assert_eq!(parsed.byte_len, png.len());
        assert!(parsed.summary.contains("diagram.png"));
    }

    #[tokio::test]
    async fn oversized_image_file_returns_too_large() {
        let tree = crate::tests::TempTree::new("rf_big_png");
        let mut png = vec![0u8; (capy_core::media::MAX_IMAGE_BYTES as usize) + 16];
        png[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        tree.write("huge.png", &png);

        let tool = crate::ReadFileTool::boxed(crate::PathGuard::default_for(&tree.root).unwrap());
        let err = tool.run(json!({ "path": "huge.png" })).await.unwrap_err();
        assert!(
            matches!(
                err,
                super::ToolError::TooLarge {
                    limit_mb: 5,
                    hint,
                    ..
                } if hint.contains("resize")
            ),
            "{err:?}"
        );

        // Even images larger than MAX_FILE_BYTES (10 MiB) get the 5 MiB image hint.
        let mut giant = vec![0u8; (super::MAX_FILE_BYTES as usize) + 16];
        giant[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        tree.write("giant.png", &giant);
        let err2 = tool.run(json!({ "path": "giant.png" })).await.unwrap_err();
        assert!(
            matches!(
                err2,
                super::ToolError::TooLarge {
                    limit_mb: 5,
                    hint,
                    ..
                } if hint.contains("resize")
            ),
            "{err2:?}"
        );
    }

    // Two files whose char boundaries fall on even vs odd bytes, so whatever
    // limit you pick, one of them puts the cut inside a 2-byte "é".
    #[tokio::test]
    async fn large_file_is_truncated_without_panic() {
        let tree = crate::tests::TempTree::new("rf_trunc");
        let tool = crate::ReadFileTool::boxed(crate::PathGuard::default_for(&tree.root).unwrap());
        for (name, prefix) in [("even", ""), ("odd", "a")] {
            let path = format!("trunc_{name}.txt");
            let body = format!("{prefix}{}", "é".repeat(500_000)); // ~1 MB
            tree.write(&path, &body);

            let out = tool.run(json!({ "path": path })).await.unwrap();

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
        }
    }
}

// read_file's offset (1-based line number) and limit (lines).
#[cfg(test)]
mod offset_limit {
    use super::read_file;
    use crate::tests::read;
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
            let dir = "../../target";
            let _ = std::fs::create_dir_all(dir);
            let path = format!("target/capy_lines_{name}_{}.txt", std::process::id());
            let _ = std::fs::create_dir_all("target");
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
            Err(e) => e.to_string(),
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
            Err(e) => assert!(e.to_string().contains("offset"), "{e}"),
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
        let props = &read().spec().parameters["properties"];
        assert!(
            props.get("offset").is_some() && props.get("limit").is_some(),
            "{props}"
        );
        let f = Lines::new("wired", 2000);
        let out = read()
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
        let f = Lines::raw(
            "long_utf8",
            &format!("a{}\nshort\n", "é".repeat(super::READ_LIMIT)),
        );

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
        let f = Lines::raw(
            "long",
            &format!("{}\nshort\n", "x".repeat(super::READ_LIMIT * 2)),
        );

        let out = read_file(&f.0, None, None).await.unwrap();
        assert!(out.contains("[truncated"), "{}", tail(&out));
        assert_eq!(next_offset(&out), Some(2), "{}", tail(&out));
        let again = read_file(&f.0, Some(2), None).await.unwrap();
        assert_eq!(again, "2\tshort\n");
    }

    // The notice gives the line count, so the model can jump to any part
    // (the end, say) without reading every page before it.
    #[tokio::test]
    async fn a_cut_says_which_lines_were_shown_of_how_many() {
        let f = Lines::new("count", 2000);

        let out = read_file(&f.0, Some(10), Some(2)).await.unwrap();
        assert!(
            out.ends_with("[showing lines 10-11 of 2000; call again with offset=12]"),
            "{}",
            tail(&out)
        );
        let out = read_file(&f.0, None, None).await.unwrap();
        let next = next_offset(&out).unwrap();
        assert!(
            out.contains(&format!("lines 1-{} of 2000;", next - 1)),
            "{}",
            tail(&out)
        );
    }

    // One past the last line is past the end, like any larger offset. An empty Ok
    // reads to the model as an empty file.
    #[tokio::test]
    async fn offset_one_past_the_last_line_is_err() {
        let f = Lines::new("one_past", 2000);
        let err = match read_file(&f.0, Some(2001), None).await {
            Ok(out) => panic!("expected an error, got: {:?}", head(&out)),
            Err(e) => e.to_string(),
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
            Err(e) => {
                assert!(matches!(e, super::ToolError::TooLarge { .. }), "{e:?}");
                e.to_string()
            }
        };
        assert!(err.contains("MB limit") && err.contains("bash"), "{err}");
    }

    #[tokio::test]
    async fn limit_zero_is_err_and_huge_limit_does_not_overflow() {
        let f = Lines::new("limit_edge", 10);
        let err = read_file(&f.0, Some(1), Some(0)).await.unwrap_err();
        assert!(matches!(err, super::ToolError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("limit"), "{err}");

        let out = read_file(&f.0, Some(9), Some(u64::MAX)).await.unwrap();
        assert_eq!(out, shown(9) + &shown(10));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_file_rejects_fifo_without_blocking() {
        let tree = crate::tests::TempTree::new("fifo_reject");
        let pipe_path = tree.root.join("blocking_pipe");
        let c_path = std::ffi::CString::new(pipe_path.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        let guard = super::PathGuard::new(&tree.root, &[]).unwrap();
        let err = super::read_file_in(&guard, "blocking_pipe", None, None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, super::ToolError::InvalidInput(ref msg) if msg.contains("not a regular file")),
            "{err:?}"
        );
    }
}
