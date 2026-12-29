use super::file_ops::{read_existing_utf8, unified_diff, write_atomic};
use super::{PathGuard, Tool, ToolError, ToolFuture, Typed, TypedTool, truncate_line};
use capy_core::tool::PostEditHook;
use schemars::JsonSchema;
use serde::Deserialize;
use similar::TextDiff;
use std::path::PathBuf;
use std::sync::Arc;

pub struct EditFileTool {
    guard: PathGuard,
    post_edit: Option<Arc<dyn PostEditHook>>,
}

impl EditFileTool {
    #[cfg(test)]
    pub fn boxed(guard: PathGuard) -> Box<dyn Tool> {
        Self::boxed_with_description(
            guard,
            capy_core::prompts::render_default_tool("edit_file", super::DEFAULT_TIMEOUT.as_secs()),
        )
    }

    pub fn boxed_with_description(
        guard: PathGuard,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Self::boxed_with_description_and_hook(guard, description, None)
    }

    pub fn boxed_with_description_and_hook(
        guard: PathGuard,
        description: impl Into<String>,
        post_edit: Option<Arc<dyn PostEditHook>>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "edit_file",
            description,
            EditFileTool { guard, post_edit },
        ))
    }
}

impl TypedTool for EditFileTool {
    type Input = EditFileArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let guard = self.guard.clone();
        let post_edit = self.post_edit.clone();
        Box::pin(async move {
            let outcome = tokio::task::spawn_blocking(move || {
                edit_file_outcome(&guard, &input.path, &input.old_string, &input.new_string)
            })
            .await??;
            let mut summary = outcome.summary;
            if let Some(hook) = post_edit
                && let Some(note) = hook
                    .on_file_written(outcome.abs_path, outcome.rel_display, outcome.updated)
                    .await
                && !note.trim().is_empty()
            {
                summary.push('\n');
                summary.push_str(note.trim_end());
                let total = summary.len() as u64;
                summary = capy_core::tool::truncate(summary, total);
            }
            Ok(summary)
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        preview_edit_in(
            &self.guard,
            &input.path,
            &input.old_string,
            &input.new_string,
        )
    }

    fn side_effect(&self) -> capy_core::tool::SideEffect {
        capy_core::tool::SideEffect::WorkspaceFiles
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct EditFileArgs {
    /// Path relative to the project root
    path: String,
    /// Exact existing text to replace (must match uniquely; omit read_file line-number prefixes)
    old_string: String,
    /// Replacement text
    new_string: String,
}

struct EditPlan {
    updated: String,
    start_line: usize,
    end_line: usize,
}

const MAX_CLOSEST_FILE_LINES: usize = 2_000;
const MAX_CLOSEST_NEEDLE_BYTES: usize = 2_000;
const MAX_CLOSEST_CHAR_BYTES: usize = 400;
const MAX_LISTED_MATCHES: usize = 20;

fn byte_to_line(text: &str, byte_offset: usize) -> usize {
    text.as_bytes()[..byte_offset]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

fn find_all_matches(haystack: &str, needle: &str) -> Vec<usize> {
    let mut positions = Vec::new();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        positions.push(pos);
        let step = haystack[pos..].chars().next().map_or(1, char::len_utf8);
        start = pos + step;
    }
    positions
}

fn has_read_file_line_prefixes(s: &str) -> bool {
    s.lines().any(|line| {
        let digits = line.bytes().take_while(u8::is_ascii_digit).count();
        digits > 0 && line.as_bytes().get(digits) == Some(&b'\t')
    })
}

fn closest_lines(original: &str, old_string: &str) -> Option<String> {
    let old_lines: Vec<&str> = old_string.lines().collect();
    if old_lines.is_empty() {
        return None;
    }

    let orig_lines: Vec<&str> = original.lines().collect();
    if orig_lines.is_empty() || orig_lines.len() > MAX_CLOSEST_FILE_LINES {
        return None;
    }

    let win_len = old_lines.len().min(orig_lines.len());
    let orig_trimmed: Vec<&str> = orig_lines.iter().map(|l| l.trim()).collect();
    let old_trimmed: Vec<&str> = old_lines.iter().map(|l| l.trim()).collect();
    let old_joined = old_trimmed.join("\n");
    if old_joined.len() > MAX_CLOSEST_NEEDLE_BYTES {
        return None;
    }
    let use_char_diff = old_lines.len() <= 20 && old_joined.len() <= MAX_CLOSEST_CHAR_BYTES;

    let mut best: Option<(usize, f32)> = None;
    for idx in 0..=orig_lines.len() - win_len {
        let win_trimmed = &orig_trimmed[idx..idx + win_len];
        let score = if use_char_diff {
            let win_joined = win_trimmed.join("\n");
            // Char-level ratio >= 0.5 is impossible when byte lengths differ by > 4x.
            if win_joined.len() > old_joined.len() * 4 + 16
                || old_joined.len() > win_joined.len() * 4 + 16
            {
                continue;
            }
            TextDiff::from_chars(&win_joined, &old_joined).ratio()
        } else {
            TextDiff::from_slices(win_trimmed, &old_trimmed).ratio()
        };
        if best.is_none_or(|(_, best_score)| score > best_score) {
            best = Some((idx, score));
        }
    }

    let (idx, score) = best?;
    if score < 0.5 {
        return None;
    }
    let snippet = orig_lines[idx..idx + win_len]
        .iter()
        .enumerate()
        .map(|(i, line)| format!("{}\t{}", idx + 1 + i, truncate_line(line)))
        .collect::<Vec<_>>()
        .join("\n");
    Some(snippet)
}

fn zero_match_error(path_label: &str, original: &str, old_string: &str) -> ToolError {
    let mut msg = format!("old_string matched 0 places in {path_label}");
    if has_read_file_line_prefixes(old_string) {
        msg.push_str(
            "\nhint: old_string appears to include `N\\t` line-number prefixes from read_file; omit them",
        );
    }
    if original.contains("\r\n") && old_string.contains('\n') && !old_string.contains("\r\n") {
        msg.push_str(
            "\nhint: file uses CRLF (\\r\\n) line endings, whereas old_string uses LF (\\n)",
        );
    }
    if let Some(snippet) = closest_lines(original, old_string) {
        msg.push_str(&format!("\nclosest lines in {path_label}:\n{snippet}"));
    }
    ToolError::EditFailed(msg)
}

fn plan_edit(
    path_label: &str,
    original: &str,
    old_string: &str,
    new_string: &str,
) -> Result<EditPlan, ToolError> {
    if old_string.is_empty() {
        return Err(ToolError::EditFailed("old_string must not be empty".into()));
    }
    if old_string == new_string {
        return Err(ToolError::EditFailed(
            "old_string and new_string are identical; nothing to change".into(),
        ));
    }

    let matches = find_all_matches(original, old_string);
    match matches.as_slice() {
        [] => Err(zero_match_error(path_label, original, old_string)),
        [pos] => {
            let end = pos + old_string.len();
            let mut updated =
                String::with_capacity(original.len() - old_string.len() + new_string.len());
            updated.push_str(&original[..*pos]);
            updated.push_str(new_string);
            updated.push_str(&original[end..]);

            let start_line = byte_to_line(original, *pos);
            let last = original[..end]
                .strip_suffix('\n')
                .map_or(end, str::len)
                .max(*pos);
            let end_line = byte_to_line(original, last);
            Ok(EditPlan {
                updated,
                start_line,
                end_line,
            })
        }
        many => {
            let mut lines = many
                .iter()
                .take(MAX_LISTED_MATCHES)
                .map(|&pos| byte_to_line(original, pos).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            if many.len() > MAX_LISTED_MATCHES {
                lines.push_str(", ...");
            }
            Err(ToolError::EditFailed(format!(
                "old_string matched {} places in {path_label} (lines {lines}); include more surrounding lines so it matches once",
                many.len()
            )))
        }
    }
}

fn read_target_for_edit(
    guard: &PathGuard,
    path: &str,
) -> Result<(std::path::PathBuf, String, String), ToolError> {
    let target = guard.resolve_existing(path)?;
    if guard.is_write_denied(&target) {
        return Err(ToolError::Denied(format!(
            "{} is write-protected by harness rules",
            guard.rel_display(&target, path)
        )));
    }
    if target.is_dir() {
        return Err(ToolError::InvalidInput(format!("{path} is a directory")));
    }
    let rel = guard.rel_display(&target, path);
    let original = read_existing_utf8(&target, &rel)?
        .ok_or_else(|| ToolError::NotFound(format!("{path} does not exist")))?;
    Ok((target, rel, original))
}

fn preview_edit_in(
    guard: &PathGuard,
    path: &str,
    old_string: &str,
    new_string: &str,
) -> Result<String, ToolError> {
    let (_, rel, original) = read_target_for_edit(guard, path)?;
    let plan = plan_edit(&rel, &original, old_string, new_string)?;
    Ok(unified_diff(&rel, &original, &plan.updated, false))
}

struct EditOutcome {
    summary: String,
    abs_path: PathBuf,
    rel_display: String,
    updated: String,
}

fn edit_file_outcome(
    guard: &PathGuard,
    path: &str,
    old_string: &str,
    new_string: &str,
) -> Result<EditOutcome, ToolError> {
    let (target, rel, original) = read_target_for_edit(guard, path)?;
    let plan = plan_edit(&rel, &original, old_string, new_string)?;
    write_atomic(&target, plan.updated.as_bytes())?;
    let summary = format!(
        "edited {rel} (replaced line{})",
        if plan.start_line == plan.end_line {
            format!(" {}", plan.start_line)
        } else {
            format!("s {}-{}", plan.start_line, plan.end_line)
        }
    );
    Ok(EditOutcome {
        summary,
        abs_path: target,
        rel_display: rel,
        updated: plan.updated,
    })
}

#[cfg(test)]
fn edit_file_in(
    guard: &PathGuard,
    path: &str,
    old_string: &str,
    new_string: &str,
) -> Result<String, ToolError> {
    edit_file_outcome(guard, path, old_string, new_string).map(|o| o.summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::TempTree;
    use serde_json::json;
    use std::fs;

    fn preview_edit_in(
        root: &std::path::Path,
        path: &str,
        old_string: &str,
        new_string: &str,
    ) -> Result<String, ToolError> {
        let guard = PathGuard::default_for(root)?;
        super::preview_edit_in(&guard, path, old_string, new_string)
    }

    fn edit_file_in(
        root: &std::path::Path,
        path: &str,
        old_string: &str,
        new_string: &str,
    ) -> Result<String, ToolError> {
        let guard = PathGuard::default_for(root)?;
        super::edit_file_in(&guard, path, old_string, new_string)
    }

    #[test]
    fn the_model_sees_a_flat_schema_from_the_args_struct() {
        assert_eq!(
            EditFileTool::boxed(PathGuard::default_for(".").unwrap())
                .spec()
                .parameters,
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path relative to the project root" },
                    "old_string": { "type": "string", "description": "Exact existing text to replace (must match uniquely; omit read_file line-number prefixes)" },
                    "new_string": { "type": "string", "description": "Replacement text" }
                },
                "required": ["path", "old_string", "new_string"]
            })
        );
    }

    #[test]
    fn unique_match_previews_diff_without_touching_disk_and_run_applies_edit() {
        let tree = TempTree::new("edit_unique");
        let mut lines: Vec<String> = (1..=30).map(|i| format!("line {i}\n")).collect();
        let original = lines.concat();
        tree.write("src/lib.rs", &original);

        let diff =
            preview_edit_in(&tree.root, "src/lib.rs", "line 25\n", "line 25 fixed\n").unwrap();
        assert!(
            diff.contains("--- a/src/lib.rs\n+++ b/src/lib.rs"),
            "{diff}"
        );
        assert!(diff.contains("-line 25\n+line 25 fixed"), "{diff}");
        assert!(!diff.contains("line 1\n"), "{diff}");
        assert_eq!(
            fs::read_to_string(tree.root.join("src/lib.rs")).unwrap(),
            original
        );

        let summary =
            edit_file_in(&tree.root, "src/lib.rs", "line 25\n", "line 25 fixed\n").unwrap();
        assert!(
            summary.contains("src/lib.rs") && summary.contains("line 25"),
            "{summary}"
        );

        lines[24] = "line 25 fixed\n".to_string();
        assert_eq!(
            fs::read_to_string(tree.root.join("src/lib.rs")).unwrap(),
            lines.concat()
        );
    }

    #[test]
    fn zero_matches_shows_closest_lines_and_line_prefix_hint() {
        let tree = TempTree::new("edit_zero");
        let original =
            "fn parse() {\n    let mut total = 0;\n    total = n * seconds_per(unit)?;\n}\n";
        tree.write("src/parse.rs", original);

        let err = format!(
            "{:#}",
            preview_edit_in(
                &tree.root,
                "src/parse.rs",
                "totl = n * seconds_per(unit)?;",
                "x"
            )
            .unwrap_err()
        );
        assert!(err.contains("0 places"), "{err}");
        assert!(
            err.contains("3\t    total = n * seconds_per(unit)?;"),
            "{err}"
        );
        assert_eq!(
            fs::read_to_string(tree.root.join("src/parse.rs")).unwrap(),
            original
        );

        let prefix_err = format!(
            "{:#}",
            preview_edit_in(
                &tree.root,
                "src/parse.rs",
                "3\t    total = n * seconds_per(unit)?;",
                "x",
            )
            .unwrap_err()
        );
        assert!(prefix_err.contains("read_file"), "{prefix_err}");
        assert!(
            prefix_err.contains("3\t    total = n * seconds_per(unit)?;"),
            "{prefix_err}"
        );
        assert_eq!(
            fs::read_to_string(tree.root.join("src/parse.rs")).unwrap(),
            original
        );
    }

    #[test]
    fn multiple_matches_reports_count_and_every_line_number() {
        let tree = TempTree::new("edit_multi");
        let mut lines: Vec<String> = (1..=22).map(|i| format!("// line {i}\n")).collect();
        lines.push("    let mut total = n * seconds_per(unit)?;\n".to_string());
        lines.push("    for part in rest {\n".to_string());
        lines.push("        total = n * seconds_per(unit)?;\n".to_string());
        lines.push("    }\n".to_string());
        let original = lines.concat();
        tree.write("src/parse.rs", &original);

        let err = format!(
            "{:#}",
            preview_edit_in(
                &tree.root,
                "src/parse.rs",
                "total = n * seconds_per(unit)?;",
                "total += n * seconds_per(unit)?;",
            )
            .unwrap_err()
        );
        assert!(err.contains("2 places"), "{err}");
        assert!(err.contains("23, 25"), "{err}");
        assert_eq!(
            fs::read_to_string(tree.root.join("src/parse.rs")).unwrap(),
            original
        );
    }

    #[test]
    fn preserves_trailing_newline_absence_and_crlf_handling() {
        let tree = TempTree::new("edit_newlines");

        tree.write("no_nl.txt", "first\nsecond");
        edit_file_in(&tree.root, "no_nl.txt", "second", "SECOND").unwrap();
        assert_eq!(
            fs::read_to_string(tree.root.join("no_nl.txt")).unwrap(),
            "first\nSECOND"
        );

        tree.write("with_nl.txt", "first\nsecond\n");
        edit_file_in(&tree.root, "with_nl.txt", "second", "SECOND").unwrap();
        assert_eq!(
            fs::read_to_string(tree.root.join("with_nl.txt")).unwrap(),
            "first\nSECOND\n"
        );

        let crlf_original = "alpha\r\nbeta\r\ngamma\r\n";
        tree.write("crlf.txt", crlf_original);

        let crlf_err = format!(
            "{:#}",
            preview_edit_in(&tree.root, "crlf.txt", "alpha\nbeta", "alpha\nBETA").unwrap_err()
        );
        assert!(crlf_err.contains("CRLF"), "{crlf_err}");
        assert_eq!(
            fs::read(tree.root.join("crlf.txt")).unwrap(),
            crlf_original.as_bytes()
        );

        edit_file_in(
            &tree.root,
            "crlf.txt",
            "alpha\r\nbeta\r\n",
            "alpha\r\nBETA\r\n",
        )
        .unwrap();
        assert_eq!(
            fs::read(tree.root.join("crlf.txt")).unwrap(),
            b"alpha\r\nBETA\r\ngamma\r\n"
        );

        let single_line_err = format!(
            "{:#}",
            preview_edit_in(&tree.root, "crlf.txt", "missing", "x").unwrap_err()
        );
        assert!(!single_line_err.contains("CRLF"), "{single_line_err}");
    }

    #[test]
    fn handles_multibyte_utf8_at_start_and_end_of_old_string() {
        let tree = TempTree::new("edit_utf8");
        tree.write("utf8.txt", "hello — café\nsecond line\n");

        let diff = preview_edit_in(&tree.root, "utf8.txt", "— café", "-> cafe").unwrap();
        assert!(diff.contains("-hello — café\n+hello -> cafe"), "{diff}");

        let summary = edit_file_in(&tree.root, "utf8.txt", "— café", "-> cafe").unwrap();
        assert!(summary.contains("line 1"), "{summary}");
        assert_eq!(
            fs::read_to_string(tree.root.join("utf8.txt")).unwrap(),
            "hello -> cafe\nsecond line\n"
        );

        tree.write("dup.txt", "é\né\n");
        let err = format!(
            "{:#}",
            preview_edit_in(&tree.root, "dup.txt", "é", "e").unwrap_err()
        );
        assert!(err.contains("2 places") && err.contains("1, 2"), "{err}");
    }

    #[test]
    fn invalid_inputs_fail_in_preview_without_touching_disk() {
        let tree = TempTree::new("edit_invalid");
        tree.write("ok.txt", "hello\n");
        tree.write("bin.dat", [0xff, 0xfe, 0x00]);
        tree.mkdir("dir");

        assert!(preview_edit_in(&tree.root, "ok.txt", "", "x").is_err());
        assert!(preview_edit_in(&tree.root, "ok.txt", "hello", "hello").is_err());
        assert!(preview_edit_in(&tree.root, "missing.txt", "a", "b").is_err());
        assert!(preview_edit_in(&tree.root, "dir", "a", "b").is_err());
        assert!(preview_edit_in(&tree.root, "bin.dat", "a", "b").is_err());
        assert!(preview_edit_in(&tree.root, "../outside.txt", "a", "b").is_err());

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc/hosts", tree.root.join("out_link")).unwrap();
            let err = format!(
                "{:#}",
                preview_edit_in(&tree.root, "out_link", "a", "b").unwrap_err()
            );
            assert!(err.contains("outside the project"), "{err}");
        }

        assert_eq!(
            fs::read_to_string(tree.root.join("ok.txt")).unwrap(),
            "hello\n"
        );
        assert!(!tree.root.join("missing.txt").exists());
    }

    #[tokio::test]
    async fn post_edit_hook_fires_only_on_successful_edit_and_caps_output() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingHook {
            calls: AtomicUsize,
            note: Option<String>,
        }
        impl PostEditHook for CountingHook {
            fn on_file_written(
                &self,
                _abs_path: PathBuf,
                _rel_display: String,
                _new_content: String,
            ) -> capy_core::tool::PostEditFuture<'_> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let note = self.note.clone();
                Box::pin(async move { note })
            }
        }

        let tree = TempTree::new("edit_hook");
        tree.write("a.txt", "hello world\n");
        let guard = PathGuard::default_for(&tree.root).unwrap();
        let hook = Arc::new(CountingHook {
            calls: AtomicUsize::new(0),
            note: Some(format!(
                "diag: {}",
                "x".repeat(capy_core::tool::limits::READ_LIMIT + 500)
            )),
        });
        let tool = EditFileTool::boxed_with_description_and_hook(guard, "edit", Some(hook.clone()));

        // preview() and failed edits must NOT invoke the hook.
        tool.preview(&json!({ "path": "a.txt", "old_string": "hello", "new_string": "hi" }))
            .unwrap();
        assert!(
            tool.run(json!({ "path": "a.txt", "old_string": "nope", "new_string": "hi" }))
                .await
                .is_err()
        );
        assert_eq!(hook.calls.load(Ordering::SeqCst), 0);

        // Successful edit fires the hook once and caps output at READ_LIMIT + marker.
        let out = tool
            .run(json!({ "path": "a.txt", "old_string": "hello", "new_string": "hi" }))
            .await
            .unwrap();
        assert_eq!(hook.calls.load(Ordering::SeqCst), 1);
        assert!(out.contains("diag: "));
        assert!(out.contains("truncated"));
    }
}
