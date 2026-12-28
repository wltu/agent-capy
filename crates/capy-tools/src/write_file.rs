use super::file_ops::{read_existing_utf8, unified_diff, write_atomic};
use super::{PathGuard, Tool, ToolError, ToolFuture, Typed, TypedTool};
use capy_core::tool::PostEditHook;
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;

pub struct WriteFileTool {
    guard: PathGuard,
    post_edit: Option<Arc<dyn PostEditHook>>,
}

impl WriteFileTool {
    #[cfg(test)]
    pub fn boxed(guard: PathGuard) -> Box<dyn Tool> {
        Self::boxed_with_description(
            guard,
            capy_core::prompts::render_default_tool("write_file", super::DEFAULT_TIMEOUT.as_secs()),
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
            "write_file",
            description,
            WriteFileTool { guard, post_edit },
        ))
    }
}

impl TypedTool for WriteFileTool {
    type Input = WriteFileArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let guard = self.guard.clone();
        let post_edit = self.post_edit.clone();
        Box::pin(async move {
            let content = input.content;
            let outcome = tokio::task::spawn_blocking(move || {
                write_file_outcome(&guard, &input.path, content)
            })
            .await??;
            let mut summary = outcome.summary;
            if let Some(hook) = post_edit
                && let Some(note) = hook
                    .on_file_written(outcome.abs_path, outcome.rel_display, outcome.content)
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
        preview_write_in(&self.guard, &input.path, &input.content)
    }

    fn side_effect(&self) -> capy_core::tool::SideEffect {
        capy_core::tool::SideEffect::WorkspaceFiles
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct WriteFileArgs {
    /// Path relative to the project root
    path: String,
    /// Full UTF-8 content to write to the file
    content: String,
}

fn preview_write_in(guard: &PathGuard, path: &str, content: &str) -> Result<String, ToolError> {
    let target = guard.resolve_write(path)?;
    let existing = read_existing_utf8(&target, path)?;
    let is_new = existing.is_none();
    let old = existing.unwrap_or_default();
    Ok(unified_diff(
        &guard.rel_display(&target, path),
        &old,
        content,
        is_new,
    ))
}

struct WriteOutcome {
    summary: String,
    abs_path: PathBuf,
    rel_display: String,
    content: String,
}

fn write_file_outcome(
    guard: &PathGuard,
    path: &str,
    content: String,
) -> Result<WriteOutcome, ToolError> {
    let target = guard.resolve_write(path)?;
    read_existing_utf8(&target, path)?;
    write_atomic(&target, content.as_bytes())?;
    let lines = content.split_inclusive('\n').count();
    let rel = guard.rel_display(&target, path);
    let summary = format!("wrote {rel} ({} bytes, {lines} lines)", content.len());
    Ok(WriteOutcome {
        summary,
        abs_path: target,
        rel_display: rel,
        content,
    })
}

#[cfg(test)]
fn write_file_in(guard: &PathGuard, path: &str, content: &str) -> Result<String, ToolError> {
    write_file_outcome(guard, path, content.to_string()).map(|o| o.summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::TempTree;
    use serde_json::json;
    use std::fs;

    fn preview_write_in(
        root: &std::path::Path,
        path: &str,
        content: &str,
    ) -> Result<String, ToolError> {
        let guard = PathGuard::default_for(root)?;
        super::preview_write_in(&guard, path, content)
    }

    fn write_file_in(
        root: &std::path::Path,
        path: &str,
        content: &str,
    ) -> Result<String, ToolError> {
        let guard = PathGuard::default_for(root)?;
        super::write_file_in(&guard, path, content)
    }

    #[test]
    fn the_model_sees_a_flat_schema_from_the_args_struct() {
        assert_eq!(
            WriteFileTool::boxed(PathGuard::default_for(".").unwrap())
                .spec()
                .parameters,
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path relative to the project root" },
                    "content": { "type": "string", "description": "Full UTF-8 content to write to the file" }
                },
                "required": ["path", "content"]
            })
        );
    }

    #[test]
    fn creates_new_nested_file_only_after_run() {
        let tree = TempTree::new("write_new");
        let diff = preview_write_in(&tree.root, "nested/dir/hello.txt", "hello\nworld\n").unwrap();

        assert!(
            diff.contains("--- /dev/null\n+++ b/nested/dir/hello.txt"),
            "{diff}"
        );
        assert!(diff.contains("+hello\n+world"), "{diff}");
        assert!(!tree.root.join("nested").exists());

        let summary = write_file_in(&tree.root, "nested/dir/hello.txt", "hello\nworld\n").unwrap();
        assert_eq!(
            fs::read_to_string(tree.root.join("nested/dir/hello.txt")).unwrap(),
            "hello\nworld\n"
        );
        assert!(
            summary.contains("nested/dir/hello.txt") && summary.contains("12 bytes"),
            "{summary}"
        );
    }

    #[test]
    fn overwrites_existing_file_with_context_limited_diff() {
        let tree = TempTree::new("write_overwrite");
        let mut lines: Vec<String> = (1..=40).map(|i| format!("line {i}\n")).collect();
        let original = lines.concat();
        tree.write("src/app.rs", &original);

        lines[20] = "line 21 updated\n".to_string();
        let updated = lines.concat();

        let diff = preview_write_in(&tree.root, "src/app.rs", &updated).unwrap();
        assert!(
            diff.contains("--- a/src/app.rs\n+++ b/src/app.rs"),
            "{diff}"
        );
        assert!(diff.contains("-line 21\n+line 21 updated"), "{diff}");
        assert!(!diff.contains("line 1\n"), "{diff}");
        assert_eq!(
            fs::read_to_string(tree.root.join("src/app.rs")).unwrap(),
            original
        );

        write_file_in(&tree.root, "src/app.rs", &updated).unwrap();
        assert_eq!(
            fs::read_to_string(tree.root.join("src/app.rs")).unwrap(),
            updated
        );
    }

    #[test]
    fn refuses_outside_paths_directories_and_binary_files_in_preview() {
        let tree = TempTree::new("write_refuse");
        tree.mkdir("sub");
        tree.write("bin.dat", [0xff, 0xfe, 0x00, 0x01]);

        for outside in ["../escape.txt", "/etc/hosts", "a/../../out.txt"] {
            let err = format!(
                "{:#}",
                preview_write_in(&tree.root, outside, "x").unwrap_err()
            );
            assert!(err.contains("outside the project"), "{outside}: {err}");
        }

        let dir_err = format!(
            "{:#}",
            preview_write_in(&tree.root, "sub", "x").unwrap_err()
        );
        assert!(dir_err.contains("directory"), "{dir_err}");

        let bin_err = format!(
            "{:#}",
            preview_write_in(&tree.root, "bin.dat", "x").unwrap_err()
        );
        assert!(bin_err.contains("not UTF-8"), "{bin_err}");
        assert_eq!(
            fs::read(tree.root.join("bin.dat")).unwrap(),
            [0xff, 0xfe, 0x00, 0x01]
        );

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc/hosts", tree.root.join("out_link")).unwrap();
            let err = format!(
                "{:#}",
                preview_write_in(&tree.root, "out_link", "x").unwrap_err()
            );
            assert!(err.contains("outside the project"), "{err}");
        }
    }

    #[test]
    fn large_new_file_preview_is_capped() {
        let tree = TempTree::new("write_cap");
        let content: String = (1..=250).map(|i| format!("line {i}\n")).collect();
        let diff = preview_write_in(&tree.root, "big.txt", &content).unwrap();

        assert!(diff.contains("[... "), "{diff}");
        assert!(!tree.root.join("big.txt").exists());
    }

    #[tokio::test]
    async fn post_edit_hook_fires_only_on_successful_write_and_ignores_blank_notes() {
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

        let tree = TempTree::new("write_hook");
        let guard = PathGuard::default_for(&tree.root).unwrap();
        let hook = Arc::new(CountingHook {
            calls: AtomicUsize::new(0),
            note: Some("   \n\t ".into()),
        });
        let tool =
            WriteFileTool::boxed_with_description_and_hook(guard, "write", Some(hook.clone()));

        tool.preview(&json!({ "path": "a.txt", "content": "hi\n" }))
            .unwrap();
        assert!(
            tool.run(json!({ "path": "../escape.txt", "content": "hi\n" }))
                .await
                .is_err()
        );
        assert_eq!(hook.calls.load(Ordering::SeqCst), 0);

        let out = tool
            .run(json!({ "path": "a.txt", "content": "hi\n" }))
            .await
            .unwrap();
        assert_eq!(hook.calls.load(Ordering::SeqCst), 1);
        assert!(
            !out.ends_with('\n'),
            "blank note must not add trailing newline: {out:?}"
        );
    }
}
