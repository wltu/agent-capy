use super::file_ops::{
    project_root, read_existing_utf8, resolve_write_path_in, unified_diff, write_atomic,
};
use super::{Tool, ToolFuture, Typed, TypedTool};
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::Path;

pub struct WriteFileTool;

impl WriteFileTool {
    pub fn boxed() -> Box<dyn Tool> {
        Box::new(Typed::new(
            "write_file",
            "Create a new UTF-8 text file or overwrite an existing UTF-8 file in the project. \
             Paths are relative to the project root, and missing parent directories are created \
             automatically. The user approves a unified diff before anything is written. Prefer \
             `edit_file` for targeted changes to existing files.",
            WriteFileTool,
        ))
    }
}

impl TypedTool for WriteFileTool {
    type Input = WriteFileArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            let root = project_root()?;
            tokio::task::spawn_blocking(move || write_file_in(&root, &input.path, &input.content))
                .await?
        })
    }

    fn preview(&self, input: &Self::Input) -> anyhow::Result<Option<String>> {
        let root = project_root()?;
        preview_write_in(&root, &input.path, &input.content).map(Some)
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct WriteFileArgs {
    /// Path relative to the project root
    path: String,
    /// Full UTF-8 content to write to the file
    content: String,
}

fn rel_display(root: &Path, target: &Path, fallback: &str) -> String {
    target
        .strip_prefix(root)
        .ok()
        .map(|p| p.display().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn preview_write_in(root: &Path, path: &str, content: &str) -> anyhow::Result<String> {
    let target = resolve_write_path_in(root, path)?;
    let existing = read_existing_utf8(&target, path)?;
    let is_new = existing.is_none();
    let old = existing.unwrap_or_default();
    Ok(unified_diff(
        &rel_display(root, &target, path),
        &old,
        content,
        is_new,
    ))
}

fn write_file_in(root: &Path, path: &str, content: &str) -> anyhow::Result<String> {
    let target = resolve_write_path_in(root, path)?;
    read_existing_utf8(&target, path)?;
    write_atomic(&target, content.as_bytes())?;
    let lines = content.split_inclusive('\n').count();
    let rel = rel_display(root, &target, path);
    Ok(format!(
        "wrote {rel} ({} bytes, {lines} lines)",
        content.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::tests::TempTree;
    use serde_json::json;
    use std::fs;

    #[test]
    fn the_model_sees_a_flat_schema_from_the_args_struct() {
        assert_eq!(
            WriteFileTool::boxed().spec().parameters,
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
}
