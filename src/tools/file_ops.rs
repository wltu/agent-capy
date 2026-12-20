use super::{MAX_FILE_BYTES, ToolError, truncate_line};
use similar::TextDiff;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_DIFF_LINES: usize = 100;

pub(super) fn read_existing_utf8(
    target: &Path,
    display_path: &str,
) -> Result<Option<String>, ToolError> {
    let meta = match fs::metadata(target) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(ToolError::io(format!("failed to read {display_path}"), e)),
    };
    let size = meta.len();
    if size > MAX_FILE_BYTES {
        return Err(ToolError::TooLarge {
            path: display_path.to_string(),
            size,
            limit_mb: MAX_FILE_BYTES / (1024 * 1024),
            hint: "",
        });
    }
    let bytes =
        fs::read(target).map_err(|e| ToolError::io(format!("failed to read {display_path}"), e))?;
    Ok(Some(String::from_utf8(bytes).map_err(|_| {
        ToolError::NotUtf8(display_path.to_string())
    })?))
}

pub(super) fn write_atomic(target: &Path, bytes: &[u8]) -> Result<(), ToolError> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| ToolError::InvalidInput("target path has no parent directory".into()))?;
    fs::create_dir_all(parent).map_err(|e| {
        ToolError::io(
            format!("failed to create directory {}", parent.display()),
            e,
        )
    })?;

    let existing_perms = fs::metadata(target).ok().map(|m| m.permissions());

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".capy_tmp_{}_{}", std::process::id(), seq));

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|e| {
            ToolError::io(
                format!("failed to create temp file {}", tmp_path.display()),
                e,
            )
        })?;

    let res = (|| {
        if let Some(perms) = existing_perms {
            file.set_permissions(perms).map_err(|e| {
                ToolError::io(
                    format!("failed to copy permissions for {}", target.display()),
                    e,
                )
            })?;
        }

        file.write_all(bytes)
            .map_err(|e| ToolError::io(format!("failed to write {}", target.display()), e))?;
        file.sync_all()
            .map_err(|e| ToolError::io(format!("failed to sync {}", target.display()), e))?;
        drop(file);

        fs::rename(&tmp_path, target).map_err(|e| {
            ToolError::io(
                format!("failed to rename temp file to {}", target.display()),
                e,
            )
        })?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

pub(super) fn unified_diff(rel_path: &str, old: &str, new: &str, is_new: bool) -> String {
    let a = if is_new {
        "/dev/null".to_string()
    } else {
        format!("a/{rel_path}")
    };
    let b = format!("b/{rel_path}");

    let diff = TextDiff::from_lines(old, new);
    let mut udiff = diff.unified_diff();
    udiff.context_radius(3).header(&a, &b);
    let rendered = udiff.to_string();

    if rendered.is_empty() {
        return if is_new {
            format!("--- {a}\n+++ {b}")
        } else {
            format!("--- {a}\n+++ {b}\n(no changes)")
        };
    }

    let trimmed = rendered.trim_end_matches('\n');
    let lines: Vec<_> = trimmed.split('\n').map(truncate_line).collect();
    if lines.len() > MAX_DIFF_LINES {
        let mut out = lines[..MAX_DIFF_LINES].join("\n");
        out.push_str(&format!(
            "\n[... {} more lines]",
            lines.len() - MAX_DIFF_LINES
        ));
        out
    } else {
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::tests::TempTree;

    fn tmp_entries(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".capy_tmp_"))
            .collect()
    }

    #[test]
    fn write_atomic_creates_overwrites_and_leaves_no_temp_files() {
        let tree = TempTree::new("atomic");
        let target = tree.root.join("nested/sub/file.txt");

        write_atomic(&target, b"first\n").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"first\n");
        assert!(tmp_entries(target.parent().unwrap()).is_empty());

        write_atomic(&target, b"second\n").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"second\n");
        assert!(tmp_entries(target.parent().unwrap()).is_empty());

        // Rename onto an existing directory fails and cleans up its temp file.
        tree.mkdir("existing_dir");
        assert!(write_atomic(&tree.root.join("existing_dir"), b"x").is_err());
        assert!(tmp_entries(&tree.root).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_preserves_executable_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let tree = TempTree::new("atomic_perms");
        let script = tree.root.join("run.sh");
        fs::write(&script, b"#!/bin/sh\necho old\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        write_atomic(&script, b"#!/bin/sh\necho new\n").unwrap();
        let mode = fs::metadata(&script).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755);
        assert_eq!(fs::read(&script).unwrap(), b"#!/bin/sh\necho new\n");
    }

    #[test]
    fn unified_diff_limits_context_and_caps_huge_diffs() {
        let mut old_lines: Vec<String> = (1..=200).map(|i| format!("line {i}\n")).collect();
        let old = old_lines.concat();
        old_lines[99] = "line 100 CHANGED\n".to_string();
        let new = old_lines.concat();

        let diff = unified_diff("src/lib.rs", &old, &new, false);
        assert!(diff.contains("--- a/src/lib.rs"), "{diff}");
        assert!(diff.contains("+++ b/src/lib.rs"), "{diff}");
        assert!(diff.contains("-line 100\n+line 100 CHANGED"), "{diff}");
        assert!(!diff.contains("line 1\n"), "{diff}");
        assert!(!diff.contains("line 200\n"), "{diff}");

        let big_new: String = (1..=250).map(|i| format!("new line {i}\n")).collect();
        let capped = unified_diff("big.txt", "", &big_new, true);
        assert!(
            capped.starts_with("--- /dev/null\n+++ b/big.txt\n"),
            "{capped}"
        );
        assert!(capped.contains("[... "), "{capped}");
        let kept_lines = capped.lines().count();
        assert_eq!(kept_lines, MAX_DIFF_LINES + 1, "{capped}");

        let long_line = format!("a{}\n", "é".repeat(300));
        let wide = unified_diff("min.js", "", &long_line, true);
        let added = wide.lines().last().unwrap();
        assert!(added.ends_with('…'), "{wide}");
        assert!(
            added.len() <= crate::tools::MAX_LINE_BYTES + "…".len(),
            "{wide}"
        );
    }
}
