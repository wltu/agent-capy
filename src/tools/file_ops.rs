use super::{MAX_FILE_BYTES, ToolError, truncate_line};
use similar::TextDiff;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_DIFF_LINES: usize = 100;
const MAX_SYMLINK_DEPTH: usize = 40;

pub(super) fn project_root() -> Result<PathBuf, ToolError> {
    std::env::current_dir()
        .map_err(|e| ToolError::io("can't determine current directory", e))?
        .canonicalize()
        .map_err(|e| ToolError::io("can't resolve current directory", e))
}

pub(super) fn rel_display(root: &Path, target: &Path, fallback: &str) -> String {
    target
        .strip_prefix(root)
        .ok()
        .map(|p| p.display().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

pub(super) fn resolve_write_path_in(root: &Path, path: &str) -> Result<PathBuf, ToolError> {
    if path.trim().is_empty() {
        return Err(ToolError::InvalidInput("path must not be empty".into()));
    }
    if path.chars().last().is_some_and(std::path::is_separator)
        || path == "."
        || path.ends_with("/.")
        || path.ends_with("\\.")
    {
        return Err(ToolError::InvalidInput(format!(
            "{path} is a directory path, not a file"
        )));
    }
    let root = root
        .canonicalize()
        .map_err(|e| ToolError::io("can't resolve project root", e))?;
    let candidate = if Path::new(path).is_absolute() {
        PathBuf::from(path)
    } else {
        root.join(path)
    };
    resolve_write_candidate(&root, path, &candidate, 0)
}

fn resolve_write_candidate(
    root: &Path,
    display_path: &str,
    candidate: &Path,
    depth: usize,
) -> Result<PathBuf, ToolError> {
    if depth > MAX_SYMLINK_DEPTH {
        return Err(ToolError::InvalidInput(format!(
            "too many levels of symbolic links: {display_path}"
        )));
    }

    match fs::symlink_metadata(candidate) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                if let Ok(canon) = fs::canonicalize(candidate) {
                    return ensure_writable_file_in(root, display_path, canon);
                }
                let link_target = fs::read_link(candidate)
                    .map_err(|e| ToolError::io(format!("can't read symlink {display_path}"), e))?;
                return resolve_write_candidate(
                    root,
                    display_path,
                    &if link_target.is_absolute() {
                        link_target
                    } else {
                        candidate.parent().unwrap_or(root).join(link_target)
                    },
                    depth + 1,
                );
            }
            ensure_writable_file_in(
                root,
                display_path,
                fs::canonicalize(candidate)
                    .map_err(|e| ToolError::io(format!("can't resolve {display_path}"), e))?,
            )
        }
        Err(e) if is_missing_or_not_dir(&e) => resolve_missing_path(root, display_path, candidate),
        Err(e) => Err(ToolError::io(format!("can't access {display_path}"), e)),
    }
}

fn ensure_writable_file_in(
    root: &Path,
    display_path: &str,
    canon: PathBuf,
) -> Result<PathBuf, ToolError> {
    if !canon.starts_with(root) {
        return Err(ToolError::outside_project(display_path, root));
    }
    if canon == root {
        return Err(ToolError::InvalidInput(format!(
            "{display_path} resolves to the project root"
        )));
    }
    if canon.is_dir() {
        return Err(ToolError::InvalidInput(format!(
            "{display_path} is a directory"
        )));
    }
    Ok(canon)
}

fn resolve_missing_path(
    root: &Path,
    display_path: &str,
    candidate: &Path,
) -> Result<PathBuf, ToolError> {
    let ancestor = candidate
        .ancestors()
        .find_map(|anc| match fs::symlink_metadata(anc) {
            Ok(_) => Some(Ok(anc)),
            Err(e) if is_missing_or_not_dir(&e) => None,
            Err(e) => Some(Err(e)),
        })
        .transpose()
        .map_err(|e| ToolError::io(format!("can't access {display_path}"), e))?
        .ok_or_else(|| ToolError::InvalidInput(format!("can't resolve {display_path}")))?;

    let canon_ancestor = fs::canonicalize(ancestor)
        .map_err(|e| ToolError::io(format!("can't resolve {display_path}"), e))?;
    if !canon_ancestor.starts_with(root) {
        return Err(ToolError::outside_project(display_path, root));
    }
    if !canon_ancestor.is_dir() {
        return Err(ToolError::InvalidInput(format!(
            "parent {} of {display_path} is not a directory",
            ancestor.display()
        )));
    }

    let tail = candidate
        .strip_prefix(ancestor)
        .map_err(|_| ToolError::InvalidInput(format!("can't resolve {display_path}")))?;
    let mut resolved = canon_ancestor;
    for comp in tail.components() {
        match comp {
            Component::Normal(seg) => resolved.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ToolError::outside_project(display_path, root));
            }
        }
    }
    if resolved == root {
        return Err(ToolError::InvalidInput(format!(
            "{display_path} resolves to the project root"
        )));
    }
    if fs::symlink_metadata(&resolved).is_ok() {
        return Err(ToolError::InvalidInput(format!(
            "{display_path} is not a valid file path"
        )));
    }
    Ok(resolved)
}

fn is_missing_or_not_dir(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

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
    fn resolves_existing_new_and_nested_paths_inside_root() {
        let tree = TempTree::new("resolve_ok");
        tree.write("existing.txt", "hi\n");
        tree.mkdir("dir");

        assert_eq!(
            resolve_write_path_in(&tree.root, "existing.txt").unwrap(),
            tree.root.join("existing.txt")
        );
        assert_eq!(
            resolve_write_path_in(&tree.root, "./dir/new.txt").unwrap(),
            tree.root.join("dir/new.txt")
        );
        assert_eq!(
            resolve_write_path_in(&tree.root, "a/b/c/nested.txt").unwrap(),
            tree.root.join("a/b/c/nested.txt")
        );
    }

    #[test]
    fn refuses_outside_paths_root_empty_and_directories() {
        let tree = TempTree::new("resolve_bad");
        tree.mkdir("sub");
        tree.write("real.txt", "ok\n");

        for bad in [
            "",
            "   ",
            ".",
            "sub",
            "sub/",
            "sub/.",
            "newdir/",
            "newdir/.",
            "real.txt/",
            "real.txt/.",
            "real.txt/child.txt",
            "..",
            "/etc/passwd",
            "a/../../outside",
            "sub/../../outside",
        ] {
            let err = resolve_write_path_in(&tree.root, bad).unwrap_err();
            assert!(!err.to_string().is_empty(), "expected error for {bad:?}");
        }

        for outside in ["..", "/etc/passwd", "a/../../outside", "sub/../../outside"] {
            let err = resolve_write_path_in(&tree.root, outside).unwrap_err();
            assert!(
                matches!(err, ToolError::OutsideProject { .. }),
                "{outside}: {err:?}"
            );
            assert!(
                err.to_string().contains("outside the project"),
                "{outside}: {err}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlinks_pointing_outside_and_allows_symlinks_inside() {
        use std::os::unix::fs::symlink;

        let tree = TempTree::new("resolve_symlinks");
        tree.write("real.txt", "ok\n");
        tree.mkdir("dir");

        symlink("/etc/hosts", tree.root.join("out_existing")).unwrap();
        for p in ["out_existing", "out_existing/", "out_existing/."] {
            let err = resolve_write_path_in(&tree.root, p)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("outside the project")
                    || err.contains("not a")
                    || err.contains("directory"),
                "{p}: {err}"
            );
        }

        symlink("/etc/capy_nonexistent_xyz", tree.root.join("out_dangling")).unwrap();
        for p in ["out_dangling", "out_dangling/", "out_dangling/."] {
            let err = resolve_write_path_in(&tree.root, p)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("outside the project")
                    || err.contains("not a")
                    || err.contains("directory"),
                "{p}: {err}"
            );
        }

        symlink("/etc", tree.root.join("out_dir")).unwrap();
        let err = format!(
            "{:#}",
            resolve_write_path_in(&tree.root, "out_dir/new.txt").unwrap_err()
        );
        assert!(err.contains("outside the project"), "{err}");

        symlink("real.txt", tree.root.join("in_existing")).unwrap();
        assert_eq!(
            resolve_write_path_in(&tree.root, "in_existing").unwrap(),
            tree.root.join("real.txt")
        );

        symlink("dir/future.txt", tree.root.join("in_dangling")).unwrap();
        assert_eq!(
            resolve_write_path_in(&tree.root, "in_dangling").unwrap(),
            tree.root.join("dir/future.txt")
        );

        symlink("loop_b", tree.root.join("loop_a")).unwrap();
        symlink("loop_a", tree.root.join("loop_b")).unwrap();
        let err = format!(
            "{:#}",
            resolve_write_path_in(&tree.root, "loop_a").unwrap_err()
        );
        assert!(err.contains("symbolic links"), "{err}");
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
