use super::ToolError;
use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

const MAX_SYMLINK_DEPTH: usize = 40;

pub const DEFAULT_DENY_PATTERNS: &[&str] = &[
    ".git",
    ".git/**",
    "**/.git",
    "**/.git/**",
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    "**/*.pem",
    "**/*.key",
];

/// Enforces a canonicalized project-root boundary and sensitive-path deny globs
/// across all file tools.
#[derive(Clone, Debug)]
pub struct PathGuard {
    root: PathBuf,
    deny_set: GlobSet,
    write_deny_set: GlobSet,
    allow_outside_root: bool,
    external_denied_paths: Vec<PathBuf>,
}

fn compile_glob_set(patterns: &[String]) -> Result<GlobSet, ToolError> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        let norm = pat.trim().trim_start_matches("./").trim_end_matches('/');
        if norm.is_empty() {
            return Err(ToolError::InvalidInput(format!(
                "invalid deny path pattern `{pat}`: must not be empty"
            )));
        }
        let glob = GlobBuilder::new(norm)
            .literal_separator(true)
            .case_insensitive(true)
            .build()
            .map_err(|e| {
                ToolError::InvalidInput(format!("invalid deny path pattern `{pat}`: {e}"))
            })?;
        builder.add(glob);
    }
    builder
        .build()
        .map_err(|e| ToolError::InvalidInput(format!("failed to compile deny patterns: {e}")))
}

impl PathGuard {
    pub fn new(root: impl AsRef<Path>, deny_patterns: &[String]) -> Result<Self, ToolError> {
        let root = root
            .as_ref()
            .canonicalize()
            .map_err(|e| ToolError::io("can't resolve project root", e))?;
        let deny_set = compile_glob_set(deny_patterns)?;
        Ok(Self {
            root,
            deny_set,
            write_deny_set: GlobSet::empty(),
            allow_outside_root: false,
            external_denied_paths: Vec::new(),
        })
    }

    /// Configures write-only deny globs (reads remain allowed while `write_file`
    /// and `edit_file` are blocked).
    pub fn with_write_denies(mut self, patterns: &[String]) -> Result<Self, ToolError> {
        self.write_deny_set = compile_glob_set(patterns)?;
        Ok(self)
    }

    /// Allows file tools to read and write paths outside the project root
    /// (intended for disposable benchmark containers running without a sandbox).
    /// Deny patterns and sensitive credential paths (`credentials.toml`, `~/.ssh`, etc.)
    /// continue to apply both inside and outside the project root.
    pub fn with_allow_outside_root(mut self, allow: bool) -> Self {
        self.allow_outside_root = allow;
        self.external_denied_paths = if allow {
            let mut denied = capy_core::sandbox::user_home_dir()
                .map(|h| capy_core::sandbox::default_denied_read_paths(&h))
                .unwrap_or_default();
            if let Some(creds) = capy_core::credentials::credentials_path() {
                let resolved =
                    capy_core::sandbox::canonicalize_or_normalize(&creds).unwrap_or(creds);
                if !denied.contains(&resolved) {
                    denied.push(resolved);
                }
            }
            denied
        } else {
            Vec::new()
        };
        self
    }

    pub fn default_for(root: impl AsRef<Path>) -> Result<Self, ToolError> {
        let patterns: Vec<String> = DEFAULT_DENY_PATTERNS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        Self::new(root, &patterns)
    }

    pub fn with_extra_denies(root: impl AsRef<Path>, extra: &[String]) -> Result<Self, ToolError> {
        let mut patterns: Vec<String> = DEFAULT_DENY_PATTERNS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        patterns.extend(extra.iter().cloned());
        Self::new(root, &patterns)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn rel_display(&self, target: &Path, fallback: &str) -> String {
        target
            .strip_prefix(&self.root)
            .ok()
            .map(|p| p.display().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| fallback.to_string())
    }

    /// Returns true if `path` (or any of its ancestors) matches a deny glob or
    /// sensitive external credential path.
    pub fn is_denied(&self, path: &Path) -> bool {
        if let Ok(rel) = path.strip_prefix(&self.root) {
            return rel
                .ancestors()
                .take_while(|a| !a.as_os_str().is_empty())
                .any(|a| self.deny_set.is_match(a));
        }
        if !self.allow_outside_root {
            return false;
        }
        self.matches_external_deny(path)
    }

    /// Returns true if `path` matches any configured deny glob or external credential
    /// path, regardless of whether `allow_outside_root` is enabled.
    pub fn matches_deny_pattern(&self, path: &Path) -> bool {
        if let Ok(rel) = path.strip_prefix(&self.root) {
            return rel
                .ancestors()
                .take_while(|a| !a.as_os_str().is_empty())
                .any(|a| self.deny_set.is_match(a));
        }
        self.matches_external_deny(path)
    }

    fn matches_external_deny(&self, path: &Path) -> bool {
        let resolved = capy_core::sandbox::canonicalize_or_normalize(path)
            .unwrap_or_else(|_| path.to_path_buf());
        if self
            .external_denied_paths
            .iter()
            .any(|d| resolved == *d || resolved.starts_with(d))
        {
            return true;
        }
        let stripped: PathBuf = resolved
            .components()
            .filter(|c| !matches!(c, Component::RootDir | Component::Prefix(_)))
            .collect();
        stripped
            .ancestors()
            .take_while(|a| !a.as_os_str().is_empty())
            .any(|a| self.deny_set.is_match(a))
    }

    /// Returns true if `path` (or any of its ancestors under `self.root`) matches a write-deny glob.
    pub fn is_write_denied(&self, path: &Path) -> bool {
        let Ok(rel) = path.strip_prefix(&self.root) else {
            return false;
        };
        rel.ancestors()
            .take_while(|a| !a.as_os_str().is_empty())
            .any(|a| self.write_deny_set.is_match(a))
    }

    /// Resolves an existing file or directory inside the project root and rejects denied paths.
    pub fn resolve_existing(&self, path: &str) -> Result<PathBuf, ToolError> {
        if path.trim().is_empty() {
            return Err(ToolError::InvalidInput("path must not be empty".into()));
        }
        let candidate = self.join_candidate(path);
        // canonicalize resolves `..` and symlinks, so both boundary and deny checks
        // evaluate the real target path.
        let full = fs::canonicalize(&candidate)
            .map_err(|e| ToolError::io(format!("can't open {path}"), e))?;
        if !self.allow_outside_root && !full.starts_with(&self.root) {
            return Err(ToolError::outside_project(path, &self.root));
        }
        if self.is_denied(&full) {
            return Err(ToolError::Denied(format!(
                "{} is protected by path deny rules",
                self.rel_display(&full, path)
            )));
        }
        Ok(full)
    }

    /// Resolves a writable file path (existing or not yet created) inside the project root
    /// and rejects directories, outside-root escapes, and denied sensitive paths.
    pub fn resolve_write(&self, path: &str) -> Result<PathBuf, ToolError> {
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
        let candidate = self.join_candidate(path);
        let target = self.resolve_write_candidate(path, &candidate, 0)?;
        if self.is_denied(&target) {
            return Err(ToolError::Denied(format!(
                "{} is protected by path deny rules",
                self.rel_display(&target, path)
            )));
        }
        if self.is_write_denied(&target) {
            return Err(ToolError::Denied(format!(
                "{} is write-protected by harness rules",
                self.rel_display(&target, path)
            )));
        }
        Ok(target)
    }

    fn join_candidate(&self, path: &str) -> PathBuf {
        let p = Path::new(path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }

    fn resolve_write_candidate(
        &self,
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
                        return self.ensure_writable_file(display_path, canon);
                    }
                    let link_target = fs::read_link(candidate).map_err(|e| {
                        ToolError::io(format!("can't read symlink {display_path}"), e)
                    })?;
                    let next = if link_target.is_absolute() {
                        link_target
                    } else {
                        candidate.parent().unwrap_or(&self.root).join(link_target)
                    };
                    return self.resolve_write_candidate(display_path, &next, depth + 1);
                }
                let canon = fs::canonicalize(candidate)
                    .map_err(|e| ToolError::io(format!("can't resolve {display_path}"), e))?;
                self.ensure_writable_file(display_path, canon)
            }
            Err(e) if is_missing_or_not_dir(&e) => {
                self.resolve_missing_path(display_path, candidate)
            }
            Err(e) => Err(ToolError::io(format!("can't access {display_path}"), e)),
        }
    }

    fn ensure_writable_file(
        &self,
        display_path: &str,
        canon: PathBuf,
    ) -> Result<PathBuf, ToolError> {
        if !self.allow_outside_root && !canon.starts_with(&self.root) {
            return Err(ToolError::outside_project(display_path, &self.root));
        }
        if canon == self.root {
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
        &self,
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
        if !self.allow_outside_root && !canon_ancestor.starts_with(&self.root) {
            return Err(ToolError::outside_project(display_path, &self.root));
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
                    if self.allow_outside_root {
                        return Err(ToolError::InvalidInput(format!(
                            "can't resolve {display_path}"
                        )));
                    }
                    return Err(ToolError::outside_project(display_path, &self.root));
                }
            }
        }
        if resolved == self.root {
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
}

fn is_missing_or_not_dir(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::TempTree;
    use crate::{EditFileTool, GlobTool, GrepTool, ReadFileTool, WriteFileTool};
    use serde_json::json;

    #[test]
    fn resolves_existing_new_and_nested_paths_inside_root() {
        let tree = TempTree::new("pg_ok");
        tree.write("existing.txt", "hi\n");
        tree.mkdir("dir");
        let guard = PathGuard::default_for(&tree.root).unwrap();

        assert_eq!(guard.resolve_existing(".").unwrap(), tree.root);
        assert_eq!(
            guard.resolve_existing("dir").unwrap(),
            tree.root.join("dir")
        );
        assert_eq!(
            guard.resolve_existing("dir/../existing.txt").unwrap(),
            tree.root.join("existing.txt")
        );
        assert_eq!(
            guard.resolve_write("existing.txt").unwrap(),
            tree.root.join("existing.txt")
        );
        assert_eq!(
            guard.resolve_write("./dir/new.txt").unwrap(),
            tree.root.join("dir/new.txt")
        );
        assert_eq!(
            guard.resolve_write("a/b/c/nested.txt").unwrap(),
            tree.root.join("a/b/c/nested.txt")
        );
    }

    #[test]
    fn refuses_outside_paths_root_empty_and_directories() {
        let tree = TempTree::new("pg_bad");
        tree.mkdir("sub");
        tree.write("real.txt", "ok\n");
        let guard = PathGuard::default_for(&tree.root).unwrap();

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
            assert!(
                guard.resolve_write(bad).is_err(),
                "expected err for {bad:?}"
            );
        }

        for outside in ["..", "/etc", "a/../../outside", "sub/../../outside"] {
            let err = guard.resolve_write(outside).unwrap_err();
            assert!(
                matches!(err, ToolError::OutsideProject { .. }),
                "{outside}: {err:?}"
            );
        }

        for outside in ["..", "/etc", "sub/../../"] {
            let err = guard.resolve_existing(outside).unwrap_err();
            assert!(
                matches!(err, ToolError::OutsideProject { .. }),
                "{outside}: {err:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlinks_pointing_outside_and_allows_symlinks_inside() {
        use std::os::unix::fs::symlink;

        let tree = TempTree::new("pg_symlinks");
        tree.write("real.txt", "ok\n");
        tree.mkdir("dir");
        let guard = PathGuard::default_for(&tree.root).unwrap();

        symlink("/etc/hosts", tree.root.join("out_existing")).unwrap();
        assert!(matches!(
            guard.resolve_existing("out_existing").unwrap_err(),
            ToolError::OutsideProject { .. }
        ));
        assert!(guard.resolve_write("out_existing").is_err());

        symlink("/etc/capy_nonexistent_xyz", tree.root.join("out_dangling")).unwrap();
        assert!(guard.resolve_write("out_dangling").is_err());

        symlink("/etc", tree.root.join("out_dir")).unwrap();
        assert!(matches!(
            guard.resolve_write("out_dir/new.txt").unwrap_err(),
            ToolError::OutsideProject { .. }
        ));

        symlink("real.txt", tree.root.join("in_existing")).unwrap();
        assert_eq!(
            guard.resolve_write("in_existing").unwrap(),
            tree.root.join("real.txt")
        );

        symlink("dir/future.txt", tree.root.join("in_dangling")).unwrap();
        assert_eq!(
            guard.resolve_write("in_dangling").unwrap(),
            tree.root.join("dir/future.txt")
        );

        symlink("loop_b", tree.root.join("loop_a")).unwrap();
        symlink("loop_a", tree.root.join("loop_b")).unwrap();
        assert!(
            guard
                .resolve_write("loop_a")
                .unwrap_err()
                .to_string()
                .contains("symbolic links")
        );
    }

    #[test]
    fn denies_sensitive_paths_and_allows_lookalikes() {
        let tree = TempTree::new("pg_sensitive");
        tree.write(".env", "SECRET=hunter2\n");
        tree.write("sub/.env.local", "TOKEN=abc\n");
        tree.write(".git/config", "[core]\n");
        tree.write("certs/server.key", "KEY\n");
        tree.write("certs/ca.pem", "PEM\n");
        tree.write("src/env.rs", "fn env() {}\n");
        tree.write("vendor/sub/.git/config", "[core]\n");
        tree.write("vendor/sub/.git/hooks/post-checkout", "#!/bin/sh\n");
        tree.write("Cargo.toml", "[package]\n");
        let guard = PathGuard::default_for(&tree.root).unwrap();

        for secret in [
            ".env",
            "sub/.env.local",
            ".git/config",
            "vendor/sub/.git/config",
            "vendor/sub/.git/hooks/post-checkout",
            "certs/server.key",
            "certs/ca.pem",
        ] {
            let r_err = guard.resolve_existing(secret).unwrap_err();
            assert!(matches!(r_err, ToolError::Denied(_)), "{secret}: {r_err:?}");
            let w_err = guard.resolve_write(secret).unwrap_err();
            assert!(matches!(w_err, ToolError::Denied(_)), "{secret}: {w_err:?}");
        }

        for allowed in ["src/env.rs", "Cargo.toml"] {
            assert!(guard.resolve_existing(allowed).is_ok(), "{allowed}");
            assert!(guard.resolve_write(allowed).is_ok(), "{allowed}");
        }

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(".env", tree.root.join("innocent.txt")).unwrap();
            let err = guard.resolve_existing("innocent.txt").unwrap_err();
            assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
            let w_err = guard.resolve_write("innocent.txt").unwrap_err();
            assert!(matches!(w_err, ToolError::Denied(_)), "{w_err:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_root_normalizes_cleanly() {
        let tree = TempTree::new("pg_symroot");
        tree.write("ok.txt", "hello\n");
        let link = std::env::temp_dir().join(format!("capy_symroot_link_{}", std::process::id()));
        let _ = fs::remove_file(&link);
        std::os::unix::fs::symlink(&tree.root, &link).unwrap();

        let guard = PathGuard::default_for(&link).unwrap();
        let resolved = guard.resolve_existing("ok.txt").unwrap();
        let _ = fs::remove_file(&link);
        assert_eq!(resolved, tree.root.join("ok.txt"));
        assert_eq!(guard.root(), &tree.root);
    }

    #[tokio::test]
    async fn all_five_file_tools_enforce_path_guard() {
        let tree = TempTree::new("pg_all_tools");
        tree.write(".env", "SECRET=hunter2\n");
        tree.write("visible.txt", "hello\n");
        let guard = PathGuard::default_for(&tree.root).unwrap();

        let read_err = ReadFileTool::boxed(guard.clone())
            .run(json!({ "path": ".env" }))
            .await
            .unwrap_err();
        assert!(matches!(read_err, ToolError::Denied(_)), "{read_err:?}");

        let glob_out = GlobTool::boxed(guard.clone())
            .run(json!({ "pattern": "**/*" }))
            .await
            .unwrap();
        assert!(glob_out.contains("visible.txt"), "{glob_out}");
        assert!(!glob_out.contains(".env"), "{glob_out}");

        let grep_out = GrepTool::boxed(guard.clone())
            .run(json!({ "pattern": "hunter2" }))
            .await
            .unwrap();
        assert!(grep_out.contains("no matches"), "{grep_out}");

        let write_err = WriteFileTool::boxed(guard.clone())
            .preview(&json!({ "path": ".env", "content": "overwritten\n" }))
            .unwrap_err();
        assert!(matches!(write_err, ToolError::Denied(_)), "{write_err:?}");

        let edit_err = EditFileTool::boxed(guard)
            .preview(&json!({
                "path": ".env",
                "old_string": "hunter2",
                "new_string": "nope"
            }))
            .unwrap_err();
        assert!(matches!(edit_err, ToolError::Denied(_)), "{edit_err:?}");

        assert_eq!(
            fs::read_to_string(tree.root.join(".env")).unwrap(),
            "SECRET=hunter2\n"
        );
    }

    #[tokio::test]
    async fn directory_name_in_deny_paths_blocks_nested_files() {
        let tree = TempTree::new("pg_deny_dir");
        tree.write("secrets/api.txt", "TOP_SECRET\n");
        tree.write("secrets/nested/token.txt", "TOKEN\n");
        tree.write("public.txt", "hello\n");
        let guard = PathGuard::with_extra_denies(&tree.root, &["secrets".into()]).unwrap();

        for secret in ["secrets/api.txt", "secrets/nested/token.txt"] {
            assert!(matches!(
                guard.resolve_existing(secret),
                Err(ToolError::Denied(_))
            ));
            assert!(matches!(
                guard.resolve_write(secret),
                Err(ToolError::Denied(_))
            ));
        }

        let glob_out = GlobTool::boxed(guard.clone())
            .run(json!({ "pattern": "**/*" }))
            .await
            .unwrap();
        assert!(glob_out.contains("public.txt"), "{glob_out}");
        assert!(!glob_out.contains("secrets"), "{glob_out}");

        let grep_out = GrepTool::boxed(guard)
            .run(json!({ "pattern": "TOP_SECRET|TOKEN" }))
            .await
            .unwrap();
        assert!(grep_out.contains("no matches"), "{grep_out}");
    }

    #[tokio::test]
    async fn default_deny_patterns_match_case_insensitively() {
        let tree = TempTree::new("pg_case_insensitive");
        tree.write(".ENV", "SECRET=upper\n");
        tree.write("certs/ca.PEM", "PRIVATE KEY\n");
        tree.write("tls/server.KEY", "SECRET KEY\n");
        tree.write("public.txt", "ok\n");
        let guard = PathGuard::default_for(&tree.root).unwrap();

        for secret in [".ENV", ".Env.local", "certs/ca.PEM", "tls/server.KEY"] {
            assert!(
                matches!(guard.resolve_write(secret), Err(ToolError::Denied(_))),
                "{secret} should be denied for write"
            );
        }
        for existing in [".ENV", "certs/ca.PEM", "tls/server.KEY"] {
            assert!(
                matches!(guard.resolve_existing(existing), Err(ToolError::Denied(_))),
                "{existing} should be denied for read"
            );
        }

        let glob_out = GlobTool::boxed(guard.clone())
            .run(json!({ "pattern": "**/*" }))
            .await
            .unwrap();
        assert!(glob_out.contains("public.txt"), "{glob_out}");
        assert!(!glob_out.contains(".ENV"), "{glob_out}");
        assert!(!glob_out.contains(".PEM"), "{glob_out}");
        assert!(!glob_out.contains(".KEY"), "{glob_out}");

        let grep_out = GrepTool::boxed(guard)
            .run(json!({ "pattern": "SECRET|PRIVATE" }))
            .await
            .unwrap();
        assert!(grep_out.contains("no matches"), "{grep_out}");
    }

    #[tokio::test]
    async fn write_denies_allow_reads_but_block_writes_edits_and_symlinks() {
        let tree = TempTree::new("pg_write_deny");
        tree.write(".capy/features.json", "{\"ok\":true}\n");
        tree.write(".capy/verify.toml", "language = \"rust\"\n");
        tree.write(".capy/progress.md", "# Progress\n");

        let guard = PathGuard::default_for(&tree.root)
            .unwrap()
            .with_write_denies(&[
                ".capy/features.json".into(),
                ".capy/verify.toml".into(),
                ".capy/progress.md".into(),
            ])
            .unwrap();

        for protected in [
            ".capy/features.json",
            ".capy/verify.toml",
            ".capy/progress.md",
        ] {
            let read_out = ReadFileTool::boxed(guard.clone())
                .run(json!({ "path": protected }))
                .await
                .unwrap();
            assert!(!read_out.is_empty(), "{protected}");

            let write_err = WriteFileTool::boxed(guard.clone())
                .preview(&json!({ "path": protected, "content": "hacked\n" }))
                .unwrap_err();
            assert!(
                matches!(write_err, ToolError::Denied(_)),
                "{protected}: {write_err:?}"
            );

            let edit_err = EditFileTool::boxed(guard.clone())
                .preview(&json!({
                    "path": protected,
                    "old_string": "a",
                    "new_string": "b"
                }))
                .unwrap_err();
            assert!(
                matches!(edit_err, ToolError::Denied(_)),
                "{protected}: {edit_err:?}"
            );
        }

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(".capy/features.json", tree.root.join("alias.json"))
                .unwrap();
            let err = guard.resolve_write("alias.json").unwrap_err();
            assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        }
    }

    #[test]
    fn deny_paths_normalize_trailing_slash_and_leading_dot_slash() {
        let tree = TempTree::new("deny_norm");
        tree.write("secrets/api.key", "secret");
        tree.write(".env.prod", "TOKEN=1");

        let guard =
            PathGuard::with_extra_denies(&tree.root, &["secrets/".into(), "./.env.prod".into()])
                .unwrap();
        assert!(matches!(
            guard.resolve_existing("secrets/api.key"),
            Err(ToolError::Denied(_))
        ));
        assert!(matches!(
            guard.resolve_write("secrets/new.key"),
            Err(ToolError::Denied(_))
        ));
        assert!(matches!(
            guard.resolve_existing(".env.prod"),
            Err(ToolError::Denied(_))
        ));
    }

    #[tokio::test]
    async fn allow_outside_root_permits_external_file_tools_while_keeping_denies() {
        let parent = TempTree::new("outside_parent");
        let proj_dir = parent.root.join("proj");
        let ext_dir = parent.root.join("ext");
        fs::create_dir_all(&proj_dir).unwrap();
        fs::create_dir_all(proj_dir.join(".git/hooks")).unwrap();
        fs::create_dir_all(&ext_dir).unwrap();
        fs::write(proj_dir.join(".env"), "SECRET=1\n").unwrap();
        fs::create_dir_all(ext_dir.join("packet")).unwrap();
        fs::write(ext_dir.join("packet/doc.md"), "hello from /app/packet\n").unwrap();
        fs::write(ext_dir.join(".env"), "EXT_SECRET=1\n").unwrap();

        let guard = PathGuard::default_for(&proj_dir)
            .unwrap()
            .with_write_denies(&["locked/**".into()])
            .unwrap()
            .with_allow_outside_root(true);

        // Reading, globbing, grepping, writing, and editing outside project root work.
        let ext_doc = ext_dir.join("packet/doc.md");
        let read_out = ReadFileTool::boxed(guard.clone())
            .run(json!({ "path": ext_doc.to_str().unwrap() }))
            .await
            .unwrap();
        assert!(read_out.contains("hello from /app/packet"), "{read_out}");

        // Relative outside-root creation (`../ext/rel.txt`) resolves cleanly.
        let rel_created = guard.resolve_write("../ext/rel.txt").unwrap();
        assert_eq!(
            rel_created,
            fs::canonicalize(&ext_dir).unwrap().join("rel.txt")
        );

        let ext_new = ext_dir.join("out/result.txt");
        WriteFileTool::boxed(guard.clone())
            .run(json!({ "path": ext_new.to_str().unwrap(), "content": "alpha\n" }))
            .await
            .unwrap();
        EditFileTool::boxed(guard.clone())
            .run(json!({
                "path": ext_new.to_str().unwrap(),
                "old_string": "alpha",
                "new_string": "beta"
            }))
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&ext_new).unwrap(), "beta\n");

        let glob_out = GlobTool::boxed(guard.clone())
            .run(json!({ "path": ext_dir.to_str().unwrap(), "pattern": "**/*.md" }))
            .await
            .unwrap();
        assert!(glob_out.contains("doc.md"), "{glob_out}");

        let grep_out = GrepTool::boxed(guard.clone())
            .run(json!({ "path": ext_dir.to_str().unwrap(), "pattern": "beta" }))
            .await
            .unwrap();
        assert!(grep_out.contains("result.txt"), "{grep_out}");

        // Sensitive project-root and external deny rules still apply.
        assert!(matches!(
            guard.resolve_existing(".env"),
            Err(ToolError::Denied(_))
        ));
        assert!(matches!(
            guard.resolve_write(".env.local"),
            Err(ToolError::Denied(_))
        ));
        assert!(matches!(
            guard.resolve_write("locked/file.txt"),
            Err(ToolError::Denied(_))
        ));
        assert!(matches!(
            guard.resolve_existing(ext_dir.join(".env").to_str().unwrap()),
            Err(ToolError::Denied(_))
        ));
        if let Some(creds) = capy_core::credentials::credentials_path() {
            assert!(
                guard.is_denied(&creds),
                "credentials.toml must remain denied"
            );
        }

        // `..` after a missing segment must never bypass `.git` via symlinks.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(proj_dir.join(".git"), proj_dir.join("link")).unwrap();
            assert!(
                guard
                    .resolve_write("missing/../link/hooks/post-checkout")
                    .is_err()
            );
        }
    }
}
