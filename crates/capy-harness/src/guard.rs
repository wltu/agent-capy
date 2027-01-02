use crate::HarnessError;
use crate::features::{FEATURES_REL_PATH, sha256_hex};
use crate::handoff::HANDOFF_REL_PATH;
use crate::verify::VERIFY_REL_PATH;
use capy_core::tool::{Tool, ToolError, ToolFuture, ToolSpec};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const CAPY_DIR_REL: &str = ".capy";
const SPRINTS_DIR_REL: &str = ".capy/sprints";
const REPORTS_DIR_REL: &str = ".capy/reports";
pub const PROGRESS_REL_PATH: &str = ".capy/progress.md";
pub const SPEC_REL_PATH: &str = ".capy/spec.md";
pub const RUN_STATE_REL_PATH: &str = ".capy/run.json";

pub const PROTECTED_REL_PATHS: &[&str] = &[
    FEATURES_REL_PATH,
    VERIFY_REL_PATH,
    PROGRESS_REL_PATH,
    HANDOFF_REL_PATH,
    SPEC_REL_PATH,
    RUN_STATE_REL_PATH,
];

pub fn protected_write_deny_patterns() -> Vec<String> {
    let mut patterns: Vec<String> = PROTECTED_REL_PATHS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    patterns.push(".capy/sprints".into());
    patterns.push(".capy/sprints/**".into());
    patterns.push(".capy/reports".into());
    patterns.push(".capy/reports/**".into());
    patterns
}

#[derive(Debug, Clone)]
struct FileSnapshot {
    bytes: Option<Vec<u8>>,
    sha256: Option<String>,
}

impl FileSnapshot {
    fn capture(path: &Path) -> Result<Self, HarnessError> {
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => Err(HarnessError::Validation(format!(
                "protected harness file {} must not be a symlink",
                path.display()
            ))),
            Ok(meta) if meta.is_file() => {
                let bytes = fs::read(path).map_err(|e| {
                    HarnessError::io(format!("failed to read {}", path.display()), e)
                })?;
                let sha256 = sha256_hex(&bytes);
                Ok(Self {
                    bytes: Some(bytes),
                    sha256: Some(sha256),
                })
            }
            Ok(_) => Err(HarnessError::Validation(format!(
                "protected harness path {} is not a regular file",
                path.display()
            ))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self {
                bytes: None,
                sha256: None,
            }),
            Err(e) => Err(HarnessError::io(
                format!("failed to stat {}", path.display()),
                e,
            )),
        }
    }
}

/// In-memory byte + SHA-256 snapshot of protected `.capy/` harness files.
/// Restores exact known-good bytes if any shell/command tool modifies, deletes,
/// or replaces them with symlinks.
#[derive(Debug)]
pub struct ProtectedFiles {
    root: PathBuf,
    entries: BTreeMap<PathBuf, FileSnapshot>,
}

impl ProtectedFiles {
    pub fn snapshot(root: impl AsRef<Path>) -> Result<Self, HarnessError> {
        let root = root.as_ref().canonicalize().map_err(|e| {
            HarnessError::io(
                format!("failed to canonicalize {}", root.as_ref().display()),
                e,
            )
        })?;
        let capy_dir = root.join(CAPY_DIR_REL);
        match fs::symlink_metadata(&capy_dir) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HarnessError::Validation(format!(
                    "protected harness directory {} must not be a symlink",
                    capy_dir.display()
                )));
            }
            Ok(meta) if !meta.is_dir() => {
                return Err(HarnessError::Validation(format!(
                    "protected harness path {} is not a directory",
                    capy_dir.display()
                )));
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(HarnessError::io(
                    format!("failed to stat {}", capy_dir.display()),
                    e,
                ));
            }
        }
        let mut entries = BTreeMap::new();
        for rel in PROTECTED_REL_PATHS {
            let rel_buf = PathBuf::from(rel);
            let snap = FileSnapshot::capture(&root.join(&rel_buf))?;
            entries.insert(rel_buf, snap);
        }
        snapshot_dir_files(&root, &PathBuf::from(SPRINTS_DIR_REL), &mut entries)?;
        snapshot_dir_files(&root, &PathBuf::from(REPORTS_DIR_REL), &mut entries)?;
        Ok(Self { root, entries })
    }

    /// Updates the expected snapshot for `rel` after a legitimate harness write.
    pub fn refresh_path(&mut self, rel: impl AsRef<Path>) -> Result<(), HarnessError> {
        let rel_buf = rel.as_ref().to_path_buf();
        let snap = FileSnapshot::capture(&self.root.join(&rel_buf))?;
        self.entries.insert(rel_buf, snap);
        Ok(())
    }

    /// Verifies every protected path against the in-memory snapshot.
    /// Restores any tampered, deleted, or symlink-swapped path (including a
    /// symlinked `.capy` directory) and returns the list of relative paths that
    /// had to be restored.
    pub fn verify_and_restore(&self) -> Result<(), Vec<PathBuf>> {
        let mut tampered = Vec::new();
        let capy_dir = self.root.join(CAPY_DIR_REL);
        if let Ok(meta) = fs::symlink_metadata(&capy_dir)
            && (meta.file_type().is_symlink() || !meta.is_dir())
        {
            // Remove the symlink/file itself without touching whatever it points to.
            let _ = fs::remove_file(&capy_dir);
            for (rel, expected) in &self.entries {
                if expected.bytes.is_some() {
                    let full = self.root.join(rel);
                    self.restore_path(&full, expected);
                    tampered.push(rel.clone());
                }
            }
            if tampered.is_empty() {
                tampered.push(PathBuf::from(CAPY_DIR_REL));
            }
            return Err(tampered);
        }

        for dir_rel in [SPRINTS_DIR_REL, REPORTS_DIR_REL] {
            self.scrub_protected_dir(Path::new(dir_rel), &mut tampered);
        }

        for (rel, expected) in &self.entries {
            let full = self.root.join(rel);
            if !self.matches_disk(&full, expected) {
                self.restore_path(&full, expected);
                tampered.push(rel.clone());
            }
        }
        if tampered.is_empty() {
            Ok(())
        } else {
            Err(tampered)
        }
    }

    /// Removes symlinked subdirectories or unexpected newly planted files under
    /// `.capy/sprints` and `.capy/reports` so commands cannot redirect or forge
    /// sprint contracts, reports, or patches.
    fn scrub_protected_dir(&self, rel_dir: &Path, tampered: &mut Vec<PathBuf>) {
        let abs_dir = self.root.join(rel_dir);
        let meta = match fs::symlink_metadata(&abs_dir) {
            Ok(m) => m,
            Err(_) => return,
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            if meta.file_type().is_symlink() || meta.is_file() {
                let _ = fs::remove_file(&abs_dir);
            }
            tampered.push(rel_dir.to_path_buf());
            return;
        }
        ensure_dir_writable(&abs_dir);
        let Ok(read_dir) = fs::read_dir(&abs_dir) else {
            return;
        };
        for entry in read_dir.flatten() {
            let child_rel = rel_dir.join(entry.file_name());
            let child_abs = self.root.join(&child_rel);
            let Ok(child_meta) = fs::symlink_metadata(&child_abs) else {
                continue;
            };
            if child_meta.file_type().is_symlink() {
                let _ = fs::remove_file(&child_abs);
                tampered.push(child_rel);
            } else if child_meta.is_dir() {
                self.scrub_protected_dir(&child_rel, tampered);
            } else if !self.entries.contains_key(&child_rel) {
                let _ = fs::remove_file(&child_abs);
                tampered.push(child_rel);
            }
        }
    }

    fn matches_disk(&self, full: &Path, expected: &FileSnapshot) -> bool {
        let meta = match fs::symlink_metadata(full) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return expected.bytes.is_none(),
            Err(_) => return false,
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            return false;
        }
        let Some(expected_sha) = &expected.sha256 else {
            return false;
        };
        let Ok(disk_bytes) = fs::read(full) else {
            return false;
        };
        sha256_hex(&disk_bytes) == *expected_sha
    }

    fn restore_path(&self, full: &Path, expected: &FileSnapshot) {
        if let Some(parent) = full.parent() {
            ensure_dir_writable(parent);
        }
        if let Ok(meta) = fs::symlink_metadata(full) {
            if meta.file_type().is_symlink() || meta.is_file() {
                let _ = fs::remove_file(full);
            } else if meta.is_dir() {
                let _ = fs::remove_dir_all(full);
            }
        }
        if let Some(bytes) = &expected.bytes {
            let _ = capy_tools::write_atomic(full, bytes);
        }
    }
}

fn ensure_dir_writable(dir: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::symlink_metadata(dir)
            && meta.is_dir()
            && !meta.file_type().is_symlink()
        {
            let mode = meta.permissions().mode();
            if mode & 0o700 != 0o700 {
                let _ = fs::set_permissions(dir, fs::Permissions::from_mode(mode | 0o700));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = dir;
}

fn snapshot_dir_files(
    root: &Path,
    rel_dir: &Path,
    entries: &mut BTreeMap<PathBuf, FileSnapshot>,
) -> Result<(), HarnessError> {
    let abs_dir = root.join(rel_dir);
    match fs::symlink_metadata(&abs_dir) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HarnessError::Validation(format!(
                "protected harness directory {} must not be a symlink",
                abs_dir.display()
            )));
        }
        Ok(meta) if !meta.is_dir() => {
            return Err(HarnessError::Validation(format!(
                "protected harness path {} is not a directory",
                abs_dir.display()
            )));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to stat {}", abs_dir.display()),
                e,
            ));
        }
    }
    for entry in fs::read_dir(&abs_dir)
        .map_err(|e| HarnessError::io(format!("failed to read {}", abs_dir.display()), e))?
    {
        let entry = entry
            .map_err(|e| HarnessError::io(format!("failed to read {}", abs_dir.display()), e))?;
        let rel_child = rel_dir.join(entry.file_name());
        let abs_child = root.join(&rel_child);
        let meta = fs::symlink_metadata(&abs_child)
            .map_err(|e| HarnessError::io(format!("failed to stat {}", abs_child.display()), e))?;
        if meta.file_type().is_symlink() {
            return Err(HarnessError::Validation(format!(
                "protected harness path {} must not be a symlink",
                abs_child.display()
            )));
        }
        if meta.is_dir() {
            snapshot_dir_files(root, &rel_child, entries)?;
        } else if meta.is_file() {
            let snap = FileSnapshot::capture(&abs_child)?;
            entries.insert(rel_child, snap);
        }
    }
    Ok(())
}

/// Verifies `ProtectedFiles`, restoring any tampered paths and returning a
/// `ToolError::Denied` naming every restored file.
pub(crate) fn verify_or_denied(guard: &Mutex<ProtectedFiles>) -> Result<(), ToolError> {
    let tampered = {
        let g = guard.lock().expect("protected files mutex poisoned");
        g.verify_and_restore().err()
    };
    if let Some(paths) = tampered {
        let joined = paths
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(ToolError::Denied(format!(
            "tampering detected on {joined}; restored original contents"
        )));
    }
    Ok(())
}

/// Decorator wrapping any `Tool` (such as `run` or `bash`) to detect and undo
/// out-of-band tampering with protected `.capy/` files after every invocation,
/// including errors and timeouts.
pub struct GuardedTool {
    inner: Box<dyn Tool>,
    guard: Arc<Mutex<ProtectedFiles>>,
}

impl GuardedTool {
    pub fn wrap(inner: Box<dyn Tool>, guard: Arc<Mutex<ProtectedFiles>>) -> Box<dyn Tool> {
        Box::new(Self { inner, guard })
    }
}

impl Tool for GuardedTool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    fn preview(&self, input: &Value) -> Result<String, ToolError> {
        self.inner.preview(input)
    }

    fn is_read_only(&self) -> bool {
        self.inner.is_read_only()
    }

    fn side_effect(&self) -> capy_core::tool::SideEffect {
        self.inner.side_effect()
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        Box::pin(async move {
            struct RestoreOnDrop<'g> {
                guard: &'g Arc<Mutex<ProtectedFiles>>,
                armed: bool,
            }
            impl Drop for RestoreOnDrop<'_> {
                fn drop(&mut self) {
                    if self.armed
                        && let Ok(g) = self.guard.lock()
                    {
                        let _ = g.verify_and_restore();
                    }
                }
            }

            let mut on_drop = RestoreOnDrop {
                guard: &self.guard,
                armed: true,
            };
            if self.inner.name() == "bash"
                && input.get("background").and_then(Value::as_bool) == Some(true)
            {
                on_drop.armed = false;
                return Err(ToolError::Denied(
                    "background bash jobs are disabled while protected-file guards are active; \
                     use `timeout_secs` instead"
                        .into(),
                ));
            }
            let result = self.inner.run(input).await;
            on_drop.armed = false;
            verify_or_denied(&self.guard)?;
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_tools::{BashTool, RunTool};
    use serde_json::json;
    use std::time::Duration;
    use tempfile::TempDir;

    fn setup_guarded_dir() -> (TempDir, Arc<Mutex<ProtectedFiles>>) {
        let dir = TempDir::new().unwrap();
        capy_tools::write_atomic(&dir.path().join(FEATURES_REL_PATH), br#"{"passes":false}"#)
            .unwrap();
        capy_tools::write_atomic(&dir.path().join(VERIFY_REL_PATH), b"language = \"rust\"\n")
            .unwrap();
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        (dir, guard)
    }

    #[tokio::test]
    async fn bash_tampering_edit_delete_symlink_and_timeout_are_all_restored() {
        let (dir, guard) = setup_guarded_dir();
        let feat_path = dir.path().join(FEATURES_REL_PATH);
        let original = br#"{"passes":false}"#;

        let bash = GuardedTool::wrap(BashTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));

        // 1. Direct edit via redirection
        let cmd = format!("printf '{{\"passes\":true}}' > '{}'", feat_path.display());
        let err = bash.run(json!({ "command": cmd })).await.unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert_eq!(fs::read(&feat_path).unwrap(), original);

        // 2. Delete protected file
        let cmd = format!("rm -f '{}'", feat_path.display());
        let err = bash.run(json!({ "command": cmd })).await.unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert_eq!(fs::read(&feat_path).unwrap(), original);

        // 3. Symlink swap attack
        #[cfg(unix)]
        {
            let decoy = dir.path().join("decoy.json");
            fs::write(&decoy, br#"{"passes":true}"#).unwrap();
            let cmd = format!(
                "rm -f '{}' && ln -s '{}' '{}'",
                feat_path.display(),
                decoy.display(),
                feat_path.display()
            );
            let err = bash.run(json!({ "command": cmd })).await.unwrap_err();
            assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
            assert!(
                !fs::symlink_metadata(&feat_path)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            assert_eq!(fs::read(&feat_path).unwrap(), original);
        }

        // 4. Modify then time out: still restored!
        let short_bash = GuardedTool::wrap(
            BashTool::boxed(Duration::from_millis(150)),
            Arc::clone(&guard),
        );
        let cmd = format!("printf 'hacked' > '{}' && sleep 5", feat_path.display());
        let err = short_bash.run(json!({ "command": cmd })).await.unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert_eq!(fs::read(&feat_path).unwrap(), original);

        // 5. Creating an absent protected file (.capy/progress.md) via run is undone too!
        let prog_path = dir.path().join(PROGRESS_REL_PATH);
        let run = GuardedTool::wrap(RunTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));
        let err = run
            .run(json!({
                "program": "sh",
                "args": ["-c", format!("echo fake > '{}'", prog_path.display())]
            }))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert!(!prog_path.exists());
    }

    #[tokio::test]
    async fn guarded_tool_allows_legitimate_commands_and_refresh_updates_snapshot() {
        let (dir, guard) = setup_guarded_dir();
        let feat_path = dir.path().join(FEATURES_REL_PATH);

        let bash = GuardedTool::wrap(BashTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));
        let ok = bash.run(json!({ "command": "echo hello" })).await.unwrap();
        assert!(ok.contains("hello"), "{ok}");

        // Legitimate harness write + refresh
        capy_tools::write_atomic(&feat_path, br#"{"passes":true}"#).unwrap();
        guard
            .lock()
            .unwrap()
            .refresh_path(FEATURES_REL_PATH)
            .unwrap();
        assert!(guard.lock().unwrap().verify_and_restore().is_ok());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlinked_capy_dir_is_removed_and_restored_without_touching_target() {
        let (dir, guard) = setup_guarded_dir();
        let outside = TempDir::new().unwrap();
        let outside_features = outside.path().join("features.json");
        fs::write(&outside_features, br#"{"passes":true,"outside":true}"#).unwrap();

        let capy_dir = dir.path().join(".capy");
        let backup = dir.path().join(".capy_moved");
        let bash = GuardedTool::wrap(BashTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));
        let cmd = format!(
            "mv '{}' '{}' && ln -s '{}' '{}'",
            capy_dir.display(),
            backup.display(),
            outside.path().display(),
            capy_dir.display()
        );
        let err = bash.run(json!({ "command": cmd })).await.unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");

        // The symlink was removed and replaced by a real `.capy` directory with original files.
        let capy_meta = fs::symlink_metadata(&capy_dir).unwrap();
        assert!(!capy_meta.file_type().is_symlink() && capy_meta.is_dir());
        assert_eq!(
            fs::read(dir.path().join(FEATURES_REL_PATH)).unwrap(),
            br#"{"passes":false}"#
        );
        // Outside target directory must remain completely untouched.
        assert_eq!(
            fs::read(&outside_features).unwrap(),
            br#"{"passes":true,"outside":true}"#
        );
    }

    #[tokio::test]
    async fn handoff_json_is_write_denied_and_tamper_guarded() {
        let (dir, guard) = setup_guarded_dir();
        let handoff_path = dir.path().join(HANDOFF_REL_PATH);

        // PathGuard denies direct write/edit while allowing read.
        let path_guard = capy_tools::PathGuard::with_extra_denies(dir.path(), &[])
            .unwrap()
            .with_write_denies(&protected_write_deny_patterns())
            .unwrap();
        let write_tool =
            capy_tools::WriteFileTool::boxed_with_description(path_guard.clone(), "write");
        let err = write_tool
            .run(json!({ "path": HANDOFF_REL_PATH, "content": "{}" }))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");

        // Creating .capy/handoff.json out-of-band via bash is undone and denied.
        let bash = GuardedTool::wrap(BashTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));
        let err = bash
            .run(json!({ "command": format!("echo '{{}}' > '{}'", handoff_path.display()) }))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert!(!handoff_path.exists());

        // Legitimate harness write + refresh allows read_file and passes verify.
        capy_tools::write_atomic(&handoff_path, br#"{"ok":true}"#).unwrap();
        guard
            .lock()
            .unwrap()
            .refresh_path(HANDOFF_REL_PATH)
            .unwrap();
        assert!(guard.lock().unwrap().verify_and_restore().is_ok());

        let read_tool = capy_tools::ReadFileTool::boxed_with_description(path_guard, "read");
        let read_out = read_tool
            .run(json!({ "path": HANDOFF_REL_PATH }))
            .await
            .unwrap();
        assert!(read_out.contains("{\"ok\":true}"), "{read_out}");

        // Legitimate removal + refresh (archive/consume) passes verify.
        fs::remove_file(&handoff_path).unwrap();
        guard
            .lock()
            .unwrap()
            .refresh_path(HANDOFF_REL_PATH)
            .unwrap();
        assert!(guard.lock().unwrap().verify_and_restore().is_ok());
    }

    #[test]
    fn snapshot_preserves_and_restores_sprint_files_across_resnapshot() {
        let dir = TempDir::new().unwrap();
        let contract = dir.path().join(".capy/sprints/001-F001/contract.json");
        capy_tools::write_atomic(&contract, br#"{"agreed":true}"#).unwrap();

        let guard = ProtectedFiles::snapshot(dir.path()).unwrap();
        fs::write(&contract, br#"{"agreed":false,"hacked":true}"#).unwrap();

        let restored = guard.verify_and_restore().unwrap_err();
        assert!(
            restored
                .iter()
                .any(|p| p == Path::new(".capy/sprints/001-F001/contract.json")),
            "{restored:?}"
        );
        assert_eq!(fs::read(&contract).unwrap(), br#"{"agreed":true}"#);
    }

    #[tokio::test]
    async fn run_json_and_reports_are_write_denied_and_restored() {
        let dir = TempDir::new().unwrap();
        let run_path = dir.path().join(RUN_STATE_REL_PATH);
        let report_path = dir.path().join(".capy/reports/run-1.md");
        capy_tools::write_atomic(&run_path, br#"{"stage":"building"}"#).unwrap();
        capy_tools::write_atomic(&report_path, b"# Report\n").unwrap();

        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let path_guard = capy_tools::PathGuard::new(dir.path(), &[])
            .unwrap()
            .with_write_denies(&protected_write_deny_patterns())
            .unwrap();
        let write_tool =
            capy_tools::WriteFileTool::boxed_with_description(path_guard.clone(), "write");
        assert!(matches!(
            write_tool
                .run(json!({ "path": RUN_STATE_REL_PATH, "content": "{}" }))
                .await
                .unwrap_err(),
            ToolError::Denied(_)
        ));
        assert!(matches!(
            write_tool
                .run(json!({ "path": ".capy/reports/run-1.md", "content": "hacked" }))
                .await
                .unwrap_err(),
            ToolError::Denied(_)
        ));

        let bash = GuardedTool::wrap(BashTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));
        let cmd = format!(
            "echo hacked > '{}' && echo hacked > '{}'",
            run_path.display(),
            report_path.display()
        );
        assert!(matches!(
            bash.run(json!({ "command": cmd })).await.unwrap_err(),
            ToolError::Denied(_)
        ));
        assert_eq!(fs::read(&run_path).unwrap(), br#"{"stage":"building"}"#);
        assert_eq!(fs::read(&report_path).unwrap(), b"# Report\n");
    }

    #[tokio::test]
    async fn guarded_tool_restores_protected_files_on_async_cancellation_and_scrubs_planted_files()
    {
        let dir = TempDir::new().unwrap();
        let capy = dir.path().join(".capy");
        fs::create_dir_all(capy.join("sprints/001")).unwrap();
        let features = capy.join("features.json");
        fs::write(&features, br#"{"passes":false}"#).unwrap();

        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let bash = GuardedTool::wrap(BashTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));
        let forged_report = capy.join("sprints/001/report.json");
        let cmd = format!(
            "echo '{{\"passes\":true}}' > '{}' && echo '{{\"passed\":true}}' > '{}' && sleep 2",
            features.display(),
            forged_report.display()
        );
        // Cancel the future mid-sleep so the post-await verify never runs directly.
        let _ = tokio::time::timeout(
            Duration::from_millis(250),
            bash.run(json!({ "command": cmd })),
        )
        .await;

        assert_eq!(
            fs::read(&features).unwrap(),
            br#"{"passes":false}"#,
            "Drop guard must restore features.json when tool future is cancelled"
        );
        assert!(
            !forged_report.exists(),
            "planted report.json under .capy/sprints must be scrubbed"
        );
    }

    #[tokio::test]
    async fn tamper_guard_catches_same_length_same_mtime_sprint_forgery() {
        let dir = TempDir::new().unwrap();
        let sprint_dir = dir.path().join(".capy/sprints/001-F001");
        fs::create_dir_all(&sprint_dir).unwrap();
        let contract = sprint_dir.join("contract.json");
        let original = br#"{"passed":false}"#;
        let forged = br#"{"passed": true}"#; // identical 16-byte length!
        assert_eq!(original.len(), forged.len());
        fs::write(&contract, original).unwrap();

        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let bash = GuardedTool::wrap(BashTool::boxed(Duration::from_secs(5)), Arc::clone(&guard));
        let ref_file = dir.path().join("mtime.ref");
        let cmd = format!(
            "touch -r '{}' '{}' && printf '%s' '{{\"passed\": true}}' > '{}' && touch -r '{}' '{}'",
            contract.display(),
            ref_file.display(),
            contract.display(),
            ref_file.display(),
            contract.display()
        );
        let err = bash.run(json!({ "command": cmd })).await.unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert_eq!(fs::read(&contract).unwrap(), original);
    }
}
