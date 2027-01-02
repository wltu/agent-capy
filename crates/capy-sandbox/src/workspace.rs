//! Throwaway copy-on-write (CoW) workspaces for isolated sessions and `--yolo` runs.
//!
//! Backends:
//! - **macOS APFS:** `clonefile(2)` O(1) copy-on-write clone preserving uncommitted edits.
//! - **Linux / non-APFS:** detached `git worktree` (copying uncommitted working-tree edits
//!   so behavior matches `clonefile`) or a private directory copy for non-git directories.
//!
//! All session mutations happen inside the throwaway workspace; the real checkout stays
//! 100% untouched until explicitly applied by a human (`[a]pply` or `capy apply`).

use capy_core::config::user_data_dir;
use capy_core::sandbox::{SandboxError, canonicalize_or_normalize};
use serde::{Deserialize, Serialize};
use similar::TextDiff;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use uuid::Uuid;

/// Directories ignored when diffing or copying uncommitted workspace edits.
const IGNORED_TOP_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__"];

/// Which CoW/isolation mechanism backs an [`IsolatedWorkspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceBackend {
    MacOsClonefile,
    GitWorktree,
    DirectoryCopy,
}

impl WorkspaceBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MacOsClonefile => "APFS clonefile",
            Self::GitWorktree => "git worktree (fallback)",
            Self::DirectoryCopy => "directory copy (fallback)",
        }
    }
}

/// Summary and unified diff of changes made inside an [`IsolatedWorkspace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceDiff {
    pub created: Vec<PathBuf>,
    pub modified: Vec<PathBuf>,
    pub deleted: Vec<PathBuf>,
    pub binary_changed: Vec<PathBuf>,
    pub capy_touched: Vec<PathBuf>,
    pub insertions: usize,
    pub deletions: usize,
    pub unified_diff: String,
    pub commits_ahead: usize,
}

impl WorkspaceDiff {
    pub fn is_empty(&self) -> bool {
        self.created.is_empty()
            && self.modified.is_empty()
            && self.deleted.is_empty()
            && self.binary_changed.is_empty()
    }

    pub fn changed_file_count(&self) -> usize {
        self.created.len() + self.modified.len() + self.deleted.len() + self.binary_changed.len()
    }

    pub fn summary_line(&self) -> String {
        format!(
            "{} file(s) changed (+{} / -{}, {} created, {} modified, {} deleted{})",
            self.changed_file_count(),
            self.insertions,
            self.deletions,
            self.created.len(),
            self.modified.len(),
            self.deleted.len(),
            if self.commits_ahead > 0 {
                format!(", {} commit(s) ahead", self.commits_ahead)
            } else {
                String::new()
            }
        )
    }
}

/// Options controlling how workspace changes are applied back to `original_root`.
#[derive(Debug, Clone, Default)]
pub struct ApplyOptions {
    /// When true, replay commits created inside the throwaway workspace via `git format-patch`
    /// + `git am` (requires clean `original_root` and a known `base_head`).
    pub apply_commits: bool,
    /// When false (default), refuse to overwrite `.capy/` protected files unless opted in.
    pub allow_capy_edits: bool,
    /// Compute and validate without mutating `original_root`.
    pub dry_run: bool,
}

/// Outcome of applying an isolated workspace back to the real checkout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyReport {
    pub applied_files: usize,
    pub deleted_files: usize,
    pub replayed_commits: usize,
    pub skipped_capy: Vec<PathBuf>,
    pub dry_run: bool,
}

/// Persisted metadata saved under `~/.local/share/capy/workspaces/<id>/manifest.json`
/// for headless and `--yolo` runs so `capy apply <id>` can inspect or apply them later.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedWorkspaceManifest {
    pub id: String,
    pub original_root: PathBuf,
    pub workspace_path: PathBuf,
    pub patch_path: PathBuf,
    pub backend: WorkspaceBackend,
    pub base_head: Option<String>,
    pub base_was_clean: bool,
    pub created_at: String,
    pub summary: String,
    pub commits_ahead: usize,
}

/// Live throwaway copy of a repository. Automatically cleaned up on [`Drop`] unless
/// [`IsolatedWorkspace::keep`] or [`IsolatedWorkspace::save_handoff`] is called.
pub struct IsolatedWorkspace {
    original_root: PathBuf,
    /// Container temp directory holding the cloned tree (and overlay upper/work dirs).
    staging_dir: PathBuf,
    /// Path where commands and tools execute (the isolated copy of `original_root`).
    workspace_path: PathBuf,
    backend: WorkspaceBackend,
    base_head: Option<String>,
    base_was_clean: bool,
    warnings: Vec<String>,
    keep_on_drop: bool,
    /// When `backend == GitWorktree`, we must run `git worktree remove` before removing staging.
    is_registered_worktree: bool,
}

impl std::fmt::Debug for IsolatedWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IsolatedWorkspace")
            .field("original_root", &self.original_root)
            .field("workspace_path", &self.workspace_path)
            .field("backend", &self.backend)
            .field("keep_on_drop", &self.keep_on_drop)
            .finish()
    }
}

impl IsolatedWorkspace {
    /// Creates an isolated throwaway workspace for `repo_root` inside a private staging directory.
    pub fn prepare(repo_root: &Path) -> Result<Self, SandboxError> {
        let base =
            default_workspaces_root().unwrap_or_else(|| std::env::temp_dir().join("capy-ws"));
        Self::prepare_in(repo_root, &base)
    }

    /// Creates an isolated throwaway workspace under `staging_parent` (deterministic for tests).
    pub fn prepare_in(repo_root: &Path, staging_parent: &Path) -> Result<Self, SandboxError> {
        let original_root = canonicalize_or_normalize(repo_root).map_err(|e| {
            SandboxError::InvalidPolicy(format!(
                "failed to resolve repo root `{}`: {e}",
                repo_root.display()
            ))
        })?;
        if !original_root.is_dir() {
            return Err(SandboxError::InvalidPolicy(format!(
                "repo root `{}` is not a directory",
                original_root.display()
            )));
        }

        fs::create_dir_all(staging_parent).map_err(|e| {
            SandboxError::Unavailable(format!(
                "failed to create workspace staging dir `{}`: {e}",
                staging_parent.display()
            ))
        })?;

        let run_uuid = Uuid::now_v7().to_string();
        let staging_dir = staging_parent.join(format!("ws-{run_uuid}"));
        fs::create_dir_all(&staging_dir).map_err(|e| {
            SandboxError::Unavailable(format!(
                "failed to create staging dir `{}`: {e}",
                staging_dir.display()
            ))
        })?;

        // Clean up `staging_dir` automatically if preparation fails before `IsolatedWorkspace` is constructed.
        struct StagingCleanupGuard(Option<PathBuf>);
        impl Drop for StagingCleanupGuard {
            fn drop(&mut self) {
                if let Some(dir) = self.0.take() {
                    let _ = fs::remove_dir_all(dir);
                }
            }
        }
        let mut cleanup_guard = StagingCleanupGuard(Some(staging_dir.clone()));

        let base_head = git_rev_parse_head(&original_root);
        let base_was_clean = git_is_clean(&original_root);

        let workspace_path = staging_dir.join("tree");
        let mut warnings = Vec::new();

        // Platform-optimal CoW path:
        #[cfg(target_os = "macos")]
        {
            match apfs_clonefile(&original_root, &workspace_path) {
                Ok(()) => {
                    cleanup_guard.0 = None;
                    return Ok(Self {
                        original_root,
                        staging_dir,
                        workspace_path,
                        backend: WorkspaceBackend::MacOsClonefile,
                        base_head,
                        base_was_clean,
                        warnings,
                        keep_on_drop: false,
                        is_registered_worktree: false,
                    });
                }
                Err(err) => {
                    warnings.push(format!(
                        "APFS clonefile unavailable ({err}); falling back to workspace copy"
                    ));
                }
            }
        }

        // Detached git worktree fallback (copying uncommitted dirty files).
        if base_head.is_some()
            && let Ok(()) = prepare_git_worktree_with_dirty(&original_root, &workspace_path)
        {
            #[cfg(target_os = "linux")]
            warnings.push(
                "using git worktree fallback (uncommitted edits copied into isolated workspace)"
                    .into(),
            );
            cleanup_guard.0 = None;
            return Ok(Self {
                original_root,
                staging_dir,
                workspace_path,
                backend: WorkspaceBackend::GitWorktree,
                base_head,
                base_was_clean,
                warnings,
                keep_on_drop: false,
                is_registered_worktree: true,
            });
        }

        // Universal fallback for non-git repos or non-APFS filesystems.
        copy_tree_filtered(&original_root, &workspace_path, true)?;
        cleanup_guard.0 = None;
        Ok(Self {
            original_root,
            staging_dir,
            workspace_path,
            backend: WorkspaceBackend::DirectoryCopy,
            base_head,
            base_was_clean,
            warnings,
            keep_on_drop: false,
            is_registered_worktree: false,
        })
    }

    pub fn original_root(&self) -> &Path {
        &self.original_root
    }

    pub fn workspace_path(&self) -> &Path {
        &self.workspace_path
    }

    pub fn backend(&self) -> WorkspaceBackend {
        self.backend
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn base_head(&self) -> Option<&str> {
        self.base_head.as_deref()
    }

    /// Prevents automatic deletion of the isolated workspace when dropped.
    pub fn keep(&mut self) {
        self.keep_on_drop = true;
    }

    /// Computes the exact net diff between `original_root` and `workspace_path`, ignoring
    /// `.git/`, `target/`, `node_modules/`, etc.
    pub fn diff(&self) -> Result<WorkspaceDiff, SandboxError> {
        compute_workspace_diff(
            &self.original_root,
            &self.workspace_path,
            self.base_head.as_deref(),
        )
    }

    /// Applies the isolated workspace's changes back to `original_root`.
    pub fn apply_to_original(&self, opts: &ApplyOptions) -> Result<ApplyReport, SandboxError> {
        apply_workspace_changes(
            &self.original_root,
            &self.workspace_path,
            self.base_head.as_deref(),
            self.base_was_clean,
            opts,
        )
    }

    /// Persists `diff.patch` + `manifest.json` so headless / `--yolo` runs can be reviewed
    /// and applied later with `capy apply <id>`. Disarms automatic cleanup on drop.
    pub fn save_handoff(&mut self, run_id: &str) -> Result<SavedWorkspaceManifest, SandboxError> {
        let root = default_workspaces_root().ok_or_else(|| {
            SandboxError::Unavailable(
                "unable to determine user data dir for workspace handoff".into(),
            )
        })?;
        self.save_handoff_in(run_id, &root)
    }

    pub fn save_handoff_in(
        &mut self,
        run_id: &str,
        handoffs_root: &Path,
    ) -> Result<SavedWorkspaceManifest, SandboxError> {
        let clean_id = sanitize_id(run_id)?;
        let diff = self.diff()?;
        let handoff_dir = handoffs_root.join(&clean_id);
        fs::create_dir_all(&handoff_dir).map_err(|e| {
            SandboxError::Unavailable(format!(
                "failed to create handoff dir `{}`: {e}",
                handoff_dir.display()
            ))
        })?;

        let patch_path = handoff_dir.join("diff.patch");
        fs::write(&patch_path, &diff.unified_diff).map_err(|e| {
            SandboxError::Unavailable(format!(
                "failed to write patch `{}`: {e}",
                patch_path.display()
            ))
        })?;

        let created_at = OffsetDateTime::now_utc()
            .format(&Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".into());

        let manifest = SavedWorkspaceManifest {
            id: clean_id,
            original_root: self.original_root.clone(),
            workspace_path: self.workspace_path.clone(),
            patch_path,
            backend: self.backend,
            base_head: self.base_head.clone(),
            base_was_clean: self.base_was_clean,
            created_at,
            summary: diff.summary_line(),
            commits_ahead: diff.commits_ahead,
        };

        let manifest_path = handoff_dir.join("manifest.json");
        let json = serde_json::to_string_pretty(&manifest).map_err(|e| {
            SandboxError::Unavailable(format!("failed to serialize workspace manifest: {e}"))
        })?;
        fs::write(&manifest_path, json).map_err(|e| {
            SandboxError::Unavailable(format!(
                "failed to write manifest `{}`: {e}",
                manifest_path.display()
            ))
        })?;

        self.keep_on_drop = true;
        Ok(manifest)
    }

    /// Explicitly removes the isolated workspace immediately.
    pub fn cleanup(mut self) {
        self.keep_on_drop = false;
        self.cleanup_inner();
    }

    fn cleanup_inner(&mut self) {
        if self.is_registered_worktree {
            let _ = safe_git_command(&self.original_root)
                .args([
                    "worktree",
                    "remove",
                    "--force",
                    &self.workspace_path.to_string_lossy(),
                ])
                .output();
            self.is_registered_worktree = false;
        }
        let _ = fs::remove_dir_all(&self.staging_dir);
    }
}

impl Drop for IsolatedWorkspace {
    fn drop(&mut self) {
        if !self.keep_on_drop {
            self.cleanup_inner();
        }
    }
}

/// Default directory storing persisted isolated workspaces and manifests (`~/.local/share/capy/workspaces`).
pub fn default_workspaces_root() -> Option<PathBuf> {
    user_data_dir().map(|d| d.join("workspaces"))
}

/// Loads a saved workspace manifest by ID from `handoffs_root`.
pub fn load_saved_manifest(
    id: &str,
    handoffs_root: &Path,
) -> Result<SavedWorkspaceManifest, SandboxError> {
    let clean_id = sanitize_id(id)?;
    let path = handoffs_root.join(clean_id).join("manifest.json");
    let raw = fs::read_to_string(&path).map_err(|e| {
        SandboxError::InvalidPolicy(format!(
            "saved workspace manifest `{}` not found: {e}",
            path.display()
        ))
    })?;
    serde_json::from_str(&raw).map_err(|e| {
        SandboxError::InvalidPolicy(format!(
            "corrupt workspace manifest `{}`: {e}",
            path.display()
        ))
    })
}

/// Safely removes a saved workspace and its handoff directory, verifying both paths are
/// strict descendants of `handoffs_root` and unregistering any `GitWorktree` first.
pub fn cleanup_saved_workspace(
    manifest: &SavedWorkspaceManifest,
    handoffs_root: &Path,
) -> Result<(), SandboxError> {
    let root_canon = canonicalize_or_normalize(handoffs_root).map_err(|e| {
        SandboxError::InvalidPolicy(format!(
            "failed to resolve workspaces root `{}`: {e}",
            handoffs_root.display()
        ))
    })?;

    if manifest.backend == WorkspaceBackend::GitWorktree && manifest.original_root.is_dir() {
        let _ = safe_git_command(&manifest.original_root)
            .args([
                "worktree",
                "remove",
                "--force",
                &manifest.workspace_path.to_string_lossy(),
            ])
            .output();
    }

    // Remove the `ws-<uuid>` staging parent when `workspace_path` ends with `/tree`.
    let staging_target = if manifest
        .workspace_path
        .file_name()
        .is_some_and(|n| n == "tree")
    {
        manifest
            .workspace_path
            .parent()
            .unwrap_or(&manifest.workspace_path)
    } else {
        &manifest.workspace_path
    };
    if staging_target.exists()
        && let Ok(canon) = canonicalize_or_normalize(staging_target)
        && canon.starts_with(&root_canon)
        && canon != root_canon
    {
        let _ = fs::remove_dir_all(&canon);
    }

    if let Some(handoff_dir) = manifest.patch_path.parent()
        && handoff_dir.exists()
        && let Ok(canon) = canonicalize_or_normalize(handoff_dir)
        && canon.starts_with(&root_canon)
        && canon != root_canon
    {
        let _ = fs::remove_dir_all(&canon);
    }
    Ok(())
}

/// Lists all saved workspace manifests under `handoffs_root`, newest first.
pub fn list_saved_manifests(handoffs_root: &Path) -> Vec<SavedWorkspaceManifest> {
    let Ok(entries) = fs::read_dir(handoffs_root) else {
        return Vec::new();
    };
    let mut manifests = Vec::new();
    for entry in entries.flatten() {
        let mpath = entry.path().join("manifest.json");
        if let Ok(raw) = fs::read_to_string(&mpath)
            && let Ok(m) = serde_json::from_str::<SavedWorkspaceManifest>(&raw)
        {
            manifests.push(m);
        }
    }
    manifests.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    manifests
}

/// Applies changes from a persisted [`SavedWorkspaceManifest`] back to `manifest.original_root`.
pub fn apply_saved_manifest(
    manifest: &SavedWorkspaceManifest,
    opts: &ApplyOptions,
) -> Result<ApplyReport, SandboxError> {
    if !manifest.workspace_path.is_dir() {
        return Err(SandboxError::InvalidPolicy(format!(
            "isolated workspace `{}` no longer exists on disk (use `git apply {}` instead)",
            manifest.workspace_path.display(),
            manifest.patch_path.display()
        )));
    }
    apply_workspace_changes(
        &manifest.original_root,
        &manifest.workspace_path,
        manifest.base_head.as_deref(),
        manifest.base_was_clean,
        opts,
    )
}

/// Validates a unified diff / git patch string before invoking `git apply`, rejecting
/// `.git/` paths, `..` traversal, absolute paths, `120000` symlinks, and (unless
/// `allow_capy` is true) `.capy/` paths.
pub fn validate_patch_content(patch: &str, allow_capy: bool) -> Result<(), SandboxError> {
    let mut old_rem: usize = 0;
    let mut new_rem: usize = 0;
    let mut seen_diff_header = false;

    for line in patch.lines() {
        // Inside a unified diff hunk, only advance remaining line counters so added/deleted/
        // context lines (such as SQL `-- ../x` or documentation mentioning `120000`) are
        // never misparsed as patch headers.
        if old_rem > 0 || new_rem > 0 {
            if line.starts_with(' ') {
                old_rem = old_rem.saturating_sub(1);
                new_rem = new_rem.saturating_sub(1);
                continue;
            }
            if line.starts_with('-') {
                old_rem = old_rem.saturating_sub(1);
                continue;
            }
            if line.starts_with('+') {
                new_rem = new_rem.saturating_sub(1);
                continue;
            }
            if line.starts_with('\\') {
                continue;
            }
            // Empty context line (trailing whitespace stripped) counts as context when inside a hunk.
            if line.is_empty() {
                old_rem = old_rem.saturating_sub(1);
                new_rem = new_rem.saturating_sub(1);
                continue;
            }
            old_rem = 0;
            new_rem = 0;
        }

        if let Some((old_c, new_c)) = parse_unified_hunk_counts(line) {
            old_rem = old_c;
            new_rem = new_c;
            continue;
        }

        // Ignore git format-patch preamble / commit message text before the first diff header,
        // unless a bare `--- ` / `+++ ` unified diff starts directly.
        if !seen_diff_header {
            if line.starts_with("diff --git ") || line.starts_with("--- ") {
                seen_diff_header = true;
            } else {
                continue;
            }
        }

        if line.starts_with("new file mode 120000")
            || line.starts_with("old mode 120000")
            || line.starts_with("new mode 120000")
            || line.starts_with("deleted file mode 120000")
            || (line.starts_with("index ") && line.trim_end().ends_with(" 120000"))
        {
            return Err(SandboxError::InvalidPolicy(
                "patch contains a symlink mode (`120000`), which is refused for safety".into(),
            ));
        }

        let mut candidate_paths: Vec<String> = Vec::new();
        if let Some(rest) = line.strip_prefix("diff --git ") {
            for tok in split_git_diff_header_paths(rest)? {
                let decoded = decode_git_patch_path(&tok)?;
                let p = decoded
                    .strip_prefix("a/")
                    .or_else(|| decoded.strip_prefix("b/"))
                    .unwrap_or(&decoded);
                candidate_paths.push(p.to_string());
            }
        } else if let Some(rest) = line
            .strip_prefix("--- ")
            .or_else(|| line.strip_prefix("+++ "))
        {
            let tok = rest.split('\t').next().unwrap_or(rest).trim_end();
            if tok != "/dev/null" {
                let decoded = decode_git_patch_path(tok)?;
                let p = decoded
                    .strip_prefix("a/")
                    .or_else(|| decoded.strip_prefix("b/"))
                    .unwrap_or(&decoded);
                candidate_paths.push(p.to_string());
            }
        } else if let Some(rest) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
            .or_else(|| line.strip_prefix("copy from "))
            .or_else(|| line.strip_prefix("copy to "))
        {
            candidate_paths.push(decode_git_patch_path(rest.trim_end())?);
        }

        for unquoted in candidate_paths {
            let p = Path::new(&unquoted);
            validate_safe_rel_path(p)?;
            if has_path_component_ci(p, ".git") {
                return Err(SandboxError::InvalidPolicy(format!(
                    "patch attempts to modify protected `.git` path `{unquoted}`"
                )));
            }
            if !allow_capy && has_path_component_ci(p, ".capy") {
                return Err(SandboxError::InvalidPolicy(format!(
                    "patch modifies protected `.capy/` path `{unquoted}` (pass --allow-capy to explicitly include it)"
                )));
            }
        }
    }
    Ok(())
}

/// Parses `@@ -a[,b] +c[,d] @@` unified hunk header into `(old_lines, new_lines)`.
fn parse_unified_hunk_counts(line: &str) -> Option<(usize, usize)> {
    let rest = line.strip_prefix("@@ -")?;
    let (header, _) = rest.split_once(" @@")?;
    let (old_part, new_part) = header.split_once(" +")?;
    let parse_count = |spec: &str| -> Option<usize> {
        match spec.split_once(',') {
            Some((start, count)) => {
                start.parse::<usize>().ok()?;
                count.parse::<usize>().ok()
            }
            None => {
                spec.parse::<usize>().ok()?;
                Some(1)
            }
        }
    };
    Some((parse_count(old_part)?, parse_count(new_part)?))
}

/// Splits the two path tokens after `diff --git `, supporting both C-quoted `"..."` paths
/// and unquoted paths containing spaces (`a/dir with spaces/f b/dir with spaces/f`).
fn split_git_diff_header_paths(rest: &str) -> Result<Vec<String>, SandboxError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Err(SandboxError::InvalidPolicy(
            "patch contains empty `diff --git` header".into(),
        ));
    }

    // Fast path when either side is C-quoted: parse the two tokens cleanly.
    if trimmed.starts_with('"') || trimmed.contains(" \"") {
        let mut out = Vec::new();
        let bytes = trimmed.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            if bytes[i] == b'"' {
                let start = i;
                i += 1;
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    return Err(SandboxError::InvalidPolicy(
                        "patch contains unterminated quoted path".into(),
                    ));
                }
                out.push(trimmed[start..i].to_string());
            } else {
                // Unquoted token up to the next quoted token or end-of-line.
                let start = i;
                if let Some(rel) = trimmed[start..].find(" \"") {
                    out.push(trimmed[start..start + rel].to_string());
                    i = start + rel + 1;
                } else {
                    out.push(trimmed[start..].to_string());
                    break;
                }
            }
        }
        if out.len() != 2 {
            return Err(SandboxError::InvalidPolicy(format!(
                "malformed `diff --git` header: `{trimmed}`"
            )));
        }
        return Ok(out);
    }

    // Unquoted paths: prefer exact symmetric `a/<p> b/<p>` split (handles arbitrary spaces).
    if let Some(after_a) = trimmed.strip_prefix("a/") {
        for (idx, _) in after_a.match_indices(" b/") {
            let left = &after_a[..idx];
            let right = &after_a[idx + 3..];
            if left == right && !left.is_empty() {
                return Ok(vec![format!("a/{left}"), format!("b/{right}")]);
            }
        }
        // Asymmetric rename with unquoted spaces: accept only when there is a single unambiguous ` b/` split.
        let mut splits = after_a.match_indices(" b/");
        if let (Some((idx, _)), None) = (splits.next(), splits.next()) {
            let left = &after_a[..idx];
            let right = &after_a[idx + 3..];
            if !left.is_empty() && !right.is_empty() {
                return Ok(vec![format!("a/{left}"), format!("b/{right}")]);
            }
        }
    }

    // Fallback for non-`a/`/`b/` headers without spaces.
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() == 2 {
        return Ok(parts.into_iter().map(String::from).collect());
    }
    Err(SandboxError::InvalidPolicy(format!(
        "ambiguous or malformed `diff --git` header: `{trimmed}`"
    )))
}

/// Decodes a Git patch path, unquoting C-style octal and backslash escapes (`"a/\056capy/..."`)
/// so path checks see the exact path `git apply` will write.
fn decode_git_patch_path(raw: &str) -> Result<String, SandboxError> {
    if !raw.starts_with('"') {
        if raw.contains('"') || raw.contains('\\') {
            return Err(SandboxError::InvalidPolicy(format!(
                "patch contains unexpected escape or quote in path `{raw}`"
            )));
        }
        return Ok(raw.to_string());
    }
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| {
            SandboxError::InvalidPolicy(format!("patch contains malformed quoted path `{raw}`"))
        })?;
    let bytes = inner.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            decoded.push(bytes[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            return Err(SandboxError::InvalidPolicy(format!(
                "patch contains trailing backslash in path `{raw}`"
            )));
        }
        match bytes[i] {
            b'\\' => {
                decoded.push(b'\\');
                i += 1;
            }
            b'"' => {
                decoded.push(b'"');
                i += 1;
            }
            b't' => {
                decoded.push(b'\t');
                i += 1;
            }
            b'n' => {
                decoded.push(b'\n');
                i += 1;
            }
            b'r' => {
                decoded.push(b'\r');
                i += 1;
            }
            b'a' => {
                decoded.push(0x07);
                i += 1;
            }
            b'b' => {
                decoded.push(0x08);
                i += 1;
            }
            b'f' => {
                decoded.push(0x0c);
                i += 1;
            }
            b'v' => {
                decoded.push(0x0b);
                i += 1;
            }
            b'0'..=b'7' => {
                if i + 2 >= bytes.len()
                    || !matches!(bytes[i + 1], b'0'..=b'7')
                    || !matches!(bytes[i + 2], b'0'..=b'7')
                {
                    return Err(SandboxError::InvalidPolicy(format!(
                        "patch contains invalid octal escape in path `{raw}`"
                    )));
                }
                let val = ((bytes[i] - b'0') as u16) * 64
                    + ((bytes[i + 1] - b'0') as u16) * 8
                    + ((bytes[i + 2] - b'0') as u16);
                if val == 0 || val > 255 {
                    return Err(SandboxError::InvalidPolicy(format!(
                        "patch contains invalid byte escape in path `{raw}`"
                    )));
                }
                decoded.push(val as u8);
                i += 3;
            }
            _ => {
                return Err(SandboxError::InvalidPolicy(format!(
                    "patch contains unsupported escape sequence in path `{raw}`"
                )));
            }
        }
    }
    String::from_utf8(decoded).map_err(|_| {
        SandboxError::InvalidPolicy(format!("patch contains non-UTF-8 escaped path `{raw}`"))
    })
}

/// Applies changes from `isolated_root` back onto `original_root`.
pub fn apply_workspace_changes(
    original_root: &Path,
    isolated_root: &Path,
    base_head: Option<&str>,
    base_was_clean: bool,
    opts: &ApplyOptions,
) -> Result<ApplyReport, SandboxError> {
    let diff = compute_workspace_diff(original_root, isolated_root, base_head)?;

    if opts.apply_commits {
        let Some(base) = base_head else {
            return Err(SandboxError::InvalidPolicy(
                "`--apply-commits` requires a git repository with a recorded base HEAD".into(),
            ));
        };
        if !is_valid_git_sha(base) {
            return Err(SandboxError::InvalidPolicy(format!(
                "invalid recorded base HEAD `{base}`"
            )));
        }
        if !base_was_clean || !git_is_clean(original_root) {
            return Err(SandboxError::InvalidPolicy(
                "`--apply-commits` requires a clean real checkout (commit or stash first, or omit `--apply-commits` for working-tree patch mode)".into(),
            ));
        }
        if diff.commits_ahead == 0 {
            return Ok(ApplyReport {
                applied_files: 0,
                deleted_files: 0,
                replayed_commits: 0,
                skipped_capy: Vec::new(),
                dry_run: opts.dry_run,
            });
        }
        // Inspect every committed tree entry across `{base}..HEAD` (catches commits that touched
        // `.capy/` or added `120000` symlinks even if later reverted in the working tree).
        validate_commit_range(isolated_root, base, opts.allow_capy_edits)?;

        if opts.dry_run {
            return Ok(ApplyReport {
                applied_files: diff.changed_file_count(),
                deleted_files: diff.deleted.len(),
                replayed_commits: diff.commits_ahead,
                skipped_capy: Vec::new(),
                dry_run: true,
            });
        }
        let range = format!("{base}..HEAD");
        let patch_out = safe_git_command(isolated_root)
            .args(["format-patch", "--stdout", &range, "--"])
            .output()
            .map_err(|e| SandboxError::Unavailable(format!("git format-patch failed: {e}")))?;
        if !patch_out.status.success() {
            return Err(SandboxError::Unavailable(format!(
                "git format-patch failed: {}",
                String::from_utf8_lossy(&patch_out.stderr).trim()
            )));
        }
        let patch_str = String::from_utf8_lossy(&patch_out.stdout);
        validate_patch_content(&patch_str, opts.allow_capy_edits)?;

        // Pass the patch via temp file instead of piping stdin to avoid pipe deadlock on large patch sets.
        let mut patch_file = tempfile::Builder::new()
            .prefix("capy-am-")
            .suffix(".patch")
            .tempfile()
            .map_err(|e| {
                SandboxError::Unavailable(format!("failed to create temp patch file: {e}"))
            })?;
        {
            use std::io::Write;
            patch_file
                .write_all(&patch_out.stdout)
                .and_then(|()| patch_file.flush())
                .map_err(|e| {
                    SandboxError::Unavailable(format!("failed to write temp patch: {e}"))
                })?;
        }
        let out = safe_git_command(original_root)
            .args(["am", "--3way"])
            .arg(patch_file.path())
            .output()
            .map_err(|e| SandboxError::Unavailable(format!("git am failed to run: {e}")))?;
        if !out.status.success() {
            let _ = safe_git_command(original_root)
                .args(["am", "--abort"])
                .output();
            return Err(SandboxError::Unavailable(format!(
                "git am failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            )));
        }
        return Ok(ApplyReport {
            applied_files: diff.changed_file_count(),
            deleted_files: diff.deleted.len(),
            replayed_commits: diff.commits_ahead,
            skipped_capy: Vec::new(),
            dry_run: false,
        });
    }

    // Refuse working-tree overwrite if `original_root` HEAD moved since the workspace was cloned.
    if let Some(base) = base_head
        && let Some(curr_head) = git_rev_parse_head(original_root)
        && curr_head != base
    {
        return Err(SandboxError::InvalidPolicy(format!(
            "real checkout HEAD moved from {base} to {curr_head} since this workspace was created; use `git apply` on the saved diff.patch to merge safely without reverting newer commits"
        )));
    }

    // Check for critical `.capy/` policy/verify tampering when `!allow_capy_edits`.
    if !opts.allow_capy_edits {
        let critical_capy: Vec<String> = diff
            .capy_touched
            .iter()
            .filter(|p| is_critical_capy_file(p))
            .map(|p| p.display().to_string())
            .collect();
        if !critical_capy.is_empty() {
            return Err(SandboxError::InvalidPolicy(format!(
                "isolated workspace modified protected `.capy/` file(s): {} (pass --allow-capy to explicitly include them)",
                critical_capy.join(", ")
            )));
        }
    }

    let orig_canon = canonicalize_or_normalize(original_root).map_err(|e| {
        SandboxError::InvalidPolicy(format!(
            "failed to resolve original root `{}`: {e}",
            original_root.display()
        ))
    })?;

    let mut applied_files = 0usize;
    let mut deleted_files = 0usize;
    let mut skipped_capy: Vec<PathBuf> = Vec::new();

    // Process deletions BEFORE creations so file<->directory replacements work cleanly.
    for rel in &diff.deleted {
        validate_safe_rel_path(rel)?;
        if has_path_component_ci(rel, ".git") {
            continue;
        }
        if !opts.allow_capy_edits && has_path_component_ci(rel, ".capy") {
            skipped_capy.push(rel.clone());
            continue;
        }
        let dst = ensure_no_symlink_target(&orig_canon, rel)?;
        if !opts.dry_run && dst.exists() {
            fs::remove_file(&dst).map_err(|e| {
                SandboxError::Unavailable(format!("failed to remove `{}`: {e}", dst.display()))
            })?;
        }
        deleted_files += 1;
    }

    for rel in diff
        .created
        .iter()
        .chain(diff.modified.iter())
        .chain(diff.binary_changed.iter())
    {
        validate_safe_rel_path(rel)?;
        if has_path_component_ci(rel, ".git") {
            continue;
        }
        if !opts.allow_capy_edits && has_path_component_ci(rel, ".capy") {
            skipped_capy.push(rel.clone());
            continue;
        }
        let src = isolated_root.join(rel);
        let dst = ensure_no_symlink_target(&orig_canon, rel)?;
        if !opts.dry_run {
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    SandboxError::Unavailable(format!(
                        "failed to create dir `{}`: {e}",
                        parent.display()
                    ))
                })?;
                let parent_canon = canonicalize_or_normalize(parent).map_err(|e| {
                    SandboxError::InvalidPolicy(format!(
                        "failed to verify parent `{}`: {e}",
                        parent.display()
                    ))
                })?;
                if !parent_canon.starts_with(&orig_canon) {
                    return Err(SandboxError::InvalidPolicy(format!(
                        "refusing to write outside repository root: `{}`",
                        rel.display()
                    )));
                }
            }
            fs::copy(&src, &dst).map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to copy `{}` -> `{}`: {e}",
                    src.display(),
                    dst.display()
                ))
            })?;
        }
        applied_files += 1;
    }

    // If the ONLY changes in the workspace were skipped `.capy/` files, report a clear refusal
    // rather than silently applying 0 files.
    if applied_files == 0 && deleted_files == 0 && !skipped_capy.is_empty() {
        let list: Vec<String> = skipped_capy
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        return Err(SandboxError::InvalidPolicy(format!(
            "isolated workspace modified protected `.capy/` file(s): {} (pass --allow-capy to explicitly include them)",
            list.join(", ")
        )));
    }

    Ok(ApplyReport {
        applied_files,
        deleted_files,
        replayed_commits: 0,
        skipped_capy,
        dry_run: opts.dry_run,
    })
}

/// Computes net working-tree diff between `original_root` and `isolated_root`.
pub fn compute_workspace_diff(
    original_root: &Path,
    isolated_root: &Path,
    base_head: Option<&str>,
) -> Result<WorkspaceDiff, SandboxError> {
    let orig_files = collect_relative_files(original_root)?;
    let iso_files = collect_relative_files(isolated_root)?;

    let mut all_paths: BTreeSet<PathBuf> = BTreeSet::new();
    all_paths.extend(orig_files.keys().cloned());
    all_paths.extend(iso_files.keys().cloned());

    let mut created = Vec::new();
    let mut modified = Vec::new();
    let mut deleted = Vec::new();
    let mut binary_changed = Vec::new();
    let mut capy_touched = Vec::new();
    let mut insertions = 0usize;
    let mut deletions = 0usize;
    let mut unified_diff = String::new();

    for rel in all_paths {
        let orig_path = orig_files.get(&rel);
        let iso_path = iso_files.get(&rel);

        // Short-circuit identical files via streaming compare + exec-bit check to avoid
        // loading every unchanged file in large repos into memory.
        if let (Some(op), Some(ip)) = (orig_path, iso_path)
            && files_identical_and_same_exec(op, ip)?
        {
            continue;
        }

        let orig_bytes = match orig_path {
            Some(p) => Some(fs::read(p).map_err(|e| {
                SandboxError::Unavailable(format!("failed to read `{}`: {e}", p.display()))
            })?),
            None => None,
        };
        let iso_bytes = match iso_path {
            Some(p) => Some(fs::read(p).map_err(|e| {
                SandboxError::Unavailable(format!("failed to read `{}`: {e}", p.display()))
            })?),
            None => None,
        };
        let orig_exec = orig_path
            .map(|p| is_executable_file(p.as_path()))
            .unwrap_or(false);
        let iso_exec = iso_path
            .map(|p| is_executable_file(p.as_path()))
            .unwrap_or(false);

        if orig_bytes == iso_bytes && orig_exec == iso_exec {
            continue;
        }

        if has_path_component_ci(&rel, ".capy") {
            capy_touched.push(rel.clone());
        }

        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let new_mode = if iso_exec { "100755" } else { "100644" };
        let old_mode = if orig_exec { "100755" } else { "100644" };
        match (orig_bytes, iso_bytes) {
            (None, Some(new_b)) => {
                if let Ok(new_s) = String::from_utf8(new_b) {
                    created.push(rel);
                    let diff = TextDiff::from_lines("", &new_s);
                    let (ins, del) = count_diff_lines(&diff);
                    insertions += ins;
                    deletions += del;
                    unified_diff.push_str(&format!("diff --git a/{rel_str} b/{rel_str}\n"));
                    unified_diff.push_str(&format!("new file mode {new_mode}\n"));
                    unified_diff.push_str(
                        &diff
                            .unified_diff()
                            .header("/dev/null", &format!("b/{rel_str}"))
                            .to_string(),
                    );
                } else {
                    binary_changed.push(rel);
                    unified_diff.push_str(&format!(
                        "diff --git a/{rel_str} b/{rel_str}\nnew file mode {new_mode}\nBinary files /dev/null and b/{rel_str} differ\n"
                    ));
                }
            }
            (Some(old_b), None) => {
                deleted.push(rel);
                if let Ok(old_s) = String::from_utf8(old_b) {
                    let diff = TextDiff::from_lines(&old_s, "");
                    let (ins, del) = count_diff_lines(&diff);
                    insertions += ins;
                    deletions += del;
                    unified_diff.push_str(&format!("diff --git a/{rel_str} b/{rel_str}\n"));
                    unified_diff.push_str(&format!("deleted file mode {old_mode}\n"));
                    unified_diff.push_str(
                        &diff
                            .unified_diff()
                            .header(&format!("a/{rel_str}"), "/dev/null")
                            .to_string(),
                    );
                } else {
                    unified_diff.push_str(&format!(
                        "diff --git a/{rel_str} b/{rel_str}\ndeleted file mode {old_mode}\nBinary files a/{rel_str} and /dev/null differ\n"
                    ));
                }
            }
            (Some(old_b), Some(new_b)) => {
                match (String::from_utf8(old_b), String::from_utf8(new_b)) {
                    (Ok(old_s), Ok(new_s)) => {
                        modified.push(rel);
                        let diff = TextDiff::from_lines(&old_s, &new_s);
                        let (ins, del) = count_diff_lines(&diff);
                        insertions += ins;
                        deletions += del;
                        unified_diff.push_str(&format!("diff --git a/{rel_str} b/{rel_str}\n"));
                        if old_mode != new_mode {
                            unified_diff
                                .push_str(&format!("old mode {old_mode}\nnew mode {new_mode}\n"));
                        }
                        if old_s != new_s {
                            unified_diff.push_str(
                                &diff
                                    .unified_diff()
                                    .header(&format!("a/{rel_str}"), &format!("b/{rel_str}"))
                                    .to_string(),
                            );
                        }
                    }
                    _ => {
                        binary_changed.push(rel);
                        unified_diff.push_str(&format!(
                            "diff --git a/{rel_str} b/{rel_str}\nBinary files a/{rel_str} and b/{rel_str} differ\n"
                        ));
                    }
                }
            }
            (None, None) => {}
        }
    }

    let commits_ahead = base_head
        .and_then(|base| git_commits_ahead(isolated_root, base))
        .unwrap_or(0);

    Ok(WorkspaceDiff {
        created,
        modified,
        deleted,
        binary_changed,
        capy_touched,
        insertions,
        deletions,
        unified_diff,
        commits_ahead,
    })
}

fn count_diff_lines<'a>(diff: &TextDiff<'a, 'a, str>) -> (usize, usize) {
    let mut ins = 0usize;
    let mut del = 0usize;
    for change in diff.iter_all_changes() {
        match change.tag() {
            similar::ChangeTag::Insert => ins += 1,
            similar::ChangeTag::Delete => del += 1,
            similar::ChangeTag::Equal => {}
        }
    }
    (ins, del)
}

#[cfg(target_os = "macos")]
fn apfs_clonefile(src: &Path, dst: &Path) -> Result<(), String> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    unsafe extern "C" {
        fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32)
        -> libc::c_int;
    }

    let c_src = CString::new(src.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    let c_dst = CString::new(dst.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().to_string())
    }
}

fn prepare_git_worktree_with_dirty(original_root: &Path, dst: &Path) -> Result<(), SandboxError> {
    let out = safe_git_command(original_root)
        .args([
            "worktree",
            "add",
            "--detach",
            &dst.to_string_lossy(),
            "HEAD",
        ])
        .output()
        .map_err(|e| SandboxError::Unavailable(format!("git worktree add failed: {e}")))?;
    if !out.status.success() {
        return Err(SandboxError::Unavailable(format!(
            "git worktree add failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }

    // Copy uncommitted tracked modifications and untracked non-ignored files so behavior
    // matches APFS clonefile. Parse `git status -z` properly (consuming the second NUL
    // token on `R`/`C` renames/copies and preserving symlinks without dereferencing targets).
    let status = safe_git_command(original_root)
        .args(["status", "--porcelain=v1", "-z"])
        .output()
        .map_err(|e| SandboxError::Unavailable(format!("git status failed: {e}")))?;
    if status.status.success() {
        let mut iter = status.stdout.split(|&b| b == 0).peekable();
        while let Some(entry) = iter.next() {
            if entry.len() < 4 {
                continue;
            }
            let code = &entry[0..2];
            let rel_str = String::from_utf8_lossy(&entry[3..]);
            let rel = Path::new(rel_str.as_ref());

            // On rename/copy (`R` or `C`), git emits `XY new_path\0old_path\0`.
            if (code.contains(&b'R') || code.contains(&b'C'))
                && let Some(old_raw) = iter.next()
            {
                let old_str = String::from_utf8_lossy(old_raw);
                let old_rel = Path::new(old_str.as_ref());
                if code.contains(&b'R')
                    && validate_safe_rel_path(old_rel).is_ok()
                    && !is_ignored_rel(old_rel)
                {
                    let _ = fs::remove_file(dst.join(old_rel));
                }
            }

            if validate_safe_rel_path(rel).is_err() || is_ignored_rel(rel) {
                continue;
            }
            let src_path = original_root.join(rel);
            let dst_path = dst.join(rel);
            if code.contains(&b'D') && fs::symlink_metadata(&src_path).is_err() {
                let _ = fs::remove_file(&dst_path);
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&src_path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                #[cfg(unix)]
                if let Ok(target) = fs::read_link(&src_path) {
                    if let Some(parent) = dst_path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let _ = fs::remove_file(&dst_path);
                    let _ = std::os::unix::fs::symlink(target, &dst_path);
                }
            } else if meta.is_file() {
                if let Some(parent) = dst_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::copy(&src_path, &dst_path);
            } else if meta.is_dir() {
                let _ = copy_tree_filtered(&src_path, &dst_path, false);
            }
        }
    }
    Ok(())
}

fn copy_tree_filtered(src: &Path, dst: &Path, include_dot_git: bool) -> Result<(), SandboxError> {
    fs::create_dir_all(dst).map_err(|e| {
        SandboxError::Unavailable(format!("failed to create `{}`: {e}", dst.display()))
    })?;
    let entries = fs::read_dir(src).map_err(|e| {
        SandboxError::Unavailable(format!("failed to read `{}`: {e}", src.display()))
    })?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if IGNORED_TOP_DIRS.iter().any(|ignored| {
            !ignored.eq_ignore_ascii_case(".git") && name_str.eq_ignore_ascii_case(ignored)
        }) {
            continue;
        }
        if name_str.eq_ignore_ascii_case(".git") && !include_dot_git {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let Ok(meta) = fs::symlink_metadata(&src_path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            #[cfg(unix)]
            if let Ok(target) = fs::read_link(&src_path) {
                let _ = std::os::unix::fs::symlink(target, &dst_path);
            }
        } else if meta.is_dir() {
            copy_tree_filtered(&src_path, &dst_path, include_dot_git)?;
        } else if meta.is_file() {
            fs::copy(&src_path, &dst_path).map_err(|e| {
                SandboxError::Unavailable(format!("failed to copy `{}`: {e}", src_path.display()))
            })?;
        }
    }
    Ok(())
}

fn collect_relative_files(root: &Path) -> Result<BTreeMap<PathBuf, PathBuf>, SandboxError> {
    let mut out = BTreeMap::new();
    walk_files(root, root, &mut out)?;
    Ok(out)
}

fn walk_files(
    base: &Path,
    dir: &Path,
    out: &mut BTreeMap<PathBuf, PathBuf>,
) -> Result<(), SandboxError> {
    let entries = fs::read_dir(dir).map_err(|e| {
        SandboxError::Unavailable(format!("failed to read `{}`: {e}", dir.display()))
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        let rel = path.strip_prefix(base).unwrap_or(&path).to_path_buf();
        if is_ignored_rel(&rel) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            walk_files(base, &path, out)?;
        } else if meta.is_file() {
            out.insert(rel, path);
        }
    }
    Ok(())
}

fn has_path_component_ci(rel: &Path, needle: &str) -> bool {
    rel.components().any(|c| {
        c.as_os_str()
            .to_str()
            .is_some_and(|s| s.eq_ignore_ascii_case(needle))
    })
}

fn is_critical_capy_file(rel: &Path) -> bool {
    let mut comps = rel.components();
    let Some(first) = comps.next().and_then(|c| c.as_os_str().to_str()) else {
        return false;
    };
    if !first.eq_ignore_ascii_case(".capy") {
        return false;
    }
    comps
        .next()
        .and_then(|c| c.as_os_str().to_str())
        .is_some_and(|f| {
            f.eq_ignore_ascii_case("config.toml") || f.eq_ignore_ascii_case("verify.toml")
        })
}

fn is_ignored_rel(rel: &Path) -> bool {
    if has_path_component_ci(rel, ".git") {
        return true;
    }
    rel.components().next().is_some_and(|c| {
        let s = c.as_os_str().to_string_lossy();
        IGNORED_TOP_DIRS
            .iter()
            .any(|ignored| s.eq_ignore_ascii_case(ignored))
    })
}

fn validate_safe_rel_path(rel: &Path) -> Result<(), SandboxError> {
    if rel.as_os_str().is_empty() || rel.is_absolute() {
        return Err(SandboxError::InvalidPolicy(format!(
            "refusing unsafe path `{}`",
            rel.display()
        )));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SandboxError::InvalidPolicy(format!(
                    "refusing path traversal `{}`",
                    rel.display()
                )));
            }
        }
    }
    Ok(())
}

fn ensure_no_symlink_target(orig_canon: &Path, rel: &Path) -> Result<PathBuf, SandboxError> {
    let mut cur = orig_canon.to_path_buf();
    for comp in rel.components() {
        if let Component::Normal(part) = comp {
            cur.push(part);
            if let Ok(meta) = fs::symlink_metadata(&cur)
                && meta.file_type().is_symlink()
            {
                return Err(SandboxError::InvalidPolicy(format!(
                    "refusing to follow symlink `{}` in repository checkout",
                    rel.display()
                )));
            }
        }
    }
    Ok(cur)
}

fn is_valid_git_sha(raw: &str) -> bool {
    (40..=64).contains(&raw.len()) && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

fn safe_git_command(cwd: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.current_dir(cwd).args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "diff.external=",
        "-c",
        "protocol.ext.allow=never",
    ]);
    cmd
}

fn validate_commit_range(
    isolated_root: &Path,
    base: &str,
    allow_capy: bool,
) -> Result<(), SandboxError> {
    let range = format!("{base}..HEAD");
    // Use `git log --raw` (not `diff-tree`) so EVERY intermediate commit in `base..HEAD`
    // is inspected, even if a later commit reverts a `.capy/` or symlink modification.
    let out = safe_git_command(isolated_root)
        .args([
            "log",
            "--raw",
            "-r",
            "--no-commit-id",
            "--format=",
            "-z",
            &range,
            "--",
        ])
        .output()
        .map_err(|e| SandboxError::Unavailable(format!("git log failed: {e}")))?;
    if !out.status.success() {
        return Err(SandboxError::Unavailable(format!(
            "git log failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    // Format with `-z`: optional leading `\n`, then `:oldmode newmode oldsha newsha status\0path\0`
    // (and second path on R/C).
    let mut iter = out.stdout.split(|&b| b == 0);
    while let Some(meta_raw) = iter.next() {
        let meta_cow = String::from_utf8_lossy(meta_raw);
        let meta = meta_cow.trim();
        if meta.is_empty() {
            continue;
        }
        let parts: Vec<&str> = meta.split_whitespace().collect();
        let old_mode = parts.first().copied().unwrap_or("").trim_start_matches(':');
        let new_mode = parts.get(1).copied().unwrap_or("");
        let status = parts.get(4).copied().unwrap_or("");
        let is_symlink = old_mode == "120000" || new_mode == "120000";

        let mut paths = Vec::new();
        if let Some(p1) = iter.next() {
            paths.push(String::from_utf8_lossy(p1).to_string());
        }
        if (status.starts_with('R') || status.starts_with('C'))
            && let Some(p2) = iter.next()
        {
            paths.push(String::from_utf8_lossy(p2).to_string());
        }
        for p_str in paths {
            let p = Path::new(&p_str);
            validate_safe_rel_path(p)?;
            if is_symlink {
                return Err(SandboxError::InvalidPolicy(format!(
                    "commit touches symlink `{p_str}`, which is refused by --apply-commits"
                )));
            }
            if has_path_component_ci(p, ".git") {
                return Err(SandboxError::InvalidPolicy(format!(
                    "commit modifies protected `.git` path `{p_str}`"
                )));
            }
            if !allow_capy && has_path_component_ci(p, ".capy") {
                return Err(SandboxError::InvalidPolicy(format!(
                    "commit modifies protected `.capy/` path `{p_str}` (pass --allow-capy to explicitly include it)"
                )));
            }
        }
    }
    Ok(())
}

fn is_executable_file(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| (m.permissions().mode() & 0o111) != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

fn files_identical_and_same_exec(a: &Path, b: &Path) -> Result<bool, SandboxError> {
    use std::io::Read;
    let ma = fs::metadata(a)
        .map_err(|e| SandboxError::Unavailable(format!("failed to stat `{}`: {e}", a.display())))?;
    let mb = fs::metadata(b)
        .map_err(|e| SandboxError::Unavailable(format!("failed to stat `{}`: {e}", b.display())))?;
    if ma.len() != mb.len() || is_executable_file(a) != is_executable_file(b) {
        return Ok(false);
    }
    let mut fa = fs::File::open(a)
        .map_err(|e| SandboxError::Unavailable(format!("failed to open `{}`: {e}", a.display())))?;
    let mut fb = fs::File::open(b)
        .map_err(|e| SandboxError::Unavailable(format!("failed to open `{}`: {e}", b.display())))?;
    let mut ba = [0u8; 8192];
    let mut bb = [0u8; 8192];
    loop {
        let na = fa.read(&mut ba).map_err(|e| {
            SandboxError::Unavailable(format!("failed to read `{}`: {e}", a.display()))
        })?;
        let nb = fb.read(&mut bb).map_err(|e| {
            SandboxError::Unavailable(format!("failed to read `{}`: {e}", b.display()))
        })?;
        if na != nb || ba[..na] != bb[..nb] {
            return Ok(false);
        }
        if na == 0 {
            return Ok(true);
        }
    }
}

fn sanitize_id(raw: &str) -> Result<String, SandboxError> {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() || cleaned.chars().all(|c| c == '_') {
        return Err(SandboxError::InvalidPolicy(format!(
            "invalid workspace ID `{raw}`"
        )));
    }
    Ok(cleaned)
}

fn git_rev_parse_head(root: &Path) -> Option<String> {
    let out = safe_git_command(root)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        None
    }
}

fn git_is_clean(root: &Path) -> bool {
    safe_git_command(root)
        .args(["status", "--porcelain=v1"])
        .output()
        .map(|o| o.status.success() && o.stdout.is_empty())
        .unwrap_or(false)
}

fn git_commits_ahead(root: &Path, base_head: &str) -> Option<usize> {
    if !is_valid_git_sha(base_head) {
        return None;
    }
    let range = format!("{base_head}..HEAD");
    let out = safe_git_command(root)
        .args(["rev-list", "--count", &range, "--"])
        .output()
        .ok()?;
    if out.status.success() {
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<usize>()
            .ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn init_git_repo(dir: &Path) {
        let run = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(dir)
                .args(args)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        };
        run(&["init", "-q"]);
        run(&["config", "user.email", "test@example.com"]);
        run(&["config", "user.name", "Test User"]);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/main.rs"), "fn main() { println!(\"v1\"); }\n").unwrap();
        fs::write(dir.join("README.md"), "# Demo\n").unwrap();
        run(&["add", "."]);
        run(&["commit", "-q", "-m", "initial"]);
    }

    #[test]
    fn destructive_command_inside_cow_leaves_real_repo_untouched() {
        let repo = TempDir::new().unwrap();
        let staging = TempDir::new().unwrap();
        init_git_repo(repo.path());

        let ws = IsolatedWorkspace::prepare_in(repo.path(), staging.path()).unwrap();
        #[cfg(target_os = "macos")]
        assert_eq!(ws.backend(), WorkspaceBackend::MacOsClonefile);

        // Simulate a confused model deleting the entire `src/` directory inside the workspace.
        fs::remove_dir_all(ws.workspace_path().join("src")).unwrap();
        assert!(!ws.workspace_path().join("src").exists());

        // Real repo is 100% untouched!
        assert!(repo.path().join("src/main.rs").is_file());
        let diff = ws.diff().unwrap();
        assert_eq!(diff.deleted, vec![PathBuf::from("src/main.rs")]);
        assert!(diff.unified_diff.contains("deleted file mode"));

        // Dropping without applying cleans up temp workspace and leaves real repo intact.
        drop(ws);
        assert!(repo.path().join("src/main.rs").is_file());
    }

    #[test]
    fn approved_edits_diff_and_apply_cleanly_while_ignoring_git_and_protecting_capy() {
        let repo = TempDir::new().unwrap();
        let staging = TempDir::new().unwrap();
        init_git_repo(repo.path());

        let ws = IsolatedWorkspace::prepare_in(repo.path(), staging.path()).unwrap();
        fs::write(
            ws.workspace_path().join("src/main.rs"),
            "fn main() { println!(\"v2\"); }\n",
        )
        .unwrap();
        fs::write(ws.workspace_path().join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        fs::remove_file(ws.workspace_path().join("README.md")).unwrap();
        // Noise under target/ must be ignored.
        fs::create_dir_all(ws.workspace_path().join("target/debug")).unwrap();
        fs::write(ws.workspace_path().join("target/debug/bin"), b"noise").unwrap();

        let diff = ws.diff().unwrap();
        assert_eq!(diff.created, vec![PathBuf::from("src/lib.rs")]);
        assert_eq!(diff.modified, vec![PathBuf::from("src/main.rs")]);
        assert_eq!(diff.deleted, vec![PathBuf::from("README.md")]);
        assert!(!diff.unified_diff.contains("target/debug"));

        // Dry run leaves real repo unchanged.
        let dry = ws
            .apply_to_original(&ApplyOptions {
                dry_run: true,
                ..ApplyOptions::default()
            })
            .unwrap();
        assert!(dry.dry_run);
        assert_eq!(dry.applied_files, 2);
        assert_eq!(dry.deleted_files, 1);
        assert!(repo.path().join("README.md").exists());

        // Real apply transfers edits cleanly.
        let applied = ws.apply_to_original(&ApplyOptions::default()).unwrap();
        assert_eq!(applied.applied_files, 2);
        assert_eq!(applied.deleted_files, 1);
        assert_eq!(
            fs::read_to_string(repo.path().join("src/main.rs")).unwrap(),
            "fn main() { println!(\"v2\"); }\n"
        );
        assert!(repo.path().join("src/lib.rs").is_file());
        assert!(!repo.path().join("README.md").exists());
        assert!(!repo.path().join("target/debug/bin").exists());

        // Protected `.capy/` edits are refused unless explicitly allowed.
        fs::create_dir_all(ws.workspace_path().join(".capy")).unwrap();
        fs::write(ws.workspace_path().join(".capy/features.json"), "{}").unwrap();
        let err = ws.apply_to_original(&ApplyOptions::default()).unwrap_err();
        assert!(err.to_string().contains(".capy/"), "{err}");
    }

    #[test]
    fn save_handoff_and_apply_commits_replay_cleanly() {
        let repo = TempDir::new().unwrap();
        let staging = TempDir::new().unwrap();
        let handoffs = TempDir::new().unwrap();
        init_git_repo(repo.path());

        let mut ws = IsolatedWorkspace::prepare_in(repo.path(), staging.path()).unwrap();
        fs::write(
            ws.workspace_path().join("src/new.rs"),
            "pub const X: i32 = 1;\n",
        )
        .unwrap();
        assert!(
            Command::new("git")
                .current_dir(ws.workspace_path())
                .args(["add", "src/new.rs"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .current_dir(ws.workspace_path())
                .args(["commit", "-q", "-m", "feat: add X"])
                .status()
                .unwrap()
                .success()
        );

        let manifest = ws.save_handoff_in("run-42", handoffs.path()).unwrap();
        assert_eq!(manifest.commits_ahead, 1);
        assert!(manifest.patch_path.is_file());

        // Workspace survives drop because save_handoff kept it.
        drop(ws);
        let loaded = load_saved_manifest("run-42", handoffs.path()).unwrap();
        let listed = list_saved_manifests(handoffs.path());
        assert_eq!(listed.len(), 1);

        let report = apply_saved_manifest(
            &loaded,
            &ApplyOptions {
                apply_commits: true,
                ..ApplyOptions::default()
            },
        )
        .unwrap();
        assert_eq!(report.replayed_commits, 1);
        assert!(repo.path().join("src/new.rs").is_file());
    }

    #[test]
    fn git_worktree_fallback_copies_dirty_tracked_and_untracked_files() {
        let repo = TempDir::new().unwrap();
        let dst_parent = TempDir::new().unwrap();
        init_git_repo(repo.path());

        // Create uncommitted tracked modification + untracked file.
        fs::write(
            repo.path().join("src/main.rs"),
            "fn main() { /* dirty */ }\n",
        )
        .unwrap();
        fs::write(repo.path().join("notes.txt"), "untracked\n").unwrap();

        let dst = dst_parent.path().join("wt");
        prepare_git_worktree_with_dirty(repo.path(), &dst).unwrap();
        assert_eq!(
            fs::read_to_string(dst.join("src/main.rs")).unwrap(),
            "fn main() { /* dirty */ }\n"
        );
        assert_eq!(
            fs::read_to_string(dst.join("notes.txt")).unwrap(),
            "untracked\n"
        );

        let _ = Command::new("git")
            .current_dir(repo.path())
            .args(["worktree", "remove", "--force", &dst.to_string_lossy()])
            .status();
    }

    #[test]
    fn validate_patch_blocks_c_quoted_capy_and_retargeted_symlinks() {
        let c_quoted_capy = concat!(
            "diff --git \"a/\\056capy/verify.toml\" \"b/\\056capy/verify.toml\"\n",
            "--- /dev/null\n",
            "+++ \"b/\\056capy/verify.toml\"\n",
        );
        let err = validate_patch_content(c_quoted_capy, false).unwrap_err();
        assert!(err.to_string().contains(".capy/"), "{err}");

        let c_quoted_git = concat!(
            "diff --git \"a/\\056git/hooks/post-checkout\" \"b/\\056git/hooks/post-checkout\"\n",
            "--- /dev/null\n",
            "+++ \"b/\\056git/hooks/post-checkout\"\n",
        );
        let err = validate_patch_content(c_quoted_git, true).unwrap_err();
        assert!(err.to_string().contains(".git"), "{err}");

        let retargeted_symlink = concat!(
            "diff --git a/link b/link\n",
            "index 1111111..2222222 120000\n",
            "--- a/link\n",
            "+++ b/link\n",
        );
        let err = validate_patch_content(retargeted_symlink, true).unwrap_err();
        assert!(err.to_string().contains("120000"), "{err}");
    }

    #[test]
    fn validate_commit_range_catches_reverted_intermediate_capy_commit() {
        let repo = TempDir::new().unwrap();
        init_git_repo(repo.path());
        let base_out = Command::new("git")
            .current_dir(repo.path())
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap();
        assert!(base_out.status.success());
        let base = String::from_utf8_lossy(&base_out.stdout).trim().to_string();

        let run = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(repo.path())
                .args(args)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        };

        // Intermediate commit creates `.capy/verify.toml`, then a second commit removes it.
        fs::create_dir_all(repo.path().join(".capy")).unwrap();
        fs::write(repo.path().join(".capy/verify.toml"), "test = [\"true\"]\n").unwrap();
        run(&["add", ".capy/verify.toml"]);
        run(&["commit", "-q", "-m", "touch capy"]);
        run(&["rm", "-q", ".capy/verify.toml"]);
        run(&["commit", "-q", "-m", "revert capy"]);

        let err = validate_commit_range(repo.path(), &base, false).unwrap_err();
        assert!(err.to_string().contains(".capy/"), "{err}");
        assert!(validate_commit_range(repo.path(), &base, true).is_ok());
    }

    #[test]
    fn validate_patch_content_blocks_space_paths_and_ignores_hunk_bodies() {
        // Unquoted path with multiple spaces targeting `.capy/` in an empty/binary diff must be blocked.
        let space_capy = "diff --git a/x y z/.capy/verify.toml b/x y z/.capy/verify.toml\n\
                          new file mode 100644\n\
                          index 0000000..e69de29\n";
        let err = validate_patch_content(space_capy, false).unwrap_err();
        assert!(err.to_string().contains(".capy/"), "{err}");

        let space_traversal = "diff --git a/x y z/../../escape b/x y z/../../escape\n\
                               GIT binary patch\nliteral 0\nHcmV?d00001\n";
        assert!(validate_patch_content(space_traversal, false).is_err());

        // Valid diff deleting SQL comment `-- ../old.sql` and showing context ` new file mode 120000`
        // inside a hunk body must pass cleanly.
        let legitimate = "From deadbeef Mon Sep 17 00:00:00 2001\n\
                          Subject: [PATCH] mention new file mode 120000 in commit body\n\n\
                          diff --git a/queries/app.sql b/queries/app.sql\n\
                          index 1111111..2222222 100644\n\
                          --- a/queries/app.sql\n\
                          +++ b/queries/app.sql\n\
                          @@ -1,3 +1,3 @@\n\
                           -- keep\n\
                          --- ../old.sql\n\
                          +  new file mode 120000\n\
                           SELECT 1;\n";
        validate_patch_content(legitimate, false).unwrap();
    }
}
