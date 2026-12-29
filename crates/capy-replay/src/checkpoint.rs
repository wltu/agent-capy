use crate::ReplayError;
use capy_core::agent::{CheckpointFuture, CheckpointHook};
use capy_core::config::{CheckpointBackend, CheckpointsConfig};
use capy_core::session::{self, CheckpointKind, RecordedCheckpoint, SessionEvent};
use capy_tools::git::{
    DEFAULT_GIT_TIMEOUT, is_git_repo, run_git_untruncated, run_git_with_env, run_git_with_stdin,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tempfile::TempDir;

pub use capy_tools::git::EPHEMERAL_CAPY_REL_PATHS;

const COW_SKIPPED_DIRS: &[&str] = &[
    ".git",
    ".capy",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
];

/// Identifies a stored checkpoint artifact (either a hidden git ref or a CoW directory).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointTarget {
    GitRef(String),
    CowDir(PathBuf),
}

impl CheckpointTarget {
    pub fn display_label(&self) -> String {
        match self {
            Self::GitRef(r) => r.clone(),
            Self::CowDir(p) => p.display().to_string(),
        }
    }

    pub fn from_serialized(raw: &str) -> Self {
        if raw.starts_with("refs/capy/") {
            Self::GitRef(raw.to_string())
        } else {
            Self::CowDir(PathBuf::from(raw))
        }
    }

    pub fn from_recorded(cp: &RecordedCheckpoint) -> Option<Self> {
        if let Some(r) = &cp.git_ref {
            Some(Self::GitRef(r.clone()))
        } else {
            cp.cow_path.as_ref().map(|p| Self::CowDir(p.clone()))
        }
    }
}

fn validate_safe_component(value: &str, field: &str) -> Result<(), ReplayError> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || value.starts_with('-')
        || value.contains("..")
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ReplayError::Checkpoint(format!(
            "invalid checkpoint {field}: `{value}`"
        )));
    }
    Ok(())
}

pub(crate) fn validate_git_checkpoint_ref(ref_name: &str) -> Result<(), ReplayError> {
    let Some(rest) = ref_name.strip_prefix("refs/capy/") else {
        return Err(ReplayError::Checkpoint(format!(
            "checkpoint git ref must start with `refs/capy/`: `{ref_name}`"
        )));
    };
    let Some((session_id, label)) = rest.split_once('/') else {
        return Err(ReplayError::Checkpoint(format!(
            "malformed checkpoint git ref: `{ref_name}`"
        )));
    };
    if label.contains('/') {
        return Err(ReplayError::Checkpoint(format!(
            "malformed checkpoint git ref: `{ref_name}`"
        )));
    }
    validate_safe_component(session_id, "session_id")?;
    validate_safe_component(label, "label")?;
    Ok(())
}

fn path_from_git_bytes(bytes: &[u8]) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        PathBuf::from(OsStr::from_bytes(bytes))
    }
    #[cfg(not(unix))]
    {
        PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn remove_path_if_exists(path: &Path) -> Result<(), ReplayError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(ReplayError::io(path, e)),
    };
    if meta.file_type().is_dir() {
        fs::remove_dir_all(path).map_err(|e| ReplayError::io(path, e))
    } else {
        fs::remove_file(path).map_err(|e| ReplayError::io(path, e))
    }
}

/// Ensures no intermediate path component between `root` and `dst` is a symlink,
/// and removes any regular file blocking a directory ancestor when restoring a nested path.
fn prepare_parent_dirs_safely(
    root: &Path,
    rel: &Path,
    remove_file_blocking_dir: bool,
) -> Result<(), ReplayError> {
    let mut cur = root.to_path_buf();
    let Some(parent) = rel.parent() else {
        return Ok(());
    };
    for comp in parent.components() {
        let Component::Normal(part) = comp else {
            return Err(ReplayError::Checkpoint(format!(
                "refusing unsafe relative path during restore: {}",
                rel.display()
            )));
        };
        cur.push(part);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(ReplayError::Checkpoint(format!(
                        "refusing to traverse symlink during restore: {}",
                        cur.display()
                    )));
                }
                if !meta.is_dir() {
                    if remove_file_blocking_dir {
                        fs::remove_file(&cur).map_err(|e| ReplayError::io(&cur, e))?;
                        fs::create_dir(&cur).map_err(|e| ReplayError::io(&cur, e))?;
                    } else {
                        return Err(ReplayError::Checkpoint(format!(
                            "non-directory blocks restore path: {}",
                            cur.display()
                        )));
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&cur).map_err(|e| ReplayError::io(&cur, e))?;
            }
            Err(e) => return Err(ReplayError::io(&cur, e)),
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointCreateOutcome {
    Created {
        target: CheckpointTarget,
        used_cow_clone: bool,
    },
    SkippedSizeCap {
        untracked_bytes: u64,
        cap_bytes: u64,
    },
    Disabled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredCheckpointEntry {
    pub session_id: String,
    pub label: String,
    pub target: CheckpointTarget,
    pub created_unix: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruneReport {
    pub removed_git_refs: usize,
    pub removed_cow_dirs: usize,
}

fn is_ephemeral_capy_rel(rel: &str) -> bool {
    let norm = rel.replace('\\', "/");
    EPHEMERAL_CAPY_REL_PATHS
        .iter()
        .any(|p| norm == *p || norm.starts_with(&format!("{p}/")))
}

fn git_exclude_pathspecs() -> Vec<String> {
    let mut specs = Vec::with_capacity(EPHEMERAL_CAPY_REL_PATHS.len() + 1);
    specs.push(".".to_string());
    for p in EPHEMERAL_CAPY_REL_PATHS {
        specs.push(format!(":(exclude){p}"));
    }
    specs
}

/// Computes total byte size of non-ignored untracked files in a git repo (excluding ephemeral `.capy/`).
pub async fn untracked_bytes_in_git_repo(repo_root: &Path) -> Result<u64, ReplayError> {
    let out = run_git_untruncated(
        repo_root,
        &["ls-files", "--others", "--exclude-standard", "-z"],
        DEFAULT_GIT_TIMEOUT,
    )
    .await?;
    if !out.success() {
        return Err(ReplayError::Git(format!(
            "git ls-files failed: {}",
            out.stderr
        )));
    }
    let mut total = 0u64;
    for rel_bytes in out.stdout.split(|&b| b == 0).filter(|p| !p.is_empty()) {
        let rel_lossy = String::from_utf8_lossy(rel_bytes);
        if is_ephemeral_capy_rel(&rel_lossy) {
            continue;
        }
        let full = repo_root.join(path_from_git_bytes(rel_bytes));
        if let Ok(meta) = fs::symlink_metadata(&full)
            && meta.is_file()
        {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}

/// Captures the current working tree into a temporary git index (never touching `.git/index`)
/// and returns its git tree OID. Seeds the temporary index from the repo's real index when
/// present so tracked-but-ignored files are preserved and git's stat-cache avoids re-hashing
/// unchanged files on every checkpoint.
async fn write_working_tree_oid(
    repo_root: &Path,
    cached_real_index: Option<&Path>,
) -> Result<String, ReplayError> {
    let tmp = TempDir::new().map_err(|e| ReplayError::io(repo_root, e))?;
    // Point GIT_INDEX_FILE inside the temp dir; seed from the real index if it exists.
    let index_path = tmp.path().join("index");
    let resolved_real_index = match cached_real_index {
        Some(p) => Some(p.to_path_buf()),
        None => resolve_git_index_path(repo_root).await,
    };
    let mut seeded = false;
    if let Some(real_index) = resolved_real_index
        && real_index.is_file()
        && fs::copy(&real_index, &index_path).is_ok()
    {
        seeded = true;
        // Backdate the copied temp index mtime to epoch + 1s (non-zero so Git's
        // `is_racy_timestamp` triggers for every entry). Without this, `fs::copy`
        // gives `index_path` a newer mtime than a same-size edit made within the
        // same coarse filesystem tick as the original commit, causing `git add -A`
        // to skip re-hashing the modified file.
        if let Ok(f) = fs::OpenOptions::new().write(true).open(&index_path) {
            let _ = f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1));
        }
    }
    let envs = [("GIT_INDEX_FILE", index_path.as_os_str())];

    let specs = git_exclude_pathspecs();
    let mut add_args: Vec<&str> = vec!["add", "-A", "--"];
    for s in &specs {
        add_args.push(s.as_str());
    }
    let add = run_git_with_env(repo_root, &add_args, &envs, DEFAULT_GIT_TIMEOUT).await?;
    if !add.success() {
        return Err(ReplayError::Git(format!(
            "git add -A (temp index) failed: {}",
            add.stderr
        )));
    }
    // Remove any tracked ephemeral `.capy/*` entries copied from the real index.
    // `-f` is required so git removes staged entries even when their working-tree content
    // differs from both `HEAD` and the copied index (temp index only; never touches worktree).
    if seeded {
        let mut rm_args: Vec<&str> =
            vec!["rm", "--cached", "-f", "-q", "-r", "--ignore-unmatch", "--"];
        rm_args.extend_from_slice(EPHEMERAL_CAPY_REL_PATHS);
        let rm = run_git_with_env(repo_root, &rm_args, &envs, DEFAULT_GIT_TIMEOUT).await?;
        if !rm.success() {
            return Err(ReplayError::Git(format!(
                "git rm --cached (temp index) failed: {}",
                rm.stderr
            )));
        }
    }

    let write_tree =
        run_git_with_env(repo_root, &["write-tree"], &envs, DEFAULT_GIT_TIMEOUT).await?;
    if !write_tree.success() {
        return Err(ReplayError::Git(format!(
            "git write-tree failed: {}",
            write_tree.stderr
        )));
    }
    let tree_oid = write_tree.stdout_lossy().trim().to_string();
    if tree_oid.is_empty() {
        return Err(ReplayError::Git("git write-tree returned empty OID".into()));
    }
    Ok(tree_oid)
}

async fn resolve_git_index_path(repo_root: &Path) -> Option<PathBuf> {
    let idx_out = run_git_untruncated(
        repo_root,
        &["rev-parse", "--git-path", "index"],
        DEFAULT_GIT_TIMEOUT,
    )
    .await
    .ok()?;
    if !idx_out.success() {
        return None;
    }
    let raw = idx_out.stdout_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    Some(if p.is_absolute() {
        p
    } else {
        repo_root.join(p)
    })
}

/// Parses `git ls-tree -r -z <tree>` output into `(is_gitlink, raw_path_bytes)` entries.
fn parse_ls_tree_entries(stdout: &[u8]) -> Vec<(bool, Vec<u8>)> {
    let mut out = Vec::new();
    for rec in stdout.split(|&b| b == 0).filter(|r| !r.is_empty()) {
        let Some(tab_pos) = rec.iter().position(|&b| b == b'\t') else {
            continue;
        };
        let header = &rec[..tab_pos];
        let path = &rec[tab_pos + 1..];
        if path.is_empty() {
            continue;
        }
        let is_gitlink = header.starts_with(b"160000 ");
        out.push((is_gitlink, path.to_vec()));
    }
    out
}

fn is_gitignore_bytes(path: &[u8]) -> bool {
    path == b".gitignore" || path.ends_with(b"/.gitignore")
}

/// Hidden git-ref checkpoint backend (`refs/capy/<session>/<label>`).
#[derive(Debug, Clone)]
pub struct GitCheckpointStore {
    repo_root: PathBuf,
    max_untracked_mb: u64,
    cached_index_path: std::sync::Arc<std::sync::OnceLock<PathBuf>>,
}

impl GitCheckpointStore {
    pub fn new(repo_root: impl Into<PathBuf>, max_untracked_mb: u64) -> Self {
        Self {
            repo_root: repo_root.into(),
            max_untracked_mb,
            cached_index_path: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    fn with_cached_index(
        repo_root: impl Into<PathBuf>,
        max_untracked_mb: u64,
        cached_index_path: std::sync::Arc<std::sync::OnceLock<PathBuf>>,
    ) -> Self {
        Self {
            repo_root: repo_root.into(),
            max_untracked_mb,
            cached_index_path,
        }
    }

    async fn write_tree_oid_cached(&self) -> Result<String, ReplayError> {
        let index_path = if let Some(p) = self.cached_index_path.get() {
            Some(p.as_path())
        } else if let Some(resolved) = resolve_git_index_path(&self.repo_root).await {
            let _ = self.cached_index_path.set(resolved);
            self.cached_index_path.get().map(PathBuf::as_path)
        } else {
            None
        };
        write_working_tree_oid(&self.repo_root, index_path).await
    }

    pub fn ref_name(session_id: &str, label: &str) -> String {
        format!("refs/capy/{session_id}/{label}")
    }

    pub async fn create(
        &self,
        session_id: &str,
        label: &str,
    ) -> Result<CheckpointCreateOutcome, ReplayError> {
        validate_safe_component(session_id, "session_id")?;
        validate_safe_component(label, "label")?;
        if self.max_untracked_mb > 0 {
            let cap_bytes = self.max_untracked_mb.saturating_mul(1024 * 1024);
            let untracked_bytes = untracked_bytes_in_git_repo(&self.repo_root).await?;
            if untracked_bytes > cap_bytes {
                return Ok(CheckpointCreateOutcome::SkippedSizeCap {
                    untracked_bytes,
                    cap_bytes,
                });
            }
        }

        let tree_oid = self.write_tree_oid_cached().await?;
        let msg = format!("capy checkpoint {session_id} {label}");
        let commit_envs = [
            ("GIT_AUTHOR_NAME", OsStr::new("capy")),
            ("GIT_AUTHOR_EMAIL", OsStr::new("capy@local")),
            ("GIT_COMMITTER_NAME", OsStr::new("capy")),
            ("GIT_COMMITTER_EMAIL", OsStr::new("capy@local")),
        ];
        let commit = run_git_with_env(
            &self.repo_root,
            &["commit-tree", &tree_oid, "-m", &msg],
            &commit_envs,
            DEFAULT_GIT_TIMEOUT,
        )
        .await?;
        if !commit.success() {
            return Err(ReplayError::Git(format!(
                "git commit-tree failed: {}",
                commit.stderr
            )));
        }
        let commit_oid = commit.stdout_lossy().trim().to_string();

        let ref_name = Self::ref_name(session_id, label);
        let update = run_git_untruncated(
            &self.repo_root,
            &["update-ref", &ref_name, &commit_oid],
            DEFAULT_GIT_TIMEOUT,
        )
        .await?;
        if !update.success() {
            return Err(ReplayError::Git(format!(
                "git update-ref {ref_name} failed: {}",
                update.stderr
            )));
        }

        Ok(CheckpointCreateOutcome::Created {
            target: CheckpointTarget::GitRef(ref_name),
            used_cow_clone: false,
        })
    }

    /// Returns `true` if the current working tree (excluding `.git/` and ephemeral `.capy/`)
    /// matches `ref_name`'s recorded tree byte-for-byte.
    pub async fn working_tree_matches(&self, ref_name: &str) -> Result<bool, ReplayError> {
        validate_git_checkpoint_ref(ref_name)?;
        let rev_spec = format!("{ref_name}^{{tree}}");
        let rev = run_git_untruncated(
            &self.repo_root,
            &["rev-parse", "--verify", &rev_spec],
            DEFAULT_GIT_TIMEOUT,
        )
        .await?;
        if !rev.success() {
            return Err(ReplayError::Git(format!(
                "invalid checkpoint ref `{ref_name}`: {}",
                rev.stderr
            )));
        }
        let expected_tree = rev.stdout_lossy().trim().to_string();
        let current_tree = self.write_tree_oid_cached().await?;
        Ok(expected_tree == current_tree)
    }

    /// Restores working-tree files from `ref_name` without modifying `.git/index`, `HEAD`,
    /// branches, `.git/`, ephemeral `.capy/` files, or `.gitignore`-ignored build artifacts.
    pub async fn restore(&self, ref_name: &str) -> Result<(), ReplayError> {
        validate_git_checkpoint_ref(ref_name)?;

        // 1. Collect paths (and modes, to skip `160000` gitlinks) in the target checkpoint tree.
        let target_tree_out = run_git_untruncated(
            &self.repo_root,
            &["ls-tree", "-r", "-z", ref_name],
            DEFAULT_GIT_TIMEOUT,
        )
        .await?;
        if !target_tree_out.success() {
            return Err(ReplayError::Git(format!(
                "git ls-tree {ref_name} failed: {}",
                target_tree_out.stderr
            )));
        }
        let mut target_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        let mut target_gitignores: Vec<String> = Vec::new();
        for (is_gitlink, path_bytes) in parse_ls_tree_entries(&target_tree_out.stdout) {
            if is_gitlink {
                continue;
            }
            if is_gitignore_bytes(&path_bytes)
                && let Ok(s) = std::str::from_utf8(&path_bytes)
            {
                target_gitignores.push(s.to_string());
            }
            target_paths.insert(path_bytes);
        }

        // Prepare a temporary index populated with `ref_name` for checkout.
        let checkout_tmp = TempDir::new().map_err(|e| ReplayError::io(&self.repo_root, e))?;
        let checkout_index = checkout_tmp.path().join("index");
        let checkout_envs = [("GIT_INDEX_FILE", checkout_index.as_os_str())];
        if !target_paths.is_empty() {
            let read_tree = run_git_with_env(
                &self.repo_root,
                &["read-tree", ref_name],
                &checkout_envs,
                DEFAULT_GIT_TIMEOUT,
            )
            .await?;
            if !read_tree.success() {
                return Err(ReplayError::Git(format!(
                    "git read-tree {ref_name} failed: {}",
                    read_tree.stderr
                )));
            }
        }

        // 1b. Restore target `.gitignore` files FIRST so that if the undone step deleted
        // or edited `.gitignore`, previously ignored files (`.env`, `target/`, `node_modules/`)
        // stay ignored when we scan the current working tree below.
        if !target_gitignores.is_empty() {
            for gi in &target_gitignores {
                let rel = Path::new(gi);
                prepare_parent_dirs_safely(&self.repo_root, rel, true)?;
                let full = self.repo_root.join(rel);
                if let Ok(meta) = fs::symlink_metadata(&full)
                    && meta.file_type().is_dir()
                {
                    fs::remove_dir_all(&full).map_err(|e| ReplayError::io(&full, e))?;
                }
            }
            let mut gi_args: Vec<&str> = vec!["checkout-index", "-f", "--"];
            for gi in &target_gitignores {
                gi_args.push(gi.as_str());
            }
            let gi_checkout = run_git_with_env(
                &self.repo_root,
                &gi_args,
                &checkout_envs,
                DEFAULT_GIT_TIMEOUT,
            )
            .await?;
            if !gi_checkout.success() {
                return Err(ReplayError::Git(format!(
                    "git checkout-index (.gitignore) failed: {}",
                    gi_checkout.stderr
                )));
            }
        }

        // 2. Collect non-ignored paths currently present in the working tree via temp index.
        let current_tree_oid = self.write_tree_oid_cached().await?;
        let current_tree_out = run_git_untruncated(
            &self.repo_root,
            &["ls-tree", "-r", "-z", &current_tree_oid],
            DEFAULT_GIT_TIMEOUT,
        )
        .await?;
        if !current_tree_out.success() {
            return Err(ReplayError::Git(format!(
                "git ls-tree current failed: {}",
                current_tree_out.stderr
            )));
        }

        // Remove files that exist now but did NOT exist in the target checkpoint.
        for (is_gitlink, rel_bytes) in parse_ls_tree_entries(&current_tree_out.stdout) {
            if is_gitlink {
                continue;
            }
            let rel_lossy = String::from_utf8_lossy(&rel_bytes);
            if rel_lossy == ".git"
                || rel_lossy.starts_with(".git/")
                || is_ephemeral_capy_rel(&rel_lossy)
            {
                continue;
            }
            if !target_paths.contains(&rel_bytes) {
                let full = self.repo_root.join(path_from_git_bytes(&rel_bytes));
                remove_path_if_exists(&full)?;
                prune_empty_parents(&self.repo_root, full.parent());
            }
        }

        // 3. Resolve any file <-> directory type conflicts before checkout, then restore files.
        if !target_paths.is_empty() {
            for rel_bytes in &target_paths {
                let rel_path = path_from_git_bytes(rel_bytes);
                prepare_parent_dirs_safely(&self.repo_root, &rel_path, true)?;
                let full = self.repo_root.join(&rel_path);
                if let Ok(meta) = fs::symlink_metadata(&full)
                    && meta.file_type().is_dir()
                {
                    fs::remove_dir_all(&full).map_err(|e| ReplayError::io(&full, e))?;
                }
            }

            let checkout = run_git_with_env(
                &self.repo_root,
                &["checkout-index", "-a", "-f"],
                &checkout_envs,
                DEFAULT_GIT_TIMEOUT,
            )
            .await?;
            if !checkout.success() {
                return Err(ReplayError::Git(format!(
                    "git checkout-index failed: {}",
                    checkout.stderr
                )));
            }
        }

        Ok(())
    }

    pub async fn list_refs(
        &self,
        session_filter: Option<&str>,
    ) -> Result<Vec<StoredCheckpointEntry>, ReplayError> {
        let prefix = match session_filter {
            Some(sid) => format!("refs/capy/{sid}/"),
            None => "refs/capy/".to_string(),
        };
        let out = run_git_untruncated(
            &self.repo_root,
            &[
                "for-each-ref",
                "--format=%(refname)\t%(committerdate:unix)",
                &prefix,
            ],
            DEFAULT_GIT_TIMEOUT,
        )
        .await?;
        if !out.success() {
            return Err(ReplayError::Git(format!(
                "git for-each-ref failed: {}",
                out.stderr
            )));
        }
        let mut entries = Vec::new();
        for line in out.stdout_lossy().lines() {
            let Some((refname, ts_str)) = line.split_once('\t') else {
                continue;
            };
            let Some(rest) = refname.strip_prefix("refs/capy/") else {
                continue;
            };
            let Some((sid, label)) = rest.split_once('/') else {
                continue;
            };
            let created_unix = ts_str.trim().parse::<u64>().unwrap_or(0);
            entries.push(StoredCheckpointEntry {
                session_id: sid.to_string(),
                label: label.to_string(),
                target: CheckpointTarget::GitRef(refname.to_string()),
                created_unix,
            });
        }
        entries.sort_by(|a, b| a.session_id.cmp(&b.session_id).then(a.label.cmp(&b.label)));
        Ok(entries)
    }

    pub async fn prune_older_than(&self, max_age: Duration) -> Result<usize, ReplayError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let cutoff = now.saturating_sub(max_age.as_secs());
        let refs = self.list_refs(None).await?;
        let mut to_delete = Vec::new();
        for entry in refs {
            if entry.created_unix > 0
                && entry.created_unix < cutoff
                && let CheckpointTarget::GitRef(ref_name) = entry.target
                && validate_git_checkpoint_ref(&ref_name).is_ok()
            {
                to_delete.push(ref_name);
            }
        }
        if to_delete.is_empty() {
            return Ok(0);
        }
        let mut stdin = String::new();
        for ref_name in &to_delete {
            stdin.push_str("delete ");
            stdin.push_str(ref_name);
            stdin.push('\n');
        }
        let del = run_git_with_stdin(
            &self.repo_root,
            &["update-ref", "--stdin"],
            stdin.as_bytes(),
            DEFAULT_GIT_TIMEOUT,
        )
        .await?;
        if !del.success() {
            return Err(ReplayError::Git(format!(
                "git update-ref --stdin failed: {}",
                del.stderr
            )));
        }
        Ok(to_delete.len())
    }
}

fn prune_empty_parents(stop_at: &Path, mut dir: Option<&Path>) {
    while let Some(d) = dir {
        if d == stop_at || !d.starts_with(stop_at) {
            break;
        }
        if fs::remove_dir(d).is_err() {
            break;
        }
        dir = d.parent();
    }
}

/// Fast copy-on-write snapshot backend using macOS APFS `clonefile(2)` and
/// Linux `FICLONE` ioctl, with automatic `EXDEV` same-volume fallback and
/// clean standard-copy fallback on unsupported filesystems.
#[derive(Debug, Clone)]
pub struct CowCheckpointStore {
    project_root: PathBuf,
    primary_root: PathBuf,
    fallback_root: PathBuf,
    max_untracked_mb: u64,
}

impl CowCheckpointStore {
    pub fn new(project_root: impl Into<PathBuf>, data_dir: &Path) -> Self {
        Self::with_size_cap(project_root, data_dir, 0)
    }

    pub fn with_size_cap(
        project_root: impl Into<PathBuf>,
        data_dir: &Path,
        max_untracked_mb: u64,
    ) -> Self {
        let project_root = project_root.into();
        let key = session::project_key(&project_root);
        let primary_root = data_dir.join("checkpoints").join(key);
        let fallback_root = project_root.join(".capy").join("checkpoints");
        Self {
            project_root,
            primary_root,
            fallback_root,
            max_untracked_mb,
        }
    }

    fn validate_snapshot_dir(&self, snapshot_dir: &Path) -> Result<PathBuf, ReplayError> {
        let canonical = fs::canonicalize(snapshot_dir).map_err(|_| {
            ReplayError::Checkpoint(format!(
                "CoW snapshot directory does not exist: {}",
                snapshot_dir.display()
            ))
        })?;
        if !canonical.is_dir() {
            return Err(ReplayError::Checkpoint(format!(
                "CoW snapshot path is not a directory: {}",
                snapshot_dir.display()
            )));
        }
        let allowed_roots = [
            fs::canonicalize(&self.primary_root).ok(),
            fs::canonicalize(&self.fallback_root).ok(),
        ];
        let is_contained = allowed_roots
            .iter()
            .flatten()
            .any(|root| canonical != *root && canonical.starts_with(root));
        if !is_contained {
            return Err(ReplayError::Checkpoint(format!(
                "refusing CoW snapshot outside checkpoint store: {}",
                snapshot_dir.display()
            )));
        }
        Ok(canonical)
    }

    pub fn create(
        &self,
        session_id: &str,
        label: &str,
    ) -> Result<CheckpointCreateOutcome, ReplayError> {
        validate_safe_component(session_id, "session_id")?;
        validate_safe_component(label, "label")?;
        if self.max_untracked_mb > 0 {
            let cap_bytes = self.max_untracked_mb.saturating_mul(1024 * 1024);
            let total_bytes = cow_workspace_bytes(&self.project_root)?;
            if total_bytes > cap_bytes {
                return Ok(CheckpointCreateOutcome::SkippedSizeCap {
                    untracked_bytes: total_bytes,
                    cap_bytes,
                });
            }
        }
        let primary_dst = self.primary_root.join(session_id).join(label);
        match clone_workspace_entries_atomic(&self.project_root, &primary_dst) {
            Ok(used_cow) => Ok(CheckpointCreateOutcome::Created {
                target: CheckpointTarget::CowDir(primary_dst),
                used_cow_clone: used_cow,
            }),
            Err(CowCloneErr::CrossDevice) => {
                let fallback_dst = self.fallback_root.join(session_id).join(label);
                let used_cow =
                    match clone_workspace_entries_atomic(&self.project_root, &fallback_dst) {
                        Ok(v) => v,
                        Err(CowCloneErr::CrossDevice) => {
                            copy_workspace_entries_naive_atomic(&self.project_root, &fallback_dst)?;
                            false
                        }
                        Err(CowCloneErr::Io(path, err)) => return Err(ReplayError::io(path, err)),
                    };
                Ok(CheckpointCreateOutcome::Created {
                    target: CheckpointTarget::CowDir(fallback_dst),
                    used_cow_clone: used_cow,
                })
            }
            Err(CowCloneErr::Io(path, err)) => Err(ReplayError::io(path, err)),
        }
    }

    pub fn restore(&self, snapshot_dir: &Path) -> Result<(), ReplayError> {
        let snapshot_dir = self.validate_snapshot_dir(snapshot_dir)?;

        // Remove non-skipped entries (including symlinks) currently in project_root
        // that aren't in snapshot_dir.
        let current_entries = collect_non_skipped_files(&self.project_root)?;
        let snapshot_entries = collect_non_skipped_files(&snapshot_dir)?;
        let snapshot_set: BTreeSet<&PathBuf> = snapshot_entries.iter().collect();

        for rel in &current_entries {
            if !snapshot_set.contains(rel) {
                let full = self.project_root.join(rel);
                remove_path_if_exists(&full)?;
                prune_empty_parents(&self.project_root, full.parent());
            }
        }

        // Restore files and symlinks from snapshot_dir back into project_root.
        for rel in &snapshot_entries {
            let src = snapshot_dir.join(rel);
            let dst = self.project_root.join(rel);
            prepare_parent_dirs_safely(&self.project_root, rel, true)?;
            remove_path_if_exists(&dst)?;

            let src_meta = fs::symlink_metadata(&src).map_err(|e| ReplayError::io(&src, e))?;
            if src_meta.file_type().is_symlink() {
                #[cfg(unix)]
                {
                    let target = fs::read_link(&src).map_err(|e| ReplayError::io(&src, e))?;
                    std::os::unix::fs::symlink(&target, &dst)
                        .map_err(|e| ReplayError::io(&dst, e))?;
                }
            } else {
                let _ = clone_or_copy_file(&src, &dst).map_err(|e| ReplayError::io(&dst, e))?;
            }
        }
        Ok(())
    }

    pub fn working_tree_matches(&self, snapshot_dir: &Path) -> Result<bool, ReplayError> {
        let snapshot_dir = self.validate_snapshot_dir(snapshot_dir)?;
        let cur = fingerprint_non_skipped(&self.project_root)?;
        let snap = fingerprint_non_skipped(&snapshot_dir)?;
        Ok(cur == snap)
    }

    pub fn list_entries(
        &self,
        session_filter: Option<&str>,
    ) -> Result<Vec<StoredCheckpointEntry>, ReplayError> {
        let mut entries = Vec::new();
        for root in [&self.primary_root, &self.fallback_root] {
            if !root.is_dir() {
                continue;
            }
            let Ok(sessions) = fs::read_dir(root) else {
                continue;
            };
            for s_entry in sessions.flatten() {
                let sid = s_entry.file_name().to_string_lossy().into_owned();
                if let Some(filter) = session_filter
                    && sid != filter
                {
                    continue;
                }
                if !s_entry.path().is_dir() {
                    continue;
                }
                let Ok(labels) = fs::read_dir(s_entry.path()) else {
                    continue;
                };
                for l_entry in labels.flatten() {
                    let path = l_entry.path();
                    if !path.is_dir() {
                        continue;
                    }
                    let label = l_entry.file_name().to_string_lossy().into_owned();
                    if label.starts_with(".tmp_") {
                        continue;
                    }
                    let created_unix = l_entry
                        .metadata()
                        .ok()
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    entries.push(StoredCheckpointEntry {
                        session_id: sid.clone(),
                        label,
                        target: CheckpointTarget::CowDir(path),
                        created_unix,
                    });
                }
            }
        }
        entries.sort_by(|a, b| a.session_id.cmp(&b.session_id).then(a.label.cmp(&b.label)));
        Ok(entries)
    }

    pub fn prune_older_than(&self, max_age: Duration) -> Result<usize, ReplayError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let cutoff = now.saturating_sub(max_age.as_secs());
        let mut removed = 0usize;
        for entry in self.list_entries(None)? {
            if entry.created_unix > 0
                && entry.created_unix < cutoff
                && let CheckpointTarget::CowDir(dir) = entry.target
                && fs::remove_dir_all(&dir).is_ok()
            {
                removed += 1;
                if let Some(parent) = dir.parent() {
                    let _ = fs::remove_dir(parent);
                }
            }
        }
        Ok(removed)
    }
}

enum CowCloneErr {
    CrossDevice,
    Io(PathBuf, std::io::Error),
}

fn is_cow_skipped_name(name: &OsStr) -> bool {
    name.to_str().is_some_and(|s| COW_SKIPPED_DIRS.contains(&s))
}

fn cow_workspace_bytes(root: &Path) -> Result<u64, ReplayError> {
    let mut total = 0u64;
    cow_workspace_bytes_inner(root, &mut total)?;
    Ok(total)
}

fn cow_workspace_bytes_inner(dir: &Path, total: &mut u64) -> Result<(), ReplayError> {
    for entry_res in fs::read_dir(dir).map_err(|e| ReplayError::io(dir, e))? {
        let entry = entry_res.map_err(|e| ReplayError::io(dir, e))?;
        if is_cow_skipped_name(&entry.file_name()) {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| ReplayError::io(&path, e))?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            cow_workspace_bytes_inner(&path, total)?;
        } else if meta.is_file() {
            *total = total.saturating_add(meta.len());
        }
    }
    Ok(())
}

fn atomic_stage_dir(final_dst: &Path) -> Result<PathBuf, std::io::Error> {
    let parent = final_dst
        .parent()
        .ok_or_else(|| std::io::Error::other("snapshot destination has no parent"))?;
    fs::create_dir_all(parent)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = final_dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("snap");
    Ok(parent.join(format!(".tmp_{base}_{}_{nanos}", std::process::id())))
}

fn promote_stage_dir(stage: &Path, final_dst: &Path) -> Result<(), std::io::Error> {
    if final_dst.exists() {
        fs::remove_dir_all(final_dst)?;
    }
    fs::rename(stage, final_dst)
}

fn clone_workspace_entries_atomic(src_root: &Path, final_dst: &Path) -> Result<bool, CowCloneErr> {
    let stage =
        atomic_stage_dir(final_dst).map_err(|e| CowCloneErr::Io(final_dst.to_path_buf(), e))?;
    match clone_workspace_entries(src_root, &stage) {
        Ok(used_cow) => {
            if let Err(e) = promote_stage_dir(&stage, final_dst) {
                let _ = fs::remove_dir_all(&stage);
                return Err(CowCloneErr::Io(final_dst.to_path_buf(), e));
            }
            Ok(used_cow)
        }
        Err(err) => {
            let _ = fs::remove_dir_all(&stage);
            Err(err)
        }
    }
}

fn copy_workspace_entries_naive_atomic(
    src_root: &Path,
    final_dst: &Path,
) -> Result<(), ReplayError> {
    let stage = atomic_stage_dir(final_dst).map_err(|e| ReplayError::io(final_dst, e))?;
    match copy_workspace_entries_naive(src_root, &stage) {
        Ok(()) => {
            if let Err(e) = promote_stage_dir(&stage, final_dst) {
                let _ = fs::remove_dir_all(&stage);
                return Err(ReplayError::io(final_dst, e));
            }
            Ok(())
        }
        Err(err) => {
            let _ = fs::remove_dir_all(&stage);
            Err(err)
        }
    }
}

fn clone_workspace_entries(src_root: &Path, dst_root: &Path) -> Result<bool, CowCloneErr> {
    if dst_root.exists() {
        let _ = fs::remove_dir_all(dst_root);
    }
    fs::create_dir_all(dst_root).map_err(|e| CowCloneErr::Io(dst_root.to_path_buf(), e))?;

    let entries = fs::read_dir(src_root).map_err(|e| CowCloneErr::Io(src_root.to_path_buf(), e))?;
    let mut used_cow = false;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| CowCloneErr::Io(src_root.to_path_buf(), e))?;
        let name = entry.file_name();
        if is_cow_skipped_name(&name) {
            continue;
        }
        // Always walk via `clone_tree_recursive` so symlinks (including dangling ones)
        // are recreated without dereferencing, nested skipped dirs (`node_modules`, `target`)
        // are excluded at every depth, and `clonefile(2)` is only called on regular files.
        if clone_tree_recursive(&entry.path(), &dst_root.join(&name))? {
            used_cow = true;
        }
    }
    Ok(used_cow)
}

fn clone_tree_recursive(src: &Path, dst: &Path) -> Result<bool, CowCloneErr> {
    let meta = fs::symlink_metadata(src).map_err(|e| CowCloneErr::Io(src.to_path_buf(), e))?;
    if meta.file_type().is_symlink() {
        #[cfg(unix)]
        {
            let target = fs::read_link(src).map_err(|e| CowCloneErr::Io(src.to_path_buf(), e))?;
            std::os::unix::fs::symlink(&target, dst)
                .map_err(|e| CowCloneErr::Io(dst.to_path_buf(), e))?;
        }
        return Ok(false);
    }
    if meta.is_dir() {
        fs::create_dir_all(dst).map_err(|e| CowCloneErr::Io(dst.to_path_buf(), e))?;
        let mut used_cow = false;
        let entries = fs::read_dir(src).map_err(|e| CowCloneErr::Io(src.to_path_buf(), e))?;
        for entry_res in entries {
            let entry = entry_res.map_err(|e| CowCloneErr::Io(src.to_path_buf(), e))?;
            let name = entry.file_name();
            if is_cow_skipped_name(&name) {
                continue;
            }
            if clone_tree_recursive(&entry.path(), &dst.join(&name))? {
                used_cow = true;
            }
        }
        return Ok(used_cow);
    }
    if meta.is_file() {
        return match clone_file_only(src, dst) {
            Ok(used) => Ok(used),
            Err(CloneOsErr::CrossDevice) => Err(CowCloneErr::CrossDevice),
            Err(CloneOsErr::Unsupported) => {
                fs::copy(src, dst).map_err(|e| CowCloneErr::Io(dst.to_path_buf(), e))?;
                Ok(false)
            }
            Err(CloneOsErr::Io(e)) => Err(CowCloneErr::Io(dst.to_path_buf(), e)),
        };
    }
    Ok(false)
}

pub fn copy_workspace_entries_naive(src_root: &Path, dst_root: &Path) -> Result<(), ReplayError> {
    if dst_root.exists() {
        let _ = fs::remove_dir_all(dst_root);
    }
    fs::create_dir_all(dst_root).map_err(|e| ReplayError::io(dst_root, e))?;
    copy_dir_naive_inner(src_root, dst_root)
}

fn copy_dir_naive_inner(src_dir: &Path, dst_dir: &Path) -> Result<(), ReplayError> {
    for entry_res in fs::read_dir(src_dir).map_err(|e| ReplayError::io(src_dir, e))? {
        let entry = entry_res.map_err(|e| ReplayError::io(src_dir, e))?;
        let name = entry.file_name();
        if is_cow_skipped_name(&name) {
            continue;
        }
        let src = entry.path();
        let dst = dst_dir.join(&name);
        let meta = fs::symlink_metadata(&src).map_err(|e| ReplayError::io(&src, e))?;
        if meta.file_type().is_symlink() {
            #[cfg(unix)]
            {
                let target = fs::read_link(&src).map_err(|e| ReplayError::io(&src, e))?;
                std::os::unix::fs::symlink(&target, &dst).map_err(|e| ReplayError::io(&dst, e))?;
            }
        } else if meta.is_dir() {
            fs::create_dir_all(&dst).map_err(|e| ReplayError::io(&dst, e))?;
            copy_dir_naive_inner(&src, &dst)?;
        } else if meta.is_file() {
            // Stream bytes explicitly via `io::copy` so macOS's `std::fs::copy`
            // (which delegates to `fclonefileat` on APFS) does not turn the naive
            // baseline into a CoW clone.
            let mut reader = fs::File::open(&src).map_err(|e| ReplayError::io(&src, e))?;
            let mut writer = fs::File::create(&dst).map_err(|e| ReplayError::io(&dst, e))?;
            std::io::copy(&mut reader, &mut writer).map_err(|e| ReplayError::io(&dst, e))?;
        }
    }
    Ok(())
}

enum CloneOsErr {
    CrossDevice,
    Unsupported,
    Io(std::io::Error),
}

#[cfg(target_os = "macos")]
fn macos_clonefile(src: &Path, dst: &Path) -> Result<(), CloneOsErr> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    unsafe extern "C" {
        fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32)
        -> libc::c_int;
    }

    let c_src = CString::new(src.as_os_str().as_bytes())
        .map_err(|_| CloneOsErr::Io(std::io::Error::other("interior NUL in source path")))?;
    let c_dst = CString::new(dst.as_os_str().as_bytes())
        .map_err(|_| CloneOsErr::Io(std::io::Error::other("interior NUL in dest path")))?;

    // CLONE_NOFOLLOW (0x0001): never dereference symlinks.
    const CLONE_NOFOLLOW: u32 = 0x0001;
    // SAFETY: `c_src` and `c_dst` are valid NUL-terminated C strings alive for the call.
    let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), CLONE_NOFOLLOW) };
    if rc == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EXDEV) => Err(CloneOsErr::CrossDevice),
        Some(libc::ENOTSUP | libc::EOPNOTSUPP | libc::ENOSYS) => Err(CloneOsErr::Unsupported),
        _ => Err(CloneOsErr::Io(err)),
    }
}

#[cfg(target_os = "linux")]
fn linux_ficlone(src: &Path, dst: &Path) -> Result<(), CloneOsErr> {
    use std::os::unix::io::AsRawFd;

    const FICLONE: libc::c_ulong = 0x4004_9409;

    let src_file = fs::File::open(src).map_err(CloneOsErr::Io)?;
    let dst_file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)
        .map_err(CloneOsErr::Io)?;

    // SAFETY: valid open file descriptors for FICLONE ioctl.
    let rc = unsafe { libc::ioctl(dst_file.as_raw_fd(), FICLONE as _, src_file.as_raw_fd()) };
    if rc == 0 {
        if let Ok(meta) = src_file.metadata() {
            let _ = dst_file.set_permissions(meta.permissions());
        }
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    let _ = fs::remove_file(dst);
    match err.raw_os_error() {
        Some(libc::EXDEV) => Err(CloneOsErr::CrossDevice),
        Some(libc::EOPNOTSUPP | libc::EINVAL | libc::ENOSYS) => Err(CloneOsErr::Unsupported),
        #[cfg(not(target_os = "linux"))]
        Some(libc::ENOTSUP) => Err(CloneOsErr::Unsupported),
        _ => Err(CloneOsErr::Io(err)),
    }
}

fn clone_file_only(src: &Path, dst: &Path) -> Result<bool, CloneOsErr> {
    #[cfg(target_os = "macos")]
    {
        macos_clonefile(src, dst).map(|()| true)
    }
    #[cfg(target_os = "linux")]
    {
        linux_ficlone(src, dst).map(|()| true)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (src, dst);
        Err(CloneOsErr::Unsupported)
    }
}

fn clone_or_copy_file(src: &Path, dst: &Path) -> std::io::Result<bool> {
    match clone_file_only(src, dst) {
        Ok(used) => Ok(used),
        Err(CloneOsErr::CrossDevice | CloneOsErr::Unsupported) => {
            fs::copy(src, dst)?;
            Ok(false)
        }
        Err(CloneOsErr::Io(e)) => Err(e),
    }
}

fn collect_non_skipped_files(root: &Path) -> Result<Vec<PathBuf>, ReplayError> {
    let mut out = Vec::new();
    collect_non_skipped_inner(root, root, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_non_skipped_inner(
    root: &Path,
    dir: &Path,
    out: &mut Vec<PathBuf>,
) -> Result<(), ReplayError> {
    for entry_res in fs::read_dir(dir).map_err(|e| ReplayError::io(dir, e))? {
        let entry = entry_res.map_err(|e| ReplayError::io(dir, e))?;
        if is_cow_skipped_name(&entry.file_name()) {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| ReplayError::io(&path, e))?;
        if meta.file_type().is_symlink() {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_path_buf());
            }
            continue;
        }
        if meta.is_dir() {
            collect_non_skipped_inner(root, &path, out)?;
        } else if meta.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

fn fingerprint_non_skipped(root: &Path) -> Result<BTreeMap<PathBuf, String>, ReplayError> {
    let files = collect_non_skipped_files(root)?;
    let mut map = BTreeMap::new();
    let mut buf = vec![0u8; 64 * 1024];
    for rel in files {
        let full = root.join(&rel);
        let meta = fs::symlink_metadata(&full).map_err(|e| ReplayError::io(&full, e))?;
        let mut hasher = Sha256::new();
        if meta.file_type().is_symlink() {
            hasher.update(b"L:");
            let target = fs::read_link(&full).map_err(|e| ReplayError::io(&full, e))?;
            hasher.update(target.to_string_lossy().as_bytes());
        } else {
            hasher.update(b"F:");
            let mut f = fs::File::open(&full).map_err(|e| ReplayError::io(&full, e))?;
            loop {
                let n = f.read(&mut buf).map_err(|e| ReplayError::io(&full, e))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        map.insert(rel, hex);
    }
    Ok(map)
}

/// High-level checkpoint manager honoring `[checkpoints]` config (`auto | git | cow | off`).
#[derive(Debug, Clone)]
pub struct CheckpointManager {
    project_root: PathBuf,
    data_dir: PathBuf,
    config: CheckpointsConfig,
    cached_backend: std::sync::Arc<std::sync::OnceLock<Option<CheckpointKind>>>,
    cached_git_index: std::sync::Arc<std::sync::OnceLock<PathBuf>>,
}

impl CheckpointManager {
    pub fn new(
        project_root: impl Into<PathBuf>,
        data_dir: impl Into<PathBuf>,
        config: CheckpointsConfig,
    ) -> Self {
        Self {
            project_root: project_root.into(),
            data_dir: data_dir.into(),
            config,
            cached_backend: std::sync::Arc::new(std::sync::OnceLock::new()),
            cached_git_index: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    pub fn config(&self) -> CheckpointsConfig {
        self.config
    }

    async fn resolve_backend(&self) -> Result<Option<CheckpointKind>, ReplayError> {
        if let Some(&cached) = self.cached_backend.get() {
            return Ok(cached);
        }
        let resolved = match self.config.backend {
            CheckpointBackend::Off => None,
            CheckpointBackend::Git => {
                if is_git_repo(&self.project_root).await? {
                    Some(CheckpointKind::GitRef)
                } else {
                    None
                }
            }
            CheckpointBackend::Cow => Some(CheckpointKind::Cow),
            CheckpointBackend::Auto => {
                if is_git_repo(&self.project_root).await? {
                    Some(CheckpointKind::GitRef)
                } else {
                    Some(CheckpointKind::Cow)
                }
            }
        };
        let _ = self.cached_backend.set(resolved);
        Ok(resolved)
    }

    pub async fn create_checkpoint(
        &self,
        session_id: &str,
        label: &str,
    ) -> Result<CheckpointCreateOutcome, ReplayError> {
        let Some(kind) = self.resolve_backend().await? else {
            return Ok(CheckpointCreateOutcome::Disabled);
        };
        match kind {
            CheckpointKind::GitRef => {
                let store = GitCheckpointStore::with_cached_index(
                    &self.project_root,
                    self.config.max_untracked_mb,
                    std::sync::Arc::clone(&self.cached_git_index),
                );
                store.create(session_id, label).await
            }
            CheckpointKind::Cow => {
                let store = CowCheckpointStore::with_size_cap(
                    &self.project_root,
                    &self.data_dir,
                    self.config.max_untracked_mb,
                );
                let sid = session_id.to_string();
                let lbl = label.to_string();
                tokio::task::spawn_blocking(move || store.create(&sid, &lbl))
                    .await
                    .map_err(|e| ReplayError::Checkpoint(format!("CoW task failed: {e}")))?
            }
            CheckpointKind::Skipped => Ok(CheckpointCreateOutcome::Disabled),
        }
    }

    pub async fn create_safety_checkpoint(
        &self,
        session_id: &str,
    ) -> Result<Option<CheckpointTarget>, ReplayError> {
        let ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let label = format!("safety-{ms}");
        match self.create_checkpoint(session_id, &label).await? {
            CheckpointCreateOutcome::Created { target, .. } => Ok(Some(target)),
            CheckpointCreateOutcome::SkippedSizeCap { .. } | CheckpointCreateOutcome::Disabled => {
                Ok(None)
            }
        }
    }

    pub async fn working_tree_matches(
        &self,
        target: &CheckpointTarget,
    ) -> Result<bool, ReplayError> {
        match target {
            CheckpointTarget::GitRef(r) => {
                let store =
                    GitCheckpointStore::new(&self.project_root, self.config.max_untracked_mb);
                store.working_tree_matches(r).await
            }
            CheckpointTarget::CowDir(dir) => {
                let store = CowCheckpointStore::new(&self.project_root, &self.data_dir);
                let dir = dir.clone();
                tokio::task::spawn_blocking(move || store.working_tree_matches(&dir))
                    .await
                    .map_err(|e| ReplayError::Checkpoint(format!("CoW check failed: {e}")))?
            }
        }
    }

    pub async fn restore(&self, target: &CheckpointTarget) -> Result<(), ReplayError> {
        match target {
            CheckpointTarget::GitRef(r) => {
                let store =
                    GitCheckpointStore::new(&self.project_root, self.config.max_untracked_mb);
                store.restore(r).await
            }
            CheckpointTarget::CowDir(dir) => {
                let store = CowCheckpointStore::new(&self.project_root, &self.data_dir);
                let dir = dir.clone();
                tokio::task::spawn_blocking(move || store.restore(&dir))
                    .await
                    .map_err(|e| ReplayError::Checkpoint(format!("CoW restore failed: {e}")))?
            }
        }
    }

    pub async fn list_stored(
        &self,
        session_filter: Option<&str>,
    ) -> Result<Vec<StoredCheckpointEntry>, ReplayError> {
        let mut all = Vec::new();
        if is_git_repo(&self.project_root).await.unwrap_or(false) {
            let store = GitCheckpointStore::new(&self.project_root, self.config.max_untracked_mb);
            if let Ok(mut git_entries) = store.list_refs(session_filter).await {
                all.append(&mut git_entries);
            }
        }
        let cow = CowCheckpointStore::new(&self.project_root, &self.data_dir);
        let filter_owned = session_filter.map(ToString::to_string);
        if let Ok(Ok(mut cow_entries)) =
            tokio::task::spawn_blocking(move || cow.list_entries(filter_owned.as_deref())).await
        {
            all.append(&mut cow_entries);
        }
        Ok(all)
    }

    pub async fn prune_older_than(&self, max_age: Duration) -> Result<PruneReport, ReplayError> {
        let mut report = PruneReport::default();
        if is_git_repo(&self.project_root).await.unwrap_or(false) {
            let store = GitCheckpointStore::new(&self.project_root, self.config.max_untracked_mb);
            report.removed_git_refs = store.prune_older_than(max_age).await.unwrap_or(0);
        }
        let cow = CowCheckpointStore::new(&self.project_root, &self.data_dir);
        report.removed_cow_dirs =
            tokio::task::spawn_blocking(move || cow.prune_older_than(max_age))
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or(0);
        Ok(report)
    }

    pub async fn prune_expired_default(&self) -> Result<PruneReport, ReplayError> {
        if self.config.ttl_days == 0 {
            return Ok(PruneReport::default());
        }
        let max_age = Duration::from_secs(u64::from(self.config.ttl_days) * 86_400);
        self.prune_older_than(max_age).await
    }
}

/// Bridges `CheckpointManager` into `capy_core::agent::TurnHooks::checkpoint_hook`.
pub struct AgentCheckpointHook {
    manager: CheckpointManager,
    warnings: Vec<String>,
}

impl AgentCheckpointHook {
    pub fn new(manager: CheckpointManager) -> Self {
        Self {
            manager,
            warnings: Vec::new(),
        }
    }

    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }
}

use std::sync::atomic::{AtomicU64, Ordering};

static STEP_LABEL_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_step_label(step: u32) -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = STEP_LABEL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{step}-{ms}-{seq}")
}

impl CheckpointHook for AgentCheckpointHook {
    fn before_mutating_tool<'a>(&'a mut self, session_id: &'a str) -> CheckpointFuture<'a> {
        Box::pin(async move {
            match self.manager.create_checkpoint(session_id, "0").await {
                Ok(CheckpointCreateOutcome::Created { target, .. }) => {
                    let (kind, git_ref, cow_path) = match target {
                        CheckpointTarget::GitRef(r) => (CheckpointKind::GitRef, Some(r), None),
                        CheckpointTarget::CowDir(p) => (CheckpointKind::Cow, None, Some(p)),
                    };
                    Some(SessionEvent::Checkpoint {
                        step: 0,
                        kind,
                        git_ref,
                        cow_path,
                        external_tools: Vec::new(),
                        ts: session::utc_now_rfc3339(),
                    })
                }
                Ok(CheckpointCreateOutcome::SkippedSizeCap {
                    untracked_bytes,
                    cap_bytes,
                }) => {
                    self.warnings.push(format!(
                        "skipped step 0 checkpoint: untracked files ({} MB) exceed cap ({} MB)",
                        untracked_bytes / (1024 * 1024),
                        cap_bytes / (1024 * 1024)
                    ));
                    // Record a Skipped step-0 marker so later turns cannot record post-mutation
                    // workspace state as the step-0 baseline.
                    Some(SessionEvent::Checkpoint {
                        step: 0,
                        kind: CheckpointKind::Skipped,
                        git_ref: None,
                        cow_path: None,
                        external_tools: Vec::new(),
                        ts: session::utc_now_rfc3339(),
                    })
                }
                Ok(CheckpointCreateOutcome::Disabled) => None,
                Err(err) => {
                    self.warnings
                        .push(format!("warning: step 0 checkpoint failed: {err}"));
                    Some(SessionEvent::Checkpoint {
                        step: 0,
                        kind: CheckpointKind::Skipped,
                        git_ref: None,
                        cow_path: None,
                        external_tools: Vec::new(),
                        ts: session::utc_now_rfc3339(),
                    })
                }
            }
        })
    }

    fn after_mutating_step<'a>(
        &'a mut self,
        session_id: &'a str,
        step: u32,
        external_tools: &'a [String],
    ) -> CheckpointFuture<'a> {
        Box::pin(async move {
            let label = unique_step_label(step);
            match self.manager.create_checkpoint(session_id, &label).await {
                Ok(CheckpointCreateOutcome::Created { target, .. }) => {
                    let (kind, git_ref, cow_path) = match target {
                        CheckpointTarget::GitRef(r) => (CheckpointKind::GitRef, Some(r), None),
                        CheckpointTarget::CowDir(p) => (CheckpointKind::Cow, None, Some(p)),
                    };
                    Some(SessionEvent::Checkpoint {
                        step,
                        kind,
                        git_ref,
                        cow_path,
                        external_tools: external_tools.to_vec(),
                        ts: session::utc_now_rfc3339(),
                    })
                }
                Ok(CheckpointCreateOutcome::SkippedSizeCap {
                    untracked_bytes,
                    cap_bytes,
                }) => {
                    self.warnings.push(format!(
                        "skipped step {step} checkpoint: untracked files ({} MB) exceed cap ({} MB)",
                        untracked_bytes / (1024 * 1024),
                        cap_bytes / (1024 * 1024)
                    ));
                    // Record a marker so `/undo` still detects the mutation and warns on external tools.
                    Some(SessionEvent::Checkpoint {
                        step,
                        kind: CheckpointKind::Skipped,
                        git_ref: None,
                        cow_path: None,
                        external_tools: external_tools.to_vec(),
                        ts: session::utc_now_rfc3339(),
                    })
                }
                Ok(CheckpointCreateOutcome::Disabled) => None,
                Err(err) => {
                    self.warnings
                        .push(format!("warning: step {step} checkpoint failed: {err}"));
                    Some(SessionEvent::Checkpoint {
                        step,
                        kind: CheckpointKind::Skipped,
                        git_ref: None,
                        cow_path: None,
                        external_tools: external_tools.to_vec(),
                        ts: session::utc_now_rfc3339(),
                    })
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command as StdCommand;

    fn init_git_repo(root: &Path) {
        let run = |args: &[&str]| {
            let out = StdCommand::new("git")
                .current_dir(root)
                .args(args)
                .env("GIT_AUTHOR_NAME", "tester")
                .env("GIT_AUTHOR_EMAIL", "tester@local")
                .env("GIT_COMMITTER_NAME", "tester")
                .env("GIT_COMMITTER_EMAIL", "tester@local")
                .output()
                .expect("git command");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        run(&["init", "-q"]);
        fs::write(root.join(".gitignore"), "target/\n").unwrap();
        fs::write(root.join("a.txt"), "initial\n").unwrap();
        run(&["add", "-A"]);
        run(&["commit", "-q", "-m", "init"]);
    }

    fn git_out(root: &Path, args: &[&str]) -> String {
        let out = StdCommand::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .expect("git command");
        assert!(out.status.success(), "git {:?} failed", args);
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    #[tokio::test]
    async fn git_checkpoints_leave_user_index_and_branches_untouched_and_restore_cleanly() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path();
        init_git_repo(repo);

        // Create staged change, unstaged change, untracked file, and ignored target/ artifact!
        fs::write(repo.join("staged.txt"), "staged v1\n").unwrap();
        git_out(repo, &["add", "staged.txt"]);
        fs::write(repo.join("a.txt"), "dirty pre-session\n").unwrap();
        fs::write(repo.join("untracked.txt"), "pre-session untracked\n").unwrap();
        fs::create_dir_all(repo.join("target")).unwrap();
        fs::write(repo.join("target/build.bin"), "keep ignored artifact").unwrap();

        let status_before = git_out(repo, &["status", "--porcelain=v1"]);
        let cached_before = git_out(repo, &["diff", "--cached"]);
        let branch_before = git_out(repo, &["branch", "--all"]);
        let stash_before = git_out(repo, &["stash", "list"]);

        let store = GitCheckpointStore::new(repo, 500);
        let cp0 = match store.create("sess-1", "0").await.unwrap() {
            CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            other => panic!("unexpected outcome: {other:?}"),
        };
        assert_eq!(cp0, "refs/capy/sess-1/0");

        // Git hygiene checks immediately after snapshot:
        assert_eq!(git_out(repo, &["status", "--porcelain=v1"]), status_before);
        assert_eq!(git_out(repo, &["diff", "--cached"]), cached_before);
        assert_eq!(git_out(repo, &["branch", "--all"]), branch_before);
        assert_eq!(git_out(repo, &["stash", "list"]), stash_before);
        assert!(store.working_tree_matches(&cp0).await.unwrap());

        // Simulate 2 mutating turns: edit a.txt and create new_by_agent.txt
        fs::write(repo.join("a.txt"), "edited by turn 1\n").unwrap();
        fs::write(repo.join("new_by_agent.txt"), "created in turn 1\n").unwrap();
        assert!(!store.working_tree_matches(&cp0).await.unwrap());

        // Restore back to step 0!
        store.restore(&cp0).await.unwrap();
        assert_eq!(
            fs::read_to_string(repo.join("a.txt")).unwrap(),
            "dirty pre-session\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("untracked.txt")).unwrap(),
            "pre-session untracked\n"
        );
        assert!(
            !repo.join("new_by_agent.txt").exists(),
            "files created after checkpoint must be deleted"
        );
        assert_eq!(
            fs::read_to_string(repo.join("target/build.bin")).unwrap(),
            "keep ignored artifact",
            "ignored build artifacts must be preserved"
        );
        // User's staged diff, branches, and stash must still be 100% untouched!
        assert_eq!(git_out(repo, &["diff", "--cached"]), cached_before);
        assert_eq!(git_out(repo, &["branch", "--all"]), branch_before);
        assert_eq!(git_out(repo, &["stash", "list"]), stash_before);
    }

    #[test]
    fn cow_checkpoint_creates_isolated_snapshot_and_restores_cleanly() {
        let dir = TempDir::new().unwrap();
        let project = dir.path().join("proj");
        let data = dir.path().join("data");
        fs::create_dir_all(project.join("src")).unwrap();
        fs::create_dir_all(project.join("target")).unwrap();
        fs::write(project.join("src/main.rs"), "fn main() {}\n").unwrap();
        fs::write(project.join("target/cache.o"), "keep me").unwrap();

        let store = CowCheckpointStore::new(&project, &data);
        let (snap_dir, _used_cow) = match store.create("sess-cow", "0").unwrap() {
            CheckpointCreateOutcome::Created {
                target: CheckpointTarget::CowDir(p),
                used_cow_clone,
            } => (p, used_cow_clone),
            other => panic!("unexpected outcome: {other:?}"),
        };

        assert!(snap_dir.join("src/main.rs").exists());
        assert!(!snap_dir.join("target").exists(), "target must be skipped");
        assert!(store.working_tree_matches(&snap_dir).unwrap());

        // Mutate workspace and add a new file.
        fs::write(project.join("src/main.rs"), "fn main() { panic!(); }\n").unwrap();
        fs::write(project.join("src/extra.rs"), "pub fn x() {}\n").unwrap();
        assert!(!store.working_tree_matches(&snap_dir).unwrap());
        // Modifying original must NOT affect snapshot!
        assert_eq!(
            fs::read_to_string(snap_dir.join("src/main.rs")).unwrap(),
            "fn main() {}\n"
        );

        // Restore must revert src/main.rs, delete src/extra.rs, and keep target/cache.o!
        store.restore(&snap_dir).unwrap();
        assert_eq!(
            fs::read_to_string(project.join("src/main.rs")).unwrap(),
            "fn main() {}\n"
        );
        assert!(!project.join("src/extra.rs").exists());
        assert_eq!(
            fs::read_to_string(project.join("target/cache.o")).unwrap(),
            "keep me"
        );
    }

    #[tokio::test]
    async fn git_checkpoint_preserves_ignored_files_after_gitignore_edit_and_handles_file_dir_swap()
    {
        let dir = TempDir::new().unwrap();
        let repo = dir.path();
        init_git_repo(repo);

        fs::write(repo.join(".gitignore"), ".env\nsecrets/\nignored.track\n").unwrap();
        fs::write(repo.join(".env"), "API_KEY=keep-me\n").unwrap();
        fs::create_dir_all(repo.join("secrets")).unwrap();
        fs::write(repo.join("secrets/key.txt"), "top-secret\n").unwrap();
        fs::write(repo.join("ignored.track"), "force-tracked\n").unwrap();
        fs::write(repo.join("swap"), "i am a file\n").unwrap();

        // Force-add a tracked-but-ignored file.
        assert!(
            StdCommand::new("git")
                .current_dir(repo)
                .args(["add", "-f", ".gitignore", "ignored.track", "swap"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            StdCommand::new("git")
                .current_dir(repo)
                .args(["commit", "-q", "-m", "init"])
                .env("GIT_AUTHOR_NAME", "tester")
                .env("GIT_AUTHOR_EMAIL", "tester@local")
                .env("GIT_COMMITTER_NAME", "tester")
                .env("GIT_COMMITTER_EMAIL", "tester@local")
                .status()
                .unwrap()
                .success()
        );

        let store = GitCheckpointStore::new(repo, 500);
        let cp0 = match store.create("sess-gi", "0").await.unwrap() {
            CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            other => panic!("unexpected: {other:?}"),
        };

        // Step 1: delete `.gitignore`, mutate tracked-but-ignored file, and replace file `swap` with a directory.
        fs::remove_file(repo.join(".gitignore")).unwrap();
        fs::write(repo.join("ignored.track"), "mutated\n").unwrap();
        fs::remove_file(repo.join("swap")).unwrap();
        fs::create_dir_all(repo.join("swap/nested")).unwrap();
        fs::write(repo.join("swap/nested/a.txt"), "dir content").unwrap();

        store.restore(&cp0).await.unwrap();

        // Ignored files must survive untouched, tracked-but-ignored restored, and file<->dir swap resolved!
        assert_eq!(
            fs::read_to_string(repo.join(".env")).unwrap(),
            "API_KEY=keep-me\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("secrets/key.txt")).unwrap(),
            "top-secret\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("ignored.track")).unwrap(),
            "force-tracked\n"
        );
        assert!(repo.join("swap").is_file());
        assert_eq!(
            fs::read_to_string(repo.join("swap")).unwrap(),
            "i am a file\n"
        );

        // Untrusted git refs and flag injection must be rejected.
        assert!(store.restore("--output=/tmp/pwn").await.is_err());
        assert!(store.restore("HEAD").await.is_err());
        assert!(
            store
                .working_tree_matches("refs/capy/../HEAD")
                .await
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn cow_checkpoint_blocks_symlink_traversal_dangling_symlinks_nested_skipped_and_outside_paths()
    {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().unwrap();
        let project = dir.path().join("proj");
        let outside = dir.path().join("outside");
        let data = dir.path().join("data");
        fs::create_dir_all(project.join("sub")).unwrap();
        fs::create_dir_all(project.join("packages/web/node_modules/pkg")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(project.join("sub/config.txt"), "safe\n").unwrap();
        fs::write(
            project.join("packages/web/node_modules/pkg/index.js"),
            "big",
        )
        .unwrap();
        fs::write(outside.join("config.txt"), "DO_NOT_TOUCH\n").unwrap();
        // Dangling symlink at root must NOT abort snapshot creation!
        symlink("/nonexistent/dangling-target", project.join("broken_link")).unwrap();

        let store = CowCheckpointStore::with_size_cap(&project, &data, 500);
        let snap_dir = match store.create("sess-sec", "0").unwrap() {
            CheckpointCreateOutcome::Created {
                target: CheckpointTarget::CowDir(p),
                ..
            } => p,
            other => panic!("unexpected: {other:?}"),
        };

        // Nested node_modules must NOT be cloned into snapshot.
        assert!(!snap_dir.join("packages/web/node_modules").exists());
        assert!(
            fs::symlink_metadata(snap_dir.join("broken_link"))
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // Attack: replace `sub/` directory with symlink pointing outside project_root!
        fs::remove_dir_all(project.join("sub")).unwrap();
        symlink(&outside, project.join("sub")).unwrap();

        // Restore must remove the symlink and restore `sub/config.txt` inside project_root
        // WITHOUT touching `outside/config.txt`!
        store.restore(&snap_dir).unwrap();
        assert!(
            !fs::symlink_metadata(project.join("sub"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            fs::read_to_string(project.join("sub/config.txt")).unwrap(),
            "safe\n"
        );
        assert_eq!(
            fs::read_to_string(outside.join("config.txt")).unwrap(),
            "DO_NOT_TOUCH\n"
        );

        // Untrusted snapshot paths outside checkpoint store and bad session IDs must be rejected.
        assert!(store.restore(&outside).is_err());
        assert!(store.working_tree_matches(&outside).is_err());
        assert!(store.create("../evil", "0").is_err());
        assert!(store.create("ok", "-bad").is_err());
    }

    #[tokio::test]
    async fn git_checkpoint_excludes_ephemeral_capy_staged_mid_session() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path();
        init_git_repo(repo);

        let store = GitCheckpointStore::new(repo, 500);

        // Step 0: `.capy/run.json` does not exist yet and is not tracked.
        let _cp0 = match store.create("sess-eph", "0").await.unwrap() {
            CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            other => panic!("unexpected: {other:?}"),
        };

        // Mid-session: a tool/user stages `.capy/run.json` into the real git index.
        fs::create_dir_all(repo.join(".capy")).unwrap();
        fs::write(repo.join(".capy/run.json"), "{\"state\":\"v1\"}\n").unwrap();
        assert!(
            StdCommand::new("git")
                .current_dir(repo)
                .args(["add", "-f", ".capy/run.json"])
                .status()
                .unwrap()
                .success()
        );

        // Step 1 on the SAME store instance must still exclude `.capy/run.json` from the tree.
        let cp1 = match store.create("sess-eph", "1").await.unwrap() {
            CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            other => panic!("unexpected: {other:?}"),
        };

        let listed = git_out(repo, &["ls-tree", "-r", "--name-only", &cp1]);
        assert!(
            !listed.lines().any(|line| line == ".capy/run.json"),
            "ephemeral .capy/run.json leaked into checkpoint tree: {listed}"
        );

        // Updating `.capy/run.json` must not break `working_tree_matches` or get overwritten on restore.
        fs::write(repo.join(".capy/run.json"), "{\"state\":\"v2\"}\n").unwrap();
        assert!(store.working_tree_matches(&cp1).await.unwrap());
        store.restore(&cp1).await.unwrap();
        assert_eq!(
            fs::read_to_string(repo.join(".capy/run.json")).unwrap(),
            "{\"state\":\"v2\"}\n"
        );
    }
}
