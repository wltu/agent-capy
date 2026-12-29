//! Crash-safe `git worktree` pool for isolated parallel attempts.
//!
//! Each attempt gets its own detached worktree rooted under `$TMPDIR/capy-worktrees/run-<pid>-<id>/attempt-<n>`.
//! Dirty working trees are materialized into a temporary detached commit via a private
//! `GIT_INDEX_FILE` so the user's real `.git/index`, `HEAD`, branches, and `git stash`
//! are never touched.
//!
//! Cleanup is guaranteed across normal completion, async cancellation, panics, and
//! `SIGINT`/`SIGTERM` via three layers:
//! 1. Explicit async `WorktreeGuard::cleanup()`
//! 2. Synchronous `Drop` guard (`git worktree remove --force` + `fs::remove_dir_all` + `git worktree prune`)
//! 3. Process-wide active worktree registry (`cleanup_all_registered_worktrees()`) +
//!    startup pruning of orphaned dead-PID directories.

use crate::HarnessError;
use crate::guard::RUN_STATE_REL_PATH;
use crate::handoff::HANDOFF_REL_PATH;
use capy_tools::git::{
    GitOutput, run_git_with_env as tools_run_git_env, run_git_with_env_os as tools_run_git_env_os,
    run_git_with_stdin as tools_run_git_stdin,
};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as SyncCommand, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use uuid::Uuid;

const WORKTREE_GIT_TIMEOUT: Duration = Duration::from_secs(30);
const WORKTREE_ROOT_DIR_NAME: &str = "capy-worktrees";

/// Ephemeral `.capy/` runtime paths excluded from base snapshots and diffs.
const EPHEMERAL_CAPY_PATHS: &[&str] = &[
    HANDOFF_REL_PATH,
    RUN_STATE_REL_PATH,
    ".capy/sprints",
    ".capy/reports",
    ".capy/checkpoints",
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct RegisteredWorktree {
    repo_root: PathBuf,
    path: PathBuf,
}

static ACTIVE_WORKTREES: OnceLock<Mutex<Vec<RegisteredWorktree>>> = OnceLock::new();
static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

fn registry() -> &'static Mutex<Vec<RegisteredWorktree>> {
    ACTIVE_WORKTREES.get_or_init(|| Mutex::new(Vec::new()))
}

fn register_worktree(repo_root: &Path, path: &Path) {
    let mut guard = registry().lock().unwrap_or_else(|e| e.into_inner());
    guard.push(RegisteredWorktree {
        repo_root: repo_root.to_path_buf(),
        path: path.to_path_buf(),
    });
}

fn unregister_worktree(path: &Path) {
    let mut guard = registry().lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|entry| entry.path != path);
}

/// Synchronously cleans up every currently registered active worktree in this process.
/// Intended to be invoked on `SIGINT`/`SIGTERM` before exiting.
pub fn cleanup_all_registered_worktrees() {
    let entries: Vec<RegisteredWorktree> = {
        let mut guard = registry().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    let mut pruned_repos = Vec::new();
    for entry in entries {
        remove_worktree_sync(&entry.repo_root, &entry.path, false);
        if !pruned_repos.contains(&entry.repo_root) {
            pruned_repos.push(entry.repo_root);
        }
    }
    for repo in pruned_repos {
        let _ = SyncCommand::new("git")
            .current_dir(&repo)
            .args(["worktree", "prune"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Summary of the base snapshot from which all attempts in a parallel run start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseSnapshot {
    /// Canonical repository top-level directory.
    pub repo_root: PathBuf,
    /// Detached commit SHA checked out into every attempt worktree.
    pub commit_sha: String,
    /// True when uncommitted tracked/untracked changes were materialized into a temp commit.
    pub materialized_dirty: bool,
}

/// Diff extracted from an attempt worktree relative to its `base_commit`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorktreeDiff {
    /// Binary-safe unified diff (`git diff --binary`) suitable for `git apply --3way`.
    pub patch: Vec<u8>,
    /// Human-readable text diff (`git diff --no-color`, UTF-8 lossy) for display/judging.
    pub display_diff: String,
    /// Total added lines across changed text files.
    pub added_lines: usize,
    /// Total removed lines across changed text files.
    pub removed_lines: usize,
    /// Relative paths of modified/added/deleted files.
    pub changed_files: Vec<String>,
}

impl WorktreeDiff {
    pub fn is_empty(&self) -> bool {
        self.patch.is_empty() && self.changed_files.is_empty()
    }
}

/// Build-cache environment overrides for attempt tools & check commands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BuildEnvOverrides {
    /// Optional `RUSTC_WRAPPER` pointing to `sccache` when auto-detected.
    pub rustc_wrapper: Option<PathBuf>,
    /// Optional `CARGO_TARGET_DIR` when `--shared-target` is enabled.
    pub cargo_target_dir: Option<PathBuf>,
}

impl BuildEnvOverrides {
    /// Detects default build environment overrides:
    /// - Auto-detects `sccache` on `PATH` unless `RUSTC_WRAPPER` is already set.
    /// - Sets `CARGO_TARGET_DIR` to `<repo_root>/target` only when `shared_target` is true.
    pub fn resolve(repo_root: &Path, shared_target: bool) -> Self {
        let rustc_wrapper = if std::env::var_os("RUSTC_WRAPPER").is_none() {
            detect_sccache()
        } else {
            None
        };
        let cargo_target_dir = if shared_target {
            Some(repo_root.join("target"))
        } else {
            None
        };
        Self {
            rustc_wrapper,
            cargo_target_dir,
        }
    }

    /// Returns `(KEY, VALUE)` environment pairs to apply to child commands.
    /// When `sandbox_enforcing` is true, skips auto-detected `sccache` because
    /// network-off OS sandboxes block `sccache`'s localhost server (`127.0.0.1:4226`)
    /// and cache directory writes.
    pub fn env_pairs_for(&self, sandbox_enforcing: bool) -> Vec<(String, String)> {
        let mut pairs = Vec::new();
        if !sandbox_enforcing && let Some(ref wrapper) = self.rustc_wrapper {
            pairs.push(("RUSTC_WRAPPER".to_string(), wrapper.display().to_string()));
        }
        if let Some(ref target) = self.cargo_target_dir {
            pairs.push(("CARGO_TARGET_DIR".to_string(), target.display().to_string()));
        }
        pairs
    }
}

/// Locates `sccache` on `PATH`, if installed and executable.
pub fn detect_sccache() -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let bin_name = if cfg!(windows) {
        "sccache.exe"
    } else {
        "sccache"
    };
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = fs::metadata(&candidate)
                    && meta.permissions().mode() & 0o111 != 0
                {
                    return Some(candidate);
                }
            }
            #[cfg(not(unix))]
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// Manages a run's temporary worktrees rooted under `$TMPDIR/capy-worktrees/run-<pid>-<uuid>`.
#[derive(Debug, Clone)]
pub struct WorktreePool {
    base: BaseSnapshot,
    run_dir: PathBuf,
}

impl WorktreePool {
    /// Initializes a worktree pool for `project_dir`:
    /// - Verifies `project_dir` is inside a git repository
    /// - Prunes stale/orphaned `capy-worktrees` entries from dead PIDs
    /// - Materializes any dirty working-tree changes into a temporary detached commit
    pub async fn prepare(project_dir: &Path) -> Result<Self, HarnessError> {
        let repo_root = resolve_repo_root(project_dir).await?;
        let _ = prune_stale_worktrees(&repo_root).await;
        let base = materialize_base_snapshot(&repo_root).await?;

        let base_dir = base_worktrees_dir();
        fs::create_dir_all(&base_dir)
            .map_err(|e| HarnessError::io(format!("failed to create {}", base_dir.display()), e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&base_dir, fs::Permissions::from_mode(0o700));
        }

        let run_id = Uuid::now_v7().simple().to_string();
        let seq = RUN_SEQ.fetch_add(1, Ordering::Relaxed);
        let run_dir = base_dir.join(format!("run-{}-{seq}-{run_id}", std::process::id()));
        fs::create_dir_all(&run_dir)
            .map_err(|e| HarnessError::io(format!("failed to create {}", run_dir.display()), e))?;

        Ok(Self { base, run_dir })
    }

    pub fn base(&self) -> &BaseSnapshot {
        &self.base
    }

    pub fn repo_root(&self) -> &Path {
        &self.base.repo_root
    }

    /// Creates a new detached `git worktree` for `attempt_id` checked out at `base.commit_sha`.
    pub async fn create_attempt(&self, attempt_id: usize) -> Result<WorktreeGuard, HarnessError> {
        let path = self.run_dir.join(format!("attempt-{attempt_id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        // Register cleanup guard *before* spawning `git worktree add` so cancellation,
        // timeout, or partial checkout failures never leak an orphaned worktree.
        register_worktree(&self.base.repo_root, &path);
        let mut guard = WorktreeGuard {
            repo_root: self.base.repo_root.clone(),
            path: path.clone(),
            base_commit: self.base.commit_sha.clone(),
            run_dir: self.run_dir.clone(),
            cleaned: AtomicBool::new(false),
        };

        let args: [&OsStr; 5] = [
            OsStr::new("worktree"),
            OsStr::new("add"),
            OsStr::new("--detach"),
            path.as_os_str(),
            OsStr::new(&self.base.commit_sha),
        ];
        // Concurrent `git worktree add` calls on a fresh repo can transiently race when
        // creating `.git/worktrees/` or taking git metadata locks; retry briefly on failure.
        let mut last_stderr = String::new();
        let mut added = false;
        for retry in 0..3u64 {
            if retry > 0 {
                if path.exists() {
                    let _ = fs::remove_dir_all(&path);
                }
                tokio::time::sleep(Duration::from_millis(25 * retry)).await;
            }
            let out = run_git_env_os(&self.base.repo_root, &args, &[]).await?;
            if out.status.success() {
                added = true;
                break;
            }
            last_stderr = out.stderr;
        }
        if !added {
            return Err(HarnessError::Git(format!(
                "git worktree add failed for attempt {attempt_id}: {last_stderr}"
            )));
        }

        let canonical_path = fs::canonicalize(&path).unwrap_or(path);
        if canonical_path != guard.path {
            unregister_worktree(&guard.path);
            register_worktree(&self.base.repo_root, &canonical_path);
            guard.path = canonical_path;
        }

        Ok(guard)
    }

    /// Removes the empty run directory after all guards have been cleaned up.
    pub fn cleanup_run_dir(&self) {
        let _ = fs::remove_dir(&self.run_dir);
    }
}

/// RAII guard for a single detached `git worktree`.
///
/// Always cleans up the worktree directory and git worktree metadata on `cleanup().await`
/// or synchronously in `Drop` (including panics and cancelled futures).
#[derive(Debug)]
pub struct WorktreeGuard {
    repo_root: PathBuf,
    path: PathBuf,
    base_commit: String,
    run_dir: PathBuf,
    cleaned: AtomicBool,
}

impl WorktreeGuard {
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Extracts a binary-safe unified diff and line stats of all changes inside this
    /// worktree relative to `base_commit` (including newly created untracked files,
    /// excluding ephemeral `.capy/` runtime files) without touching the worktree's index.
    pub async fn collect_diff(&self) -> Result<WorktreeDiff, HarnessError> {
        collect_worktree_diff(&self.path, &self.base_commit).await
    }

    /// Explicitly cleans up the worktree asynchronously.
    pub async fn cleanup(self) -> Result<(), HarnessError> {
        if self.cleaned.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        unregister_worktree(&self.path);

        let args: [&OsStr; 4] = [
            OsStr::new("worktree"),
            OsStr::new("remove"),
            OsStr::new("--force"),
            self.path.as_os_str(),
        ];
        let remove = run_git_env_os(&self.repo_root, &args, &[]).await;
        let remove_failed = match &remove {
            Ok(out) => !out.status.success(),
            Err(_) => true,
        };
        // Avoid running `git worktree prune` when `worktree remove` succeeded: a concurrent
        // `git worktree prune` can race with a sibling attempt's in-flight `git worktree add`.
        if remove_failed {
            if self.path.exists() {
                let _ = fs::remove_dir_all(&self.path);
            }
            let _ = run_git_env(&self.repo_root, &["worktree", "prune"], &[]).await;
        }
        let _ = fs::remove_dir(&self.run_dir);
        Ok(())
    }
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        if self.cleaned.swap(true, Ordering::AcqRel) {
            return;
        }
        unregister_worktree(&self.path);
        remove_worktree_sync(&self.repo_root, &self.path, true);
        let _ = fs::remove_dir(&self.run_dir);
    }
}

fn remove_worktree_sync(repo_root: &Path, path: &Path, prune: bool) {
    let status = SyncCommand::new("git")
        .current_dir(repo_root)
        .args(["worktree", "remove", "--force"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    let remove_succeeded = matches!(status, Ok(s) if s.success());
    if !remove_succeeded && path.exists() {
        let _ = fs::remove_dir_all(path);
    }

    // Only run `git worktree prune` when `worktree remove` failed, matching `cleanup()`,
    // so concurrent sibling `git worktree add` calls are never pruned mid-creation.
    if prune && !remove_succeeded {
        let _ = SyncCommand::new("git")
            .current_dir(repo_root)
            .args(["worktree", "prune"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn base_worktrees_dir() -> PathBuf {
    #[cfg(unix)]
    {
        // Scope per-UID on shared `/tmp` systems to prevent cross-user symlink/collision issues.
        // SAFETY: `geteuid()` is always safe to call and has no preconditions.
        let uid = unsafe { libc::geteuid() };
        std::env::temp_dir().join(format!("{WORKTREE_ROOT_DIR_NAME}-{uid}"))
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir().join(WORKTREE_ROOT_DIR_NAME)
    }
}

/// Prunes stale git worktree metadata and removes orphaned `capy-worktrees/run-<pid>-*`
/// directories whose owning process is no longer alive.
pub async fn prune_stale_worktrees(repo_root: &Path) -> Result<usize, HarnessError> {
    let mut removed_dirs = 0usize;
    let root = base_worktrees_dir();
    if let Ok(entries) = fs::read_dir(&root) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if let Some(pid) = parse_run_dir_pid(name_str)
                && pid != std::process::id()
                && !is_pid_alive(pid)
                && fs::remove_dir_all(entry.path()).is_ok()
            {
                removed_dirs += 1;
            }
        }
    }
    let _ = run_git_env(repo_root, &["worktree", "prune"], &[]).await;
    Ok(removed_dirs)
}

fn parse_run_dir_pid(dir_name: &str) -> Option<u32> {
    let rest = dir_name.strip_prefix("run-")?;
    let (pid_str, _) = rest.split_once('-')?;
    pid_str.parse::<u32>().ok()
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    let Ok(pid_i32) = i32::try_from(pid) else {
        return false;
    };
    if pid_i32 <= 0 {
        return false;
    }
    // SAFETY: `kill(pid, 0)` does not send a signal; it only checks process existence.
    let rc = unsafe { libc::kill(pid_i32, 0) };
    if rc == 0 {
        return true;
    }
    let err = std::io::Error::last_os_error();
    // EPERM means the process exists but is owned by another user.
    err.raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
fn is_pid_alive(_pid: u32) -> bool {
    true
}

async fn resolve_repo_root(project_dir: &Path) -> Result<PathBuf, HarnessError> {
    let check = run_git_env(project_dir, &["rev-parse", "--is-inside-work-tree"], &[]).await?;
    if !check.status.success() || check.stdout_lossy().trim() != "true" {
        return Err(HarnessError::Git(format!(
            "parallel attempts require a git repository (`{}` is not inside a git work tree)",
            project_dir.display()
        )));
    }
    let top = run_git_env(project_dir, &["rev-parse", "--show-toplevel"], &[]).await?;
    if !top.status.success() {
        return Err(HarnessError::Git(format!(
            "failed to locate git repository root for `{}`: {}",
            project_dir.display(),
            top.stderr
        )));
    }
    let raw = PathBuf::from(top.stdout_lossy().trim());
    Ok(fs::canonicalize(&raw).unwrap_or(raw))
}

async fn materialize_base_snapshot(repo_root: &Path) -> Result<BaseSnapshot, HarnessError> {
    let head = run_git_env(repo_root, &["rev-parse", "--verify", "HEAD"], &[]).await?;
    let head_sha = if head.status.success() {
        let s = head.stdout_lossy().trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    } else {
        None
    };

    let dirty = has_non_ephemeral_changes(repo_root).await?;
    if !dirty && let Some(ref sha) = head_sha {
        return Ok(BaseSnapshot {
            repo_root: repo_root.to_path_buf(),
            commit_sha: sha.clone(),
            materialized_dirty: false,
        });
    }

    // Create a temporary detached commit using a private GIT_INDEX_FILE so the
    // user's real `.git/index`, HEAD, branches, and stash are completely untouched.
    let tmp_dir = tempfile::Builder::new()
        .prefix("capy-base-index-")
        .tempdir()
        .map_err(|e| HarnessError::io("failed to create temp index dir", e))?;
    // Important: the path must NOT exist yet before git initializes it.
    let index_path = tmp_dir.path().join("index");
    let envs = [("GIT_INDEX_FILE", index_path.as_os_str())];

    if let Some(ref sha) = head_sha {
        let rt = run_git_env(repo_root, &["read-tree", sha], &envs).await?;
        if !rt.status.success() {
            return Err(HarnessError::Git(format!(
                "git read-tree failed while snapshotting dirty tree: {}",
                rt.stderr
            )));
        }
    }

    let add = run_git_env(repo_root, &["add", "-A"], &envs).await?;
    if !add.status.success() {
        return Err(HarnessError::Git(format!(
            "git add -A failed while snapshotting dirty tree: {}",
            add.stderr
        )));
    }

    // Remove ephemeral `.capy/` runtime files from the temp index if staged.
    let mut rm_args = vec!["rm", "--cached", "-q", "-r", "--ignore-unmatch", "--"];
    rm_args.extend_from_slice(EPHEMERAL_CAPY_PATHS);
    let _ = run_git_env(repo_root, &rm_args, &envs).await?;

    let wt = run_git_env(repo_root, &["write-tree"], &envs).await?;
    if !wt.status.success() {
        return Err(HarnessError::Git(format!(
            "git write-tree failed while snapshotting dirty tree: {}",
            wt.stderr
        )));
    }
    let tree_sha = wt.stdout_lossy().trim().to_string();

    let mut commit_args = vec!["commit-tree", "--no-gpg-sign", &tree_sha];
    if let Some(ref sha) = head_sha {
        commit_args.push("-p");
        commit_args.push(sha.as_str());
    }
    commit_args.push("-m");
    commit_args.push("capy parallel base snapshot");

    let commit_envs = [
        ("GIT_AUTHOR_NAME", OsStr::new("capy")),
        ("GIT_AUTHOR_EMAIL", OsStr::new("capy@local")),
        ("GIT_COMMITTER_NAME", OsStr::new("capy")),
        ("GIT_COMMITTER_EMAIL", OsStr::new("capy@local")),
    ];
    let ct = run_git_env(repo_root, &commit_args, &commit_envs).await?;
    if !ct.status.success() {
        return Err(HarnessError::Git(format!(
            "git commit-tree failed while snapshotting dirty tree: {}",
            ct.stderr
        )));
    }
    let commit_sha = ct.stdout_lossy().trim().to_string();

    Ok(BaseSnapshot {
        repo_root: repo_root.to_path_buf(),
        commit_sha,
        materialized_dirty: true,
    })
}

async fn has_non_ephemeral_changes(repo_root: &Path) -> Result<bool, HarnessError> {
    let mut args = vec!["status", "--porcelain=v1", "-uall", "--", "."];
    let excludes: Vec<String> = EPHEMERAL_CAPY_PATHS
        .iter()
        .map(|p| format!(":(exclude){p}"))
        .collect();
    for ex in &excludes {
        args.push(ex.as_str());
    }
    let out = run_git_env(repo_root, &args, &[]).await?;
    if !out.status.success() {
        return Err(HarnessError::Git(format!(
            "git status failed: {}",
            out.stderr
        )));
    }
    Ok(!out.stdout_lossy().trim().is_empty())
}

async fn collect_worktree_diff(
    worktree_root: &Path,
    base_commit: &str,
) -> Result<WorktreeDiff, HarnessError> {
    let tmp_dir = tempfile::Builder::new()
        .prefix("capy-diff-index-")
        .tempdir()
        .map_err(|e| HarnessError::io("failed to create temp diff index dir", e))?;
    let index_path = tmp_dir.path().join("index");
    let envs = [("GIT_INDEX_FILE", index_path.as_os_str())];

    let rt = run_git_env(worktree_root, &["read-tree", base_commit], &envs).await?;
    if !rt.status.success() {
        return Err(HarnessError::Git(format!(
            "git read-tree failed while collecting diff: {}",
            rt.stderr
        )));
    }

    let add = run_git_env(worktree_root, &["add", "-A"], &envs).await?;
    if !add.status.success() {
        return Err(HarnessError::Git(format!(
            "git add -A failed while collecting diff: {}",
            add.stderr
        )));
    }

    // Exclude ephemeral `.capy/` paths via diff pathspecs rather than `git rm --cached`
    // so repos that legitimately track any of those paths never emit spurious deletions.
    let excludes: Vec<String> = EPHEMERAL_CAPY_PATHS
        .iter()
        .map(|p| format!(":(exclude){p}"))
        .collect();

    let mut diff_bin_args = vec![
        "diff",
        "--cached",
        "--binary",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        base_commit,
        "--",
        ".",
    ];
    for ex in &excludes {
        diff_bin_args.push(ex.as_str());
    }
    let diff_bin = run_git_env(worktree_root, &diff_bin_args, &envs).await?;
    if !diff_bin.status.success() {
        return Err(HarnessError::Git(format!(
            "git diff --binary failed: {}",
            diff_bin.stderr
        )));
    }

    let mut diff_text_args = vec![
        "diff",
        "--cached",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        base_commit,
        "--",
        ".",
    ];
    for ex in &excludes {
        diff_text_args.push(ex.as_str());
    }
    let diff_text = run_git_env(worktree_root, &diff_text_args, &envs).await?;
    if !diff_text.status.success() {
        return Err(HarnessError::Git(format!(
            "git diff failed: {}",
            diff_text.stderr
        )));
    }

    let mut numstat_args = vec![
        "-c",
        "core.quotePath=false",
        "diff",
        "--cached",
        "--numstat",
        "-z",
        base_commit,
        "--",
        ".",
    ];
    for ex in &excludes {
        numstat_args.push(ex.as_str());
    }
    let numstat = run_git_env(worktree_root, &numstat_args, &envs).await?;
    if !numstat.status.success() {
        return Err(HarnessError::Git(format!(
            "git diff --numstat failed: {}",
            numstat.stderr
        )));
    }

    let (added_lines, removed_lines, changed_files) = parse_numstat_z(&numstat.stdout);

    Ok(WorktreeDiff {
        patch: diff_bin.stdout,
        display_diff: diff_text.stdout_lossy(),
        added_lines,
        removed_lines,
        changed_files,
    })
}

/// Parses `git diff --numstat -z` output, handling non-ASCII filenames, spaces, and renames
/// (`<add>\t<del>\t\0<old>\0<new>\0`) without octal C-quoting.
fn parse_numstat_z(raw: &[u8]) -> (usize, usize, Vec<String>) {
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut files = Vec::new();
    let mut parts = raw.split(|&b| b == 0);
    while let Some(rec) = parts.next() {
        if rec.is_empty() {
            continue;
        }
        let s = String::from_utf8_lossy(rec);
        let mut fields = s.splitn(3, '\t');
        let Some(a) = fields.next() else { continue };
        let Some(r) = fields.next() else { continue };
        let Some(path) = fields.next() else { continue };
        if let Ok(n) = a.parse::<usize>() {
            added = added.saturating_add(n);
        }
        if let Ok(n) = r.parse::<usize>() {
            removed = removed.saturating_add(n);
        }
        if path.is_empty() {
            // Rename/copy entry: followed by `<old>\0<new>\0`.
            let _old = parts.next();
            if let Some(new_bytes) = parts.next()
                && !new_bytes.is_empty()
            {
                files.push(String::from_utf8_lossy(new_bytes).into_owned());
            }
        } else {
            files.push(path.to_string());
        }
    }
    (added, removed, files)
}

/// Checks whether `patch` can be applied cleanly to `repo_root` without mutating files.
/// Resolves `repo_root` to the git top-level root so subdirectory callers never skip paths.
pub async fn check_patch_applies(repo_root: &Path, patch: &[u8]) -> Result<(), HarnessError> {
    if patch.is_empty() {
        return Ok(());
    }
    let root = resolve_repo_root(repo_root).await?;
    let out = run_git_stdin(&root, &["apply", "--check", "--3way"], patch).await?;
    if !out.status.success() {
        // Fallback check without --3way (e.g. when applying onto a dirty repo where base blobs
        // aren't in the index).
        let plain = run_git_stdin(&root, &["apply", "--check"], patch).await?;
        if !plain.status.success() {
            return Err(HarnessError::Git(format!(
                "patch does not apply cleanly to {}: {}",
                root.display(),
                plain.stderr
            )));
        }
    }
    Ok(())
}

/// Applies `patch` to `repo_root` atomically after dry-run checking (`--check` / `--check --3way`),
/// so merge conflicts never write conflict markers or mutate `.git/index`.
pub async fn apply_patch(repo_root: &Path, patch: &[u8]) -> Result<(), HarnessError> {
    if patch.is_empty() {
        return Ok(());
    }
    let root = resolve_repo_root(repo_root).await?;
    // 1. Prefer plain `git apply` when clean so `.git/index` is never touched.
    let check_plain = run_git_stdin(&root, &["apply", "--check"], patch).await?;
    if check_plain.status.success() {
        let applied = run_git_stdin(&root, &["apply"], patch).await?;
        if !applied.status.success() {
            return Err(HarnessError::Git(format!(
                "git apply failed: {}",
                applied.stderr
            )));
        }
        return Ok(());
    }

    // 2. Dry-run `--3way` first so conflicts NEVER write `<<<<<<<` markers or unmerged index entries.
    let check_three_way = run_git_stdin(&root, &["apply", "--check", "--3way"], patch).await?;
    if !check_three_way.status.success() {
        return Err(HarnessError::Git(format!(
            "merge conflict applying winning patch to {}:\n{}",
            root.display(),
            check_three_way.stderr
        )));
    }

    let three_way = run_git_stdin(&root, &["apply", "--3way"], patch).await?;
    if !three_way.status.success() {
        return Err(HarnessError::Git(format!(
            "merge conflict applying winning patch to {}:\n{}",
            root.display(),
            three_way.stderr
        )));
    }
    Ok(())
}

async fn run_git_env(
    root: &Path,
    args: &[&str],
    envs: &[(&str, &OsStr)],
) -> Result<GitOutput, HarnessError> {
    tools_run_git_env(root, args, envs, WORKTREE_GIT_TIMEOUT)
        .await
        .map_err(HarnessError::from)
}

async fn run_git_env_os<S: AsRef<OsStr>>(
    root: &Path,
    args: &[S],
    envs: &[(&str, &OsStr)],
) -> Result<GitOutput, HarnessError> {
    tools_run_git_env_os(root, args, envs, WORKTREE_GIT_TIMEOUT)
        .await
        .map_err(HarnessError::from)
}

async fn run_git_stdin(
    root: &Path,
    args: &[&str],
    stdin_bytes: &[u8],
) -> Result<GitOutput, HarnessError> {
    tools_run_git_stdin(root, args, stdin_bytes, WORKTREE_GIT_TIMEOUT)
        .await
        .map_err(HarnessError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use tempfile::TempDir;

    fn git_sync(root: &Path, args: &[&str]) -> String {
        let out = SyncCommand::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .expect("git should run");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn init_repo() -> TempDir {
        let dir = TempDir::new().unwrap();
        git_sync(dir.path(), &["init"]);
        git_sync(dir.path(), &["config", "user.name", "Test"]);
        git_sync(dir.path(), &["config", "user.email", "test@example.com"]);
        fs::write(dir.path().join("hello.txt"), "v1\n").unwrap();
        git_sync(dir.path(), &["add", "."]);
        git_sync(dir.path(), &["commit", "-m", "initial"]);
        dir
    }

    #[tokio::test]
    async fn non_git_dir_errors_clearly() {
        let dir = TempDir::new().unwrap();
        let err = WorktreePool::prepare(dir.path()).await.unwrap_err();
        assert!(
            err.to_string().contains("require a git repository"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn worktrees_are_isolated_and_cleaned_up_with_zero_leaks() {
        let repo = init_repo();
        let before = git_sync(repo.path(), &["worktree", "list"]);

        let pool = WorktreePool::prepare(repo.path()).await.unwrap();
        assert!(!pool.base().materialized_dirty);

        let wt0 = pool.create_attempt(0).await.unwrap();
        let wt1 = pool.create_attempt(1).await.unwrap();

        fs::write(wt0.path().join("hello.txt"), "from-attempt-0\n").unwrap();
        fs::write(wt0.path().join("new_file.txt"), "brand new\n").unwrap();

        assert_eq!(
            fs::read_to_string(wt1.path().join("hello.txt")).unwrap(),
            "v1\n"
        );
        assert!(!wt1.path().join("new_file.txt").exists());
        assert_eq!(
            fs::read_to_string(repo.path().join("hello.txt")).unwrap(),
            "v1\n"
        );

        let diff = wt0.collect_diff().await.unwrap();
        assert!(!diff.is_empty());
        assert_eq!(diff.added_lines, 2);
        assert_eq!(diff.removed_lines, 1);
        assert_eq!(
            diff.changed_files,
            vec!["hello.txt".to_string(), "new_file.txt".to_string()]
        );

        let wt0_path = wt0.path().to_path_buf();
        let wt1_path = wt1.path().to_path_buf();
        wt0.cleanup().await.unwrap();
        drop(wt1);
        pool.cleanup_run_dir();

        assert!(!wt0_path.exists());
        assert!(!wt1_path.exists());
        let after = git_sync(repo.path(), &["worktree", "list"]);
        assert_eq!(before, after);
    }

    #[tokio::test]
    async fn dirty_tree_is_materialized_without_touching_index_or_stash() {
        let repo = init_repo();
        // Staged change, unstaged change, and untracked file.
        fs::write(repo.path().join("staged.txt"), "staged\n").unwrap();
        git_sync(repo.path(), &["add", "staged.txt"]);
        fs::write(repo.path().join("hello.txt"), "v1-dirty\n").unwrap();
        fs::write(repo.path().join("untracked.txt"), "wip\n").unwrap();
        // Ephemeral file should be excluded.
        fs::create_dir_all(repo.path().join(".capy")).unwrap();
        fs::write(repo.path().join(HANDOFF_REL_PATH), "{}").unwrap();

        let status_before = git_sync(repo.path(), &["status", "--porcelain=v1"]);
        let stash_before = git_sync(repo.path(), &["stash", "list"]);
        let branches_before = git_sync(repo.path(), &["branch", "--list"]);

        let pool = WorktreePool::prepare(repo.path()).await.unwrap();
        assert!(pool.base().materialized_dirty);

        let wt = pool.create_attempt(0).await.unwrap();
        assert_eq!(
            fs::read_to_string(wt.path().join("staged.txt")).unwrap(),
            "staged\n"
        );
        assert_eq!(
            fs::read_to_string(wt.path().join("hello.txt")).unwrap(),
            "v1-dirty\n"
        );
        assert_eq!(
            fs::read_to_string(wt.path().join("untracked.txt")).unwrap(),
            "wip\n"
        );
        assert!(!wt.path().join(HANDOFF_REL_PATH).exists());

        wt.cleanup().await.unwrap();
        pool.cleanup_run_dir();

        assert_eq!(
            status_before,
            git_sync(repo.path(), &["status", "--porcelain=v1"])
        );
        assert_eq!(stash_before, git_sync(repo.path(), &["stash", "list"]));
        assert_eq!(
            branches_before,
            git_sync(repo.path(), &["branch", "--list"])
        );
    }

    #[tokio::test]
    async fn drop_cleans_up_worktree_even_on_panic() {
        let repo = init_repo();
        let before = git_sync(repo.path(), &["worktree", "list"]);
        let pool = WorktreePool::prepare(repo.path()).await.unwrap();
        let wt = pool.create_attempt(0).await.unwrap();
        let wt_path = wt.path().to_path_buf();

        let panicked = catch_unwind(AssertUnwindSafe(move || {
            let _guard = wt;
            assert!(_guard.path().exists());
            panic!("simulated crash");
        }));
        assert!(panicked.is_err());
        pool.cleanup_run_dir();

        assert!(!wt_path.exists());
        let after = git_sync(repo.path(), &["worktree", "list"]);
        assert_eq!(before, after);
    }

    #[tokio::test]
    async fn apply_patch_applies_edits_and_new_files_and_detects_conflicts() {
        let repo = init_repo();
        let pool = WorktreePool::prepare(repo.path()).await.unwrap();
        let wt = pool.create_attempt(0).await.unwrap();

        fs::write(wt.path().join("hello.txt"), "v2-winner\n").unwrap();
        fs::write(wt.path().join("added.txt"), "added line\n").unwrap();

        let diff = wt.collect_diff().await.unwrap();
        wt.cleanup().await.unwrap();
        pool.cleanup_run_dir();

        check_patch_applies(repo.path(), &diff.patch).await.unwrap();
        apply_patch(repo.path(), &diff.patch).await.unwrap();

        assert_eq!(
            fs::read_to_string(repo.path().join("hello.txt")).unwrap(),
            "v2-winner\n"
        );
        assert_eq!(
            fs::read_to_string(repo.path().join("added.txt")).unwrap(),
            "added line\n"
        );

        // Now move main repo underneath with conflicting change and verify conflict error
        // leaves both files and `.git/index` completely untouched (no conflict markers).
        fs::write(repo.path().join("hello.txt"), "conflicting-edit\n").unwrap();
        let status_before = git_sync(repo.path(), &["status", "--porcelain"]);
        let err = apply_patch(repo.path(), &diff.patch).await.unwrap_err();
        assert!(
            err.to_string().contains("conflict") || err.to_string().contains("failed"),
            "unexpected error: {err}"
        );
        assert_eq!(
            fs::read_to_string(repo.path().join("hello.txt")).unwrap(),
            "conflicting-edit\n"
        );
        assert_eq!(
            git_sync(repo.path(), &["status", "--porcelain"]),
            status_before
        );
    }

    #[tokio::test]
    async fn apply_patch_from_subdirectory_applies_repo_root_paths() {
        let repo = init_repo();
        let sub = repo.path().join("nested/sub");
        fs::create_dir_all(&sub).unwrap();

        let pool = WorktreePool::prepare(&sub).await.unwrap();
        let wt = pool.create_attempt(0).await.unwrap();
        fs::write(wt.path().join("hello.txt"), "edited-from-sub\n").unwrap();
        let diff = wt.collect_diff().await.unwrap();
        wt.cleanup().await.unwrap();
        pool.cleanup_run_dir();

        // Calling check_patch_applies & apply_patch with `sub` must still patch repo-root `hello.txt`.
        check_patch_applies(&sub, &diff.patch).await.unwrap();
        apply_patch(&sub, &diff.patch).await.unwrap();
        assert_eq!(
            fs::read_to_string(repo.path().join("hello.txt")).unwrap(),
            "edited-from-sub\n"
        );
    }

    #[tokio::test]
    async fn worktree_diff_survives_noprefix_gpgsign_and_unicode_paths() {
        let repo = init_repo();
        git_sync(repo.path(), &["config", "diff.noprefix", "true"]);
        git_sync(repo.path(), &["config", "commit.gpgsign", "true"]);
        git_sync(repo.path(), &["config", "gpg.program", "/nonexistent/gpg"]);
        fs::write(repo.path().join("hello.txt"), "dirty-base\n").unwrap();

        let pool = WorktreePool::prepare(repo.path()).await.unwrap();
        assert!(pool.base().materialized_dirty);
        let wt = pool.create_attempt(0).await.unwrap();
        fs::write(wt.path().join("hello.txt"), "updated\n").unwrap();
        fs::write(wt.path().join("café.txt"), "bonjour\n").unwrap();

        let diff = wt.collect_diff().await.unwrap();
        wt.cleanup().await.unwrap();
        pool.cleanup_run_dir();

        assert!(
            diff.changed_files.iter().any(|f| f == "café.txt"),
            "unicode filename should not be octal-quoted: {:?}",
            diff.changed_files
        );
        apply_patch(repo.path(), &diff.patch).await.unwrap();
        assert_eq!(
            fs::read_to_string(repo.path().join("café.txt")).unwrap(),
            "bonjour\n"
        );
    }

    #[test]
    fn parse_run_dir_pid_handles_valid_and_invalid_names() {
        assert_eq!(parse_run_dir_pid("run-12345-019babcdef01"), Some(12345));
        assert_eq!(parse_run_dir_pid("other-12345-abc"), None);
        assert_eq!(parse_run_dir_pid("run-notapid-abc"), None);
    }
}
