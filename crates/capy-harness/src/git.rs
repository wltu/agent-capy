use crate::HarnessError;
use crate::features::{FEATURES_REL_PATH, hex_encode, sha256_hex};
use crate::guard::{PROGRESS_REL_PATH, RUN_STATE_REL_PATH, SPEC_REL_PATH};
use crate::handoff::HANDOFF_REL_PATH;
use crate::verify::VERIFY_REL_PATH;
use capy_tools::git::DEFAULT_GIT_TIMEOUT as GIT_TIMEOUT;
use capy_tools::{ExecOutput, exec_in_dir};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

/// Deterministic digest of a repository's working tree and HEAD state.
/// Used to detect whether *this* session changed any files even when the repo
/// started with pre-existing uncommitted edits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeFingerprint(String);

impl TreeFingerprint {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

async fn run_git(root: &Path, args: &[&str]) -> Result<ExecOutput, HarnessError> {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    exec_in_dir(root, "git", &owned, GIT_TIMEOUT)
        .await
        .map_err(HarnessError::from)
}

/// Runs a git command without `exec_in_dir`'s 10 KB output truncation so
/// full status lists and diffs are never silently dropped.
async fn run_git_untruncated(
    root: &Path,
    args: &[&str],
) -> Result<(std::process::ExitStatus, Vec<u8>, String), HarnessError> {
    let out = capy_tools::git::run_git_untruncated(root, args, GIT_TIMEOUT)
        .await
        .map_err(|e| match e {
            capy_core::tool::ToolError::Timeout(_) => HarnessError::Git(format!(
                "git {} timed out after {}s",
                args.join(" "),
                GIT_TIMEOUT.as_secs()
            )),
            other => HarnessError::from(other),
        })?;
    Ok((out.status, out.stdout, out.stderr))
}

/// Streams a git command's full stdout directly into `hasher` in O(1) memory,
/// enforcing `GIT_TIMEOUT` and checking exit status.
async fn hash_git_stdout(
    root: &Path,
    args: &[&str],
    hasher: &mut Sha256,
) -> Result<(), HarnessError> {
    let mut cmd = Command::new("git");
    cmd.current_dir(root)
        .args(args)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| HarnessError::io(format!("failed to start git {}", args.join(" ")), e))?;
    let mut stdout = child.stdout.take().expect("stdout piped");
    let mut stderr = child.stderr.take().expect("stderr piped");

    let run = async {
        let stderr_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf).await;
            buf
        });
        let mut buf = [0u8; 8192];
        loop {
            let n = stdout.read(&mut buf).await.map_err(|e| {
                HarnessError::io(format!("failed reading git {} stdout", args.join(" ")), e)
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let status = child.wait().await.map_err(|e| {
            HarnessError::io(format!("failed waiting on git {}", args.join(" ")), e)
        })?;
        let stderr_bytes = stderr_task.await.unwrap_or_default();
        Ok::<_, HarnessError>((status, stderr_bytes))
    };

    let (status, stderr_bytes) = tokio::time::timeout(GIT_TIMEOUT, run).await.map_err(|_| {
        HarnessError::Git(format!(
            "git {} timed out after {}s",
            args.join(" "),
            GIT_TIMEOUT.as_secs()
        ))
    })??;

    if !status.success() {
        let msg = String::from_utf8_lossy(&stderr_bytes);
        return Err(HarnessError::Git(format!(
            "git {} failed: {}",
            args.join(" "),
            msg.trim()
        )));
    }
    Ok(())
}

/// Returns true if `root` is inside a git working tree.
pub async fn is_git_repo(root: &Path) -> Result<bool, HarnessError> {
    capy_tools::git::is_git_repo(root)
        .await
        .map_err(HarnessError::from)
}

/// Parsed entry from `git status --porcelain=v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PorcelainEntry {
    pub status: String,
    pub paths: Vec<String>,
}

/// Parses `git status --porcelain=v1` lines into status codes and unquoted paths
/// (preserving both old and new paths on renames).
pub(crate) fn parse_porcelain_entries(porcelain: &str) -> Vec<PorcelainEntry> {
    let mut out = Vec::new();
    for line in porcelain.lines() {
        if line.len() <= 3 {
            continue;
        }
        let status = line[..2].trim().to_string();
        let rest = &line[3..];
        let paths = if let Some((old, new)) = rest.split_once(" -> ") {
            vec![unquote_git_path(old), unquote_git_path(new)]
        } else {
            vec![unquote_git_path(rest)]
        };
        out.push(PorcelainEntry { status, paths });
    }
    out
}

fn unquote_git_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
    } else {
        trimmed.to_string()
    }
}

/// Returns concise `git status --short` output (empty when clean or not a git repo).
pub async fn status_short(root: &Path) -> Result<String, HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(String::new());
    }
    let out = run_git(root, &["status", "--short"]).await?;
    if !out.success() {
        return Err(HarnessError::Git(format!(
            "git status --short failed: {}",
            out.stderr.trim()
        )));
    }
    Ok(out.stdout.trim_end().to_string())
}

/// Returns concise `git status --short` output excluding ephemeral `.capy/` runtime files
/// (`.capy/handoff.json`, `.capy/sprints/`, `.capy/run.json`, `.capy/reports/`) so shutdown
/// never prompts or fails trying to commit ephemeral files.
pub async fn committable_status_short(root: &Path) -> Result<String, HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(String::new());
    }
    let exclude_handoff = format!(":(exclude){HANDOFF_REL_PATH}");
    let exclude_sprints = ":(exclude).capy/sprints";
    let exclude_run = format!(":(exclude){RUN_STATE_REL_PATH}");
    let exclude_reports = ":(exclude).capy/reports";
    let exclude_checkpoints = ":(exclude).capy/checkpoints";
    let out = run_git(
        root,
        &[
            "status",
            "--short",
            "--",
            ".",
            &exclude_handoff,
            exclude_sprints,
            &exclude_run,
            exclude_reports,
            exclude_checkpoints,
        ],
    )
    .await?;
    if !out.success() {
        return Err(HarnessError::Git(format!(
            "git status --short failed: {}",
            out.stderr.trim()
        )));
    }
    Ok(out.stdout.trim_end().to_string())
}

/// Returns the full `HEAD` commit SHA, or `Ok(None)` for non-git dirs or unborn HEADs (0 commits).
pub async fn head_commit(root: &Path) -> Result<Option<String>, HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(None);
    }
    let out = run_git(root, &["rev-parse", "HEAD"]).await?;
    if !out.success() {
        return Ok(None);
    }
    let sha = out.stdout.trim();
    if sha.is_empty() {
        Ok(None)
    } else {
        Ok(Some(sha.to_string()))
    }
}

/// Returns machine-readable `git status --porcelain=v1 -uall` output without truncation.
pub async fn status_porcelain(root: &Path) -> Result<String, HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(String::new());
    }
    let (status, stdout, stderr) =
        run_git_untruncated(root, &["status", "--porcelain=v1", "-uall"]).await?;
    if !status.success() {
        return Err(HarnessError::Git(format!(
            "git status --porcelain failed: {stderr}"
        )));
    }
    Ok(String::from_utf8_lossy(&stdout).into_owned())
}

/// Returns up to `limit` lines of `git log --oneline`.
/// Returns an empty list cleanly for non-git dirs or unborn HEADs (0 commits).
pub async fn log_oneline(root: &Path, limit: usize) -> Result<Vec<String>, HarnessError> {
    if limit == 0 || !is_git_repo(root).await? {
        return Ok(Vec::new());
    }
    let limit_arg = limit.to_string();
    let out = run_git(root, &["log", "-n", &limit_arg, "--oneline"]).await?;
    if !out.success() {
        let stderr = out.stderr.to_lowercase();
        if stderr.contains("does not have any commits yet")
            || stderr.contains("unknown revision")
            || stderr.contains("ambiguous argument 'head'")
        {
            return Ok(Vec::new());
        }
        return Err(HarnessError::Git(format!(
            "git log failed: {}",
            out.stderr.trim()
        )));
    }
    Ok(out
        .stdout
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty())
        .map(String::from)
        .collect())
}

/// Returns a concise summary of unstaged, staged, and untracked changes.
pub async fn diff_stat(root: &Path) -> Result<String, HarnessError> {
    diff_stat_since(root, None).await
}

/// Returns concise diff stats from `base_commit` (when present, capturing WIP commits
/// across `--resume`) or against `HEAD` when `base_commit` is `None`.
pub async fn diff_stat_since(
    root: &Path,
    base_commit: Option<&str>,
) -> Result<String, HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(String::new());
    }
    let mut sections = Vec::new();

    if let Some(base) = base_commit {
        let diff = run_git(
            root,
            &["diff", "--stat", base, "--", ".", ":(exclude).capy"],
        )
        .await?;
        if diff.success() && !diff.stdout.trim().is_empty() {
            sections.push(diff.stdout.trim_end().to_string());
        }
    } else {
        let unstaged = run_git(root, &["diff", "--stat"]).await?;
        if unstaged.success() && !unstaged.stdout.trim().is_empty() {
            sections.push(unstaged.stdout.trim_end().to_string());
        }

        let staged = run_git(root, &["diff", "--cached", "--stat"]).await?;
        if staged.success() && !staged.stdout.trim().is_empty() {
            sections.push(format!("staged:\n{}", staged.stdout.trim_end()));
        }
    }

    let untracked = run_git(root, &["ls-files", "--others", "--exclude-standard"]).await?;
    if untracked.success() && !untracked.stdout.trim().is_empty() {
        let files: Vec<&str> = untracked
            .stdout
            .lines()
            .filter(|l| !l.is_empty() && !is_excluded_path(l, false))
            .collect();
        if !files.is_empty() {
            sections.push(format!("untracked: {}", files.join(", ")));
        }
    }

    Ok(sections.join("\n"))
}

const SPRINTS_REL_DIR: &str = ".capy/sprints";
const REPORTS_REL_DIR: &str = ".capy/reports";
const CHECKPOINTS_REL_DIR: &str = ".capy/checkpoints";
const MAX_UNTRACKED_DIFF_FILE_BYTES: u64 = 512 * 1024;
const MAX_UNIFIED_DIFF_BYTES: usize = 2 * 1024 * 1024;

fn is_excluded_path(rel: &str, exclude_all_capy: bool) -> bool {
    let norm = rel.replace('\\', "/");
    if exclude_all_capy {
        norm == ".capy" || norm.starts_with(".capy/")
    } else {
        norm == HANDOFF_REL_PATH
            || norm == RUN_STATE_REL_PATH
            || norm == SPRINTS_REL_DIR
            || norm.starts_with(".capy/sprints/")
            || norm == REPORTS_REL_DIR
            || norm.starts_with(".capy/reports/")
            || norm == CHECKPOINTS_REL_DIR
            || norm.starts_with(".capy/checkpoints/")
    }
}

/// Computes a deterministic fingerprint of `HEAD`, tracked diffs, and untracked
/// non-ignored files (excluding ephemeral `.capy/handoff.json` and `.capy/sprints/`,
/// or a directory tree hash when not in a git repo).
pub async fn working_tree_fingerprint(root: &Path) -> Result<TreeFingerprint, HarnessError> {
    working_tree_fingerprint_inner(root, false).await
}

/// Computes a deterministic fingerprint of all project files outside `.capy/`
/// (both git and non-git directories), used to verify read-only roles did not
/// modify repository files.
pub async fn non_capy_tree_fingerprint(root: &Path) -> Result<TreeFingerprint, HarnessError> {
    working_tree_fingerprint_inner(root, true).await
}

async fn working_tree_fingerprint_inner(
    root: &Path,
    exclude_all_capy: bool,
) -> Result<TreeFingerprint, HarnessError> {
    if !is_git_repo(root).await? {
        return non_git_fingerprint(root, exclude_all_capy);
    }

    let mut hasher = Sha256::new();

    let head = run_git(root, &["rev-parse", "HEAD"]).await?;
    hasher.update(b"HEAD\0");
    if head.success() {
        hasher.update(head.stdout.trim().as_bytes());
    } else {
        hasher.update(b"UNBORN");
    }
    hasher.update(b"\0");

    let exclude_handoff = format!(":(exclude){HANDOFF_REL_PATH}");
    let exclude_sprints = format!(":(exclude){SPRINTS_REL_DIR}");
    let exclude_run = format!(":(exclude){RUN_STATE_REL_PATH}");
    let exclude_reports = format!(":(exclude){REPORTS_REL_DIR}");
    let exclude_checkpoints = format!(":(exclude){CHECKPOINTS_REL_DIR}");
    let exclude_capy = ":(exclude).capy";

    let status_args: Vec<&str> = if exclude_all_capy {
        vec![
            "status",
            "--porcelain=v1",
            "-uall",
            "-z",
            "--",
            ".",
            exclude_capy,
        ]
    } else {
        vec![
            "status",
            "--porcelain=v1",
            "-uall",
            "-z",
            "--",
            ".",
            &exclude_handoff,
            &exclude_sprints,
            &exclude_run,
            &exclude_reports,
            &exclude_checkpoints,
        ]
    };
    let diff_args: Vec<&str> = if exclude_all_capy {
        vec!["diff", "--", ".", exclude_capy]
    } else {
        vec![
            "diff",
            "--",
            ".",
            &exclude_handoff,
            &exclude_sprints,
            &exclude_run,
            &exclude_reports,
            &exclude_checkpoints,
        ]
    };
    let cached_args: Vec<&str> = if exclude_all_capy {
        vec!["diff", "--cached", "--", ".", exclude_capy]
    } else {
        vec![
            "diff",
            "--cached",
            "--",
            ".",
            &exclude_handoff,
            &exclude_sprints,
            &exclude_run,
            &exclude_reports,
            &exclude_checkpoints,
        ]
    };

    hasher.update(b"STATUS\0");
    hash_git_stdout(root, &status_args, &mut hasher).await?;
    hasher.update(b"\0");

    hasher.update(b"DIFF\0");
    hash_git_stdout(root, &diff_args, &mut hasher).await?;
    hasher.update(b"\0");

    hasher.update(b"CACHED\0");
    hash_git_stdout(root, &cached_args, &mut hasher).await?;
    hasher.update(b"\0");

    let (untracked_status, untracked_stdout, untracked_stderr) =
        run_git_untruncated(root, &["ls-files", "--others", "--exclude-standard", "-z"]).await?;
    if !untracked_status.success() {
        return Err(HarnessError::Git(format!(
            "git ls-files failed: {untracked_stderr}"
        )));
    }
    let mut paths: Vec<&[u8]> = untracked_stdout
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .filter(|p| !is_excluded_path(&String::from_utf8_lossy(p), exclude_all_capy))
        .collect();
    paths.sort_unstable();
    hasher.update(b"UNTRACKED\0");
    for rel_bytes in paths {
        hasher.update(rel_bytes);
        hasher.update(b"\0");
        let rel = String::from_utf8_lossy(rel_bytes);
        let full = root.join(rel.as_ref());
        if let Ok(meta) = fs::symlink_metadata(&full) {
            if meta.file_type().is_symlink() {
                hasher.update(b"L:");
                if let Ok(target) = fs::read_link(&full) {
                    hasher.update(target.to_string_lossy().as_bytes());
                }
            } else if meta.is_file() {
                hasher.update(b"F:");
                if let Ok(bytes) = fs::read(&full) {
                    hasher.update(sha256_hex(&bytes).as_bytes());
                }
            }
        }
        hasher.update(b"\0");
    }

    Ok(TreeFingerprint(hex_encode(hasher.finalize().as_slice())))
}

/// Returns the untruncated unified diff of tracked unstaged + staged changes plus
/// synthetic added-line hunks for untracked non-ignored files (excluding `.capy/`).
pub async fn unified_diff(root: &Path) -> Result<String, HarnessError> {
    unified_diff_since(root, None).await
}

/// Returns the unified diff since `base_commit` (capturing WIP commits across `--resume`)
/// plus untracked non-ignored files (excluding `.capy/`), falling back to `HEAD` when
/// `base_commit` is `None`.
pub async fn unified_diff_since(
    root: &Path,
    base_commit: Option<&str>,
) -> Result<String, HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(String::new());
    }
    let mut combined = String::new();
    if let Some(base) = base_commit {
        let args = ["diff", "--no-color", base, "--", ".", ":(exclude).capy"];
        let (status, stdout, stderr) = run_git_untruncated(root, &args).await?;
        if !status.success() {
            return Err(HarnessError::Git(format!(
                "git {} failed: {stderr}",
                args.join(" ")
            )));
        }
        let chunk = String::from_utf8_lossy(&stdout);
        if !chunk.is_empty() {
            combined.push_str(&chunk);
            if !combined.ends_with('\n') {
                combined.push('\n');
            }
        }
    } else {
        for args in [
            &["diff", "--no-color", "--", ".", ":(exclude).capy"][..],
            &[
                "diff",
                "--cached",
                "--no-color",
                "--",
                ".",
                ":(exclude).capy",
            ][..],
        ] {
            let (status, stdout, stderr) = run_git_untruncated(root, args).await?;
            if !status.success() {
                return Err(HarnessError::Git(format!(
                    "git {} failed: {stderr}",
                    args.join(" ")
                )));
            }
            let chunk = String::from_utf8_lossy(&stdout);
            if !chunk.is_empty() {
                combined.push_str(&chunk);
                if !combined.ends_with('\n') {
                    combined.push('\n');
                }
            }
        }
    }

    append_untracked_diffs(root, &mut combined).await?;
    Ok(combined)
}

async fn append_untracked_diffs(root: &Path, combined: &mut String) -> Result<(), HarnessError> {
    let (status, stdout, stderr) =
        run_git_untruncated(root, &["ls-files", "--others", "--exclude-standard", "-z"]).await?;
    if !status.success() {
        return Err(HarnessError::Git(format!("git ls-files failed: {stderr}")));
    }
    let mut untracked: Vec<String> = stdout
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| String::from_utf8_lossy(p).into_owned())
        .filter(|p| !p.starts_with(".capy/") && p != ".capy")
        .collect();
    untracked.sort();
    for rel in untracked {
        if combined.len() >= MAX_UNIFIED_DIFF_BYTES {
            break;
        }
        let full = root.join(&rel);
        let Ok(meta) = fs::symlink_metadata(&full) else {
            continue;
        };
        if meta.file_type().is_symlink()
            || !meta.is_file()
            || meta.len() > MAX_UNTRACKED_DIFF_FILE_BYTES
        {
            continue;
        }
        let Ok(bytes) = fs::read(&full) else {
            continue;
        };
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        let line_count = text.lines().count();
        combined.push_str(&format!(
            "diff --git a/{rel} b/{rel}\n--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1,{line_count} @@\n"
        ));
        for line in text.lines() {
            combined.push('+');
            combined.push_str(line);
            combined.push('\n');
            if combined.len() >= MAX_UNIFIED_DIFF_BYTES {
                break;
            }
        }
    }
    Ok(())
}

/// Stages all non-ignored changes except ephemeral `.capy/` runtime files
/// and commits with `message`, returning the short commit hash.
pub async fn commit_all(root: &Path, message: &str) -> Result<String, HarnessError> {
    if message.trim().is_empty() {
        return Err(HarnessError::Validation(
            "commit message must not be empty".into(),
        ));
    }
    let add = run_git(root, &["add", "-A"]).await?;
    if !add.success() {
        return Err(HarnessError::Git(format!(
            "git add -A failed: {}",
            add.stderr.trim()
        )));
    }
    // Unstage ephemeral runtime files even when they are not in `.gitignore`.
    let ephemeral = [
        HANDOFF_REL_PATH,
        SPRINTS_REL_DIR,
        RUN_STATE_REL_PATH,
        REPORTS_REL_DIR,
        CHECKPOINTS_REL_DIR,
    ];
    let has_head = head_commit(root).await?.is_some();
    if has_head {
        let mut args = vec!["reset", "-q", "HEAD", "--"];
        args.extend_from_slice(&ephemeral);
        let _ = run_git(root, &args).await?;
    } else {
        let mut args = vec!["rm", "--cached", "-q", "-r", "--ignore-unmatch", "--"];
        args.extend_from_slice(&ephemeral);
        let _ = run_git(root, &args).await?;
    }
    let commit = run_git(root, &["commit", "-m", message]).await?;
    if !commit.success() {
        let detail = if !commit.stderr.trim().is_empty() {
            commit.stderr.trim()
        } else {
            commit.stdout.trim()
        };
        return Err(HarnessError::Git(format!("git commit failed: {detail}")));
    }
    let rev = run_git(root, &["rev-parse", "--short", "HEAD"]).await?;
    Ok(rev.stdout.trim().to_string())
}

/// Saves a unified diff from `base_commit` (plus untracked non-`.capy/` files) to `patch_path`.
/// Returns `Ok(true)` if non-empty diff content was written.
pub async fn save_failed_patch(
    root: &Path,
    base_commit: &str,
    patch_path: &Path,
) -> Result<bool, HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(false);
    }
    let (status, stdout, stderr) = run_git_untruncated(
        root,
        &[
            "diff",
            "--no-color",
            base_commit,
            "--",
            ".",
            ":(exclude).capy",
        ],
    )
    .await?;
    if !status.success() {
        return Err(HarnessError::Git(format!(
            "git diff {base_commit} failed: {stderr}"
        )));
    }
    let mut combined = String::from_utf8_lossy(&stdout).into_owned();
    if combined.len() > MAX_UNIFIED_DIFF_BYTES {
        let cut = combined.floor_char_boundary(MAX_UNIFIED_DIFF_BYTES);
        combined.truncate(cut);
        combined.push_str("\n... [diff truncated]\n");
    }
    if !combined.is_empty() && !combined.ends_with('\n') {
        combined.push('\n');
    }

    append_untracked_diffs(root, &mut combined).await?;

    if combined.trim().is_empty() {
        return Ok(false);
    }
    capy_tools::write_atomic(patch_path, combined.as_bytes())?;
    Ok(true)
}

/// Rolls tracked and untracked changes (including any WIP commits made since `target_commit`)
/// back to `target_commit`, preserving `.capy/` harness state and progress logs.
pub async fn rollback_to_commit(root: &Path, target_commit: &str) -> Result<(), HarnessError> {
    if !is_git_repo(root).await? {
        return Ok(());
    }
    let verify_ref = format!("{target_commit}^{{commit}}");
    let verify = run_git(root, &["rev-parse", "--verify", &verify_ref]).await?;
    if !verify.success() {
        return Err(HarnessError::Git(format!(
            "cannot rollback: invalid commit `{target_commit}`: {}",
            verify.stderr.trim()
        )));
    }

    // Preserve tracked harness memory files across `git reset --hard`.
    let preserved_paths = [
        PROGRESS_REL_PATH,
        FEATURES_REL_PATH,
        VERIFY_REL_PATH,
        SPEC_REL_PATH,
    ];
    let saved_files: Vec<(&str, Vec<u8>)> = preserved_paths
        .iter()
        .filter_map(|&rel| fs::read(root.join(rel)).ok().map(|bytes| (rel, bytes)))
        .collect();

    let reset = run_git(root, &["reset", "--hard", target_commit]).await?;
    if !reset.success() {
        return Err(HarnessError::Git(format!(
            "git reset --hard {target_commit} failed: {}",
            reset.stderr.trim()
        )));
    }

    let clean = run_git(root, &["clean", "-fd", "--exclude=.capy"]).await?;
    if !clean.success() {
        return Err(HarnessError::Git(format!(
            "git clean -fd failed: {}",
            clean.stderr.trim()
        )));
    }

    for (rel, bytes) in saved_files {
        capy_tools::write_atomic(&root.join(rel), &bytes)?;
    }
    Ok(())
}

fn non_git_fingerprint(
    root: &Path,
    exclude_all_capy: bool,
) -> Result<TreeFingerprint, HarnessError> {
    let mut files = Vec::new();
    collect_files(root, root, exclude_all_capy, &mut files)?;
    files.sort();

    let mut hasher = Sha256::new();
    hasher.update(b"NOGIT\0");
    for rel in files {
        hasher.update(rel.to_string_lossy().as_bytes());
        hasher.update(b"\0");
        let full = root.join(&rel);
        if let Ok(bytes) = fs::read(&full) {
            hasher.update(sha256_hex(&bytes).as_bytes());
        }
        hasher.update(b"\0");
    }
    Ok(TreeFingerprint(hex_encode(hasher.finalize().as_slice())))
}

fn collect_files(
    root: &Path,
    dir: &Path,
    exclude_all_capy: bool,
    out: &mut Vec<PathBuf>,
) -> Result<(), HarnessError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| HarnessError::io(format!("failed to read {}", dir.display()), e))?;
    for entry in entries {
        let entry =
            entry.map_err(|e| HarnessError::io(format!("failed to read {}", dir.display()), e))?;
        let name = entry.file_name();
        if matches!(
            name.to_str(),
            Some(".git" | "target" | "node_modules" | "__pycache__" | ".venv")
        ) {
            continue;
        }
        let path = entry.path();
        if let Ok(rel) = path.strip_prefix(root)
            && is_excluded_path(&rel.to_string_lossy(), exclude_all_capy)
        {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files(root, &path, exclude_all_capy, out)?;
        } else if meta.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    async fn init_repo(root: &Path) {
        assert!(run_git(root, &["init"]).await.unwrap().success());
        assert!(
            run_git(root, &["config", "user.name", "Capy Test"])
                .await
                .unwrap()
                .success()
        );
        assert!(
            run_git(root, &["config", "user.email", "capy@example.com"])
                .await
                .unwrap()
                .success()
        );
    }

    #[tokio::test]
    async fn non_git_directory_is_handled_gracefully() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.txt"), "hello\n").unwrap();

        assert!(!is_git_repo(dir.path()).await.unwrap());
        assert!(status_short(dir.path()).await.unwrap().is_empty());
        assert!(log_oneline(dir.path(), 5).await.unwrap().is_empty());
        assert!(diff_stat(dir.path()).await.unwrap().is_empty());

        let fp1 = working_tree_fingerprint(dir.path()).await.unwrap();
        let fp2 = working_tree_fingerprint(dir.path()).await.unwrap();
        assert_eq!(fp1, fp2);

        fs::write(dir.path().join("a.txt"), "changed\n").unwrap();
        let fp3 = working_tree_fingerprint(dir.path()).await.unwrap();
        assert_ne!(fp1, fp3);
    }

    #[tokio::test]
    async fn unborn_head_and_dirty_tree_fingerprints_and_commit_all() {
        let dir = TempDir::new().unwrap();
        init_repo(dir.path()).await;

        assert!(is_git_repo(dir.path()).await.unwrap());
        assert!(log_oneline(dir.path(), 10).await.unwrap().is_empty());

        fs::write(dir.path().join(".gitignore"), "ignored.log\n").unwrap();
        fs::write(dir.path().join("tracked.txt"), "v1\n").unwrap();
        let sha1 = commit_all(dir.path(), "initial commit").await.unwrap();
        assert!(!sha1.is_empty());
        assert_eq!(log_oneline(dir.path(), 10).await.unwrap().len(), 1);
        assert!(status_short(dir.path()).await.unwrap().is_empty());

        // Pre-existing dirty state: fingerprint stays stable when nothing changes.
        fs::write(dir.path().join("tracked.txt"), "v2\n").unwrap();
        fs::write(dir.path().join("notes.txt"), "draft 1\n").unwrap();
        fs::write(dir.path().join("ignored.log"), "noise\n").unwrap();
        let dirty_fp1 = working_tree_fingerprint(dir.path()).await.unwrap();
        let dirty_fp2 = working_tree_fingerprint(dir.path()).await.unwrap();
        assert_eq!(dirty_fp1, dirty_fp2);

        // Editing an untracked file changes the fingerprint.
        fs::write(dir.path().join("notes.txt"), "draft 2\n").unwrap();
        let dirty_fp3 = working_tree_fingerprint(dir.path()).await.unwrap();
        assert_ne!(dirty_fp1, dirty_fp3);

        let stat = diff_stat(dir.path()).await.unwrap();
        assert!(stat.contains("tracked.txt"), "{stat}");
        assert!(stat.contains("notes.txt"), "{stat}");

        // Committing stages tracked + untracked while respecting .gitignore.
        let sha2 = commit_all(dir.path(), "feat(F001): Update files")
            .await
            .unwrap();
        assert_ne!(sha1, sha2);
        assert!(status_short(dir.path()).await.unwrap().is_empty());
        assert_eq!(log_oneline(dir.path(), 10).await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn working_tree_fingerprint_detects_middle_edit_in_large_diff() {
        let dir = TempDir::new().unwrap();
        init_repo(dir.path()).await;

        let initial: String = (0..400)
            .map(|i| format!("line_{i:04}: {}\n", "a".repeat(50)))
            .collect();
        fs::write(dir.path().join("big.txt"), &initial).unwrap();
        commit_all(dir.path(), "initial big file").await.unwrap();

        // Create a >20 KB pre-existing dirty diff (well beyond exec_in_dir's 10 KB cap).
        let dirty_a: String = (0..400)
            .map(|i| format!("line_{i:04}: {}\n", "b".repeat(50)))
            .collect();
        fs::write(dir.path().join("big.txt"), &dirty_a).unwrap();
        let fp_before = working_tree_fingerprint(dir.path()).await.unwrap();

        // Flip a single byte in the middle (same byte & line count).
        let mut dirty_b = dirty_a;
        let target = "line_0200: bbb";
        let replacement = "line_0200: bXb";
        assert!(dirty_b.contains(target));
        dirty_b = dirty_b.replacen(target, replacement, 1);
        fs::write(dir.path().join("big.txt"), &dirty_b).unwrap();

        let fp_after = working_tree_fingerprint(dir.path()).await.unwrap();
        assert_ne!(
            fp_before, fp_after,
            "middle-of-diff edit past 10 KB must change working_tree_fingerprint"
        );
    }

    #[tokio::test]
    async fn commit_all_never_commits_ephemeral_handoff_json() {
        let dir = TempDir::new().unwrap();
        init_repo(dir.path()).await;

        fs::write(dir.path().join("src.txt"), "v1\n").unwrap();
        commit_all(dir.path(), "initial").await.unwrap();

        fs::write(dir.path().join("src.txt"), "v2\n").unwrap();
        capy_tools::write_atomic(&dir.path().join(HANDOFF_REL_PATH), br#"{"ephemeral":true}"#)
            .unwrap();

        commit_all(dir.path(), "wip(F001): Save progress")
            .await
            .unwrap();

        let tracked = run_git(dir.path(), &["ls-files", HANDOFF_REL_PATH])
            .await
            .unwrap();
        assert!(
            tracked.stdout.trim().is_empty(),
            "handoff.json must never be committed: {}",
            tracked.stdout
        );
        assert!(
            dir.path().join(HANDOFF_REL_PATH).is_file(),
            "handoff.json must remain on disk for the next session"
        );
    }

    #[tokio::test]
    async fn fingerprints_ignore_ephemeral_sprints_and_non_capy_catches_non_git_edits() {
        // Git repo: creating `.capy/sprints/*` does not dirty working_tree_fingerprint.
        let git_dir = TempDir::new().unwrap();
        init_repo(git_dir.path()).await;
        fs::write(git_dir.path().join("src.rs"), "pub fn a() {}\n").unwrap();
        commit_all(git_dir.path(), "init").await.unwrap();

        let fp_before = working_tree_fingerprint(git_dir.path()).await.unwrap();
        capy_tools::write_atomic(
            &git_dir.path().join(".capy/sprints/001-F001/contract.md"),
            b"# contract\n",
        )
        .unwrap();
        let fp_after = working_tree_fingerprint(git_dir.path()).await.unwrap();
        assert_eq!(fp_before, fp_after);
        assert!(
            !git_dir.path().join(".gitignore").exists(),
            "fingerprinting must not touch .gitignore"
        );

        // Non-git dir: non_capy_tree_fingerprint ignores `.capy/` writes but catches repo edits.
        let plain_dir = TempDir::new().unwrap();
        fs::write(plain_dir.path().join("app.bin"), [0u8, 1, 2, 255]).unwrap();
        let nfp1 = non_capy_tree_fingerprint(plain_dir.path()).await.unwrap();
        capy_tools::write_atomic(
            &plain_dir.path().join(".capy/features.json"),
            b"{\"passes\":true}",
        )
        .unwrap();
        let nfp2 = non_capy_tree_fingerprint(plain_dir.path()).await.unwrap();
        assert_eq!(nfp1, nfp2);

        fs::write(plain_dir.path().join("app.bin"), [0u8, 1, 2, 254]).unwrap();
        let nfp3 = non_capy_tree_fingerprint(plain_dir.path()).await.unwrap();
        assert_ne!(nfp1, nfp3);
    }

    #[tokio::test]
    async fn save_failed_patch_and_rollback_preserve_capy_files() {
        let dir = TempDir::new().unwrap();
        init_repo(dir.path()).await;
        fs::write(dir.path().join("lib.rs"), "pub fn good() -> i32 { 1 }\n").unwrap();
        capy_tools::write_atomic(&dir.path().join(PROGRESS_REL_PATH), b"# Progress\n- init\n")
            .unwrap();
        commit_all(dir.path(), "init").await.unwrap();
        let c1 = head_commit(dir.path()).await.unwrap().unwrap();

        // Simulate a stalled feature making a WIP commit + broken untracked file + harness files.
        fs::write(dir.path().join("lib.rs"), "pub fn broken( {}\n").unwrap();
        capy_tools::write_atomic(
            &dir.path().join(PROGRESS_REL_PATH),
            b"# Progress\n- init\n- wip\n",
        )
        .unwrap();
        commit_all(dir.path(), "wip(F001): partial").await.unwrap();
        fs::write(dir.path().join("stray.rs"), "broken untracked\n").unwrap();
        capy_tools::write_atomic(&dir.path().join(RUN_STATE_REL_PATH), b"{\"run\":1}\n").unwrap();
        capy_tools::write_atomic(&dir.path().join(".capy/reports/run-1.md"), b"# Report\n")
            .unwrap();

        // Ephemeral run.json and reports/ are excluded from committable_status_short.
        let status = committable_status_short(dir.path()).await.unwrap();
        assert!(status.contains("stray.rs"), "{status}");
        assert!(!status.contains("run.json"), "{status}");
        assert!(!status.contains("run-1.md"), "{status}");

        let patch_path = dir.path().join(".capy/sprints/001-F001/failed.patch");
        assert!(
            save_failed_patch(dir.path(), &c1, &patch_path)
                .await
                .unwrap()
        );
        let patch = fs::read_to_string(&patch_path).unwrap();
        assert!(patch.contains("broken"), "{patch}");
        assert!(patch.contains("stray.rs"), "{patch}");

        rollback_to_commit(dir.path(), &c1).await.unwrap();
        assert_eq!(
            head_commit(dir.path()).await.unwrap().as_deref(),
            Some(c1.as_str())
        );
        assert_eq!(
            fs::read_to_string(dir.path().join("lib.rs")).unwrap(),
            "pub fn good() -> i32 { 1 }\n"
        );
        assert!(!dir.path().join("stray.rs").exists());
        assert!(dir.path().join(RUN_STATE_REL_PATH).is_file());
        assert!(patch_path.is_file());
        assert!(
            fs::read_to_string(dir.path().join(PROGRESS_REL_PATH))
                .unwrap()
                .contains("- wip")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn untracked_symlinks_are_excluded_from_unified_diff_and_failed_patch() {
        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let secret = outside.path().join("secret.key");
        fs::write(&secret, "TOP_SECRET_HOST_KEY\n").unwrap();

        init_repo(dir.path()).await;
        fs::write(dir.path().join("lib.rs"), "pub fn a() {}\n").unwrap();
        let c1 = commit_all(dir.path(), "init").await.unwrap();

        std::os::unix::fs::symlink(&secret, dir.path().join("leak.txt")).unwrap();
        let diff = unified_diff(dir.path()).await.unwrap();
        assert!(
            !diff.contains("TOP_SECRET_HOST_KEY"),
            "untracked symlink leaked into unified_diff: {diff}"
        );

        let patch_path = dir.path().join(".capy/sprints/001/failed.patch");
        let wrote = save_failed_patch(dir.path(), &c1, &patch_path)
            .await
            .unwrap();
        if wrote {
            let patch = fs::read_to_string(&patch_path).unwrap();
            assert!(!patch.contains("TOP_SECRET_HOST_KEY"), "{patch}");
        }
    }

    #[tokio::test]
    async fn unified_diff_since_includes_wip_commits_after_base_commit() {
        let dir = TempDir::new().unwrap();
        init_repo(dir.path()).await;
        fs::write(dir.path().join("lib.rs"), "pub fn a() -> i32 { 1 }\n").unwrap();
        let base = commit_all(dir.path(), "init").await.unwrap();

        fs::write(dir.path().join("lib.rs"), "pub fn a() -> i32 { todo!() }\n").unwrap();
        let _wip = commit_all(dir.path(), "wip(F001): partial").await.unwrap();

        // Plain unified_diff against HEAD is empty because WIP is committed.
        assert!(unified_diff(dir.path()).await.unwrap().is_empty());

        // unified_diff_since(base) still surfaces the committed stub for stub_scan / Evaluator.
        let since = unified_diff_since(dir.path(), Some(&base)).await.unwrap();
        assert!(since.contains("todo!()"), "{since}");
    }
}
