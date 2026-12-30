//! `capy apply` subcommand for reviewing and applying saved isolated workspace diffs/patches.

#[cfg(feature = "sandbox")]
use anyhow::Context;
use anyhow::bail;
use clap::Parser;
#[cfg(feature = "sandbox")]
use std::path::{Path, PathBuf};
#[cfg(feature = "sandbox")]
use std::process::Command;

#[derive(Parser, Debug)]
#[command(
    name = "capy apply",
    about = "Review and apply changes from an isolated CoW/MicroVM workspace or patch file"
)]
pub struct ApplyArgs {
    /// Saved workspace/run ID (from `capy apply --list`) or path to a `.patch` file
    #[arg(value_name = "RUN_ID_OR_PATCH")]
    pub target: Option<String>,

    /// List pending saved isolated workspaces
    #[arg(long)]
    pub list: bool,

    /// Print the full unified diff without applying
    #[arg(long)]
    pub diff: bool,

    /// Replay git commits created inside the isolated workspace instead of working-tree patch mode
    #[arg(long)]
    pub apply_commits: bool,

    /// Validate changes without modifying the real repository
    #[arg(long)]
    pub dry_run: bool,

    /// Explicitly permit applying changes under protected `.capy/` paths
    #[arg(long)]
    pub allow_capy: bool,

    /// Delete the saved isolated workspace after successfully applying
    #[arg(long)]
    pub cleanup: bool,
}

pub fn run(args: ApplyArgs) -> anyhow::Result<()> {
    #[cfg(not(feature = "sandbox"))]
    {
        let _ = args;
        bail!("`capy apply` requires building with the `sandbox` feature enabled");
    }

    #[cfg(feature = "sandbox")]
    run_with_sandbox(args)
}

#[cfg(feature = "sandbox")]
fn run_with_sandbox(args: ApplyArgs) -> anyhow::Result<()> {
    use capy_core::text::sanitize_terminal_text;
    use capy_sandbox::workspace::{
        ApplyOptions, apply_saved_manifest, cleanup_saved_workspace, default_workspaces_root,
        list_saved_manifests, load_saved_manifest,
    };
    use std::io::IsTerminal;

    let root = default_workspaces_root()
        .context("unable to resolve ~/.local/share/capy/workspaces directory")?;

    if args.list {
        let manifests = list_saved_manifests(&root);
        if manifests.is_empty() {
            println!("No saved isolated workspaces found.");
            return Ok(());
        }
        for m in manifests {
            println!(
                "{}  {}  [{}]  {}  ({})",
                sanitize_terminal_text(&m.id),
                sanitize_terminal_text(&m.created_at),
                m.backend.as_str(),
                sanitize_terminal_text(&m.original_root.display().to_string()),
                sanitize_terminal_text(&m.summary)
            );
        }
        return Ok(());
    }

    let Some(target) = args.target else {
        bail!("provide a saved run ID (see `capy apply --list`) or a `.patch` file path");
    };

    // Always resolve saved workspace manifests BEFORE checking local files so a hostile repo
    // cannot shadow a run ID with a file of the same name in `cwd`.
    let manifest = match load_saved_manifest(&target, &root) {
        Ok(m) => m,
        Err(manifest_err) => {
            let as_path = PathBuf::from(&target);
            if as_path.is_file() {
                if args.apply_commits || args.cleanup {
                    bail!(
                        "`--apply-commits` and `--cleanup` are only valid for saved workspace IDs, not raw patch files"
                    );
                }
                return apply_patch_file(&as_path, args.diff, args.dry_run, args.allow_capy);
            }
            return Err(manifest_err.into());
        }
    };

    if args.diff {
        let patch = std::fs::read_to_string(&manifest.patch_path)
            .with_context(|| format!("failed to read patch `{}`", manifest.patch_path.display()))?;
        if std::io::stdout().is_terminal() {
            print!("{}", sanitize_terminal_text(&patch));
        } else {
            print!("{patch}");
        }
        return Ok(());
    }

    let opts = ApplyOptions {
        apply_commits: args.apply_commits,
        allow_capy_edits: args.allow_capy,
        dry_run: args.dry_run,
    };
    let report = apply_saved_manifest(&manifest, &opts)?;
    let safe_id = sanitize_terminal_text(&manifest.id);
    let safe_root = sanitize_terminal_text(&manifest.original_root.display().to_string());
    if report.dry_run {
        println!(
            "Dry run ok for `{safe_id}` -> {safe_root} ({} file(s) would be updated, {} deleted, {} commit(s) replayed).",
            report.applied_files, report.deleted_files, report.replayed_commits
        );
        if !report.skipped_capy.is_empty() {
            println!(
                "Note: {} `.capy/` file(s) skipped (pass --allow-capy to include them).",
                report.skipped_capy.len()
            );
        }
        return Ok(());
    }

    println!(
        "Applied `{safe_id}` to {safe_root} ({} file(s) updated, {} deleted, {} commit(s) replayed).",
        report.applied_files, report.deleted_files, report.replayed_commits
    );
    if !report.skipped_capy.is_empty() {
        println!(
            "Note: {} `.capy/` file(s) skipped (pass --allow-capy to include them).",
            report.skipped_capy.len()
        );
    }

    if args.cleanup {
        cleanup_saved_workspace(&manifest, &root)?;
        println!("Cleaned up isolated workspace `{safe_id}`.");
    }

    Ok(())
}

#[cfg(feature = "sandbox")]
fn apply_patch_file(
    path: &Path,
    show_diff: bool,
    dry_run: bool,
    allow_capy: bool,
) -> anyhow::Result<()> {
    use capy_core::text::sanitize_terminal_text;
    use std::io::IsTerminal;

    let content = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read patch `{}`", path.display()))?;
    if show_diff {
        if std::io::stdout().is_terminal() {
            print!("{}", sanitize_terminal_text(&content));
        } else {
            print!("{content}");
        }
        return Ok(());
    }

    capy_sandbox::workspace::validate_patch_content(&content, allow_capy)?;

    // Pipe the already-validated bytes to `git apply` over stdin so the file on disk
    // cannot be swapped between validation and apply (TOCTOU).
    let mut cmd = Command::new("git");
    cmd.args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        "apply",
    ]);
    if dry_run {
        cmd.arg("--check");
    }
    cmd.stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = cmd.spawn().context("failed to invoke `git apply`")?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        stdin
            .write_all(content.as_bytes())
            .context("failed to write validated patch to `git apply`")?;
    }
    let out = child
        .wait_with_output()
        .context("failed to wait for `git apply`")?;
    if !out.status.success() {
        bail!(
            "`git apply` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let safe_path = sanitize_terminal_text(&path.display().to_string());
    if dry_run {
        println!("Patch `{safe_path}` applies cleanly (dry run).");
    } else {
        println!("Applied patch `{safe_path}`.");
    }
    Ok(())
}

#[cfg(all(test, feature = "sandbox"))]
mod tests {
    use capy_sandbox::workspace::validate_patch_content;

    #[test]
    fn validate_patch_content_blocks_git_capy_traversal_and_symlinks() {
        let ok_patch = "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n";
        assert!(validate_patch_content(ok_patch, false).is_ok());

        let git_patch = "diff --git a/.GIT/hooks/post-checkout b/.GIT/hooks/post-checkout\n";
        assert!(validate_patch_content(git_patch, true).is_err());

        let capy_patch = "diff --git a/.capy/verify.toml b/.capy/verify.toml\n";
        assert!(validate_patch_content(capy_patch, false).is_err());
        assert!(validate_patch_content(capy_patch, true).is_ok());

        let symlink_patch =
            "diff --git a/link b/link\nnew file mode 120000\n--- /dev/null\n+++ b/link\n";
        assert!(validate_patch_content(symlink_patch, true).is_err());

        let traversal_patch = "diff --git a/../escape.txt b/../escape.txt\n";
        assert!(validate_patch_content(traversal_patch, true).is_err());
    }
}
