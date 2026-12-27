use crate::HarnessError;
use crate::features_tool::SessionFeatureOutcome;
use crate::git::{self, TreeFingerprint};
use crate::guard::{PROGRESS_REL_PATH, ProtectedFiles};
use crate::startup::StartupContext;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

const MAX_COMMIT_SUMMARY_CHARS: usize = 56;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitPolicy {
    /// Interactive session: display status + proposed message and ask `[y/N]`.
    Prompt,
    /// Mid-feature reset: append `.capy/progress.md` without prompting or committing yet.
    DeferCommit,
    /// Headless default: never commit automatically.
    Skip,
    /// Headless opt-in (`--auto-commit`): commit without prompting.
    AutoCommit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEndReason {
    FeaturePassed,
    HandedOff,
    EarlyWrapUp,
    MaxResets,
    EvalFailed,
    BudgetExceeded,
    Stalled,
    ModelStopped,
    MaxTurns,
    Cancelled,
    Error,
}

impl SessionEndReason {
    fn label(self) -> &'static str {
        match self {
            Self::FeaturePassed => "passed",
            Self::HandedOff => "handed_off",
            Self::EarlyWrapUp => "early_wrap_up",
            Self::MaxResets => "max_resets",
            Self::EvalFailed => "eval_failed",
            Self::BudgetExceeded => "budget_exceeded",
            Self::Stalled => "stalled",
            Self::ModelStopped => "stopped",
            Self::MaxTurns => "max_turns",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShutdownOutcome {
    NoChanges,
    LoggedOnly {
        suggested_message: String,
        restored_tampered: Vec<String>,
    },
    Committed {
        commit_hash: String,
        message: String,
        restored_tampered: Vec<String>,
    },
}

/// Runs the harness-enforced shutdown routine:
/// 1. Re-verifies `.capy/*` SHA-256 integrity (restoring any unexpected tampering)
/// 2. Compares the working tree against `startup_fingerprint` (so read-only sessions
///    on pre-dirty repos skip logging and committing!)
/// 3. Appends a structured entry to `.capy/progress.md`
/// 4. Prompts before committing (or skips / commits per `CommitPolicy`) — never auto-commits
///    in interactive mode!
pub async fn finish_session<F>(
    ctx: &StartupContext,
    outcome: &SessionFeatureOutcome,
    end_reason: SessionEndReason,
    guard: &Arc<Mutex<ProtectedFiles>>,
    commit_policy: CommitPolicy,
    confirm_commit: F,
) -> Result<ShutdownOutcome, HarnessError>
where
    F: FnOnce(&str, &str) -> bool,
{
    finish_session_since(
        ctx,
        &ctx.startup_fingerprint,
        outcome,
        end_reason,
        guard,
        commit_policy,
        confirm_commit,
    )
    .await
}

/// Variant of `finish_session` allowing a multi-reset chain to compare against
/// the working-tree fingerprint from the start of the whole chain.
pub async fn finish_session_since<F>(
    ctx: &StartupContext,
    baseline_fingerprint: &TreeFingerprint,
    outcome: &SessionFeatureOutcome,
    end_reason: SessionEndReason,
    guard: &Arc<Mutex<ProtectedFiles>>,
    commit_policy: CommitPolicy,
    confirm_commit: F,
) -> Result<ShutdownOutcome, HarnessError>
where
    F: FnOnce(&str, &str) -> bool,
{
    let restored_tampered: Vec<String> = {
        let g = guard.lock().expect("protected files mutex poisoned");
        match g.verify_and_restore() {
            Ok(()) => Vec::new(),
            Err(paths) => paths.into_iter().map(|p| p.display().to_string()).collect(),
        }
    };

    let current_fp = git::working_tree_fingerprint(&ctx.project_root).await?;
    let changed = current_fp != *baseline_fingerprint
        || outcome.passed
        || matches!(
            end_reason,
            SessionEndReason::HandedOff
                | SessionEndReason::EarlyWrapUp
                | SessionEndReason::MaxResets
                | SessionEndReason::EvalFailed
                | SessionEndReason::BudgetExceeded
                | SessionEndReason::Stalled
        );
    if !changed {
        return Ok(ShutdownOutcome::NoChanges);
    }

    let diff_stat = git::diff_stat(&ctx.project_root).await?;
    let suggested_message = build_commit_message(ctx, outcome, end_reason);
    let entry = build_progress_entry(ctx, outcome, end_reason, &diff_stat, &restored_tampered);

    append_progress_entry(&ctx.project_root.join(PROGRESS_REL_PATH), &entry)?;
    guard
        .lock()
        .expect("protected files mutex poisoned")
        .refresh_path(PROGRESS_REL_PATH)?;

    if matches!(
        commit_policy,
        CommitPolicy::DeferCommit | CommitPolicy::Skip
    ) {
        return Ok(ShutdownOutcome::LoggedOnly {
            suggested_message,
            restored_tampered,
        });
    }

    if !git::is_git_repo(&ctx.project_root).await? {
        return Ok(ShutdownOutcome::LoggedOnly {
            suggested_message,
            restored_tampered,
        });
    }

    let status = git::committable_status_short(&ctx.project_root).await?;
    if status.trim().is_empty() {
        return Ok(ShutdownOutcome::LoggedOnly {
            suggested_message,
            restored_tampered,
        });
    }

    match commit_policy {
        CommitPolicy::Skip | CommitPolicy::DeferCommit => Ok(ShutdownOutcome::LoggedOnly {
            suggested_message,
            restored_tampered,
        }),
        CommitPolicy::Prompt => {
            if confirm_commit(&status, &suggested_message) {
                let commit_hash = git::commit_all(&ctx.project_root, &suggested_message).await?;
                Ok(ShutdownOutcome::Committed {
                    commit_hash,
                    message: suggested_message,
                    restored_tampered,
                })
            } else {
                Ok(ShutdownOutcome::LoggedOnly {
                    suggested_message,
                    restored_tampered,
                })
            }
        }
        CommitPolicy::AutoCommit => {
            let commit_hash = git::commit_all(&ctx.project_root, &suggested_message).await?;
            Ok(ShutdownOutcome::Committed {
                commit_hash,
                message: suggested_message,
                restored_tampered,
            })
        }
    }
}

fn build_commit_message(
    ctx: &StartupContext,
    outcome: &SessionFeatureOutcome,
    end_reason: SessionEndReason,
) -> String {
    if !outcome.passed {
        match end_reason {
            SessionEndReason::BudgetExceeded => {
                return build_wip_commit_message(&ctx.picked_feature.id, "paused at budget limit");
            }
            SessionEndReason::Cancelled => {
                return build_wip_commit_message(&ctx.picked_feature.id, "paused by user cancel");
            }
            _ => {}
        }
    }
    let prefix = if outcome.passed { "feat" } else { "wip" };
    let raw_summary = outcome
        .summary
        .as_deref()
        .unwrap_or(&ctx.picked_feature.description);
    let clean = sanitize_one_line(raw_summary, MAX_COMMIT_SUMMARY_CHARS);
    format!("{prefix}({}): {clean}", ctx.picked_feature.id)
}

pub fn build_feat_commit_message(feature_id: &crate::features::FeatureId, summary: &str) -> String {
    let clean = sanitize_one_line(summary, MAX_COMMIT_SUMMARY_CHARS);
    format!("feat({feature_id}): {clean}")
}

pub fn build_wip_commit_message(feature_id: &crate::features::FeatureId, reason: &str) -> String {
    let clean = sanitize_one_line(reason, MAX_COMMIT_SUMMARY_CHARS);
    format!("wip({feature_id}): {clean}")
}

/// Appends a standalone run-controller note (such as a skipped/stalled feature) to
/// `.capy/progress.md` and refreshes `ProtectedFiles`.
pub fn append_run_progress_note(
    project_root: &Path,
    guard: Option<&Arc<Mutex<ProtectedFiles>>>,
    feature_id: &crate::features::FeatureId,
    badge: &str,
    reason: &str,
) -> Result<(), HarnessError> {
    let ts = capy_core::session::utc_now_rfc3339();
    let entry = format!(
        "\n## {ts} — {feature_id} [{badge}]\n- Reason: {}\n",
        reason.trim()
    );
    append_progress_entry(&project_root.join(PROGRESS_REL_PATH), &entry)?;
    if let Some(g) = guard {
        g.lock()
            .expect("protected files mutex poisoned")
            .refresh_path(PROGRESS_REL_PATH)?;
    }
    Ok(())
}

fn sanitize_one_line(raw: &str, max_chars: usize) -> String {
    let collapsed: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let trimmed = collapsed.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for ch in trimmed.chars().take(max_chars) {
        out.push(ch);
    }
    let out = out.trim().trim_end_matches('.').to_string();
    if out.is_empty() {
        "Update feature".into()
    } else {
        out
    }
}

fn build_progress_entry(
    ctx: &StartupContext,
    outcome: &SessionFeatureOutcome,
    end_reason: SessionEndReason,
    diff_stat: &str,
    restored_tampered: &[String],
) -> String {
    let ts = capy_core::session::utc_now_rfc3339();
    let badge = if outcome.passed { "PASS" } else { "WIP" };
    let summary = outcome
        .summary
        .as_deref()
        .unwrap_or(&ctx.picked_feature.description);

    let mut entry = format!(
        "\n## {ts} — {} [{badge}] ({})\n- Summary: {}\n",
        ctx.picked_feature.id,
        end_reason.label(),
        summary.trim()
    );
    if outcome.flaky_detected {
        entry.push_str("- Note: flaky check detected during verification\n");
    }
    if !restored_tampered.is_empty() {
        entry.push_str(&format!(
            "- Integrity: restored tampered file(s): {}\n",
            restored_tampered.join(", ")
        ));
    }
    if !diff_stat.trim().is_empty() {
        entry.push_str(&format!(
            "- Changes:\n```text\n{}\n```\n",
            diff_stat.trim_end()
        ));
    }
    entry
}

fn append_progress_entry(path: &Path, entry: &str) -> Result<(), HarnessError> {
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::from("# Progress\n"),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to read {}", path.display()),
                e,
            ));
        }
    };
    let mut updated = existing;
    if !updated.ends_with('\n') {
        updated.push('\n');
    }
    updated.push_str(entry);
    capy_tools::write_atomic(path, updated.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{
        FEATURES_REL_PATH, Feature, FeatureId, FeatureList, save_features_atomic,
    };
    use crate::startup::{StartupOptions, StartupOutcome, prepare_session};
    use crate::trust::{TrustStore, project_trust_hash};
    use crate::verify::{VERIFY_REL_PATH, VerifyConfig, save_verify_config_atomic};
    use capy_tools::exec_in_dir;
    use std::time::Duration;
    use tempfile::TempDir;

    async fn git_cmd(root: &Path, args: &[&str]) {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let out = exec_in_dir(root, "git", &owned, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(out.success(), "git {args:?} failed: {}", out.stderr);
    }

    async fn setup_git_project() -> (
        TempDir,
        TrustStore,
        StartupContext,
        Arc<Mutex<ProtectedFiles>>,
    ) {
        let dir = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        let trust = TrustStore::at_path(data.path().join("trusted.json"));

        git_cmd(dir.path(), &["init"]).await;
        git_cmd(dir.path(), &["config", "user.name", "Capy Test"]).await;
        git_cmd(dir.path(), &["config", "user.email", "capy@example.com"]).await;

        let f1 = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "cli",
            "Add greeting",
            vec!["Run greet".into()],
            vec!["sh".into(), "-c".into(), "test -f ok".into()],
            1,
            None,
        );
        let list = FeatureList::new("demo", vec![f1]);
        save_features_atomic(&dir.path().join(FEATURES_REL_PATH), &list).unwrap();
        let verify = VerifyConfig {
            language: "shell".into(),
            build: vec![],
            test: vec!["sh".into(), "-c".into(), "test -f ok".into()],
            smoke: vec!["sh".into(), "-c".into(), "test -f ok".into()],
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![],
        };
        save_verify_config_atomic(&dir.path().join(VERIFY_REL_PATH), &verify).unwrap();
        fs::write(dir.path().join("ok"), "1\n").unwrap();

        let verify_bytes = fs::read(dir.path().join(VERIFY_REL_PATH)).unwrap();
        let hash = project_trust_hash(&verify_bytes, &list);
        trust.record_trust(dir.path(), &hash).unwrap();

        git_cmd(dir.path(), &["add", "-A"]).await;
        git_cmd(dir.path(), &["commit", "-m", "initial"]).await;

        // Leave a pre-existing dirty file to test dirty-tree behavior!
        fs::write(dir.path().join("preexisting_dirty.txt"), "human draft\n").unwrap();

        let StartupOutcome::Ready(ctx) = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: None,
                handoff_archive_label: None,
                resets_enabled: false,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap() else {
            panic!("expected Ready");
        };
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        (dir, trust, *ctx, guard)
    }

    #[tokio::test]
    async fn readonly_session_on_pre_dirty_repo_skips_progress_and_commit() {
        let (dir, _trust, ctx, guard) = setup_git_project().await;
        let outcome = SessionFeatureOutcome::default();
        let mut prompted = false;

        let res = finish_session(
            &ctx,
            &outcome,
            SessionEndReason::ModelStopped,
            &guard,
            CommitPolicy::Prompt,
            |_, _| {
                prompted = true;
                true
            },
        )
        .await
        .unwrap();

        assert_eq!(res, ShutdownOutcome::NoChanges);
        assert!(!prompted, "read-only session must not prompt to commit");
        assert!(!dir.path().join(PROGRESS_REL_PATH).exists());
        assert_eq!(git::log_oneline(dir.path(), 10).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn changed_session_prompts_and_respects_decline_and_approve() {
        let (dir, _trust, ctx, guard) = setup_git_project().await;
        fs::write(dir.path().join("src.txt"), "implemented\n").unwrap();

        let outcome = SessionFeatureOutcome {
            passed: true,
            submitted_for_eval: false,
            summary: Some("Add hello greeting".into()),
            last_check_output: Some("ok".into()),
            flaky_detected: false,
        };

        // Decline commit → progress.md updated, zero new commits.
        let declined = finish_session(
            &ctx,
            &outcome,
            SessionEndReason::FeaturePassed,
            &guard,
            CommitPolicy::Prompt,
            |status, msg| {
                assert!(status.contains("src.txt"), "{status}");
                assert_eq!(msg, "feat(F001): Add hello greeting");
                false
            },
        )
        .await
        .unwrap();
        assert!(matches!(declined, ShutdownOutcome::LoggedOnly { .. }));
        let progress = fs::read_to_string(dir.path().join(PROGRESS_REL_PATH)).unwrap();
        assert!(progress.contains("F001 [PASS]"), "{progress}");
        assert_eq!(git::log_oneline(dir.path(), 10).await.unwrap().len(), 1);

        // Approve commit → commits cleanly!
        let committed = finish_session(
            &ctx,
            &outcome,
            SessionEndReason::FeaturePassed,
            &guard,
            CommitPolicy::Prompt,
            |_, _| true,
        )
        .await
        .unwrap();
        assert!(matches!(committed, ShutdownOutcome::Committed { .. }));
        assert!(git::status_short(dir.path()).await.unwrap().is_empty());
        assert_eq!(git::log_oneline(dir.path(), 10).await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn wip_dirty_session_uses_wip_prefix_and_skip_policy_never_commits() {
        let (dir, _trust, ctx, guard) = setup_git_project().await;
        fs::write(dir.path().join("partial.txt"), "halfway\n").unwrap();

        let outcome = SessionFeatureOutcome::default();
        let skipped = finish_session(
            &ctx,
            &outcome,
            SessionEndReason::MaxTurns,
            &guard,
            CommitPolicy::Skip,
            |_, _| panic!("Skip policy must not prompt"),
        )
        .await
        .unwrap();

        match skipped {
            ShutdownOutcome::LoggedOnly {
                suggested_message, ..
            } => {
                assert_eq!(suggested_message, "wip(F001): Add greeting");
            }
            other => panic!("expected LoggedOnly, got {other:?}"),
        }
        let progress = fs::read_to_string(dir.path().join(PROGRESS_REL_PATH)).unwrap();
        assert!(progress.contains("F001 [WIP] (max_turns)"), "{progress}");
        assert_eq!(git::log_oneline(dir.path(), 10).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn gitignored_capy_with_no_tracked_changes_logs_without_failing_commit() {
        let dir = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        let trust = TrustStore::at_path(data.path().join("trusted.json"));

        git_cmd(dir.path(), &["init"]).await;
        git_cmd(dir.path(), &["config", "user.name", "Capy Test"]).await;
        git_cmd(dir.path(), &["config", "user.email", "capy@example.com"]).await;
        fs::write(dir.path().join(".gitignore"), ".capy/\n").unwrap();
        fs::write(dir.path().join("ok"), "1\n").unwrap();
        git_cmd(dir.path(), &["add", "-A"]).await;
        git_cmd(dir.path(), &["commit", "-m", "initial"]).await;

        let f1 = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "cli",
            "Already satisfied",
            vec![],
            vec!["sh".into(), "-c".into(), "test -f ok".into()],
            1,
            None,
        );
        let list = FeatureList::new("demo", vec![f1]);
        save_features_atomic(&dir.path().join(FEATURES_REL_PATH), &list).unwrap();
        let verify = VerifyConfig {
            language: "shell".into(),
            build: vec![],
            test: vec!["sh".into(), "-c".into(), "test -f ok".into()],
            smoke: vec!["sh".into(), "-c".into(), "test -f ok".into()],
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![],
        };
        save_verify_config_atomic(&dir.path().join(VERIFY_REL_PATH), &verify).unwrap();
        let verify_bytes = fs::read(dir.path().join(VERIFY_REL_PATH)).unwrap();
        trust
            .record_trust(dir.path(), &project_trust_hash(&verify_bytes, &list))
            .unwrap();

        let StartupOutcome::Ready(ctx) = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: None,
                handoff_archive_label: None,
                resets_enabled: false,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap() else {
            panic!("expected Ready");
        };
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let outcome = SessionFeatureOutcome {
            passed: true,
            submitted_for_eval: false,
            summary: Some("Already works".into()),
            last_check_output: Some("ok".into()),
            flaky_detected: false,
        };

        // Both AutoCommit and Prompt must succeed with LoggedOnly instead of failing `git commit`.
        let auto_res = finish_session(
            &ctx,
            &outcome,
            SessionEndReason::FeaturePassed,
            &guard,
            CommitPolicy::AutoCommit,
            |_, _| panic!("must not prompt when nothing to commit"),
        )
        .await
        .unwrap();
        assert!(matches!(auto_res, ShutdownOutcome::LoggedOnly { .. }));

        let prompt_res = finish_session(
            &ctx,
            &outcome,
            SessionEndReason::FeaturePassed,
            &guard,
            CommitPolicy::Prompt,
            |_, _| panic!("must not prompt when nothing to commit"),
        )
        .await
        .unwrap();
        assert!(matches!(prompt_res, ShutdownOutcome::LoggedOnly { .. }));
        assert_eq!(git::log_oneline(dir.path(), 10).await.unwrap().len(), 1);
    }
}
