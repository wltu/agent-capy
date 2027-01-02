use crate::ReplayError;
use crate::checkpoint::{CheckpointManager, CheckpointTarget};
use capy_core::session::{
    self, CheckpointKind, ForkOrigin, LoadedSession, SessionEvent, SessionWriter, read_raw_events,
    resolve_active_timeline, step_split_index,
};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ForkPlan {
    pub source_session_id: String,
    pub source_path: PathBuf,
    pub at_step: u32,
    pub max_step: u32,
    pub model: String,
    pub prefix_events: Vec<SessionEvent>,
    pub restore_target: Option<CheckpointTarget>,
    pub has_manual_edits: bool,
}

impl ForkPlan {
    pub fn needs_confirmation(&self) -> bool {
        self.restore_target.is_some() && self.has_manual_edits
    }

    pub fn warning_message(&self) -> Option<String> {
        if self.needs_confirmation() {
            Some(format!(
                "working tree has manual edits since the last checkpoint; restoring files to step {} will overwrite them (a safety checkpoint will be saved first).",
                self.at_step
            ))
        } else {
            None
        }
    }
}

pub struct ForkApplied {
    pub writer: SessionWriter,
    pub loaded: LoadedSession,
    pub safety_checkpoint: Option<CheckpointTarget>,
    pub restored_files: bool,
}

/// Validates that `prefix` does not end mid-tool-call (an `AssistantMessage` with
/// more `tool_calls` than trailing `ToolResult`s).
fn ensure_no_mid_tool_split(prefix: &[SessionEvent], at_step: u32) -> Result<(), ReplayError> {
    let mut trailing_results = 0usize;
    for ev in prefix.iter().rev() {
        match ev {
            SessionEvent::ToolResult { .. } => trailing_results += 1,
            SessionEvent::Usage { .. }
            | SessionEvent::ApprovalRecorded { .. }
            | SessionEvent::Checkpoint { .. }
            | SessionEvent::Handoff { .. }
            | SessionEvent::EarlyWrapUp { .. } => {}
            SessionEvent::AssistantMessage { tool_calls, .. } => {
                if !tool_calls.is_empty() && trailing_results < tool_calls.len() {
                    return Err(ReplayError::Fork(format!(
                        "cannot fork at step {at_step}: step has {} tool call(s) but only {trailing_results} completed result(s)",
                        tool_calls.len()
                    )));
                }
                break;
            }
            _ => break,
        }
    }
    Ok(())
}

/// Plans a `/fork` of `source_path` at `at_step`, validating bounds and tool-call
/// completeness and checking whether restoring files would overwrite manual edits.
pub async fn plan_fork(
    source_path: &Path,
    at_step: u32,
    restore_files: bool,
    model_override: Option<&str>,
    checkpoints: Option<&CheckpointManager>,
) -> Result<ForkPlan, ReplayError> {
    let (raw, _, _) = read_raw_events(source_path)?;
    let timeline = resolve_active_timeline(&raw);

    let mut source_session_id = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let mut model = String::new();
    for ev in &timeline.events {
        match ev {
            SessionEvent::SessionStarted { id, model: m, .. } => {
                source_session_id = id.clone();
                model = m.clone();
            }
            SessionEvent::SessionResumed { model: m, .. } => {
                model = m.clone();
            }
            _ => {}
        }
    }
    if let Some(m) = model_override
        && !m.trim().is_empty()
    {
        model = m.trim().to_string();
    }

    if at_step > timeline.active_step {
        return Err(ReplayError::Fork(format!(
            "step {at_step} is out of range (session {} has {} step(s))",
            session::short_id_str(&source_session_id),
            timeline.active_step
        )));
    }

    let split = step_split_index(&timeline.events, at_step);
    let mut prefix_events = timeline.events[..split].to_vec();
    ensure_no_mid_tool_split(&prefix_events, at_step)?;

    // Preserve a rescued step-0 baseline checkpoint (e.g. after `/undo` to 0 + new prompt)
    // so the forked session can still roll back to step 0 cleanly.
    let prefix_has_step0 = prefix_events.iter().any(|ev| {
        matches!(
            ev,
            SessionEvent::Checkpoint {
                step: 0,
                git_ref,
                cow_path,
                ..
            } if git_ref.is_some() || cow_path.is_some()
        )
    });
    if !prefix_has_step0
        && let Some(cp0) = timeline
            .checkpoints
            .iter()
            .find(|cp| cp.step == 0 && (cp.git_ref.is_some() || cp.cow_path.is_some()))
    {
        let kind = if cp0.git_ref.is_some() {
            CheckpointKind::GitRef
        } else {
            CheckpointKind::Cow
        };
        let insert_at = prefix_events
            .iter()
            .position(|e| !matches!(e, SessionEvent::SessionStarted { .. }))
            .unwrap_or(prefix_events.len());
        prefix_events.insert(
            insert_at,
            SessionEvent::Checkpoint {
                step: 0,
                kind,
                git_ref: cp0.git_ref.clone(),
                cow_path: cp0.cow_path.clone(),
                external_tools: cp0.external_tools.clone(),
                ts: session::utc_now_rfc3339(),
            },
        );
    }

    let any_mutation_after = timeline.checkpoints.iter().any(|cp| cp.step > at_step);
    let restore_target = if restore_files {
        let target = timeline
            .checkpoints
            .iter()
            .filter(|cp| cp.step <= at_step)
            .max_by_key(|cp| cp.step)
            .and_then(CheckpointTarget::from_recorded);
        if target.is_none() && any_mutation_after {
            return Err(ReplayError::Fork(format!(
                "cannot restore files for step {at_step}: no restorable checkpoint exists (checkpoint was skipped or disabled)"
            )));
        }
        target
    } else {
        None
    };

    let has_manual_edits = if restore_target.is_some()
        && let Some(mgr) = checkpoints
    {
        match timeline
            .checkpoints
            .iter()
            .max_by_key(|cp| cp.step)
            .and_then(CheckpointTarget::from_recorded)
        {
            Some(latest_target) => !mgr
                .working_tree_matches(&latest_target)
                .await
                .unwrap_or(false),
            None => true,
        }
    } else {
        false
    };

    Ok(ForkPlan {
        source_session_id,
        source_path: source_path.to_path_buf(),
        at_step,
        max_step: timeline.active_step,
        model,
        prefix_events,
        restore_target,
        has_manual_edits,
    })
}

/// Applies a validated `ForkPlan`: takes a pre-rollback safety checkpoint and restores
/// files when requested, then creates an independent forked session JSONL carrying
/// `forked_from` lineage.
pub async fn apply_fork(
    data_dir: &Path,
    project_root: &Path,
    plan: &ForkPlan,
    checkpoints: Option<&CheckpointManager>,
) -> Result<ForkApplied, ReplayError> {
    let mut safety_checkpoint = None;
    let mut restored_files = false;

    if let Some(target) = &plan.restore_target
        && let Some(mgr) = checkpoints
    {
        let created = mgr
            .create_safety_checkpoint(&plan.source_session_id)
            .await?;
        if created.is_none() {
            return Err(ReplayError::Checkpoint(
                "cannot safely restore files: safety checkpoint was skipped or disabled".into(),
            ));
        }
        safety_checkpoint = created;
        mgr.restore(target).await?;
        restored_files = true;
    }

    let origin = ForkOrigin {
        session_id: plan.source_session_id.clone(),
        step: plan.at_step,
    };
    let mut writer = SessionWriter::create_fork_in(
        data_dir,
        project_root,
        &plan.model,
        origin,
        &plan.prefix_events,
    )?;
    let loaded = session::load_session(writer.path())?;
    writer.sync_from_loaded(&loaded);

    Ok(ForkApplied {
        writer,
        loaded,
        safety_checkpoint,
        restored_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_core::config::{CheckpointBackend, CheckpointsConfig};
    use capy_core::message::ToolCall;
    use capy_core::session::CheckpointKind;
    use std::fs;
    use std::process::Command as StdCommand;
    use tempfile::TempDir;

    fn init_git_repo(root: &Path) {
        for args in [
            &["init", "-q"][..],
            &["config", "user.name", "tester"][..],
            &["config", "user.email", "tester@local"][..],
        ] {
            assert!(
                StdCommand::new("git")
                    .current_dir(root)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::write(root.join("file.txt"), "v0\n").unwrap();
        assert!(
            StdCommand::new("git")
                .current_dir(root)
                .args(["add", "-A"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            StdCommand::new("git")
                .current_dir(root)
                .args(["commit", "-q", "-m", "init"])
                .status()
                .unwrap()
                .success()
        );
    }

    #[tokio::test]
    async fn fork_at_step_branches_transcript_restores_files_and_rejects_bad_steps() {
        let dir = TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);

        let mgr = CheckpointManager::new(
            &repo,
            &data_dir,
            CheckpointsConfig {
                backend: CheckpointBackend::Git,
                ..CheckpointsConfig::default()
            },
        );

        let mut parent = SessionWriter::create_in(&data_dir, &repo, "qwen3:8b").unwrap();
        let parent_id = parent.id().to_string();
        let parent_path = parent.path().to_path_buf();

        // Step 0 baseline
        let cp0 = mgr.create_checkpoint(&parent_id, "0").await.unwrap();
        let cp0_ref = match cp0 {
            crate::CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            _ => unreachable!(),
        };
        parent
            .append(&SessionEvent::Checkpoint {
                step: 0,
                kind: CheckpointKind::GitRef,
                git_ref: Some(cp0_ref),
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        // Step 1: edit file.txt -> v1
        parent
            .append(&SessionEvent::UserMessage {
                text: "write v1".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("wrote v1".into()),
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        fs::write(repo.join("file.txt"), "v1\n").unwrap();
        let cp1 = mgr.create_checkpoint(&parent_id, "1").await.unwrap();
        let cp1_ref = match cp1 {
            crate::CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            _ => unreachable!(),
        };
        parent
            .append(&SessionEvent::Checkpoint {
                step: 1,
                kind: CheckpointKind::GitRef,
                git_ref: Some(cp1_ref),
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        // Step 2: edit file.txt -> v2
        parent
            .append(&SessionEvent::UserMessage {
                text: "write v2".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("wrote v2".into()),
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        fs::write(repo.join("file.txt"), "v2\n").unwrap();
        let cp2 = mgr.create_checkpoint(&parent_id, "2").await.unwrap();
        let cp2_ref = match cp2 {
            crate::CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            _ => unreachable!(),
        };
        parent
            .append(&SessionEvent::Checkpoint {
                step: 2,
                kind: CheckpointKind::GitRef,
                git_ref: Some(cp2_ref),
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        drop(parent);

        // Out-of-bounds step must fail cleanly.
        assert!(
            plan_fork(&parent_path, 5, true, None, Some(&mgr))
                .await
                .is_err()
        );

        // Fork at step 1 with a different model and restore files!
        let plan = plan_fork(&parent_path, 1, true, Some("claude-sonnet"), Some(&mgr))
            .await
            .unwrap();
        assert!(!plan.needs_confirmation());
        let applied = apply_fork(&data_dir, &repo, &plan, Some(&mgr))
            .await
            .unwrap();
        assert!(applied.restored_files);
        assert!(applied.safety_checkpoint.is_some());
        assert_eq!(applied.loaded.active_step, 1);
        assert_eq!(applied.loaded.model.as_deref(), Some("claude-sonnet"));
        assert_eq!(
            applied.loaded.forked_from,
            Some(ForkOrigin {
                session_id: parent_id.clone(),
                step: 1
            })
        );
        // Working tree restored to v1!
        assert_eq!(fs::read_to_string(repo.join("file.txt")).unwrap(), "v1\n");
        // Parent transcript untouched (still at step 2)!
        assert_eq!(session::load_session(&parent_path).unwrap().active_step, 2);

        // Incomplete mid-tool-call step must be refused!
        let mut broken = SessionWriter::create_in(&data_dir, &repo, "qwen3:8b").unwrap();
        let broken_path = broken.path().to_path_buf();
        broken
            .append(&SessionEvent::UserMessage {
                text: "run".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        broken
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "write_file".into(),
                    arguments: "{}".into(),
                    opaque_metadata: None,
                }],
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        drop(broken);
        let err = plan_fork(&broken_path, 1, false, None, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("tool call"), "{err}");
    }

    #[tokio::test]
    async fn fork_with_model_override_ignores_old_session_resumed_and_preserves_rescued_step0() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        let data_dir = dir.path().join("data");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);
        fs::write(repo.join("f.txt"), "v0\n").unwrap();

        let mgr = CheckpointManager::new(
            &repo,
            &data_dir,
            CheckpointsConfig {
                backend: CheckpointBackend::Git,
                max_untracked_mb: 500,
                ttl_days: 30,
                record_full_requests: false,
            },
        );
        let mut parent = SessionWriter::create_in(&data_dir, &repo, "old-model").unwrap();
        let parent_id = parent.id().to_string();
        let parent_path = parent.path().to_path_buf();

        let cp0 = match mgr.create_checkpoint(&parent_id, "0").await.unwrap() {
            crate::CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            other => panic!("unexpected: {other:?}"),
        };
        // Step 1 with step-0 checkpoint, then rewind to 0 (rescuing cp0), then a resumed session + new step 1.
        parent
            .append(&SessionEvent::UserMessage {
                text: "first".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("a1".into()),
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::Checkpoint {
                step: 0,
                kind: CheckpointKind::GitRef,
                git_ref: Some(cp0.clone()),
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::Rewind {
                to_step: 0,
                safety_checkpoint: None,
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::SessionResumed {
                model: "resumed-old-model".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::UserMessage {
                text: "retry".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        parent
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("a2".into()),
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        drop(parent);

        let plan = plan_fork(&parent_path, 1, false, Some("new-model"), None)
            .await
            .unwrap();
        let applied = apply_fork(&data_dir, &repo, &plan, None).await.unwrap();
        assert_eq!(
            applied.loaded.model.as_deref(),
            Some("new-model"),
            "old SessionResumed must not overwrite forked model"
        );
        assert!(
            applied
                .loaded
                .checkpoints
                .iter()
                .any(|cp| cp.step == 0 && cp.git_ref.as_deref() == Some(cp0.as_str())),
            "rescued step-0 checkpoint must carry over into fork"
        );
    }

    #[tokio::test]
    async fn rewinding_parent_does_not_overwrite_forked_step_checkpoint_and_skipped_step0_locks() {
        use crate::checkpoint::AgentCheckpointHook;
        use capy_core::agent::CheckpointHook;

        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        let data_dir = dir.path().join("data");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);
        fs::write(repo.join("a.txt"), "v0\n").unwrap();

        let mgr = CheckpointManager::new(&repo, &data_dir, CheckpointsConfig::default());
        let mut hook = AgentCheckpointHook::new(mgr.clone());

        let mut parent = SessionWriter::create_in(&data_dir, &repo, "m1").unwrap();
        let sid = parent.id().to_string();

        // Step 1 creates a checkpoint with `"v1\n"`.
        fs::write(repo.join("a.txt"), "v1\n").unwrap();
        let ev1 = hook.after_mutating_step(&sid, 1, &[]).await.unwrap();
        let ref1 = match &ev1 {
            SessionEvent::Checkpoint { git_ref, .. } => git_ref.clone().unwrap(),
            other => panic!("expected checkpoint, got {other:?}"),
        };

        // Rewinding parent and running a new step 1 must allocate a distinct ref (never overwriting ref1).
        fs::write(repo.join("a.txt"), "v1-alt\n").unwrap();
        let ev1_alt = hook.after_mutating_step(&sid, 1, &[]).await.unwrap();
        let ref1_alt = match &ev1_alt {
            SessionEvent::Checkpoint { git_ref, .. } => git_ref.clone().unwrap(),
            other => panic!("expected checkpoint, got {other:?}"),
        };
        assert_ne!(ref1, ref1_alt, "step checkpoints must use unique refs");

        // Restoring ref1 still yields `"v1\n"` (forked child's checkpoint is intact).
        mgr.restore(&CheckpointTarget::GitRef(ref1)).await.unwrap();
        assert_eq!(fs::read_to_string(repo.join("a.txt")).unwrap(), "v1\n");

        // Skipped step-0 checkpoint marks `has_step0_checkpoint = true` so later turns do not
        // record a post-mutation workspace as step 0.
        parent
            .append(&SessionEvent::Checkpoint {
                step: 0,
                kind: CheckpointKind::Skipped,
                git_ref: None,
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        assert!(parent.has_step0_checkpoint());
        let loaded = session::load_session(parent.path()).unwrap();
        parent.sync_from_loaded(&loaded);
        assert!(parent.has_step0_checkpoint());
    }
}
