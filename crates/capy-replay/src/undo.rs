use crate::ReplayError;
use crate::checkpoint::{CheckpointManager, CheckpointTarget};
use capy_core::session::{
    self, LoadedSession, SessionEvent, SessionWriter, prompt_rewind_target, read_raw_events,
    resolve_active_timeline, step_rewind_target,
};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoGranularity {
    Prompts,
    Steps,
}

#[derive(Debug, Clone)]
pub struct UndoPlan {
    pub session_id: String,
    pub session_path: PathBuf,
    pub from_step: u32,
    pub to_step: u32,
    pub restore_target: Option<CheckpointTarget>,
    pub external_tools: Vec<String>,
    pub has_manual_edits: bool,
    pub unrecoverable_mutations: bool,
}

impl UndoPlan {
    pub fn needs_confirmation(&self) -> bool {
        (self.restore_target.is_some() && self.has_manual_edits)
            || !self.external_tools.is_empty()
            || self.unrecoverable_mutations
    }

    pub fn warning_message(&self) -> Option<String> {
        let mut lines = Vec::new();
        if self.unrecoverable_mutations {
            lines.push(
                "⚠ rolled-back step(s) modified files, but the target step has no restorable checkpoint; /undo will rewind only the transcript and leave workspace files untouched."
                    .to_string(),
            );
        }
        if self.restore_target.is_some() && self.has_manual_edits {
            lines.push(
                "⚠ manual post-session edits detected in the working tree (a safety checkpoint will be saved before rolling back)."
                    .to_string(),
            );
        }
        if !self.external_tools.is_empty() {
            lines.push(format!(
                "⚠ rolled-back step(s) ran external tool(s) whose side effects filesystem rollback cannot undo:\n  - {}",
                self.external_tools.join("\n  - ")
            ));
        }
        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }
}

pub struct UndoApplied {
    pub loaded: LoadedSession,
    pub from_step: u32,
    pub to_step: u32,
    pub safety_checkpoint: Option<CheckpointTarget>,
    pub restored_files: bool,
    pub external_tools: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct RedoPlan {
    pub session_id: String,
    pub session_path: PathBuf,
    pub from_step: u32,
    pub to_step: u32,
    pub restore_target: Option<CheckpointTarget>,
    pub has_manual_edits: bool,
}

impl RedoPlan {
    pub fn needs_confirmation(&self) -> bool {
        self.restore_target.is_some() && self.has_manual_edits
    }

    pub fn warning_message(&self) -> Option<String> {
        if self.needs_confirmation() {
            Some(
                "⚠ working tree was edited after /undo; /redo will overwrite those edits (a safety checkpoint will be saved first)."
                    .to_string(),
            )
        } else {
            None
        }
    }
}

pub struct RedoApplied {
    pub loaded: LoadedSession,
    pub from_step: u32,
    pub to_step: u32,
    pub restored_files: bool,
}

/// Plans an `/undo` on `session_path` for `count` user prompts (default) or model steps.
pub async fn plan_undo(
    session_path: &Path,
    count: usize,
    granularity: UndoGranularity,
    checkpoints: Option<&CheckpointManager>,
) -> Result<UndoPlan, ReplayError> {
    let (raw, _, _) = read_raw_events(session_path)?;
    let timeline = resolve_active_timeline(&raw);

    let session_id = timeline
        .events
        .iter()
        .find_map(|e| match e {
            SessionEvent::SessionStarted { id, .. } => Some(id.clone()),
            _ => None,
        })
        .unwrap_or_else(|| {
            session_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        });

    let to_step = match granularity {
        UndoGranularity::Prompts => prompt_rewind_target(&timeline.events, count),
        UndoGranularity::Steps => step_rewind_target(&timeline.events, count),
    }
    .ok_or_else(|| ReplayError::Undo("nothing to undo in this session".into()))?;

    let from_step = timeline.active_step;
    let mut external_tools = Vec::new();
    let mut any_mutation_in_range = false;
    for cp in &timeline.checkpoints {
        if cp.step > to_step && cp.step <= from_step {
            any_mutation_in_range = true;
            external_tools.extend(cp.external_tools.iter().cloned());
        }
    }

    let restore_target = if any_mutation_in_range {
        timeline
            .checkpoints
            .iter()
            .filter(|cp| cp.step <= to_step)
            .max_by_key(|cp| cp.step)
            .and_then(CheckpointTarget::from_recorded)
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
            // Latest checkpoint was skipped/unverifiable -> fail closed and confirm.
            None => true,
        }
    } else {
        false
    };

    let unrecoverable_mutations = any_mutation_in_range && restore_target.is_none();

    Ok(UndoPlan {
        session_id,
        session_path: session_path.to_path_buf(),
        from_step,
        to_step,
        restore_target,
        external_tools,
        has_manual_edits,
        unrecoverable_mutations,
    })
}

/// Applies a validated `UndoPlan`: creates a pre-rollback safety checkpoint first,
/// restores workspace files (if any mutating step was rolled back), and appends
/// `SessionEvent::Rewind` (strictly append-only).
pub async fn apply_undo(
    writer: &mut SessionWriter,
    plan: &UndoPlan,
    checkpoints: Option<&CheckpointManager>,
) -> Result<UndoApplied, ReplayError> {
    let mut safety_checkpoint = None;
    let mut restored_files = false;

    if let Some(target) = &plan.restore_target
        && let Some(mgr) = checkpoints
    {
        let created = mgr.create_safety_checkpoint(&plan.session_id).await?;
        if created.is_none() {
            return Err(ReplayError::Checkpoint(
                "cannot safely restore files: safety checkpoint was skipped or disabled".into(),
            ));
        }
        safety_checkpoint = created;
        mgr.restore(target).await?;
        restored_files = true;
    }

    writer.append(&SessionEvent::Rewind {
        to_step: plan.to_step,
        safety_checkpoint: safety_checkpoint.as_ref().map(|t| t.display_label()),
        ts: session::utc_now_rfc3339(),
    })?;

    // Do not persist synthetic `[interrupted]` repair events after an explicit rewind:
    // persisting an `AssistantMessage` bumps `active_step` by 1 (causing repeated
    // `/undo --step 1` to loop forever) and shifts step indices out of sync with
    // checkpoints. `load_session` already repairs `loaded.messages` in memory.
    let loaded = session::load_session(writer.path())?;
    writer.sync_from_loaded(&loaded);

    Ok(UndoApplied {
        to_step: loaded.active_step,
        loaded,
        from_step: plan.from_step,
        safety_checkpoint,
        restored_files,
        external_tools: plan.external_tools.clone(),
    })
}

/// Plans a `/redo` on `session_path` if an undone branch is still available.
pub async fn plan_redo(
    session_path: &Path,
    checkpoints: Option<&CheckpointManager>,
) -> Result<RedoPlan, ReplayError> {
    let (raw, _, _) = read_raw_events(session_path)?;
    let timeline = resolve_active_timeline(&raw);

    let session_id = timeline
        .events
        .iter()
        .find_map(|e| match e {
            SessionEvent::SessionStarted { id, .. } => Some(id.clone()),
            _ => None,
        })
        .unwrap_or_else(|| {
            session_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        });

    let slice = timeline
        .undone_stack
        .last()
        .ok_or_else(|| ReplayError::Undo("nothing to redo".into()))?;

    let restore_target = slice
        .safety_checkpoint
        .as_deref()
        .map(CheckpointTarget::from_serialized);

    let has_manual_edits = if restore_target.is_some()
        && let Some(mgr) = checkpoints
    {
        match timeline
            .checkpoints
            .iter()
            .filter(|cp| cp.step <= timeline.active_step)
            .max_by_key(|cp| cp.step)
            .and_then(CheckpointTarget::from_recorded)
        {
            Some(cur_target) => !mgr.working_tree_matches(&cur_target).await.unwrap_or(false),
            None => true,
        }
    } else {
        false
    };

    Ok(RedoPlan {
        session_id,
        session_path: session_path.to_path_buf(),
        from_step: timeline.active_step,
        to_step: slice.from_step,
        restore_target,
        has_manual_edits,
    })
}

/// Applies a validated `RedoPlan`: restores the pre-undo safety checkpoint and
/// appends `SessionEvent::Redo`.
pub async fn apply_redo(
    writer: &mut SessionWriter,
    plan: &RedoPlan,
    checkpoints: Option<&CheckpointManager>,
) -> Result<RedoApplied, ReplayError> {
    let mut restored_files = false;
    if let Some(target) = &plan.restore_target
        && let Some(mgr) = checkpoints
    {
        let created = mgr.create_safety_checkpoint(&plan.session_id).await?;
        if created.is_none() {
            return Err(ReplayError::Checkpoint(
                "cannot safely restore files: safety checkpoint was skipped or disabled".into(),
            ));
        }
        mgr.restore(target).await?;
        restored_files = true;
    }

    writer.append(&SessionEvent::Redo {
        restored_checkpoint: plan.restore_target.as_ref().map(|t| t.display_label()),
        ts: session::utc_now_rfc3339(),
    })?;

    // Do not persist synthetic `[interrupted]` repair events after an explicit rewind:
    // persisting an `AssistantMessage` bumps `active_step` by 1 (causing repeated
    // `/undo --step 1` to loop forever) and shifts step indices out of sync with
    // checkpoints. `load_session` already repairs `loaded.messages` in memory.
    let loaded = session::load_session(writer.path())?;
    writer.sync_from_loaded(&loaded);

    Ok(RedoApplied {
        to_step: loaded.active_step,
        loaded,
        from_step: plan.from_step,
        restored_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_core::config::{CheckpointBackend, CheckpointsConfig};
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
        fs::write(root.join("app.txt"), "base\n").unwrap();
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
    async fn undo_3_file_editing_turns_warns_on_external_tools_and_redo_restores() {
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
        let mut writer = SessionWriter::create_in(&data_dir, &repo, "qwen3:8b").unwrap();
        let sid = writer.id().to_string();
        let path = writer.path().to_path_buf();

        // Step 0 baseline
        let cp0 = match mgr.create_checkpoint(&sid, "0").await.unwrap() {
            crate::CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            _ => unreachable!(),
        };
        writer
            .append(&SessionEvent::Checkpoint {
                step: 0,
                kind: CheckpointKind::GitRef,
                git_ref: Some(cp0),
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        // 3 user prompts, each editing app.txt + creating turnN.txt; turn 2 also ran bash!
        for turn in 1..=3u32 {
            writer
                .append(&SessionEvent::UserMessage {
                    text: format!("edit {turn}"),
                    ts: session::utc_now_rfc3339(),
                })
                .unwrap();
            writer
                .append(&SessionEvent::AssistantMessage {
                    reasoning: None,
                    text: Some(format!("done {turn}")),
                    tool_calls: Vec::new(),
                    ts: session::utc_now_rfc3339(),
                })
                .unwrap();
            fs::write(repo.join("app.txt"), format!("turn {turn}\n")).unwrap();
            fs::write(
                repo.join(format!("turn{turn}.txt")),
                format!("created {turn}\n"),
            )
            .unwrap();
            let cp = match mgr
                .create_checkpoint(&sid, &turn.to_string())
                .await
                .unwrap()
            {
                crate::CheckpointCreateOutcome::Created {
                    target: CheckpointTarget::GitRef(r),
                    ..
                } => r,
                _ => unreachable!(),
            };
            let ext = if turn == 2 {
                vec!["bash: git push origin main".to_string()]
            } else {
                Vec::new()
            };
            writer
                .append(&SessionEvent::Checkpoint {
                    step: turn,
                    kind: CheckpointKind::GitRef,
                    git_ref: Some(cp),
                    cow_path: None,
                    external_tools: ext,
                    ts: session::utc_now_rfc3339(),
                })
                .unwrap();
        }

        // Undo 3 prompts!
        let plan = plan_undo(&path, 3, UndoGranularity::Prompts, Some(&mgr))
            .await
            .unwrap();
        assert_eq!(plan.from_step, 3);
        assert_eq!(plan.to_step, 0);
        assert!(plan.needs_confirmation());
        let warn = plan.warning_message().unwrap();
        assert!(warn.contains("git push origin main"), "{warn}");

        let applied = apply_undo(&mut writer, &plan, Some(&mgr)).await.unwrap();
        assert!(applied.restored_files);
        assert_eq!(applied.loaded.active_step, 0);
        assert_eq!(fs::read_to_string(repo.join("app.txt")).unwrap(), "base\n");
        assert!(!repo.join("turn1.txt").exists());
        assert!(!repo.join("turn2.txt").exists());
        assert!(!repo.join("turn3.txt").exists());

        // Redo must restore turn 3 files AND conversation!
        let redo_plan = plan_redo(&path, Some(&mgr)).await.unwrap();
        assert_eq!(redo_plan.to_step, 3);
        let redone = apply_redo(&mut writer, &redo_plan, Some(&mgr))
            .await
            .unwrap();
        assert!(redone.restored_files);
        assert_eq!(redone.loaded.active_step, 3);
        assert_eq!(
            fs::read_to_string(repo.join("app.txt")).unwrap(),
            "turn 3\n"
        );
        assert!(repo.join("turn3.txt").exists());
    }

    #[tokio::test]
    async fn undo_fails_closed_when_latest_ref_missing_and_syncs_usage_and_snapshot_at_step_0() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        let data_dir = dir.path().join("data");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);
        fs::write(repo.join("a.txt"), "v0\n").unwrap();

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
        let mut writer = SessionWriter::create_in(&data_dir, &repo, "qwen3:8b").unwrap();
        let sid = writer.id().to_string();
        let path = writer.path().to_path_buf();

        let cp0 = match mgr.create_checkpoint(&sid, "0").await.unwrap() {
            crate::CheckpointCreateOutcome::Created {
                target: CheckpointTarget::GitRef(r),
                ..
            } => r,
            other => panic!("unexpected: {other:?}"),
        };
        writer
            .append(&SessionEvent::UserMessage {
                text: "edit".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        writer.ensure_snapshot("sys", &[]);
        writer
            .append(&SessionEvent::Usage {
                prompt_tokens: 100,
                completion_tokens: 50,
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("done".into()),
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        fs::write(repo.join("a.txt"), "v1\n").unwrap();
        writer
            .append(&SessionEvent::Checkpoint {
                step: 0,
                kind: CheckpointKind::GitRef,
                git_ref: Some(cp0),
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        // Record a missing/pruned latest checkpoint ref -> dirty check must fail CLOSED!
        writer
            .append(&SessionEvent::Checkpoint {
                step: 1,
                kind: CheckpointKind::GitRef,
                git_ref: Some(format!("refs/capy/{sid}/pruned")),
                cow_path: None,
                external_tools: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let plan = plan_undo(&path, 1, UndoGranularity::Prompts, Some(&mgr))
            .await
            .unwrap();
        assert!(
            plan.has_manual_edits && plan.needs_confirmation(),
            "missing latest ref must fail closed and require confirmation"
        );

        // If backend is disabled so safety checkpoint returns None, apply_undo must refuse file restore.
        let off_mgr = CheckpointManager::new(
            &repo,
            &data_dir,
            CheckpointsConfig {
                backend: CheckpointBackend::Off,
                ..CheckpointsConfig::default()
            },
        );
        assert!(
            apply_undo(&mut writer, &plan, Some(&off_mgr))
                .await
                .is_err()
        );

        // Applying undo with working manager resets usage and allows fresh SessionSnapshot re-emission.
        let applied = apply_undo(&mut writer, &plan, Some(&mgr)).await.unwrap();
        assert_eq!(applied.loaded.active_step, 0);
        assert_eq!(writer.current_step(), 0);
        assert_eq!(writer.usage().model_calls, 0);
        assert_eq!(writer.usage().prompt_tokens, 0);

        writer
            .append(&SessionEvent::UserMessage {
                text: "second try".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        writer.ensure_snapshot("sys", &[]);
        let reloaded = session::load_session(&path).unwrap();
        assert_eq!(
            reloaded.system_prompt.as_deref(),
            Some("sys"),
            "SessionSnapshot must be re-emitted after rewind to step 0"
        );
    }

    #[tokio::test]
    async fn step_undo_onto_tool_step_does_not_loop_and_redo_stays_consistent() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        let data_dir = dir.path().join("data");
        fs::create_dir_all(&repo).unwrap();

        let mut writer = SessionWriter::create_in(&data_dir, &repo, "test-model").unwrap();
        let path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "inspect lib".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: None,
                tool_calls: vec![capy_core::message::ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"a.txt"}"#.into(),
                    opaque_metadata: None,
                }],
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::ToolResult {
                call_id: "c1".into(),
                content: "ok".into(),
                is_error: false,
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("Done".into()),
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        // Step-undo 1 lands cleanly on step 1 (no synthetic persisted AssistantMessage bumping it to 2).
        let p1 = plan_undo(&path, 1, UndoGranularity::Steps, None)
            .await
            .unwrap();
        assert_eq!(p1.to_step, 1);
        let a1 = apply_undo(&mut writer, &p1, None).await.unwrap();
        assert_eq!(a1.to_step, 1);
        assert_eq!(a1.loaded.active_step, 1);

        // Redo restores Step 2 cleanly with no duplicate assistant message.
        let rp = plan_redo(&path, None).await.unwrap();
        let ra = apply_redo(&mut writer, &rp, None).await.unwrap();
        assert_eq!(ra.to_step, 2);
        assert_eq!(ra.loaded.active_step, 2);
        assert_eq!(ra.loaded.messages.len(), 4);

        // Two consecutive `/undo --step 1` calls reach step 1 and then step 0 without looping.
        let p_back1 = plan_undo(&path, 1, UndoGranularity::Steps, None)
            .await
            .unwrap();
        let a_back1 = apply_undo(&mut writer, &p_back1, None).await.unwrap();
        assert_eq!(a_back1.to_step, 1);
        let p_back0 = plan_undo(&path, 1, UndoGranularity::Steps, None)
            .await
            .unwrap();
        assert_eq!(p_back0.to_step, 0);
        let a_back0 = apply_undo(&mut writer, &p_back0, None).await.unwrap();
        assert_eq!(a_back0.to_step, 0);
    }
}
