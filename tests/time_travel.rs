use capy_core::agent::{self, AgentEvent, ApprovalDecision, TurnOutcome};
use capy_core::config::{CheckpointBackend, CheckpointsConfig};
use capy_core::context::ContextManager;
use capy_core::message::{Message, ToolCall};
use capy_core::policy::Policy;
use capy_core::provider::{ChatFuture, ChatOptions, Provider, Reply, StreamEvent};
use capy_core::session::{self, ForkOrigin, SessionEvent, SessionWriter};
use capy_core::tool::{Registry, ToolSpec};
use capy_replay::{
    AgentCheckpointHook, CheckpointManager, CowCheckpointStore, DivergenceKind, ReplayOptions,
    ReplayOverrides, UndoGranularity, apply_fork, apply_redo, apply_undo,
    copy_workspace_entries_naive, plan_fork, plan_redo, plan_undo, replay_transcript,
};
use capy_tools::{BashTool, EditFileTool, PathGuard, ReadFileTool, WriteFileTool};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tokio::sync::mpsc;

struct ScriptedProvider {
    model: String,
    replies: Mutex<VecDeque<Reply>>,
}

impl ScriptedProvider {
    fn new(model: impl Into<String>, replies: Vec<Reply>) -> Self {
        Self {
            model: model.into(),
            replies: Mutex::new(VecDeque::from(replies)),
        }
    }
}

impl Provider for ScriptedProvider {
    fn name(&self) -> &str {
        "scripted"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn endpoint_display(&self) -> &str {
        "mock://scripted"
    }

    fn chat_stream<'a>(
        &'a self,
        _messages: &'a [Message],
        _tools: &'a [ToolSpec],
        _options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        let reply = self
            .replies
            .lock()
            .expect("scripted provider lock")
            .pop_front()
            .expect("scripted reply available");
        Box::pin(async move {
            if let Some(tx) = sink {
                if let Some(text) = &reply.text
                    && !text.is_empty()
                {
                    let _ = tx.send(StreamEvent::Text(text.clone())).await;
                }
                for tc in &reply.tool_calls {
                    let _ = tx
                        .send(StreamEvent::ToolCallStarted {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                        })
                        .await;
                }
            }
            Ok(reply)
        })
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> serde_json::Value {
        serde_json::json!({ "messages": messages, "tools": tools })
    }
}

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
    };
    run(&["init", "-q"]);
    fs::write(root.join(".gitignore"), "target/\n").unwrap();
    fs::write(root.join("notes.txt"), "line 0\n").unwrap();
    run(&["add", "-A"]);
    run(&["commit", "-q", "-m", "init"]);
}

fn git_stdout(root: &Path, args: &[&str]) -> String {
    let out = StdCommand::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .expect("git command");
    assert!(out.status.success(), "git {:?} failed", args);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn build_workspace_registry(root: &Path) -> Registry {
    let guard = PathGuard::default_for(root).unwrap();
    let mut registry = Registry::new();
    registry.register(ReadFileTool::boxed_with_description(
        guard.clone(),
        "Read a file",
    ));
    registry.register(WriteFileTool::boxed_with_description(
        guard.clone(),
        "Write a file",
    ));
    registry.register(EditFileTool::boxed_with_description(guard, "Edit a file"));
    registry.register(BashTool::boxed_with_description(
        Duration::from_secs(10),
        "Run shell command",
    ));
    registry
}

#[allow(clippy::too_many_arguments)]
async fn run_prompt_with_checkpoints(
    provider: &dyn Provider,
    registry: &Registry,
    policy: &mut Policy,
    history: &mut Vec<Message>,
    writer: &mut SessionWriter,
    context: &mut ContextManager,
    cp_mgr: CheckpointManager,
    prompt: &str,
) {
    history.push(Message::User(prompt.to_string()));
    writer
        .append(&SessionEvent::UserMessage {
            text: prompt.to_string(),
            ts: session::utc_now_rfc3339(),
        })
        .unwrap();

    let (tx, mut rx) = mpsc::channel(64);
    let approver = tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::ApprovalNeeded { respond, .. } = ev {
                let _ = respond.send(ApprovalDecision::Approve);
            }
        }
    });

    let cfg = agent::Config {
        max_turns: 30,
        temperature: Some(0.0),
    };
    let mut cp_hook = AgentCheckpointHook::new(cp_mgr);
    let outcome = agent::run_cancellable_with_hooks(
        agent::Runtime {
            provider,
            config: &cfg,
            registry,
        },
        agent::TurnState {
            policy,
            history,
            session: Some(writer),
            context,
        },
        tx,
        std::future::pending::<()>(),
        agent::TurnHooks {
            checkpoint_hook: Some(&mut cp_hook),
            ..agent::TurnHooks::default()
        },
    )
    .await;
    let _ = approver.await;
    assert!(
        matches!(outcome, TurnOutcome::Completed(Ok(()))),
        "unexpected outcome: {outcome:?}"
    );
}

#[tokio::test]
async fn committed_legacy_v1_fixture_replays_in_default_and_flags_missing_metadata_in_strict() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/replays/legacy_v1_multiturn.jsonl");
    assert!(fixture.is_file(), "missing fixture {}", fixture.display());

    let report = replay_transcript(&fixture, ReplayOptions::default())
        .await
        .unwrap();
    assert!(report.matched, "{}", report.format_summary());
    assert_eq!(report.steps_replayed, 4);
    assert!(
        report.elapsed_ms < 500,
        "replay should be fast, took {} ms",
        report.elapsed_ms
    );

    let strict = replay_transcript(
        &fixture,
        ReplayOptions {
            strict: true,
            overrides: ReplayOverrides::default(),
        },
    )
    .await
    .unwrap();
    assert!(!strict.matched);
    assert_eq!(strict.divergences[0].kind, DivergenceKind::MissingMetadata);
}

#[tokio::test]
async fn committed_twenty_step_fixture_replays_strictly_offline_and_detects_divergence() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/replays/twenty_step_session.jsonl");
    assert!(fixture.is_file(), "missing fixture {}", fixture.display());

    let report = replay_transcript(
        &fixture,
        ReplayOptions {
            strict: true,
            overrides: ReplayOverrides::default(),
        },
    )
    .await
    .unwrap();
    assert!(report.matched, "{}", report.format_summary());
    assert!(
        report.steps_replayed >= 20,
        "expected >= 20 steps, got {}",
        report.steps_replayed
    );
    assert!(
        report.elapsed_ms < 500,
        "expected fast offline replay, took {} ms",
        report.elapsed_ms
    );

    // Deliberate 1-line harness prompt change must pinpoint step 1 with a unified diff.
    let diverged = replay_transcript(
        &fixture,
        ReplayOptions {
            strict: true,
            overrides: ReplayOverrides {
                system_prompt: Some("You are capy in /workspace/replay-fixture (MUTATED).".into()),
                ..ReplayOverrides::default()
            },
        },
    )
    .await
    .unwrap();
    assert!(!diverged.matched);
    assert_eq!(diverged.divergences[0].step, 1);
    assert_eq!(
        diverged.divergences[0].kind,
        DivergenceKind::RequestMismatch
    );
    assert!(diverged.divergences[0].unified_diff.contains("MUTATED"));
}

#[tokio::test]
async fn gate_ng1_end_to_end_20_step_replay_fork_undo_redo_and_git_hygiene() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    let repo = dir.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    init_git_repo(&repo);

    // Pre-existing staged file & ignored artifact that must NEVER be touched!
    fs::write(repo.join("staged_by_user.txt"), "keep staged\n").unwrap();
    git_stdout(&repo, &["add", "staged_by_user.txt"]);
    fs::create_dir_all(repo.join("target")).unwrap();
    fs::write(repo.join("target/cache.dat"), "ignored build cache").unwrap();

    let cached_before = git_stdout(&repo, &["diff", "--cached"]);
    let branches_before = git_stdout(&repo, &["branch", "--all"]);
    let stash_before = git_stdout(&repo, &["stash", "list"]);

    let registry = build_workspace_registry(&repo);
    let cp_mgr = CheckpointManager::new(
        &repo,
        &data_dir,
        CheckpointsConfig {
            backend: CheckpointBackend::Git,
            ..CheckpointsConfig::default()
        },
    );

    // Build a 10-prompt, 20-step session (each prompt: 1 tool step + 1 final answer step = 2 steps).
    // Prompt 9 runs `bash` (External) to verify irreversible-action warnings!
    let mut replies = Vec::new();
    for i in 1..=10u32 {
        let tc = if i == 9 {
            ToolCall {
                id: format!("c{i}"),
                name: "bash".into(),
                arguments: serde_json::json!({ "command": "echo external-side-effect" })
                    .to_string(),
                opaque_metadata: None,
            }
        } else {
            ToolCall {
                id: format!("c{i}"),
                name: "write_file".into(),
                arguments: serde_json::json!({
                    "path": format!("step_{i}.txt"),
                    "content": format!("content from prompt {i}\n")
                })
                .to_string(),
                opaque_metadata: None,
            }
        };
        replies.push(Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![tc],
            usage: Some((100 + i * 10, 20)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        });
        replies.push(Reply {
            reasoning: None,
            text: Some(format!("Completed prompt {i}.")),
            tool_calls: Vec::new(),
            usage: Some((130 + i * 10, 15)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        });
    }

    let provider = ScriptedProvider::new("qwen3:8b", replies);
    let mut writer = SessionWriter::create_in(&data_dir, &repo, "qwen3:8b").unwrap();
    let parent_id = writer.id().to_string();
    let session_path = writer.path().to_path_buf();
    let sys_prompt = format!("You are capy in {}.", repo.display());
    let mut history = vec![Message::System(sys_prompt.clone())];
    let mut policy = Policy::default();
    let mut context = ContextManager::default();

    for i in 1..=10u32 {
        run_prompt_with_checkpoints(
            &provider,
            &registry,
            &mut policy,
            &mut history,
            &mut writer,
            &mut context,
            cp_mgr.clone(),
            &format!("perform step {i}"),
        )
        .await;
    }

    assert_eq!(writer.current_step(), 20);
    assert!(repo.join("step_10.txt").exists());
    // Git hygiene after 10 checkpoints:
    assert_eq!(git_stdout(&repo, &["diff", "--cached"]), cached_before);
    assert_eq!(git_stdout(&repo, &["branch", "--all"]), branches_before);
    assert_eq!(git_stdout(&repo, &["stash", "list"]), stash_before);

    // Check 1: Offline strict replay of the full 20-step recorded session (< 100ms, 0 API/tool side effects).
    let replay_ok = replay_transcript(
        &session_path,
        ReplayOptions {
            strict: true,
            overrides: ReplayOverrides::default(),
        },
    )
    .await
    .unwrap();
    assert!(replay_ok.matched, "{}", replay_ok.format_summary());
    assert_eq!(replay_ok.steps_replayed, 20);

    // Deliberate tool-spec change catches exact step 1 divergence.
    let mut mutated_specs = registry.specs();
    mutated_specs[0].description = "MUTATED tool description".into();
    let replay_diff = replay_transcript(
        &session_path,
        ReplayOptions {
            strict: true,
            overrides: ReplayOverrides {
                tool_specs: Some(mutated_specs),
                ..ReplayOverrides::default()
            },
        },
    )
    .await
    .unwrap();
    assert!(!replay_diff.matched);
    assert_eq!(replay_diff.divergences[0].step, 1);
    assert!(replay_diff.divergences[0].field.contains("tools"));
    assert!(replay_diff.divergences[0].unified_diff.contains("MUTATED"));

    // Check 3 & 4: /undo 3 prompts (prompts 8, 9 [bash!], 10 -> rolls back steps 20 -> 14).
    let undo_plan = plan_undo(&session_path, 3, UndoGranularity::Prompts, Some(&cp_mgr))
        .await
        .unwrap();
    assert_eq!(undo_plan.from_step, 20);
    assert_eq!(undo_plan.to_step, 14);
    assert!(undo_plan.needs_confirmation());
    let warn = undo_plan.warning_message().unwrap();
    assert!(
        warn.contains("echo external-side-effect"),
        "expected bash command in warning, got: {warn}"
    );

    let undone = apply_undo(&mut writer, &undo_plan, Some(&cp_mgr))
        .await
        .unwrap();
    assert!(undone.restored_files);
    assert_eq!(undone.loaded.active_step, 14);
    assert!(repo.join("step_7.txt").exists());
    assert!(!repo.join("step_8.txt").exists());
    assert!(!repo.join("step_10.txt").exists());
    assert_eq!(
        fs::read_to_string(repo.join("target/cache.dat")).unwrap(),
        "ignored build cache"
    );
    assert_eq!(git_stdout(&repo, &["diff", "--cached"]), cached_before);
    assert_eq!(git_stdout(&repo, &["branch", "--all"]), branches_before);
    assert_eq!(git_stdout(&repo, &["stash", "list"]), stash_before);

    // /redo restores prompt 8..10 files and active_step 20!
    let redo_plan = plan_redo(&session_path, Some(&cp_mgr)).await.unwrap();
    let redone = apply_redo(&mut writer, &redo_plan, Some(&cp_mgr))
        .await
        .unwrap();
    assert!(redone.restored_files);
    assert_eq!(redone.loaded.active_step, 20);
    assert!(repo.join("step_10.txt").exists());

    // Check 2: /fork at step 6 (after prompt 3), restoring files to step 6 and running forward with a different model!
    let fork_plan = plan_fork(
        &session_path,
        6,
        true,
        Some("claude-sonnet-4-6"),
        Some(&cp_mgr),
    )
    .await
    .unwrap();
    let forked = apply_fork(&data_dir, &repo, &fork_plan, Some(&cp_mgr))
        .await
        .unwrap();
    assert!(forked.restored_files);
    assert_eq!(forked.loaded.active_step, 6);
    assert_eq!(forked.loaded.model.as_deref(), Some("claude-sonnet-4-6"));
    assert_eq!(
        forked.loaded.forked_from,
        Some(ForkOrigin {
            session_id: parent_id,
            step: 6
        })
    );
    assert!(repo.join("step_3.txt").exists());
    assert!(!repo.join("step_4.txt").exists());
    assert!(!repo.join("step_10.txt").exists());

    // Run a new prompt forward on the forked session with the alternate model!
    let alt_provider = ScriptedProvider::new(
        "claude-sonnet-4-6",
        vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "alt_1".into(),
                    name: "write_file".into(),
                    arguments: serde_json::json!({
                        "path": "fork_branch.txt",
                        "content": "from forked branch\n"
                    })
                    .to_string(),
                    opaque_metadata: None,
                }],
                usage: Some((200, 30)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: Some("Wrote fork_branch.txt on alternate branch.".into()),
                tool_calls: Vec::new(),
                usage: Some((240, 20)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ],
    );
    let mut fork_writer = forked.writer;
    let mut fork_history = vec![Message::System(sys_prompt)];
    fork_history.extend(forked.loaded.messages);
    let mut fork_policy = Policy::default();
    let mut fork_ctx = ContextManager::default();
    run_prompt_with_checkpoints(
        &alt_provider,
        &registry,
        &mut fork_policy,
        &mut fork_history,
        &mut fork_writer,
        &mut fork_ctx,
        cp_mgr.clone(),
        "try alternate approach",
    )
    .await;
    assert!(repo.join("fork_branch.txt").exists());
    assert_eq!(fork_writer.current_step(), 8);
    // Parent transcript remains untouched at step 20!
    assert_eq!(
        session::load_session(&session_path).unwrap().active_step,
        20
    );
}

#[test]
fn cow_checkpoint_benchmark_vs_naive_copy_on_real_tree() {
    let dir = TempDir::new().unwrap();
    let project = dir.path().join("bench_repo");
    let data = dir.path().join("data");
    let naive_dst = dir.path().join("naive_copy");

    // Populate a realistic tree with substantial file data (64 files x 1 MB = 64 MB across 8 dirs)
    // so per-file APFS `clonefile(2)` extent cloning measurably beats naive byte-copying.
    let payload = "fn sample_code() -> usize { 42 }\n".repeat(32_768);
    for d in 0..8 {
        let sub = project.join(format!("src/mod_{d:02}"));
        fs::create_dir_all(&sub).unwrap();
        for f in 0..8 {
            fs::write(sub.join(format!("file_{f:02}.rs")), &payload).unwrap();
        }
    }

    let store = CowCheckpointStore::new(&project, &data);

    let t_cow = Instant::now();
    let outcome = store.create("bench-session", "0").unwrap();
    let cow_elapsed = t_cow.elapsed();

    let (snap_dir, used_cow) = match outcome {
        capy_replay::CheckpointCreateOutcome::Created {
            target: capy_replay::CheckpointTarget::CowDir(p),
            used_cow_clone,
        } => (p, used_cow_clone),
        other => panic!("unexpected CoW outcome: {other:?}"),
    };

    let t_naive = Instant::now();
    copy_workspace_entries_naive(&project, &naive_dst).unwrap();
    let naive_elapsed = t_naive.elapsed();

    eprintln!(
        "CoW checkpoint (used_cow={used_cow}) took {:?} vs naive recursive copy {:?} on 64 x 1 MB files",
        cow_elapsed, naive_elapsed
    );

    // Isolation check: modifying original file never mutates snapshot.
    fs::write(project.join("src/mod_00/file_00.rs"), "// mutated\n").unwrap();
    assert_eq!(
        fs::read_to_string(snap_dir.join("src/mod_00/file_00.rs")).unwrap(),
        payload
    );

    // On macOS APFS, `clonefile` must succeed with CoW and be dramatically faster than naive copy.
    #[cfg(target_os = "macos")]
    {
        assert!(used_cow, "expected APFS clonefile CoW clone on macOS");
        assert!(
            cow_elapsed < naive_elapsed,
            "expected CoW ({cow_elapsed:?}) < naive copy ({naive_elapsed:?})"
        );
    }
}
