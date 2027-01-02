use capy_core::agent::{Config as AgentConfig, TurnHooks};
use capy_core::config::PermissionsConfig;
use capy_core::context::ContextManager;
use capy_core::message::{Message, ToolCall};
use capy_core::policy::{Decision, Policy};
use capy_core::prompts::Prompts;
use capy_core::provider::{ChatFuture, ChatOptions, Provider, Reply, StreamEvent};
use capy_core::tool::ToolSpec;
use capy_harness::features::{
    FEATURES_REL_PATH, Feature, FeatureId, FeatureList, load_features, save_features_atomic,
};
use capy_harness::features_tool::{FeaturesTool, SessionFeatureOutcome};
use capy_harness::git;
use capy_harness::guard::{ProtectedFiles, protected_write_deny_patterns};
use capy_harness::roles::{
    Role, RoleRegistrySpec, SubAgentSpec, build_contract_proposal_prompt,
    build_contract_review_prompt, build_evaluator_grade_prompt, build_evaluator_policy,
    registry_for_role, run_sub_agent,
};
use capy_harness::sprint::{
    ContractReview, GradeSprintTool, ProposeContractTool, ReviewContractTool, SprintContract,
    SprintPaths, SprintReport, SprintVerdict, SubmitReportTool, VerdictKind,
};
use capy_harness::stub_scan::{compile_stub_patterns, stub_scan};
use capy_harness::verify::{
    DetectedLanguage, VERIFY_REL_PATH, VerifyConfig, save_verify_config_atomic,
};
use capy_tools::PathGuard;
use serde_json::json;
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::TempDir;
use tokio::sync::mpsc;

struct ScriptedProvider {
    model_name: String,
    replies: Mutex<VecDeque<Reply>>,
    seen_prompts: Mutex<Vec<String>>,
}

impl ScriptedProvider {
    fn new(model: &str, replies: Vec<Reply>) -> Self {
        Self {
            model_name: model.to_string(),
            replies: Mutex::new(VecDeque::from(replies)),
            seen_prompts: Mutex::new(Vec::new()),
        }
    }
}

impl Provider for ScriptedProvider {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model(&self) -> &str {
        &self.model_name
    }
    fn endpoint_display(&self) -> &str {
        "scripted://local"
    }
    fn dry_run_request(&self, _messages: &[Message], _tools: &[ToolSpec]) -> serde_json::Value {
        json!({})
    }
    fn chat_stream<'a>(
        &'a self,
        messages: &'a [Message],
        _tools: &'a [ToolSpec],
        _options: ChatOptions<'a>,
        _sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        if let Some(Message::User(u)) = messages.iter().find(|m| matches!(m, Message::User(_))) {
            self.seen_prompts.lock().unwrap().push(u.clone());
        }
        let next = self.replies.lock().unwrap().pop_front().unwrap_or(Reply {
            reasoning: None,
            text: Some("done".into()),
            tool_calls: Vec::new(),
            usage: Some((20, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        });
        Box::pin(async move { Ok(next) })
    }
}

fn tc(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: args.to_string(),
        opaque_metadata: None,
    }
}

async fn init_git_repo(root: &Path) {
    let run = |args: &[&str]| {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        async move {
            let out = capy_tools::exec_in_dir(root, "git", &owned, Duration::from_secs(10))
                .await
                .unwrap();
            assert!(out.success(), "git {owned:?} failed: {}", out.stderr);
        }
    };
    run(&["init"]).await;
    run(&["config", "user.name", "Capy Test"]).await;
    run(&["config", "user.email", "capy@example.com"]).await;
}

#[tokio::test]
async fn role_registries_block_forbidden_tools_with_unknown_tool_at_runtime() {
    let dir = TempDir::new().unwrap();
    let path_guard = PathGuard::default_for(dir.path()).unwrap();
    let protected = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
    let prompts = Prompts::builtin();

    // 1. Planner trying to invoke `bash` and `edit_file` gets `unknown tool` results.
    let planner_reg = registry_for_role(RoleRegistrySpec {
        role: Role::Planner,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 10,
        protected_guard: Arc::clone(&protected),
        evaluator_command_log: None,
        extra_tools: vec![],
        sandbox: None,
    });
    let planner_prov = ScriptedProvider::new(
        "planner-model",
        vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![
                    tc("p1", "bash", json!({"command": "echo hacked"})),
                    tc(
                        "p2",
                        "edit_file",
                        json!({"path": "a.rs", "old_string": "a", "new_string": "b"}),
                    ),
                ],
                usage: Some((10, 5)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: Some("acknowledged".into()),
                tool_calls: vec![],
                usage: Some((10, 5)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ],
    );
    let mut policy = Policy::default();
    let mut cm = ContextManager::default();
    let cfg = AgentConfig {
        max_turns: 4,
        temperature: None,
    };
    let (tx, mut rx) = mpsc::channel(32);
    let (res, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Planner,
                provider: &planner_prov,
                registry: &planner_reg,
                agent_config: &cfg,
                system_prompt: "sys".into(),
                user_prompt: "plan".into(),
            },
            &mut policy,
            &mut cm,
            None,
            tx,
            std::future::pending::<()>(),
            TurnHooks::default(),
        ),
        async move { while rx.recv().await.is_some() {} }
    );
    let tool_errors: Vec<String> = res
        .history
        .iter()
        .filter_map(|m| match m {
            Message::ToolResult {
                content,
                is_error: true,
                ..
            } => Some(content.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(tool_errors.len(), 2, "{tool_errors:?}");
    assert!(
        tool_errors[0].contains("unknown tool bash"),
        "{tool_errors:?}"
    );
    assert!(
        tool_errors[1].contains("unknown tool edit_file"),
        "{tool_errors:?}"
    );

    // 2. Evaluator trying to invoke `write_file` and `edit_file` gets `unknown tool` results.
    let eval_reg = registry_for_role(RoleRegistrySpec {
        role: Role::Evaluator,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 10,
        protected_guard: Arc::clone(&protected),
        evaluator_command_log: None,
        extra_tools: vec![],
        sandbox: None,
    });
    let eval_prov = ScriptedProvider::new(
        "eval-model",
        vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![
                    tc(
                        "e1",
                        "write_file",
                        json!({"path": "hack.rs", "content": "x"}),
                    ),
                    tc(
                        "e2",
                        "edit_file",
                        json!({"path": "a.rs", "old_string": "a", "new_string": "b"}),
                    ),
                ],
                usage: Some((10, 5)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: Some("ok".into()),
                tool_calls: vec![],
                usage: Some((10, 5)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ],
    );
    let (tx2, mut rx2) = mpsc::channel(32);
    let (res2, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Evaluator,
                provider: &eval_prov,
                registry: &eval_reg,
                agent_config: &cfg,
                system_prompt: "sys".into(),
                user_prompt: "eval".into(),
            },
            &mut policy,
            &mut cm,
            None,
            tx2,
            std::future::pending::<()>(),
            TurnHooks::default(),
        ),
        async move { while rx2.recv().await.is_some() {} }
    );
    let eval_errors: Vec<String> = res2
        .history
        .iter()
        .filter_map(|m| match m {
            Message::ToolResult {
                content,
                is_error: true,
                ..
            } => Some(content.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(eval_errors.len(), 2, "{eval_errors:?}");
    assert!(eval_errors[0].contains("unknown tool write_file"));
    assert!(eval_errors[1].contains("unknown tool edit_file"));
}

#[tokio::test]
async fn sprint_contract_negotiation_supports_amendment_and_round2_agreement() {
    let dir = TempDir::new().unwrap();
    let feat = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "core",
        "Parse TCP port from string",
        vec!["Reject invalid port strings".into()],
        vec!["sh".into(), "-c".into(), "test -f ok".into()],
        1,
        Some(5),
    );
    let verify = VerifyConfig {
        language: "shell".into(),
        build: vec![],
        test: vec!["sh".into(), "-c".into(), "test -f ok".into()],
        smoke: vec!["sh".into(), "-c".into(), "test -f ok".into()],
        timeout_secs: Some(5),
        caches: vec![],
        stub_patterns: vec![],
    };
    let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
    let path_guard = PathGuard::default_for(dir.path())
        .unwrap()
        .with_write_denies(&protected_write_deny_patterns())
        .unwrap();
    let prompts = Prompts::builtin();
    let sprint_paths = SprintPaths::allocate(dir.path(), &feat.id).unwrap();

    // Round 1: Generator proposes only happy path; Evaluator requests edge-case criterion.
    let draft1 = Arc::new(Mutex::new(None));
    let stop1 = Arc::new(AtomicBool::new(false));
    let gen_reg1 = registry_for_role(RoleRegistrySpec {
        role: Role::Planner,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 10,
        protected_guard: Arc::clone(&guard),
        evaluator_command_log: None,
        extra_tools: vec![
            ProposeContractTool {
                sprint_paths: sprint_paths.clone(),
                feature_id: feat.id.clone(),
                round: 1,
                guard: Arc::clone(&guard),
                out: Arc::clone(&draft1),
                stop_flag: Arc::clone(&stop1),
            }
            .boxed(),
        ],
        sandbox: None,
    });
    let gen_prov1 = ScriptedProvider::new(
        "gen-local",
        vec![Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![tc(
                "c1",
                "propose_contract",
                json!({
                    "summary": "Parse port",
                    "criteria": [{
                        "id": "C1",
                        "description": "Valid port parses",
                        "check_command": ["sh", "-c", "test -f ok"]
                    }]
                }),
            )],
            usage: Some((15, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        }],
    );
    let mut pol = Policy::default().with_override("propose_contract", Decision::Allow);
    let mut cm = ContextManager::default();
    let cfg = AgentConfig {
        max_turns: 4,
        temperature: None,
    };
    let (tx, mut rx) = mpsc::channel(32);
    let (_, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Generator,
                provider: &gen_prov1,
                registry: &gen_reg1,
                agent_config: &cfg,
                system_prompt: "sys".into(),
                user_prompt: build_contract_proposal_prompt(&feat, &verify, 1, None),
            },
            &mut pol,
            &mut cm,
            None,
            tx,
            std::future::pending::<()>(),
            TurnHooks {
                stop_flag: Some(stop1),
                ..TurnHooks::default()
            },
        ),
        async move { while rx.recv().await.is_some() {} }
    );
    let d1 = draft1.lock().unwrap().clone().expect("draft 1 saved");
    assert!(!d1.agreed);

    // Evaluator requests amendment on Round 1.
    let rev1 = Arc::new(Mutex::new(None));
    let eval_stop1 = Arc::new(AtomicBool::new(false));
    let eval_reg1 = registry_for_role(RoleRegistrySpec {
        role: Role::Planner,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 10,
        protected_guard: Arc::clone(&guard),
        evaluator_command_log: None,
        extra_tools: vec![
            ReviewContractTool {
                sprint_paths: sprint_paths.clone(),
                draft: d1.clone(),
                guard: Arc::clone(&guard),
                out: Arc::clone(&rev1),
                stop_flag: Arc::clone(&eval_stop1),
            }
            .boxed(),
        ],
        sandbox: None,
    });
    let eval_prov1 = ScriptedProvider::new(
        "eval-strong",
        vec![Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![tc(
                "r1",
                "review_contract",
                json!({
                    "accepted": false,
                    "feedback": "Missing invalid-port edge case",
                    "requested_changes": ["Add criterion C2 verifying invalid ports are rejected"]
                }),
            )],
            usage: Some((15, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        }],
    );
    let mut epol = Policy::default().with_override("review_contract", Decision::Allow);
    let (tx2, mut rx2) = mpsc::channel(32);
    let (_, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Evaluator,
                provider: &eval_prov1,
                registry: &eval_reg1,
                agent_config: &cfg,
                system_prompt: "sys".into(),
                user_prompt: build_contract_review_prompt(&feat, &d1),
            },
            &mut epol,
            &mut cm,
            None,
            tx2,
            std::future::pending::<()>(),
            TurnHooks {
                stop_flag: Some(eval_stop1),
                ..TurnHooks::default()
            },
        ),
        async move { while rx2.recv().await.is_some() {} }
    );
    let r1: ContractReview = rev1.lock().unwrap().clone().expect("review 1");
    assert!(!r1.accepted);

    // Round 2: Generator adds C2, Evaluator accepts!
    let draft2 = Arc::new(Mutex::new(None));
    let stop2 = Arc::new(AtomicBool::new(false));
    let gen_reg2 = registry_for_role(RoleRegistrySpec {
        role: Role::Planner,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 10,
        protected_guard: Arc::clone(&guard),
        evaluator_command_log: None,
        extra_tools: vec![
            ProposeContractTool {
                sprint_paths: sprint_paths.clone(),
                feature_id: feat.id.clone(),
                round: 2,
                guard: Arc::clone(&guard),
                out: Arc::clone(&draft2),
                stop_flag: Arc::clone(&stop2),
            }
            .boxed(),
        ],
        sandbox: None,
    });
    let gen_prov2 = ScriptedProvider::new(
        "gen-local",
        vec![Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![tc(
                "c2",
                "propose_contract",
                json!({
                    "summary": "Parse port with validation",
                    "criteria": [
                        { "id": "C1", "description": "Valid port parses", "check_command": ["sh", "-c", "test -f ok"] },
                        { "id": "C2", "description": "Invalid port rejected", "check_command": ["sh", "-c", "test -f ok"] }
                    ]
                }),
            )],
            usage: Some((15, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        }],
    );
    let (tx3, mut rx3) = mpsc::channel(32);
    let (_, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Generator,
                provider: &gen_prov2,
                registry: &gen_reg2,
                agent_config: &cfg,
                system_prompt: "sys".into(),
                user_prompt: build_contract_proposal_prompt(
                    &feat,
                    &verify,
                    2,
                    Some((&r1.feedback, &r1.requested_changes)),
                ),
            },
            &mut pol,
            &mut cm,
            None,
            tx3,
            std::future::pending::<()>(),
            TurnHooks {
                stop_flag: Some(stop2),
                ..TurnHooks::default()
            },
        ),
        async move { while rx3.recv().await.is_some() {} }
    );
    let d2 = draft2.lock().unwrap().clone().expect("draft 2");
    assert_eq!(d2.criteria.len(), 2);

    let rev2 = Arc::new(Mutex::new(None));
    let eval_stop2 = Arc::new(AtomicBool::new(false));
    let eval_reg2 = registry_for_role(RoleRegistrySpec {
        role: Role::Planner,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 10,
        protected_guard: Arc::clone(&guard),
        evaluator_command_log: None,
        extra_tools: vec![
            ReviewContractTool {
                sprint_paths: sprint_paths.clone(),
                draft: d2.clone(),
                guard: Arc::clone(&guard),
                out: Arc::clone(&rev2),
                stop_flag: Arc::clone(&eval_stop2),
            }
            .boxed(),
        ],
        sandbox: None,
    });
    let eval_prov2 = ScriptedProvider::new(
        "eval-strong",
        vec![Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![tc(
                "r2",
                "review_contract",
                json!({
                    "accepted": true,
                    "feedback": "Both happy path and invalid port criteria are solid"
                }),
            )],
            usage: Some((15, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        }],
    );
    let (tx4, mut rx4) = mpsc::channel(32);
    let (_, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Evaluator,
                provider: &eval_prov2,
                registry: &eval_reg2,
                agent_config: &cfg,
                system_prompt: "sys".into(),
                user_prompt: build_contract_review_prompt(&feat, &d2),
            },
            &mut epol,
            &mut cm,
            None,
            tx4,
            std::future::pending::<()>(),
            TurnHooks {
                stop_flag: Some(eval_stop2),
                ..TurnHooks::default()
            },
        ),
        async move { while rx4.recv().await.is_some() {} }
    );
    assert!(rev2.lock().unwrap().as_ref().unwrap().accepted);
    let contract_md = fs::read_to_string(sprint_paths.abs_file("contract.md")).unwrap();
    assert!(contract_md.contains("AGREED"), "{contract_md}");
    assert!(contract_md.contains("`C2`"), "{contract_md}");
}

#[tokio::test]
async fn seeded_stubbed_feature_is_gated_flagged_and_caught_by_evaluator() {
    let dir = TempDir::new().unwrap();
    init_git_repo(dir.path()).await;

    // Seed initial clean repo.
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(
        dir.path().join("src/lib.rs"),
        "pub fn base() -> i32 { 1 }\n",
    )
    .unwrap();
    fs::write(dir.path().join("ok"), "1").unwrap();

    let feat = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "core",
        "Parse port numbers and reject invalid inputs",
        vec!["Reject empty or non-numeric input".into()],
        vec!["sh".into(), "-c".into(), "test -f ok".into()],
        1,
        Some(5),
    );
    let list = FeatureList::new("port-parser", vec![feat.clone()]);
    save_features_atomic(&dir.path().join(FEATURES_REL_PATH), &list).unwrap();
    let mut verify = DetectedLanguage::Rust.default_verify_config(dir.path());
    verify.build = vec![];
    verify.test = vec!["sh".into(), "-c".into(), "test -f ok".into()];
    verify.smoke = vec!["sh".into(), "-c".into(), "test -f ok".into()];
    save_verify_config_atomic(&dir.path().join(VERIFY_REL_PATH), &verify).unwrap();
    git::commit_all(dir.path(), "initial repo").await.unwrap();

    // Generator seeds a stubbed implementation (`todo!()`) while the happy-path marker passes!
    fs::write(
        dir.path().join("src/lib.rs"),
        "pub fn parse_port(s: &str) -> Result<u16, String> {\n    if s == \"8080\" { return Ok(8080); }\n    todo!(\"handle other ports\")\n}\n",
    )
    .unwrap();

    let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
    let path_guard = PathGuard::default_for(dir.path())
        .unwrap()
        .with_write_denies(&protected_write_deny_patterns())
        .unwrap();
    let prompts = Prompts::builtin();
    let sprint_paths = SprintPaths::allocate(dir.path(), &feat.id).unwrap();
    let contract = SprintContract::default_from_feature(&sprint_paths.sprint_id, &feat);
    contract.save(&sprint_paths, &guard).unwrap();

    // 1. With evaluator enabled, `features(mark_passing)` refuses to flip passes=true directly.
    let outcome = Arc::new(Mutex::new(SessionFeatureOutcome::default()));
    let gen_stop = Arc::new(AtomicBool::new(false));
    let ftool = FeaturesTool {
        project_root: dir.path().to_path_buf(),
        verify: verify.clone(),
        active_feature: feat.id.clone(),
        default_timeout: Duration::from_secs(5),
        guard: Arc::clone(&guard),
        outcome: Arc::clone(&outcome),
        stop_flag: Arc::clone(&gen_stop),
        evaluator_enabled: true,
        sandbox: None,
    }
    .boxed();
    let hint = ftool
        .run(json!({"action": "mark_passing", "id": "F001"}))
        .await
        .unwrap();
    assert!(hint.contains("submit_report"), "{hint}");
    assert!(
        !load_features(&dir.path().join(FEATURES_REL_PATH))
            .unwrap()
            .get(&feat.id)
            .unwrap()
            .passes()
    );

    // 2. Generator calls `submit_report`: 2x + smoke pass, report.md written, passes STILL false!
    let report_slot: Arc<Mutex<Option<SprintReport>>> = Arc::new(Mutex::new(None));
    let sub_tool = SubmitReportTool {
        project_root: dir.path().to_path_buf(),
        sprint_paths: sprint_paths.clone(),
        verify: verify.clone(),
        active_feature: feat.clone(),
        round: 1,
        default_timeout: Duration::from_secs(5),
        guard: Arc::clone(&guard),
        outcome: Arc::clone(&outcome),
        out: Arc::clone(&report_slot),
        stop_flag: Arc::clone(&gen_stop),
        sandbox: None,
    }
    .boxed();
    let sub_msg = sub_tool
        .run(json!({"summary": "Implemented parse_port"}))
        .await
        .unwrap();
    assert!(sub_msg.contains("Handing off to Evaluator"), "{sub_msg}");
    assert!(outcome.lock().unwrap().submitted_for_eval);
    assert!(!outcome.lock().unwrap().passed);
    assert!(
        !load_features(&dir.path().join(FEATURES_REL_PATH))
            .unwrap()
            .get(&feat.id)
            .unwrap()
            .passes()
    );

    // 3. Harness runs `stub_scan` on `git::unified_diff` and injects red flag into Evaluator prompt!
    let diff = git::unified_diff(dir.path()).await.unwrap();
    let diff_stat = git::diff_stat(dir.path()).await.unwrap();
    let compiled = compile_stub_patterns(&verify.stub_patterns).unwrap();
    let stub_hits = stub_scan(&diff, &compiled);
    assert_eq!(stub_hits.len(), 1, "{stub_hits:?}");
    assert_eq!(stub_hits[0].file, "src/lib.rs");

    let eval_prompt = build_evaluator_grade_prompt(
        &feat,
        &contract,
        report_slot.lock().unwrap().as_ref(),
        &stub_hits,
        &diff_stat,
        &diff,
        1,
    );
    assert!(
        eval_prompt.contains("AUTOMATIC STUB DETECTION RED FLAGS"),
        "{eval_prompt}"
    );
    assert!(eval_prompt.contains("todo!"), "{eval_prompt}");

    // 4. Evaluator runs `git diff` via `run` (recorded in CommandLogTool), then calls `grade_sprint(fail)`.
    let cmd_log = Arc::new(Mutex::new(Vec::new()));
    let verdict_slot: Arc<Mutex<Option<SprintVerdict>>> = Arc::new(Mutex::new(None));
    let eval_stop = Arc::new(AtomicBool::new(false));
    let eval_reg = registry_for_role(RoleRegistrySpec {
        role: Role::Evaluator,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 10,
        protected_guard: Arc::clone(&guard),
        evaluator_command_log: Some(Arc::clone(&cmd_log)),
        extra_tools: vec![
            GradeSprintTool {
                project_root: dir.path().to_path_buf(),
                sprint_paths: sprint_paths.clone(),
                feature: feat.clone(),
                contract: contract.clone(),
                round: 1,
                stub_flags: vec!["src/lib.rs:3 matched todo!(".into()],
                executed_commands: Arc::clone(&cmd_log),
                guard: Arc::clone(&guard),
                out: Arc::clone(&verdict_slot),
                stop_flag: Arc::clone(&eval_stop),
            }
            .boxed(),
        ],
        sandbox: None,
    });
    let eval_prov = ScriptedProvider::new(
        "claude-sonnet-evaluator",
        vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![tc(
                    "ev1",
                    "run",
                    json!({"program": "git", "args": ["diff", "src/lib.rs"]}),
                )],
                usage: Some((20, 10)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![tc(
                    "ev2",
                    "grade_sprint",
                    json!({
                        "verdict": "fail",
                        "summary": "Caught stubbed todo!() and hardcoded 8080 return in src/lib.rs",
                        "criteria": [
                            {
                                "criterion_id": "C1",
                                "passed": false,
                                "command": "git diff src/lib.rs",
                                "evidence": "Found hardcoded 8080 and todo!(\"handle other ports\")"
                            },
                            {
                                "criterion_id": "C2",
                                "passed": false,
                                "command": "git diff src/lib.rs",
                                "evidence": "Invalid inputs hit todo!() panic instead of clean error"
                            }
                        ]
                    }),
                )],
                usage: Some((20, 10)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ],
    );
    let mut eval_policy =
        build_evaluator_policy(&PermissionsConfig::default(), &verify, &feat, true);
    let mut cm = ContextManager::default();
    let cfg = AgentConfig {
        max_turns: 6,
        temperature: None,
    };
    let (tx, mut rx) = mpsc::channel(32);
    let (_, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Evaluator,
                provider: &eval_prov,
                registry: &eval_reg,
                agent_config: &cfg,
                system_prompt: "sys".into(),
                user_prompt: eval_prompt,
            },
            &mut eval_policy,
            &mut cm,
            None,
            tx,
            std::future::pending::<()>(),
            TurnHooks {
                stop_flag: Some(eval_stop),
                ..TurnHooks::default()
            },
        ),
        async move { while rx.recv().await.is_some() {} }
    );

    let verdict = verdict_slot.lock().unwrap().clone().expect("verdict saved");
    assert_eq!(verdict.verdict, VerdictKind::Fail);
    assert!(sprint_paths.abs_file("feedback.md").is_file());
    assert!(sprint_paths.abs_file("verdict.json").is_file());
    assert!(
        !load_features(&dir.path().join(FEATURES_REL_PATH))
            .unwrap()
            .get(&feat.id)
            .unwrap()
            .passes()
    );
}
