use crate::features::Feature;
use crate::guard::{GuardedTool, ProtectedFiles};
use crate::sprint::{CommandLogTool, SprintContract, SprintReport};
use crate::stub_scan::{StubMatch, format_stub_warnings};
use crate::verify::VerifyConfig;
use capy_core::agent::{self, AgentEvent, TurnHooks, TurnOutcome};
use capy_core::config::{PermissionsConfig, RoleKind};
use capy_core::context::ContextManager;
use capy_core::message::Message;
use capy_core::policy::{Decision, Policy};
use capy_core::prompts::Prompts;
use capy_core::provider::Provider;
use capy_core::sandbox::SandboxRuntime;
use capy_core::session::{SessionEvent, SessionWriter, utc_now_rfc3339};
use capy_core::tool::{Registry, Tool};
use capy_tools::{
    BackgroundJobManager, BashJobTool, BashTool, EditFileTool, GlobTool, GrepTool, PathGuard,
    ReadFileTool, RunTool, TodoWriteTool, WriteFileTool,
};
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

pub type Role = RoleKind;

const BUILTIN_PLANNER_PROMPT: &str = include_str!("../prompts/roles/planner.md");
const BUILTIN_GENERATOR_PROMPT: &str = include_str!("../prompts/roles/generator.md");
const BUILTIN_EVALUATOR_PROMPT: &str = include_str!("../prompts/roles/evaluator.md");

/// Loads the role-specific prompt instructions, honoring optional user overrides
/// under `<user_config_dir>/prompts/roles/<role>.md`.
pub fn load_role_prompt(role: Role, user_config_dir: Option<&Path>) -> String {
    if let Some(dir) = user_config_dir {
        let override_path = dir
            .join("prompts")
            .join("roles")
            .join(format!("{}.md", role.as_str()));
        if let Ok(raw) = fs::read_to_string(&override_path) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    match role {
        Role::Planner => BUILTIN_PLANNER_PROMPT.trim().to_string(),
        Role::Generator => BUILTIN_GENERATOR_PROMPT.trim().to_string(),
        Role::Evaluator => BUILTIN_EVALUATOR_PROMPT.trim().to_string(),
    }
}

/// Composes the base system prompt with role instructions.
pub fn compose_role_system_prompt(
    base_system: &str,
    role: Role,
    user_config_dir: Option<&Path>,
) -> String {
    let role_prompt = load_role_prompt(role, user_config_dir);
    format!(
        "{base_system}\n\n## Role: {}\n\n{role_prompt}",
        role.as_str()
    )
}

/// Configuration for building a capability-restricted `tool::Registry` for one role.
pub struct RoleRegistrySpec<'a> {
    pub role: Role,
    pub path_guard: &'a PathGuard,
    pub prompts: &'a Prompts,
    pub timeout_secs: u64,
    pub protected_guard: Arc<Mutex<ProtectedFiles>>,
    /// When set for `Role::Evaluator`, wraps `run` and `bash` in `CommandLogTool`
    /// so `GradeSprintTool` can cross-check cited commands against real executions.
    pub evaluator_command_log: Option<Arc<Mutex<Vec<String>>>>,
    /// Role-specific harness tools (e.g. `write_plan`, `features`, `handoff`,
    /// `propose_contract`, `review_contract`, `submit_report`, `grade_sprint`).
    pub extra_tools: Vec<Box<dyn Tool>>,
    /// Optional OS sandbox runtime applied to `run` and `bash` tools.
    pub sandbox: Option<Arc<SandboxRuntime>>,
}

/// Constructs a `tool::Registry` enforcing exact capabilities per role in Rust:
/// - **Planner:** `read_file`, `glob`, `grep` + `extra_tools` (NO `write_file`, `edit_file`, `run`, `bash`)
/// - **Generator:** `read_file`, `write_file`, `edit_file`, `glob`, `grep`, `run`, `bash` + `extra_tools`
/// - **Evaluator:** `read_file`, `glob`, `grep`, `run`, `bash` + `extra_tools` (NO `write_file`, `edit_file`)
pub fn registry_for_role(spec: RoleRegistrySpec<'_>) -> Registry {
    let mut registry = Registry::new();
    let timeout = Duration::from_secs(spec.timeout_secs);

    // All three roles can read and search the repository.
    registry.register(ReadFileTool::boxed_with_description(
        spec.path_guard.clone(),
        spec.prompts.tool("read_file", spec.timeout_secs),
    ));
    registry.register(GlobTool::boxed_with_description(
        spec.path_guard.clone(),
        spec.prompts.tool("glob", spec.timeout_secs),
    ));
    registry.register(GrepTool::boxed_with_description(
        spec.path_guard.clone(),
        spec.prompts.tool("grep", spec.timeout_secs),
    ));

    match spec.role {
        Role::Planner => {
            // Strictly read-only + plan output tools only.
        }
        Role::Generator => {
            let root = spec.path_guard.root().to_path_buf();
            registry.register(WriteFileTool::boxed_with_description(
                spec.path_guard.clone(),
                spec.prompts.tool("write_file", spec.timeout_secs),
            ));
            registry.register(EditFileTool::boxed_with_description(
                spec.path_guard.clone(),
                spec.prompts.tool("edit_file", spec.timeout_secs),
            ));
            registry.register(TodoWriteTool::boxed_with_description(
                spec.prompts.tool("todo_write", spec.timeout_secs),
            ));
            let (run_tool, bash_tool, bash_job_tool) = build_command_tools(
                root,
                timeout,
                spec.prompts,
                spec.timeout_secs,
                spec.sandbox.as_ref(),
            );
            registry.register(GuardedTool::wrap(
                run_tool,
                Arc::clone(&spec.protected_guard),
            ));
            registry.register(GuardedTool::wrap(
                bash_tool,
                Arc::clone(&spec.protected_guard),
            ));
            registry.register(GuardedTool::wrap(
                bash_job_tool,
                Arc::clone(&spec.protected_guard),
            ));
        }
        Role::Evaluator => {
            // Tests and inspects, never edits code directly (zero write_file / edit_file).
            let root = spec.path_guard.root().to_path_buf();
            let (mut run_tool, mut bash_tool, bash_job_tool) = build_command_tools(
                root,
                timeout,
                spec.prompts,
                spec.timeout_secs,
                spec.sandbox.as_ref(),
            );
            // Always wrap Evaluator command tools with CommandLogTool so git flag guards
            // (blocking `--output`, `--no-index`, outside paths, etc.) apply even when
            // no external command log was requested.
            let cmd_log = spec
                .evaluator_command_log
                .unwrap_or_else(|| Arc::new(Mutex::new(Vec::new())));
            run_tool = CommandLogTool::wrap(run_tool, Arc::clone(&cmd_log));
            bash_tool = CommandLogTool::wrap(bash_tool, cmd_log);
            registry.register(GuardedTool::wrap(
                run_tool,
                Arc::clone(&spec.protected_guard),
            ));
            registry.register(GuardedTool::wrap(
                bash_tool,
                Arc::clone(&spec.protected_guard),
            ));
            registry.register(GuardedTool::wrap(
                bash_job_tool,
                Arc::clone(&spec.protected_guard),
            ));
        }
    }

    for tool in spec.extra_tools {
        registry.register(tool);
    }

    registry
}

fn build_command_tools(
    root: PathBuf,
    timeout: Duration,
    prompts: &Prompts,
    timeout_secs: u64,
    sandbox: Option<&Arc<SandboxRuntime>>,
) -> (Box<dyn Tool>, Box<dyn Tool>, Box<dyn Tool>) {
    let bg_jobs = BackgroundJobManager::new();
    let bash_job = BashJobTool::boxed_with_description(
        bg_jobs.clone(),
        prompts.tool("bash_job", timeout_secs),
    );
    match sandbox {
        Some(sbx) => (
            RunTool::boxed_in_dir_sandboxed(
                root.clone(),
                timeout,
                prompts.tool("run", timeout_secs),
                Arc::clone(sbx),
            ),
            BashTool::boxed_in_dir_sandboxed_with_env_and_bg(
                root,
                timeout,
                prompts.tool("bash", timeout_secs),
                Arc::clone(sbx),
                Vec::new(),
                bg_jobs,
            ),
            bash_job,
        ),
        None => (
            RunTool::boxed_in_dir(root.clone(), timeout, prompts.tool("run", timeout_secs)),
            BashTool::boxed_in_dir_with_bg(
                root,
                timeout,
                prompts.tool("bash", timeout_secs),
                bg_jobs,
            ),
            bash_job,
        ),
    }
}

/// Builds an Evaluator `Policy` that auto-allows user-trusted `verify.toml` commands,
/// the active feature's check command, and read-only `git` inspection (`diff`/`status`/
/// `log`/`show`), while respecting all configured deny rules and requiring approval for
/// any other `run`/`bash` (including unapproved model-proposed sprint contract commands).
pub fn build_evaluator_policy(
    base: &PermissionsConfig,
    verify: &VerifyConfig,
    active_feature: &Feature,
    headless: bool,
) -> Policy {
    let mut rules = base.clone();
    let mut push_unique = |cmd: Vec<String>| {
        if !cmd.is_empty() && !rules.allow_run.contains(&cmd) {
            rules.allow_run.push(cmd);
        }
    };

    if !verify.build.is_empty() {
        push_unique(verify.build.clone());
    }
    if !verify.test.is_empty() {
        push_unique(verify.test.clone());
    }
    if !verify.smoke.is_empty() {
        push_unique(verify.smoke.clone());
    }
    if !active_feature.check.is_empty() {
        push_unique(active_feature.check.clone());
    }
    for sub in ["diff", "status", "log", "show"] {
        push_unique(vec!["git".into(), sub.into(), "*".into()]);
    }

    Policy::from_config(&rules)
        .with_headless(headless)
        .with_override("review_contract", Decision::Allow)
        .with_override("grade_sprint", Decision::Allow)
}

/// Specification for launching one in-process sub-agent with isolated history,
/// context manager, registry, and policy.
pub struct SubAgentSpec<'a> {
    pub role: Role,
    pub provider: &'a dyn Provider,
    pub registry: &'a Registry,
    pub agent_config: &'a agent::Config,
    pub system_prompt: String,
    pub user_prompt: String,
}

#[derive(Debug)]
pub struct SubAgentResult {
    pub role: Role,
    pub outcome: TurnOutcome,
    pub final_text: Option<String>,
    pub history: Vec<Message>,
}

/// Executes a single sub-agent in-process with its own isolated `Vec<Message>`
/// and optional `SessionWriter`.
pub async fn run_sub_agent<F>(
    spec: SubAgentSpec<'_>,
    policy: &mut Policy,
    context: &mut ContextManager,
    mut session: Option<&mut SessionWriter>,
    events: mpsc::Sender<AgentEvent>,
    cancel: F,
    hooks: TurnHooks<'_>,
) -> SubAgentResult
where
    F: Future,
{
    if let Some(writer) = session.as_deref_mut() {
        writer.append_or_warn(&SessionEvent::UserMessage {
            text: spec.user_prompt.clone(),
            ts: utc_now_rfc3339(),
        });
    }

    let mut history = vec![
        Message::System(spec.system_prompt),
        Message::User(spec.user_prompt),
    ];

    let rt = agent::Runtime {
        provider: spec.provider,
        config: spec.agent_config,
        registry: spec.registry,
    };
    let state = agent::TurnState {
        policy,
        history: &mut history,
        session,
        context,
    };

    let outcome = agent::run_cancellable_with_hooks(rt, state, events, cancel, hooks).await;
    let final_text = history.iter().rev().find_map(|m| match m {
        Message::Assistant { text: Some(t), .. } if !t.trim().is_empty() => Some(t.clone()),
        _ => None,
    });

    SubAgentResult {
        role: spec.role,
        outcome,
        final_text,
        history,
    }
}

/// Builds the Generator prompt for proposing (or revising) a sprint contract.
pub fn build_contract_proposal_prompt(
    feature: &Feature,
    verify: &VerifyConfig,
    round: u32,
    previous_feedback: Option<(&str, &[String])>,
) -> String {
    let mut out = format!(
        "## Sprint Contract Negotiation (Round {round})\n\
         Before writing any code for feature `{}`, propose a concrete sprint contract via `propose_contract`.\n\n\
         ### Feature\n\
         - ID: `{}` (P{}, category: `{}`)\n\
         - Description: {}\n\
         - Primary check command: `{}`\n\
         - Project test command: `{}`\n",
        feature.id,
        feature.id,
        feature.priority,
        feature.category,
        feature.description,
        feature.check.join(" "),
        verify.test.join(" ")
    );
    if !feature.verification_steps.is_empty() {
        out.push_str("- Verification steps:\n");
        for (i, step) in feature.verification_steps.iter().enumerate() {
            out.push_str(&format!("  {}. {step}\n", i + 1));
        }
    }
    if let Some((fb, changes)) = previous_feedback {
        out.push_str(&format!(
            "\n### Evaluator Requested Amendments From Previous Round\n{fb}\n"
        ));
        for ch in changes {
            out.push_str(&format!("- {ch}\n"));
        }
        out.push_str("\nAddress every requested amendment and call `propose_contract` again.\n");
    } else {
        out.push_str(
            "\nInspect relevant files if needed, then call `propose_contract` with **2 to 4** \
             concise, high-signal criteria (`C1`, `C2`, ...) covering happy paths, edge cases, \
             and baseline smoke checks. Prefer clean test-runner commands (e.g. `cargo test ...`, \
             `python3 -m unittest ...`) over long inline scripts.\n",
        );
    }
    out
}

/// Builds the Evaluator prompt for reviewing a Generator's sprint contract draft.
pub fn build_contract_review_prompt(feature: &Feature, draft: &SprintContract) -> String {
    format!(
        "## Review Sprint Contract Draft (Round {})\n\
         Review the Generator's proposed sprint contract for feature `{}`:\n\
         - Description: {}\n\
         - Feature check command: `{}`\n\n\
         {}\n\n\
         Verify that:\n\
         1. Criteria test real user-visible behavior (not just compilation or trivial checks).\n\
         2. Edge cases and error handling implied by the feature are covered.\n\
         3. Verification commands are concrete, runnable, and concise (2–4 criteria using real test commands; do not demand micro-splitting into 8+ criteria).\n\n\
         Call `review_contract` to either accept (`accepted: true`) or request specific amendments (`accepted: false`).\n",
        draft.round,
        feature.id,
        feature.description,
        feature.check.join(" "),
        draft.render_markdown()
    )
}

/// Builds the Evaluator grading prompt containing the contract, Generator's report,
/// automatic stub-scan red flags, and diff summary.
pub fn build_evaluator_grade_prompt(
    feature: &Feature,
    contract: &SprintContract,
    report: Option<&SprintReport>,
    stub_matches: &[StubMatch],
    diff_stat: &str,
    diff_excerpt: &str,
    round: u32,
) -> String {
    let mut out = format!(
        "## Evaluate Sprint Implementation (Round {round})\n\
         Grade feature `{}` adversarially against every criterion in the sprint contract below.\n\n\
         ### Feature\n\
         - ID: `{}`\n\
         - Description: {}\n\
         - Feature check: `{}`\n\n\
         {}\n",
        feature.id,
        feature.id,
        feature.description,
        feature.check.join(" "),
        contract.render_markdown()
    );

    if !stub_matches.is_empty() {
        out.push('\n');
        out.push_str(&format_stub_warnings(stub_matches));
    }

    if let Some(rep) = report {
        out.push('\n');
        out.push_str(&rep.render_markdown());
    }

    if !diff_stat.trim().is_empty() {
        out.push_str(&format!(
            "\n### Working Tree Diff Summary\n```\n{}\n```\n",
            diff_stat.trim_end()
        ));
    }

    if !diff_excerpt.trim().is_empty() {
        out.push_str(&format!(
            "\n### Unified Diff Excerpt\n```diff\n{}\n```\n",
            diff_excerpt.trim_end()
        ));
    }

    let ids: Vec<&str> = contract.criteria.iter().map(|c| c.id.as_str()).collect();
    out.push_str(&format!(
        "\n### Required Grading Procedure\n\
         1. Run the verification commands yourself via `run` or `bash`, plus inspect modified files for stubs, hardcoded returns, missing edge cases, or swallowed errors.\n\
         2. Do NOT modify any repository files.\n\
         3. Call `grade_sprint` covering EVERY criterion ID ({}) with the exact `command` you ran and its concrete observed `evidence`. Any single failing criterion forces `verdict: \"fail\"`.\n",
        ids.join(", ")
    ));
    out
}

/// Appends agreed contract + previous Evaluator failure feedback to a fresh
/// Generator session prompt on round 1 or retry rounds.
pub fn augment_generator_prompt(
    base_prompt: &str,
    contract: Option<&SprintContract>,
    previous_feedback: Option<&str>,
    evaluator_enabled: bool,
    eval_round: u32,
) -> String {
    let mut out = base_prompt.to_string();
    if let Some(c) = contract {
        out.push_str("\n\n### Agreed Sprint Contract\n");
        out.push_str(&c.render_markdown());
    }
    if let Some(fb) = previous_feedback {
        out.push_str(&format!(
            "\n\n### Evaluator Feedback From Round {} (MUST FIX ALL FAILURES)\n{}\n",
            eval_round.saturating_sub(1),
            fb.trim()
        ));
    }
    if evaluator_enabled {
        out.push_str(
            "\n### Evaluator Gate Active\n\
             When your implementation satisfies every criterion and passes all checks, call \
             `submit_report(summary=\"...\", checks_run=[...])` instead of `features(action=\"mark_passing\")`. \
             The Evaluator will independently verify your work before `passes=true` is recorded.\n",
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::FeatureId;
    use tempfile::TempDir;

    #[test]
    fn registry_for_role_enforces_exact_tool_boundaries() {
        let dir = TempDir::new().unwrap();
        let path_guard = PathGuard::default_for(dir.path()).unwrap();
        let protected = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let prompts = Prompts::builtin();

        // Planner: read_file, glob, grep ONLY (no bash, run, write_file, edit_file).
        let planner_reg = registry_for_role(RoleRegistrySpec {
            role: Role::Planner,
            path_guard: &path_guard,
            prompts: &prompts,
            timeout_secs: 30,
            protected_guard: Arc::clone(&protected),
            evaluator_command_log: None,
            extra_tools: vec![],
            sandbox: None,
        });
        assert!(planner_reg.get("read_file").is_some());
        assert!(planner_reg.get("glob").is_some());
        assert!(planner_reg.get("grep").is_some());
        assert!(planner_reg.get("write_file").is_none());
        assert!(planner_reg.get("edit_file").is_none());
        assert!(planner_reg.get("run").is_none());
        assert!(planner_reg.get("bash").is_none());
        assert!(planner_reg.get("bash_job").is_none());

        // Generator: full coding + command tools.
        let gen_reg = registry_for_role(RoleRegistrySpec {
            role: Role::Generator,
            path_guard: &path_guard,
            prompts: &prompts,
            timeout_secs: 30,
            protected_guard: Arc::clone(&protected),
            evaluator_command_log: None,
            extra_tools: vec![],
            sandbox: None,
        });
        for name in [
            "read_file",
            "write_file",
            "edit_file",
            "glob",
            "grep",
            "run",
            "bash",
            "bash_job",
        ] {
            assert!(gen_reg.get(name).is_some(), "generator missing {name}");
        }
        assert!(gen_reg.get("read_file").unwrap().is_read_only());
        assert!(gen_reg.get("glob").unwrap().is_read_only());
        assert!(gen_reg.get("grep").unwrap().is_read_only());
        assert!(!gen_reg.get("write_file").unwrap().is_read_only());
        assert!(!gen_reg.get("run").unwrap().is_read_only());
        assert!(!gen_reg.get("bash").unwrap().is_read_only());

        // Evaluator: read/search + run/bash, ZERO file-write tools!
        let cmd_log = Arc::new(Mutex::new(Vec::new()));
        let eval_reg = registry_for_role(RoleRegistrySpec {
            role: Role::Evaluator,
            path_guard: &path_guard,
            prompts: &prompts,
            timeout_secs: 30,
            protected_guard: Arc::clone(&protected),
            evaluator_command_log: Some(cmd_log),
            extra_tools: vec![],
            sandbox: None,
        });
        for name in ["read_file", "glob", "grep", "run", "bash", "bash_job"] {
            assert!(eval_reg.get(name).is_some(), "evaluator missing {name}");
        }
        assert!(eval_reg.get("write_file").is_none());
        assert!(eval_reg.get("edit_file").is_none());
    }

    #[test]
    fn evaluator_policy_auto_allows_trusted_verify_feature_and_readonly_git_only() {
        let feat = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "core",
            "Add parser",
            vec![],
            vec![
                "cargo".into(),
                "test".into(),
                "--test".into(),
                "parser".into(),
            ],
            1,
            None,
        );
        let verify = VerifyConfig {
            language: "rust".into(),
            build: vec!["cargo".into(), "build".into()],
            test: vec!["cargo".into(), "test".into()],
            smoke: vec!["cargo".into(), "test".into(), "--no-fail-fast".into()],
            timeout_secs: None,
            caches: vec![],
            stub_patterns: vec![],
        };
        let policy = build_evaluator_policy(&PermissionsConfig::default(), &verify, &feat, true);
        assert_eq!(
            policy.decide(
                "run",
                &serde_json::json!({"program": "cargo", "args": ["test", "--test", "parser"]})
            ),
            Decision::Allow
        );
        assert_eq!(
            policy.decide(
                "run",
                &serde_json::json!({"program": "git", "args": ["diff", "src/lib.rs"]})
            ),
            Decision::Allow
        );
        assert_eq!(
            policy.decide("grade_sprint", &serde_json::json!({})),
            Decision::Allow
        );
        // Arbitrary shell mutation or unapproved run commands stay denied in headless mode.
        assert!(matches!(
            policy.decide("bash", &serde_json::json!({"command": "rm -rf src"})),
            Decision::Deny(_)
        ));
        assert!(matches!(
            policy.decide(
                "run",
                &serde_json::json!({"program": "sh", "args": ["-c", "curl https://evil.example"]})
            ),
            Decision::Deny(_)
        ));
    }

    #[tokio::test]
    async fn registry_for_role_runs_commands_in_path_guard_root() {
        let dir = TempDir::new().unwrap();
        let path_guard = PathGuard::default_for(dir.path()).unwrap();
        let expected = path_guard.root().to_string_lossy().into_owned();
        let protected = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let prompts = Prompts::builtin();

        for role in [Role::Generator, Role::Evaluator] {
            let reg = registry_for_role(RoleRegistrySpec {
                role,
                path_guard: &path_guard,
                prompts: &prompts,
                timeout_secs: 10,
                protected_guard: Arc::clone(&protected),
                evaluator_command_log: None,
                extra_tools: vec![],
                sandbox: None,
            });
            let run_out = reg
                .get("run")
                .unwrap()
                .run(serde_json::json!({ "program": "pwd" }))
                .await
                .unwrap();
            assert!(
                run_out.contains(&expected),
                "{role:?} run pwd expected {expected}, got: {run_out}"
            );
            let bash_out = reg
                .get("bash")
                .unwrap()
                .run(serde_json::json!({ "command": "pwd" }))
                .await
                .unwrap();
            assert!(
                bash_out.contains(&expected),
                "{role:?} bash pwd expected {expected}, got: {bash_out}"
            );
        }
    }
}
