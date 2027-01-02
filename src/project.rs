use crate::cli::{self, DIM, RESET};
use crate::{
    BuiltinToolsConfig, CliCodeIntelMode, CliProvider, SandboxVerbosity, build_context_manager,
    build_context_manager_for_profile, build_provider, build_provider_for_role, emit_json_result,
    exit, headless, load_agents_with_notice, register_builtin_tools, repl,
};
use capy_core::{agent, catalog, config, context, message, policy, prompts, session, tool};
use capy_harness::features::{FEATURES_REL_PATH, FeatureId};
use capy_harness::features_tool::{FeaturesTool, SessionFeatureOutcome};
use capy_harness::git;
use capy_harness::guard::{GuardedTool, ProtectedFiles, protected_write_deny_patterns};
use capy_harness::handoff::HandoffNote;
use capy_harness::handoff_tool::HandoffTool;
use capy_harness::init::{
    InitDraft, ProposeInitTool, WritePlanTool, build_init_prompt_for_unit,
    build_planner_prompt_for_unit, render_approval_summary, write_init_files,
};
use capy_harness::lifecycle::{
    FallbackHandoffContext, SessionOutcome, SessionPhase, synthesize_fallback_handoff,
};
use capy_harness::roles::{
    Role, RoleRegistrySpec, SubAgentSpec, augment_generator_prompt, build_contract_proposal_prompt,
    build_contract_review_prompt, build_evaluator_grade_prompt, build_evaluator_policy,
    compose_role_system_prompt, registry_for_role, run_sub_agent,
};
use capy_harness::shutdown::{
    CommitPolicy, SessionEndReason, ShutdownOutcome, finish_session_since,
};
use capy_harness::sprint::{
    ContractReview, GradeSprintTool, ProposeContractTool, ReviewContractTool, SprintContract,
    SprintPaths, SprintReport, SprintVerdict, SubmitReportTool, VerdictKind,
};
use capy_harness::startup::{StartupContext, StartupOptions, StartupOutcome, prepare_session};
use capy_harness::stub_scan::{compile_stub_patterns, stub_scan};
use capy_harness::trust::TrustStore;
use capy_harness::wrap_up::FeatureWrapUpChecker;
use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

/// Merges trusted `.capy/verify.toml` commands and the active feature's check command
/// into the Generator's `allow_run` list so both `/feature` and `/run` apply the same policy.
pub(crate) fn generator_permissions(
    base: &config::PermissionsConfig,
    verify: &capy_harness::verify::VerifyConfig,
    feature: &capy_harness::features::Feature,
) -> config::PermissionsConfig {
    let mut perms = base.clone();
    for cmd in [&verify.build, &verify.test, &verify.smoke, &feature.check] {
        if !cmd.is_empty() && !perms.allow_run.contains(cmd) {
            perms.allow_run.push(cmd.clone());
        }
    }
    perms
}

#[derive(Debug, Default)]
pub struct InitArgs {
    /// One-paragraph description of the project to initialize
    pub description: String,
    /// Overwrite an existing .capy/features.json
    pub force: bool,
    /// Model provider to use [default: ollama]
    pub provider: Option<CliProvider>,
    /// Provider API base URL (defaults per provider)
    pub endpoint: Option<String>,
    /// Model name (required here or in config)
    pub model: Option<String>,
    /// Model calls before capy gives up [default: 20]
    pub max_turns: Option<u32>,
    /// Command timeout in seconds [default: 30]
    pub timeout: Option<u64>,
    /// Show dimmed model reasoning on stderr
    pub show_reasoning: Option<bool>,
    /// Path to a user config TOML file
    pub config: Option<PathBuf>,
    /// Optional TuningOverlay TOML file (prompt addenda, tool descriptions, context thresholds)
    pub overlay: Option<PathBuf>,
    /// Allow write_file and edit_file without prompting during scaffolding
    pub allow_writes: bool,
    /// Sampling temperature forwarded to the provider (0.0..=2.0)
    pub temperature: Option<f32>,
    /// Disable the read-only Planner role (falls back to Phase 7 scaffolding init)
    pub no_planner: bool,
    /// Disable the OS sandbox (Seatbelt / Landlock)
    pub no_sandbox: bool,
    /// Optional code intelligence mode override (`--codeintel off|treesitter|full`)
    pub codeintel: Option<CliCodeIntelMode>,
    /// Automatically approve the generated plan and deny Ask tools (used by headless `-p --trust "/plan"`)
    pub auto_approve: bool,
    /// Optional pre-initialized sandbox runtime (e.g. a booted MicroVM or CoW-scoped runtime from `/run`)
    pub sandbox_override: Option<Arc<capy_core::sandbox::SandboxRuntime>>,
    /// Fail closed if the OS sandbox cannot initialize (used by `/run` planning)
    pub fail_closed_sandbox: bool,
}

pub type FeatureRoles = (
    (
        Box<dyn capy_core::provider::Provider>,
        config::ResolvedRoleConfig,
    ),
    Option<(
        Box<dyn capy_core::provider::Provider>,
        config::ResolvedRoleConfig,
    )>,
);

/// Builds the Generator provider/role and optional Evaluator provider/role from effective config.
pub fn build_feature_roles(app_config: &config::AppConfig) -> anyhow::Result<FeatureRoles> {
    let generator = build_provider_for_role(app_config, config::RoleKind::Generator, false)?;
    let evaluator = if app_config.v2.use_evaluator {
        Some(build_provider_for_role(
            app_config,
            config::RoleKind::Evaluator,
            false,
        )?)
    } else {
        None
    };
    Ok((generator, evaluator))
}

pub struct ProjectSessionOptions {
    pub requested_feature: Option<String>,
    pub trust_override: bool,
    pub auto_commit: bool,
    pub allow_writes: bool,
    pub print: bool,
    pub output_format: headless::OutputFormat,
    pub temperature: Option<f32>,
    pub no_sandbox: bool,
}

/// Optional channel bridge allowing `/plan` and `/feature` to render streaming
/// events, approvals, plan reviews, and confirmations inside the live TUI.
#[cfg(feature = "tui")]
#[derive(Clone)]
pub struct TuiProjectBridge {
    pub agent_tx: mpsc::Sender<agent::AgentEvent>,
    pub driver_tx: mpsc::Sender<capy_tui::DriverEvent>,
    pub cancel: Arc<tokio::sync::Notify>,
}

#[cfg(feature = "tui")]
impl TuiProjectBridge {
    pub async fn notice(&self, msg: impl Into<String>) {
        let _ = self
            .driver_tx
            .send(capy_tui::DriverEvent::Notice(msg.into()))
            .await;
    }

    pub async fn confirm(&self, title: impl Into<String>, body: impl Into<String>) -> bool {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if self
            .driver_tx
            .send(capy_tui::DriverEvent::ConfirmNeeded {
                title: title.into(),
                body: body.into(),
                respond: tx,
            })
            .await
            .is_err()
        {
            return false;
        }
        rx.await.unwrap_or(false)
    }

    pub fn confirm_sync_on_blocking_thread(
        &self,
        title: impl Into<String>,
        body: impl Into<String>,
    ) -> bool {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if self
            .driver_tx
            .blocking_send(capy_tui::DriverEvent::ConfirmNeeded {
                title: title.into(),
                body: body.into(),
                respond: tx,
            })
            .is_err()
        {
            return false;
        }
        rx.blocking_recv().unwrap_or(false)
    }

    pub fn confirm_blocking(&self, title: impl Into<String>, body: impl Into<String>) -> bool {
        let title = title.into();
        let body = body.into();
        tokio::task::block_in_place(|| self.confirm_sync_on_blocking_thread(title, body))
    }
}

/// Checks project trust for `.capy/features.json` + `.capy/verify.toml` inside the
/// TUI using a `ConfirmNeeded` modal instead of blocking on plain stdin.
#[cfg(feature = "tui")]
pub async fn ensure_project_trust_via_tui(
    cwd: &Path,
    trust_override: bool,
    bridge: &TuiProjectBridge,
) -> anyhow::Result<bool> {
    let cwd = cwd.to_path_buf();
    let bridge = bridge.clone();
    tokio::task::spawn_blocking(move || {
        let trust_store = TrustStore::default_store()?;
        match capy_harness::startup::ensure_project_trust(
            &cwd,
            &trust_store,
            trust_override,
            true,
            |summary| {
                bridge.confirm_sync_on_blocking_thread(
                    "Trust Project Verification Commands?",
                    capy_core::text::sanitize_terminal_text(summary),
                )
            },
        ) {
            Ok(()) => Ok(true),
            Err(capy_harness::HarnessError::UntrustedProject(_)) => Ok(false),
            Err(e) => Err(e.into()),
        }
    })
    .await
    .map_err(|e| anyhow::anyhow!("trust check task failed: {e}"))?
}

#[derive(Debug, PartialEq, Eq)]
enum InitApprovalChoice {
    Approve,
    Revise(String),
    Abort,
}

fn prompt_yes_no(prompt: &str) -> bool {
    eprint!("{prompt} [y/N] ");
    let _ = io::stderr().flush();
    let mut input = String::new();
    if io::stdin().read_line(&mut input).is_err() {
        return false;
    }
    let trimmed = input.trim();
    let approved = trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes");
    if !io::stdin().is_terminal() {
        eprintln!(
            "{} {DIM}(stdin is not a terminal){RESET}",
            if approved { "yes" } else { "no" }
        );
    }
    approved
}

fn prompt_init_approval() -> InitApprovalChoice {
    eprint!("\nApprove these features and check commands? [y] approve / [r] revise / [N] abort: ");
    let _ = io::stderr().flush();
    let mut input = String::new();
    if io::stdin().read_line(&mut input).is_err() {
        return InitApprovalChoice::Abort;
    }
    let answer = input.trim();
    if answer.eq_ignore_ascii_case("y") || answer.eq_ignore_ascii_case("yes") {
        InitApprovalChoice::Approve
    } else if answer.eq_ignore_ascii_case("r") || answer.eq_ignore_ascii_case("revise") {
        eprint!("Revision feedback: ");
        let _ = io::stderr().flush();
        let mut feedback = String::new();
        if io::stdin().read_line(&mut feedback).is_err() {
            return InitApprovalChoice::Abort;
        }
        let fb = feedback.trim().to_string();
        if fb.is_empty() {
            InitApprovalChoice::Abort
        } else {
            InitApprovalChoice::Revise(fb)
        }
    } else {
        InitApprovalChoice::Abort
    }
}

/// Typed outcome of `capy init`, distinguishing user approval from user abort
/// and returning accumulated token/cost usage for `capy run` budget tracking.
pub enum InitOutcome {
    Approved {
        model: String,
        prompt_tokens: u64,
        completion_tokens: u64,
        cost_usd: Option<f64>,
    },
    Aborted,
    Cancelled,
}

/// Runs `capy init "<description>"`.
pub async fn run_init(args: InitArgs, cwd: &Path) -> anyhow::Result<u8> {
    match run_init_with_outcome(args, cwd).await? {
        InitOutcome::Approved { .. } | InitOutcome::Aborted => Ok(exit::EXIT_OK),
        InitOutcome::Cancelled => Ok(exit::EXIT_CANCELLED),
    }
}

/// Runs `capy init "<description>"` and returns a typed `InitOutcome`.
pub async fn run_init_with_outcome(args: InitArgs, cwd: &Path) -> anyhow::Result<InitOutcome> {
    run_init_impl(
        args,
        cwd,
        #[cfg(feature = "tui")]
        None,
    )
    .await
}

#[cfg(feature = "tui")]
pub async fn run_init_with_bridge(
    args: InitArgs,
    cwd: &Path,
    tui_bridge: Option<TuiProjectBridge>,
) -> anyhow::Result<InitOutcome> {
    run_init_impl(args, cwd, tui_bridge).await
}

struct TurnTapChannels {
    raw_tx: mpsc::Sender<agent::AgentEvent>,
    fwd_rx: mpsc::Receiver<agent::AgentEvent>,
    tap_task: tokio::task::JoinHandle<()>,
}

async fn run_plain_init_turn(
    rt: agent::Runtime<'_>,
    state: agent::TurnState<'_>,
    tap: TurnTapChannels,
    stop_flag: Arc<AtomicBool>,
    show_reasoning: bool,
    price: Option<config::ModelPrice>,
    headless: bool,
) -> anyhow::Result<agent::TurnOutcome> {
    let interactive_stdin = !headless && io::stdin().is_terminal();
    let (outcome, render_res) = tokio::join!(
        agent::run_cancellable_with_stop(
            rt,
            state,
            tap.raw_tx,
            tokio::signal::ctrl_c(),
            Some(stop_flag),
        ),
        cli::render_events(
            tap.fwd_rx,
            show_reasoning,
            price,
            move |preview, allow_session| {
                if interactive_stdin {
                    repl::prompt_approval(preview, allow_session)
                } else {
                    cli::prompt_approval(preview, allow_session)
                }
            },
        ),
    );
    let _ = tap.tap_task.await;
    render_res?;
    Ok(outcome)
}

async fn run_init_impl(
    args: InitArgs,
    cwd: &Path,
    #[cfg(feature = "tui")] tui_bridge: Option<TuiProjectBridge>,
) -> anyhow::Result<InitOutcome> {
    #[cfg(feature = "tui")]
    let quiet_stdio = tui_bridge.is_some();
    #[cfg(not(feature = "tui"))]
    let quiet_stdio = false;

    if args.description.trim().is_empty() {
        return Err(exit::UsageError::new("/plan requires a non-empty description").into());
    }
    let features_path = cwd.join(FEATURES_REL_PATH);
    if features_path.exists() && !args.force {
        return Err(exit::UsageError::new(format!(
            "{FEATURES_REL_PATH} already exists; pass --force to re-initialize"
        ))
        .into());
    }

    let loaded = config::load(cwd, args.config.as_deref())?;
    let mut app_config = loaded.config;
    app_config.apply_cli(config::PartialConfig {
        provider: args.provider.map(Into::into),
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        max_turns: args.max_turns,
        timeout_secs: args.timeout,
        show_reasoning: args.show_reasoning,
        v2: args.no_planner.then_some(config::PartialV2Config {
            use_planner: Some(false),
            ..config::PartialV2Config::default()
        }),
        sandbox: args.no_sandbox.then_some(config::PartialSandboxConfig {
            enabled: Some(false),
            ..config::PartialSandboxConfig::default()
        }),
        codeintel: args.codeintel.map(CliCodeIntelMode::to_partial_config),
        ..config::PartialConfig::default()
    });
    app_config.validate()?;

    let sandbox_verbosity = if quiet_stdio {
        SandboxVerbosity::Silent
    } else if args.auto_approve {
        SandboxVerbosity::QuietBanners
    } else {
        SandboxVerbosity::Normal
    };
    let reused_sandbox = args.sandbox_override.is_some();
    let sandbox = if let Some(existing) = args.sandbox_override {
        existing
    } else {
        crate::init_sandbox_runtime(
            cwd,
            &app_config,
            None,
            args.no_sandbox,
            args.fail_closed_sandbox,
            sandbox_verbosity,
        )?
    };
    #[cfg(feature = "tui")]
    if !reused_sandbox && let Some(ref b) = tui_bridge {
        for w in sandbox.status().warnings() {
            b.notice(format!("warning: {w}")).await;
        }
    }
    #[cfg(not(feature = "tui"))]
    let _ = reused_sandbox;

    let model_catalog = catalog::ModelCatalog::load_best();
    let user_cfg_dir = config::user_config_dir();
    let mut loaded_prompts = prompts::Prompts::load(user_cfg_dir.as_deref())?;
    if let Some(path) = &args.overlay {
        let ov = capy_eval::overlay::TuningOverlay::load(path)
            .map_err(|e| exit::UsageError::new(e.to_string()))?;
        crate::apply_tuning_overlay(&ov, Some(path), &mut loaded_prompts, &mut app_config)?;
    }
    let path_guard =
        capy_tools::PathGuard::with_extra_denies(cwd, &app_config.permissions.deny_paths)?
            .with_write_denies(&protected_write_deny_patterns())?;
    let protected_guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(cwd)?));

    let draft_slot: Arc<Mutex<Option<InitDraft>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let use_planner = app_config.v2.use_planner;

    let (loaded_agents, agents_warning) =
        load_agents_with_notice(&app_config, &path_guard, quiet_stdio);
    #[cfg(feature = "tui")]
    if let (Some(warn), Some(b)) = (agents_warning, tui_bridge.as_ref()) {
        b.notice(warn).await;
    }
    #[cfg(not(feature = "tui"))]
    let _ = agents_warning;

    // Lightweight tree-sitter code intelligence for `/plan` (no background watcher or LSP).
    #[cfg(feature = "codeintel")]
    let codeintel = if app_config.codeintel.enabled {
        let mut ci_cfg = app_config.codeintel.clone();
        ci_cfg.lsp = false;
        capy_codeintel::CodeIntel::start_if_eligible(cwd, path_guard.clone(), ci_cfg, false)
            .await
            .ok()
            .flatten()
    } else {
        None
    };
    #[cfg(feature = "codeintel")]
    let repo_map_text = crate::render_clamped_repo_map(codeintel.as_deref(), &app_config);
    #[cfg(not(feature = "codeintel"))]
    let repo_map_text: Option<String> = None;

    let (provider, registry, mut policy, mut messages, mut context, agent_config, price, tool_name) =
        if use_planner {
            let (planner_provider, planner_role) =
                build_provider_for_role(&app_config, config::RoleKind::Planner, false)?;
            if !quiet_stdio {
                eprintln!(
                    "{DIM}[planner] {} ({}){RESET}",
                    planner_provider.model(),
                    planner_provider.name()
                );
            }
            #[cfg(feature = "tui")]
            if let Some(ref b) = tui_bridge {
                b.notice(format!(
                    "[planner] {} ({})",
                    planner_provider.model(),
                    planner_provider.name()
                ))
                .await;
            }
            #[cfg_attr(not(feature = "codeintel"), allow(unused_mut))]
            let mut registry = registry_for_role(RoleRegistrySpec {
                role: Role::Planner,
                path_guard: &path_guard,
                prompts: &loaded_prompts,
                timeout_secs: app_config.timeout_secs,
                protected_guard: Arc::clone(&protected_guard),
                evaluator_command_log: None,
                extra_tools: vec![WritePlanTool::boxed(
                    Arc::clone(&draft_slot),
                    Arc::clone(&stop_flag),
                )],
                sandbox: Some(Arc::clone(&sandbox)),
            });
            #[cfg(feature = "codeintel")]
            if let Some(ref ci) = codeintel {
                ci.register_tools(&mut registry, &loaded_prompts, app_config.timeout_secs);
            }
            let base_system = loaded_prompts.system_with_context(
                &cwd.display().to_string(),
                loaded_agents.as_ref().map(|a| a.text.as_str()),
                repo_map_text.as_deref(),
            );
            let system_prompt =
                compose_role_system_prompt(&base_system, Role::Planner, user_cfg_dir.as_deref());
            let messages = vec![
                message::Message::System(system_prompt),
                message::Message::User(build_planner_prompt_for_unit(
                    cwd,
                    &args.description,
                    planner_role.profile.unit_size,
                )),
            ];
            let context = build_context_manager_for_profile(
                &app_config,
                &planner_role.profile,
                &loaded_prompts,
            );
            let agent_config = agent::Config {
                max_turns: planner_role.max_turns,
                temperature: args.temperature.or(planner_role.temperature),
            };
            let price = app_config.price_for_with_catalog(
                planner_role.provider,
                planner_provider.model(),
                &model_catalog,
            );
            let policy = policy::Policy::from_config(&app_config.permissions)
                .with_headless(args.auto_approve)
                .with_override("write_plan", policy::Decision::Allow);
            (
                planner_provider,
                registry,
                policy,
                messages,
                context,
                agent_config,
                price,
                "write_plan",
            )
        } else {
            #[cfg(feature = "codeintel")]
            let post_edit = codeintel.as_ref().map(|ci| ci.post_edit_hook());
            #[cfg(not(feature = "codeintel"))]
            let post_edit = None;
            let mut registry = tool::Registry::new();
            register_builtin_tools(
                &mut registry,
                BuiltinToolsConfig {
                    guard: &path_guard,
                    prompts: &loaded_prompts,
                    timeout_secs: app_config.timeout_secs,
                    sandbox: Arc::clone(&sandbox),
                    extra_env: &[],
                    post_edit,
                    bg_jobs: None,
                },
                |t| GuardedTool::wrap(t, Arc::clone(&protected_guard)),
            );
            #[cfg(feature = "codeintel")]
            if let Some(ref ci) = codeintel {
                ci.register_tools(&mut registry, &loaded_prompts, app_config.timeout_secs);
            }
            registry.register(ProposeInitTool::boxed(
                Arc::clone(&draft_slot),
                Arc::clone(&stop_flag),
            ));

            let provider = build_provider(&app_config, false)?;
            let profile = app_config.resolve_profile_with_catalog(
                app_config.provider,
                provider.model(),
                None,
                &model_catalog,
            );
            let price = app_config.price_for_with_catalog(
                app_config.provider,
                provider.model(),
                &model_catalog,
            );
            let agent_config = agent::Config {
                max_turns: app_config.max_turns,
                temperature: args.temperature,
            };

            let system_prompt = loaded_prompts.system_with_context(
                &cwd.display().to_string(),
                loaded_agents.as_ref().map(|a| a.text.as_str()),
                repo_map_text.as_deref(),
            );
            let messages = vec![
                message::Message::System(system_prompt),
                message::Message::User(build_init_prompt_for_unit(
                    cwd,
                    &args.description,
                    profile.unit_size,
                )),
            ];
            let context = build_context_manager(&app_config, &loaded_prompts);
            let policy = policy::Policy::from_config(&app_config.permissions)
                .with_headless(args.auto_approve)
                .with_allow_writes(args.allow_writes)
                .with_override("propose_init", policy::Decision::Allow);
            (
                provider,
                registry,
                policy,
                messages,
                context,
                agent_config,
                price,
                "propose_init",
            )
        };

    let trust_store = TrustStore::default_store()?;
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;

    loop {
        stop_flag.store(false, Ordering::SeqCst);
        *draft_slot.lock().expect("init draft lock") = None;

        let rt = agent::Runtime {
            provider: &*provider,
            config: &agent_config,
            registry: &registry,
        };
        let state = agent::TurnState {
            policy: &mut policy,
            history: &mut messages,
            session: None,
            context: &mut context,
        };

        let (raw_tx, mut raw_rx) = mpsc::channel(64);
        let (fwd_tx, fwd_rx) = mpsc::channel(64);
        let usage_acc = Arc::new(Mutex::new((0u64, 0u64)));
        let tap_usage = Arc::clone(&usage_acc);
        let tap_task = tokio::spawn(async move {
            while let Some(ev) = raw_rx.recv().await {
                if let agent::AgentEvent::Usage {
                    prompt_tokens: p,
                    completion_tokens: c,
                    ..
                } = &ev
                {
                    let mut u = tap_usage.lock().expect("init usage mutex poisoned");
                    u.0 = u.0.saturating_add(u64::from(*p));
                    u.1 = u.1.saturating_add(u64::from(*c));
                }
                if fwd_tx.send(ev).await.is_err() {
                    break;
                }
            }
        });
        let tap = TurnTapChannels {
            raw_tx,
            fwd_rx,
            tap_task,
        };
        let outcome = {
            #[cfg(feature = "tui")]
            if let Some(ref bridge) = tui_bridge {
                let agent_tx = bridge.agent_tx.clone();
                let fwd_rx = tap.fwd_rx;
                let fwd_task = tokio::spawn(async move {
                    let mut rx = fwd_rx;
                    while let Some(ev) = rx.recv().await {
                        if agent_tx.send(ev).await.is_err() {
                            break;
                        }
                    }
                });
                let outcome = agent::run_cancellable_with_stop(
                    rt,
                    state,
                    tap.raw_tx,
                    bridge.cancel.notified(),
                    Some(Arc::clone(&stop_flag)),
                )
                .await;
                let _ = tap.tap_task.await;
                let _ = fwd_task.await;
                outcome
            } else {
                run_plain_init_turn(
                    rt,
                    state,
                    tap,
                    Arc::clone(&stop_flag),
                    app_config.show_reasoning,
                    price,
                    args.auto_approve,
                )
                .await?
            }
            #[cfg(not(feature = "tui"))]
            {
                run_plain_init_turn(
                    rt,
                    state,
                    tap,
                    Arc::clone(&stop_flag),
                    app_config.show_reasoning,
                    price,
                    args.auto_approve,
                )
                .await?
            }
        };
        let (turn_in, turn_out) = *usage_acc.lock().expect("init usage mutex poisoned");
        prompt_tokens = prompt_tokens.saturating_add(turn_in);
        completion_tokens = completion_tokens.saturating_add(turn_out);

        match outcome {
            agent::TurnOutcome::Cancelled => {
                if !quiet_stdio {
                    eprintln!("\n{DIM}[cancelled]{RESET}");
                }
                return Ok(InitOutcome::Cancelled);
            }
            agent::TurnOutcome::Completed(Err(err)) => return Err(err.into()),
            agent::TurnOutcome::Completed(Ok(()))
            | agent::TurnOutcome::ResetForced { .. }
            | agent::TurnOutcome::EarlyWrapUp { .. } => {}
        }

        let maybe_draft = draft_slot.lock().expect("init draft lock").clone();
        let Some(draft) = maybe_draft else {
            return Err(anyhow::anyhow!(
                "the model finished without calling `{tool_name}`; no .capy/ files were written"
            ));
        };

        let summary_text =
            capy_core::text::sanitize_terminal_text(&render_approval_summary(&draft));
        let choice = if args.auto_approve {
            if !quiet_stdio {
                eprintln!("\n{summary_text}");
            }
            InitApprovalChoice::Approve
        } else {
            #[cfg(feature = "tui")]
            let tui_choice = if let Some(ref bridge) = tui_bridge {
                let (tx, rx) = tokio::sync::oneshot::channel();
                Some(
                    if bridge
                        .driver_tx
                        .send(capy_tui::DriverEvent::PlanReviewNeeded {
                            summary: summary_text.clone(),
                            respond: tx,
                        })
                        .await
                        .is_err()
                    {
                        InitApprovalChoice::Abort
                    } else {
                        match rx.await {
                            Ok(capy_tui::PlanReviewDecision::Approve) => {
                                InitApprovalChoice::Approve
                            }
                            Ok(capy_tui::PlanReviewDecision::Revise(fb)) => {
                                InitApprovalChoice::Revise(fb)
                            }
                            Ok(capy_tui::PlanReviewDecision::Abort) | Err(_) => {
                                InitApprovalChoice::Abort
                            }
                        }
                    },
                )
            } else {
                None
            };
            #[cfg(not(feature = "tui"))]
            let tui_choice: Option<InitApprovalChoice> = None;

            if let Some(choice) = tui_choice {
                choice
            } else {
                eprintln!("\n{summary_text}");
                prompt_init_approval()
            }
        };

        match choice {
            InitApprovalChoice::Approve => {
                write_init_files(cwd, &draft, &trust_store)?;
                let wrote_list = if draft.spec_md.is_some() {
                    ".capy/{spec.md,features.json,verify.toml,progress.md}"
                } else {
                    ".capy/{features.json,verify.toml,progress.md}"
                };
                let next_feat = draft
                    .features
                    .pick_next()
                    .map(|f| f.id.as_str())
                    .unwrap_or("the first feature");
                let msg = format!(
                    "Wrote {wrote_list} and recorded project trust. Use /features, /feature {next_feat}, or /run to begin."
                );
                if !quiet_stdio {
                    eprintln!("{msg}");
                }
                #[cfg(feature = "tui")]
                if let Some(ref b) = tui_bridge {
                    b.notice(msg).await;
                }
                let cost_usd = price.map(|p| p.cost_usd(prompt_tokens, completion_tokens));
                return Ok(InitOutcome::Approved {
                    model: provider.model().to_string(),
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                });
            }
            InitApprovalChoice::Revise(feedback) => {
                messages.push(message::Message::User(format!(
                    "Please revise your `{tool_name}` draft based on this feedback and call `{tool_name}` again:\n{feedback}"
                )));
            }
            InitApprovalChoice::Abort => {
                if !quiet_stdio {
                    eprintln!("Aborted; no .capy/ files were written.");
                }
                return Ok(InitOutcome::Aborted);
            }
        }
    }
}

async fn emit_all_passing(
    project: &str,
    total: usize,
    env: &ChainEnv<'_>,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    let msg = format!("All {total} feature(s) in `{project}` are already passing.");
    #[cfg(feature = "tui")]
    if let Some(ref bridge) = env.tui_bridge {
        bridge.notice(msg).await;
        return Ok(exit::EXIT_OK);
    }
    if env.opts.print && env.opts.output_format.is_json() {
        let res = headless::JsonResult {
            schema_version: headless::OUTPUT_SCHEMA_VERSION,
            status: headless::RunStatus::Ok,
            session_id: None,
            provider: env.provider.name().to_string(),
            model: env.provider.model().to_string(),
            answer: Some(msg),
            turns: 0,
            tool_calls: Vec::new(),
            usage: headless::UsageRecord::default(),
            error: None,
            malformed_kind: None,
            chain_id: None,
            resets: 0,
            reorientation_turns: 0,
            reorientation_tokens: 0,
            early_wrap_ups: 0,
            evaluator_enabled: None,
            evaluator_model: None,
            eval_rounds: 0,
            parallel: None,
        };
        emit_json_result(env.opts.output_format, res, emitted_json)?;
    } else {
        println!("{msg}");
    }
    Ok(exit::EXIT_OK)
}

async fn report_shutdown_for_env(env: &ChainEnv<'_>, shutdown: ShutdownOutcome) {
    #[cfg(feature = "tui")]
    if let Some(ref bridge) = env.tui_bridge {
        match shutdown {
            ShutdownOutcome::NoChanges => {}
            ShutdownOutcome::LoggedOnly {
                suggested_message,
                restored_tampered,
            } => {
                if !restored_tampered.is_empty() {
                    bridge
                        .notice(format!(
                            "warning: restored tampered file(s) at shutdown: {}",
                            restored_tampered.join(", ")
                        ))
                        .await;
                }
                bridge
                    .notice(format!(
                        "updated .capy/progress.md (not committed; suggested: `{suggested_message}`)"
                    ))
                    .await;
            }
            ShutdownOutcome::Committed {
                commit_hash,
                message,
                restored_tampered,
            } => {
                if !restored_tampered.is_empty() {
                    bridge
                        .notice(format!(
                            "warning: restored tampered file(s) at shutdown: {}",
                            restored_tampered.join(", ")
                        ))
                        .await;
                }
                bridge
                    .notice(format!("committed {commit_hash}: {message}"))
                    .await;
            }
        }
        return;
    }
    report_shutdown(shutdown, env.quiet_banners, env.quiet_warnings);
}

fn report_shutdown(shutdown: ShutdownOutcome, quiet_banners: bool, quiet_warnings: bool) {
    if quiet_warnings {
        return;
    }
    match shutdown {
        ShutdownOutcome::NoChanges => {}
        ShutdownOutcome::LoggedOnly {
            suggested_message,
            restored_tampered,
        } => {
            if !restored_tampered.is_empty() {
                eprintln!(
                    "{DIM}warning: restored tampered file(s) at shutdown: {}{RESET}",
                    restored_tampered.join(", ")
                );
            }
            if !quiet_banners {
                eprintln!(
                    "{DIM}→ updated .capy/progress.md (not committed; suggested: `{suggested_message}`){RESET}"
                );
            }
        }
        ShutdownOutcome::Committed {
            commit_hash,
            message,
            restored_tampered,
        } => {
            if !restored_tampered.is_empty() {
                eprintln!(
                    "{DIM}warning: restored tampered file(s) at shutdown: {}{RESET}",
                    restored_tampered.join(", ")
                );
            }
            if !quiet_banners {
                eprintln!("{DIM}→ committed {commit_hash}: {message}{RESET}");
            }
        }
    }
}

async fn finish_project_session(
    env: &ChainEnv<'_>,
    ctx: &StartupContext,
    baseline_fingerprint: &capy_harness::git::TreeFingerprint,
    recorded: &SessionFeatureOutcome,
    end_reason: SessionEndReason,
    protected_guard: &Arc<Mutex<ProtectedFiles>>,
    commit_policy: CommitPolicy,
) -> anyhow::Result<ShutdownOutcome> {
    #[cfg(not(feature = "tui"))]
    let _ = env;
    Ok(finish_session_since(
        ctx,
        baseline_fingerprint,
        recorded,
        end_reason,
        protected_guard,
        commit_policy,
        |status, suggested_msg| {
            #[cfg(feature = "tui")]
            if let Some(ref bridge) = env.tui_bridge {
                let mut body = String::new();
                if !status.trim().is_empty() {
                    body.push_str(status);
                    body.push_str("\n\n");
                }
                body.push_str(&format!("Proposed commit message:\n{suggested_msg}"));
                return bridge.confirm_blocking("Commit Feature Changes?", body);
            }
            eprintln!("\n{DIM}--- session shutdown ---{RESET}");
            if !status.trim().is_empty() {
                eprintln!("{status}");
            }
            eprintln!("Proposed commit message: {suggested_msg}");
            prompt_yes_no("Commit these changes?")
        },
    )
    .await?)
}

fn final_commit_policy(opts: &ProjectSessionOptions) -> CommitPolicy {
    if opts.print {
        if opts.auto_commit {
            CommitPolicy::AutoCommit
        } else {
            CommitPolicy::Skip
        }
    } else {
        CommitPolicy::Prompt
    }
}

/// Taps an `AgentEvent` channel to record project-relative file paths read or edited
/// during the session (used by the forced-reset fallback handoff synthesizer).
async fn tap_files_seen(
    mut rx: mpsc::Receiver<agent::AgentEvent>,
    tx: mpsc::Sender<agent::AgentEvent>,
    files_seen: Arc<Mutex<Vec<String>>>,
) {
    let mut call_names: HashMap<String, String> = HashMap::new();
    while let Some(ev) = rx.recv().await {
        match &ev {
            agent::AgentEvent::ToolCallStarted { id, name } => {
                call_names.insert(id.clone(), name.clone());
            }
            agent::AgentEvent::ToolCallArguments { id, arguments } => {
                if let Some(name) = call_names.get(id)
                    && matches!(name.as_str(), "read_file" | "write_file" | "edit_file")
                    && let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments)
                    && let Some(path) = val.get("path").and_then(|v| v.as_str())
                {
                    let mut list = files_seen.lock().expect("files_seen mutex poisoned");
                    if !list.iter().any(|p| p == path) {
                        list.push(path.to_string());
                    }
                }
            }
            agent::AgentEvent::ToolResult { id, .. } => {
                call_names.remove(id);
            }
            _ => {}
        }
        if tx.send(ev).await.is_err() {
            break;
        }
    }
}

struct ChainEnv<'a> {
    app_config: &'a config::AppConfig,
    loaded_prompts: &'a prompts::Prompts,
    user_config_dir: Option<PathBuf>,
    provider: &'a dyn capy_core::provider::Provider,
    role_config: &'a config::ResolvedRoleConfig,
    evaluator: Option<(
        &'a dyn capy_core::provider::Provider,
        &'a config::ResolvedRoleConfig,
    )>,
    price: Option<config::ModelPrice>,
    eval_price: Option<config::ModelPrice>,
    opts: ProjectSessionOptions,
    timeout: Duration,
    resets_enabled: bool,
    max_resets: u32,
    quiet_banners: bool,
    quiet_warnings: bool,
    sandbox: Arc<capy_core::sandbox::SandboxRuntime>,
    #[cfg(feature = "tui")]
    tui_bridge: Option<TuiProjectBridge>,
}

struct ChainState {
    locked_feature: Option<FeatureId>,
    chain_id: Option<String>,
    parent_session_id: Option<String>,
    chain_start_fingerprint: Option<capy_harness::git::TreeFingerprint>,
    collector: headless::HeadlessCollector,
    wrap_up_counter: Arc<AtomicU32>,
    protected_guard: Option<Arc<Mutex<ProtectedFiles>>>,
    path_guard: Option<capy_tools::PathGuard>,
    registry: Option<tool::Registry>,
    #[cfg(feature = "mcp")]
    mcp_manager: Option<capy_mcp::McpManager>,
    #[cfg(feature = "codeintel")]
    codeintel: Option<Arc<capy_codeintel::CodeIntel>>,
}

struct AttemptResult {
    outcome: agent::TurnOutcome,
    recorded: SessionFeatureOutcome,
    submitted_report: Option<SprintReport>,
    maybe_handoff: Option<HandoffNote>,
    reset_was_requested: bool,
    files_seen: Vec<String>,
    session_id: String,
    session_writer: session::SessionWriter,
    meta: headless::RunMeta,
    phase: SessionPhase,
}

impl ChainState {
    /// Initializes `ProtectedFiles`, `PathGuard`, built-in tools, and MCP servers
    /// once after the first `prepare_session` succeeds, then refreshes the snapshot
    /// on subsequent reset iterations without re-spawning MCP servers.
    async fn prepare_guards_and_registry(
        &mut self,
        env: &ChainEnv<'_>,
        project_root: &Path,
    ) -> anyhow::Result<Arc<Mutex<ProtectedFiles>>> {
        let fresh_snapshot = ProtectedFiles::snapshot(project_root)?;
        if let Some(guard) = &self.protected_guard {
            *guard.lock().expect("protected files mutex poisoned") = fresh_snapshot;
            return Ok(Arc::clone(guard));
        }

        let guard = Arc::new(Mutex::new(fresh_snapshot));
        let path_guard = capy_tools::PathGuard::with_extra_denies(
            project_root,
            &env.app_config.permissions.deny_paths,
        )?
        .with_write_denies(&protected_write_deny_patterns())?;

        #[cfg_attr(not(any(feature = "mcp", feature = "codeintel")), allow(unused_mut))]
        let mut registry = registry_for_role(RoleRegistrySpec {
            role: Role::Generator,
            path_guard: &path_guard,
            prompts: env.loaded_prompts,
            timeout_secs: env.app_config.timeout_secs,
            protected_guard: Arc::clone(&guard),
            evaluator_command_log: None,
            extra_tools: Vec::new(),
            sandbox: Some(Arc::clone(&env.sandbox)),
        });

        #[cfg(feature = "codeintel")]
        if env.app_config.codeintel.enabled {
            match capy_codeintel::CodeIntel::start_if_eligible(
                project_root,
                path_guard.clone(),
                env.app_config.codeintel.clone(),
                true,
            )
            .await
            {
                Ok(Some(ci)) => {
                    crate::attach_codeintel_to_registry(
                        &ci,
                        &mut registry,
                        &path_guard,
                        env.loaded_prompts,
                        env.app_config.timeout_secs,
                        true,
                    );
                    self.codeintel = Some(ci);
                }
                Ok(None) => {}
                Err(err) => {
                    if !env.quiet_warnings {
                        eprintln!("{DIM}warning: code intelligence unavailable: {err}{RESET}");
                    }
                }
            }
        }

        #[cfg(feature = "mcp")]
        {
            let (manager, _) = crate::connect_mcp_tools(
                env.app_config,
                &mut registry,
                env.quiet_banners,
                env.quiet_warnings,
                |t| GuardedTool::wrap(t, Arc::clone(&guard)),
            )
            .await;
            self.mcp_manager = manager;
        }
        #[cfg(not(feature = "mcp"))]
        let _ = crate::warn_disabled_mcp(env.app_config, env.quiet_warnings);

        self.protected_guard = Some(Arc::clone(&guard));
        self.path_guard = Some(path_guard);
        self.registry = Some(registry);
        Ok(guard)
    }
}

async fn log_startup_banner(env: &ChainEnv<'_>, ctx: &StartupContext) {
    let smoke_badge = match &ctx.smoke {
        Some(s) if s.passed => "smoke: PASS",
        Some(_) => "smoke: FAIL (fix baseline first)",
        None => "smoke: none",
    };
    let strat_badge = match env.role_config.profile.strategy {
        context::ContextStrategy::Reset => {
            format!("reset @ {}%", env.role_config.profile.reset_threshold_pct)
        }
        context::ContextStrategy::Compact => "compact".into(),
    };
    let eval_badge = match env.evaluator {
        Some((ev, _)) => format!(" · evaluator: {}", ev.model()),
        None => " · evaluator: off".into(),
    };
    let banner = format!(
        "[generator] {} · project `{}` · feature {} (P{}) · {smoke_badge} · {strat_badge}{eval_badge}",
        env.provider.model(),
        ctx.features.project,
        ctx.picked_feature.id,
        ctx.picked_feature.priority
    );

    #[cfg(feature = "tui")]
    if let Some(ref bridge) = env.tui_bridge {
        for warning in &ctx.warnings {
            bridge.notice(format!("warning: {warning}")).await;
        }
        bridge.notice(banner).await;
        if let Some(archived) = &ctx.archived_handoff_path
            && ctx.handoff.is_some()
        {
            bridge
                .notice(format!(
                    "continuing from handoff note (archived to {})",
                    archived.display()
                ))
                .await;
        }
        return;
    }

    if !env.quiet_warnings {
        for warning in &ctx.warnings {
            eprintln!("{DIM}warning: {warning}{RESET}");
        }
    }
    if env.quiet_banners {
        return;
    }
    eprintln!("{DIM}→ {banner}{RESET}");
    if let Some(archived) = &ctx.archived_handoff_path
        && ctx.handoff.is_some()
    {
        eprintln!(
            "{DIM}→ continuing from handoff note (archived to {}){RESET}",
            archived.display()
        );
    }
}

async fn emit_role_phase(
    env: &ChainEnv<'_>,
    role: Role,
    phase: &str,
    round: u32,
    model: &str,
) -> anyhow::Result<()> {
    #[cfg(feature = "tui")]
    if let Some(ref bridge) = env.tui_bridge {
        bridge
            .notice(format!(
                "[{}] {phase} (round {round}) · {model}",
                role.as_str()
            ))
            .await;
        return Ok(());
    }
    if !env.quiet_banners {
        eprintln!(
            "{DIM}[{}] {phase} (round {round}) · {model}{RESET}",
            role.as_str()
        );
    }
    if env.opts.print && env.opts.output_format == headless::OutputFormat::StreamJson {
        headless::write_stream_event(&headless::StreamJsonEvent::RolePhase {
            role: role.as_str().to_string(),
            phase: phase.to_string(),
            round,
            model: model.to_string(),
        })?;
    }
    Ok(())
}

struct RoleRenderParams<'a> {
    spec: SubAgentSpec<'a>,
    policy: &'a mut policy::Policy,
    context_mgr: &'a mut context::ContextManager,
    session_writer: &'a mut session::SessionWriter,
    price: Option<config::ModelPrice>,
    meta: &'a headless::RunMeta,
    emit_session_start: bool,
    hooks: agent::TurnHooks<'a>,
}

async fn run_role_render_loop(
    env: &ChainEnv<'_>,
    state: &mut ChainState,
    params: RoleRenderParams<'_>,
) -> anyhow::Result<capy_harness::roles::SubAgentResult> {
    let RoleRenderParams {
        spec,
        policy,
        context_mgr,
        session_writer,
        price,
        meta,
        emit_session_start,
        hooks,
    } = params;
    let (tx, rx) = mpsc::channel(64);
    #[cfg(feature = "tui")]
    if let Some(ref bridge) = env.tui_bridge {
        let agent_tx = bridge.agent_tx.clone();
        let fwd_task = tokio::spawn(async move {
            let mut rx = rx;
            while let Some(ev) = rx.recv().await {
                if agent_tx.send(ev).await.is_err() {
                    break;
                }
            }
        });
        let res = run_sub_agent(
            spec,
            policy,
            context_mgr,
            Some(session_writer),
            tx,
            bridge.cancel.notified(),
            hooks,
        )
        .await;
        let _ = fwd_task.await;
        return Ok(res);
    }
    if env.opts.print {
        let run = run_sub_agent(
            spec,
            policy,
            context_mgr,
            Some(session_writer),
            tx,
            tokio::signal::ctrl_c(),
            hooks,
        );
        let render = async {
            match env.opts.output_format {
                headless::OutputFormat::Text => {
                    headless::render_text_into(rx, price, &mut state.collector).await
                }
                headless::OutputFormat::Json => {
                    headless::collect_json_into(rx, price, &mut state.collector).await
                }
                headless::OutputFormat::StreamJson => {
                    headless::render_stream_json_into(
                        rx,
                        meta,
                        price,
                        emit_session_start,
                        &mut state.collector,
                    )
                    .await
                }
            }
        };
        let (res, render_res) = tokio::join!(run, render);
        render_res?;
        Ok(res)
    } else {
        let interactive_stdin = std::io::stdin().is_terminal();
        let (res, render_res) = tokio::join!(
            run_sub_agent(
                spec,
                policy,
                context_mgr,
                Some(session_writer),
                tx,
                tokio::signal::ctrl_c(),
                hooks,
            ),
            cli::render_events(
                rx,
                env.app_config.show_reasoning,
                price,
                move |preview, allow_session| {
                    if interactive_stdin {
                        repl::prompt_approval(preview, allow_session)
                    } else {
                        cli::prompt_approval(preview, allow_session)
                    }
                },
            ),
        );
        render_res?;
        Ok(res)
    }
}

enum ContractOutcome {
    Agreed(SprintContract),
    Cancelled,
}

async fn negotiate_sprint_contract(
    env: &ChainEnv<'_>,
    state: &mut ChainState,
    ctx: &StartupContext,
    sprint_paths: &SprintPaths,
    protected_guard: &Arc<Mutex<ProtectedFiles>>,
    stream_started: &mut bool,
) -> anyhow::Result<ContractOutcome> {
    let (eval_provider, eval_role) = env.evaluator.expect("evaluator configured for contract");
    if !env.app_config.v2.use_sprint_contracts {
        let default_contract =
            SprintContract::default_from_feature(&sprint_paths.sprint_id, &ctx.picked_feature);
        default_contract.save(sprint_paths, protected_guard)?;
        return Ok(ContractOutcome::Agreed(default_contract));
    }

    let path_guard = state
        .path_guard
        .as_ref()
        .expect("path_guard initialized")
        .clone();
    let (loaded_agents, agents_warning) =
        load_agents_with_notice(env.app_config, &path_guard, env.quiet_warnings);
    #[cfg(feature = "tui")]
    if let (Some(warn), Some(bridge)) = (agents_warning, env.tui_bridge.as_ref()) {
        bridge.notice(warn).await;
    }
    #[cfg(not(feature = "tui"))]
    let _ = agents_warning;
    #[cfg(feature = "codeintel")]
    let repo_map_text = crate::render_clamped_repo_map(state.codeintel.as_deref(), env.app_config);
    #[cfg(not(feature = "codeintel"))]
    let repo_map_text: Option<String> = None;
    let base_system = env.loaded_prompts.system_with_context(
        &ctx.project_root.display().to_string(),
        loaded_agents.as_ref().map(|a| a.text.as_str()),
        repo_map_text.as_deref(),
    );
    let gen_sys = compose_role_system_prompt(
        &base_system,
        Role::Generator,
        env.user_config_dir.as_deref(),
    );
    let eval_sys = compose_role_system_prompt(
        &base_system,
        Role::Evaluator,
        env.user_config_dir.as_deref(),
    );

    let max_rounds = env.app_config.v2.max_contract_rounds;
    let mut prev_feedback: Option<(String, Vec<String>)> = None;
    let mut latest_draft: Option<SprintContract> = None;

    for round in 1..=max_rounds {
        // 1. Generator proposes contract (read-only + propose_contract)
        emit_role_phase(
            env,
            Role::Generator,
            "sprint contract proposal",
            round,
            env.provider.model(),
        )
        .await?;
        let draft_slot: Arc<Mutex<Option<SprintContract>>> = Arc::new(Mutex::new(None));
        let stop_flag = Arc::new(AtomicBool::new(false));
        #[cfg_attr(not(feature = "codeintel"), allow(unused_mut))]
        let mut gen_reg = registry_for_role(RoleRegistrySpec {
            role: Role::Planner, // read-only search + propose_contract only during contract phase
            path_guard: &path_guard,
            prompts: env.loaded_prompts,
            timeout_secs: env.app_config.timeout_secs,
            protected_guard: Arc::clone(protected_guard),
            evaluator_command_log: None,
            extra_tools: vec![
                ProposeContractTool {
                    sprint_paths: sprint_paths.clone(),
                    feature_id: ctx.picked_feature.id.clone(),
                    round,
                    guard: Arc::clone(protected_guard),
                    out: Arc::clone(&draft_slot),
                    stop_flag: Arc::clone(&stop_flag),
                }
                .boxed(),
            ],
            sandbox: Some(Arc::clone(&env.sandbox)),
        });
        #[cfg(feature = "codeintel")]
        if let Some(ref ci) = state.codeintel {
            ci.register_tools(
                &mut gen_reg,
                env.loaded_prompts,
                env.app_config.timeout_secs,
            );
        }
        let mut gen_session = session::SessionWriter::create_with_chain(
            &ctx.project_root,
            env.provider.model(),
            state
                .chain_id
                .as_ref()
                .map(|cid| session::SessionChainMeta {
                    chain_id: cid.clone(),
                    parent_session_id: state.parent_session_id.clone(),
                    role: Some(Role::Generator.as_str().into()),
                }),
        )?
        .with_quiet(env.quiet_warnings)
        .with_record_full_requests(env.app_config.checkpoints.record_full_requests);
        let gen_sid = gen_session.id().to_string();
        let gen_meta = headless::RunMeta {
            session_id: Some(gen_sid.clone()),
            provider: env.provider.name().to_string(),
            model: env.provider.model().to_string(),
        };
        let mut gen_policy = policy::Policy::from_config(&env.app_config.permissions)
            .with_headless(env.opts.print)
            .with_override("propose_contract", policy::Decision::Allow);
        let mut gen_ctx = build_context_manager_for_profile(
            env.app_config,
            &env.role_config.profile,
            env.loaded_prompts,
        );
        let gen_cfg = agent::Config {
            max_turns: env.role_config.max_turns,
            temperature: env.opts.temperature.or(env.role_config.temperature),
        };
        let prop_prompt = build_contract_proposal_prompt(
            &ctx.picked_feature,
            &ctx.verify,
            round,
            prev_feedback
                .as_ref()
                .map(|(fb, ch)| (fb.as_str(), ch.as_slice())),
        );
        let emit_start = !*stream_started;
        *stream_started = true;
        let gen_res = run_role_render_loop(
            env,
            state,
            RoleRenderParams {
                spec: SubAgentSpec {
                    role: Role::Generator,
                    provider: env.provider,
                    registry: &gen_reg,
                    agent_config: &gen_cfg,
                    system_prompt: gen_sys.clone(),
                    user_prompt: prop_prompt,
                },
                policy: &mut gen_policy,
                context_mgr: &mut gen_ctx,
                session_writer: &mut gen_session,
                price: env.price,
                meta: &gen_meta,
                emit_session_start: emit_start,
                hooks: agent::TurnHooks {
                    stop_flag: Some(stop_flag),
                    ..agent::TurnHooks::default()
                },
            },
        )
        .await?;
        state.parent_session_id = Some(gen_sid);
        match gen_res.outcome {
            agent::TurnOutcome::Cancelled => {
                return Ok(ContractOutcome::Cancelled);
            }
            agent::TurnOutcome::Completed(Err(e)) => return Err(e.into()),
            _ => {}
        }
        let draft = draft_slot
            .lock()
            .expect("contract draft mutex")
            .clone()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "generator finished contract round {round} without calling `propose_contract`"
                )
            })?;
        latest_draft = Some(draft.clone());

        // 2. Evaluator reviews contract (read-only + review_contract)
        emit_role_phase(
            env,
            Role::Evaluator,
            "sprint contract review",
            round,
            eval_provider.model(),
        )
        .await?;
        let review_slot: Arc<Mutex<Option<ContractReview>>> = Arc::new(Mutex::new(None));
        let eval_stop = Arc::new(AtomicBool::new(false));
        #[cfg_attr(not(feature = "codeintel"), allow(unused_mut))]
        let mut eval_reg = registry_for_role(RoleRegistrySpec {
            role: Role::Planner, // read-only search + review_contract only during contract review
            path_guard: &path_guard,
            prompts: env.loaded_prompts,
            timeout_secs: env.app_config.timeout_secs,
            protected_guard: Arc::clone(protected_guard),
            evaluator_command_log: None,
            extra_tools: vec![
                ReviewContractTool {
                    sprint_paths: sprint_paths.clone(),
                    draft: draft.clone(),
                    guard: Arc::clone(protected_guard),
                    out: Arc::clone(&review_slot),
                    stop_flag: Arc::clone(&eval_stop),
                }
                .boxed(),
            ],
            sandbox: Some(Arc::clone(&env.sandbox)),
        });
        #[cfg(feature = "codeintel")]
        if let Some(ref ci) = state.codeintel {
            ci.register_tools(
                &mut eval_reg,
                env.loaded_prompts,
                env.app_config.timeout_secs,
            );
        }
        let mut eval_session = session::SessionWriter::create_with_chain(
            &ctx.project_root,
            eval_provider.model(),
            state
                .chain_id
                .as_ref()
                .map(|cid| session::SessionChainMeta {
                    chain_id: cid.clone(),
                    parent_session_id: state.parent_session_id.clone(),
                    role: Some(Role::Evaluator.as_str().into()),
                }),
        )?
        .with_quiet(env.quiet_warnings)
        .with_record_full_requests(env.app_config.checkpoints.record_full_requests);
        let eval_sid = eval_session.id().to_string();
        let eval_meta = headless::RunMeta {
            session_id: Some(eval_sid.clone()),
            provider: eval_provider.name().to_string(),
            model: eval_provider.model().to_string(),
        };
        let mut eval_policy = policy::Policy::from_config(&env.app_config.permissions)
            .with_headless(env.opts.print)
            .with_override("review_contract", policy::Decision::Allow);
        let mut eval_ctx = build_context_manager_for_profile(
            env.app_config,
            &eval_role.profile,
            env.loaded_prompts,
        );
        let eval_cfg = agent::Config {
            max_turns: eval_role.max_turns,
            temperature: env.opts.temperature.or(eval_role.temperature),
        };
        let eval_price = env.eval_price;
        let review_prompt = build_contract_review_prompt(&ctx.picked_feature, &draft);
        let eval_res = run_role_render_loop(
            env,
            state,
            RoleRenderParams {
                spec: SubAgentSpec {
                    role: Role::Evaluator,
                    provider: eval_provider,
                    registry: &eval_reg,
                    agent_config: &eval_cfg,
                    system_prompt: eval_sys.clone(),
                    user_prompt: review_prompt,
                },
                policy: &mut eval_policy,
                context_mgr: &mut eval_ctx,
                session_writer: &mut eval_session,
                price: eval_price,
                meta: &eval_meta,
                emit_session_start: false,
                hooks: agent::TurnHooks {
                    stop_flag: Some(eval_stop),
                    ..agent::TurnHooks::default()
                },
            },
        )
        .await?;
        state.parent_session_id = Some(eval_sid);
        match eval_res.outcome {
            agent::TurnOutcome::Cancelled => {
                return Ok(ContractOutcome::Cancelled);
            }
            agent::TurnOutcome::Completed(Err(e)) => return Err(e.into()),
            _ => {}
        }
        let review = review_slot
            .lock()
            .expect("contract review mutex")
            .clone()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "evaluator finished contract round {round} without calling `review_contract`"
                )
            })?;

        if review.accepted {
            let mut agreed = draft;
            agreed.agreed = true;
            return Ok(ContractOutcome::Agreed(agreed));
        }

        prev_feedback = Some((review.feedback, review.requested_changes));
    }

    // Round cap reached without agreement.
    let mut final_draft = latest_draft.expect("at least 1 contract round ran");
    if env.opts.print {
        return Err(anyhow::anyhow!(
            "sprint contract unresolved after {max_rounds} round(s) (headless mode fails fast; \
             last evaluator feedback: {})",
            prev_feedback
                .as_ref()
                .map(|(fb, _)| fb.as_str())
                .unwrap_or("(none)")
        ));
    }

    let proceed = {
        #[cfg(feature = "tui")]
        let tui_proceed = if let Some(ref bridge) = env.tui_bridge {
            let mut body = format!(
                "Sprint contract not agreed after {max_rounds} round(s).\n\n{}\n",
                final_draft.render_markdown()
            );
            if let Some((fb, changes)) = &prev_feedback {
                body.push_str(&format!("\nLatest Evaluator feedback: {fb}\n"));
                for ch in changes {
                    body.push_str(&format!("  - {ch}\n"));
                }
            }
            body.push_str("\nProceed with this latest sprint contract draft anyway?");
            Some(bridge.confirm("Sprint Contract Not Agreed", body).await)
        } else {
            None
        };
        #[cfg(not(feature = "tui"))]
        let tui_proceed: Option<bool> = None;

        if let Some(p) = tui_proceed {
            p
        } else {
            eprintln!(
                "\n{DIM}⚠ Sprint contract not agreed after {max_rounds} round(s).{RESET}\n{}",
                final_draft.render_markdown()
            );
            if let Some((fb, changes)) = &prev_feedback {
                eprintln!("Latest Evaluator feedback: {fb}");
                for ch in changes {
                    eprintln!("  - {ch}");
                }
            }
            prompt_yes_no("Proceed with this latest sprint contract draft anyway?")
        }
    };
    if proceed {
        final_draft.agreed = true;
        final_draft.save(sprint_paths, protected_guard)?;
        Ok(ContractOutcome::Agreed(final_draft))
    } else {
        Err(anyhow::anyhow!(
            "aborted by user after sprint contract round cap ({max_rounds})"
        ))
    }
}

struct EvalGradeParams<'a> {
    sprint_paths: &'a SprintPaths,
    contract: &'a SprintContract,
    report: Option<&'a SprintReport>,
    protected_guard: &'a Arc<Mutex<ProtectedFiles>>,
    eval_round: u32,
}

async fn run_evaluator_grade(
    env: &ChainEnv<'_>,
    state: &mut ChainState,
    ctx: &StartupContext,
    params: EvalGradeParams<'_>,
) -> anyhow::Result<(Option<SprintVerdict>, bool, bool)> {
    let EvalGradeParams {
        sprint_paths,
        contract,
        report,
        protected_guard,
        eval_round,
    } = params;
    let (eval_provider, eval_role) = env.evaluator.expect("evaluator configured for grading");
    let diff = git::unified_diff(&ctx.project_root).await?;
    let diff_stat = git::diff_stat(&ctx.project_root).await?;
    let compiled_pats = compile_stub_patterns(&ctx.verify.stub_patterns)?;
    let stub_matches = stub_scan(&diff, &compiled_pats);
    let stub_flags: Vec<String> = stub_matches
        .iter()
        .map(|m| format!("{}:{} ({}) — {}", m.file, m.line, m.pattern, m.snippet))
        .collect();

    if !stub_matches.is_empty() && !env.quiet_banners {
        eprintln!(
            "{DIM}[evaluator] stub_scan flagged {} potential stub(s) in diff{RESET}",
            stub_matches.len()
        );
    }

    let before_fp = git::non_capy_tree_fingerprint(&ctx.project_root).await?;
    let features_before = std::fs::read(ctx.project_root.join(FEATURES_REL_PATH)).ok();
    let diff_excerpt = if diff.len() <= 8_000 {
        diff
    } else {
        let cut = diff.floor_char_boundary(8_000);
        format!(
            "{}\n... [diff truncated; use `read_file` or `git diff` to inspect more]",
            &diff[..cut]
        )
    };

    let path_guard = state
        .path_guard
        .as_ref()
        .expect("path_guard initialized")
        .clone();
    let (loaded_agents, agents_warning) =
        load_agents_with_notice(env.app_config, &path_guard, env.quiet_warnings);
    #[cfg(feature = "tui")]
    if let (Some(warn), Some(bridge)) = (agents_warning, env.tui_bridge.as_ref()) {
        bridge.notice(warn).await;
    }
    #[cfg(not(feature = "tui"))]
    let _ = agents_warning;
    #[cfg(feature = "codeintel")]
    let repo_map_text = crate::render_clamped_repo_map(state.codeintel.as_deref(), env.app_config);
    #[cfg(not(feature = "codeintel"))]
    let repo_map_text: Option<String> = None;
    let base_system = env.loaded_prompts.system_with_context(
        &ctx.project_root.display().to_string(),
        loaded_agents.as_ref().map(|a| a.text.as_str()),
        repo_map_text.as_deref(),
    );
    let eval_sys = compose_role_system_prompt(
        &base_system,
        Role::Evaluator,
        env.user_config_dir.as_deref(),
    );

    let cmd_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let verdict_slot: Arc<Mutex<Option<SprintVerdict>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));
    #[cfg_attr(not(feature = "codeintel"), allow(unused_mut))]
    let mut eval_reg = registry_for_role(RoleRegistrySpec {
        role: Role::Evaluator,
        path_guard: &path_guard,
        prompts: env.loaded_prompts,
        timeout_secs: env.app_config.timeout_secs,
        protected_guard: Arc::clone(protected_guard),
        evaluator_command_log: Some(Arc::clone(&cmd_log)),
        extra_tools: vec![
            GradeSprintTool {
                project_root: ctx.project_root.clone(),
                sprint_paths: sprint_paths.clone(),
                feature: ctx.picked_feature.clone(),
                contract: contract.clone(),
                round: eval_round,
                stub_flags,
                executed_commands: Arc::clone(&cmd_log),
                guard: Arc::clone(protected_guard),
                out: Arc::clone(&verdict_slot),
                stop_flag: Arc::clone(&stop_flag),
            }
            .boxed(),
        ],
        sandbox: Some(Arc::clone(&env.sandbox)),
    });
    #[cfg(feature = "codeintel")]
    if let Some(ref ci) = state.codeintel {
        ci.register_tools(
            &mut eval_reg,
            env.loaded_prompts,
            env.app_config.timeout_secs,
        );
    }

    let mut eval_session = session::SessionWriter::create_with_chain(
        &ctx.project_root,
        eval_provider.model(),
        state
            .chain_id
            .as_ref()
            .map(|cid| session::SessionChainMeta {
                chain_id: cid.clone(),
                parent_session_id: state.parent_session_id.clone(),
                role: Some(Role::Evaluator.as_str().into()),
            }),
    )?
    .with_quiet(env.quiet_warnings)
    .with_record_full_requests(env.app_config.checkpoints.record_full_requests);
    let eval_sid = eval_session.id().to_string();
    let eval_meta = headless::RunMeta {
        session_id: Some(eval_sid.clone()),
        provider: eval_provider.name().to_string(),
        model: eval_provider.model().to_string(),
    };
    let mut eval_policy = build_evaluator_policy(
        &env.app_config.permissions,
        &ctx.verify,
        &ctx.picked_feature,
        env.opts.print,
    );
    let mut eval_ctx =
        build_context_manager_for_profile(env.app_config, &eval_role.profile, env.loaded_prompts);
    let eval_cfg = agent::Config {
        max_turns: eval_role.max_turns,
        temperature: env.opts.temperature.or(eval_role.temperature),
    };
    let eval_price = env.eval_price;
    let prompt = build_evaluator_grade_prompt(
        &ctx.picked_feature,
        contract,
        report,
        &stub_matches,
        &diff_stat,
        &diff_excerpt,
        eval_round,
    );

    emit_role_phase(
        env,
        Role::Evaluator,
        "grading sprint",
        eval_round,
        eval_provider.model(),
    )
    .await?;
    state.collector.record_eval_round();

    let eval_res = run_role_render_loop(
        env,
        state,
        RoleRenderParams {
            spec: SubAgentSpec {
                role: Role::Evaluator,
                provider: eval_provider,
                registry: &eval_reg,
                agent_config: &eval_cfg,
                system_prompt: eval_sys,
                user_prompt: prompt,
            },
            policy: &mut eval_policy,
            context_mgr: &mut eval_ctx,
            session_writer: &mut eval_session,
            price: eval_price,
            meta: &eval_meta,
            emit_session_start: false,
            hooks: agent::TurnHooks {
                stop_flag: Some(stop_flag),
                ..agent::TurnHooks::default()
            },
        },
    )
    .await?;
    state.parent_session_id = Some(eval_sid);

    let cancelled = matches!(eval_res.outcome, agent::TurnOutcome::Cancelled);
    if let agent::TurnOutcome::Completed(Err(e)) = eval_res.outcome {
        return Err(e.into());
    }

    // Side-effect guard: verify Evaluator didn't modify any non-`.capy/` repo files via bash/run.
    let verdict = verdict_slot.lock().expect("verdict mutex").clone();
    let after_fp = git::non_capy_tree_fingerprint(&ctx.project_root).await?;
    let dirtied_tree = after_fp != before_fp;
    if dirtied_tree {
        if let Some(orig_bytes) = features_before {
            let _ =
                capy_tools::write_atomic(&ctx.project_root.join(FEATURES_REL_PATH), &orig_bytes);
            let _ = protected_guard
                .lock()
                .expect("protected files mutex poisoned")
                .refresh_path(FEATURES_REL_PATH);
        }
        if !env.quiet_warnings {
            eprintln!(
                "{DIM}warning: evaluator modified working tree during grading; invalidating round{RESET}"
            );
        }
    }

    Ok((verdict, cancelled, dirtied_tree))
}

struct AttemptParams<'a> {
    reset_index: u32,
    eval_round: u32,
    sprint_paths: Option<&'a SprintPaths>,
    contract: Option<&'a SprintContract>,
    previous_feedback: Option<&'a str>,
}

async fn run_chain_attempt(
    env: &ChainEnv<'_>,
    state: &mut ChainState,
    ctx: &StartupContext,
    params: AttemptParams<'_>,
    stream_started: &mut bool,
) -> anyhow::Result<AttemptResult> {
    let AttemptParams {
        reset_index,
        eval_round,
        sprint_paths,
        contract,
        previous_feedback,
    } = params;
    let phase = SessionPhase::start();
    let protected_guard = state
        .prepare_guards_and_registry(env, &ctx.project_root)
        .await?;
    let evaluator_enabled = env.evaluator.is_some();

    let effective_prompt = augment_generator_prompt(
        &ctx.initial_prompt,
        contract,
        previous_feedback,
        evaluator_enabled,
        eval_round,
    );

    let mut session_writer = session::SessionWriter::create_with_chain(
        &ctx.project_root,
        env.provider.model(),
        state
            .chain_id
            .as_ref()
            .map(|cid| session::SessionChainMeta {
                chain_id: cid.clone(),
                parent_session_id: state.parent_session_id.clone(),
                role: Some(Role::Generator.as_str().into()),
            }),
    )?
    .with_quiet(env.quiet_warnings)
    .with_record_full_requests(env.app_config.checkpoints.record_full_requests);
    let session_id = session_writer.id().to_string();
    session_writer.append_or_warn(&session::SessionEvent::UserMessage {
        text: effective_prompt.clone(),
        ts: session::utc_now_rfc3339(),
    });

    if reset_index > 0
        && env.opts.print
        && env.opts.output_format == headless::OutputFormat::StreamJson
    {
        let synthesized = ctx
            .handoff
            .as_ref()
            .is_some_and(HandoffNote::synthesized_flag);
        headless::write_stream_event(&headless::StreamJsonEvent::SessionReset {
            next_session_id: session_id.clone(),
            reset_index,
            synthesized,
        })?;
    }

    let feature_outcome = Arc::new(Mutex::new(SessionFeatureOutcome::default()));
    let submitted_report: Arc<Mutex<Option<SprintReport>>> = Arc::new(Mutex::new(None));
    let recorded_handoff: Arc<Mutex<Option<HandoffNote>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let reset_requested = Arc::new(AtomicBool::new(false));
    let files_seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let registry = state.registry.as_mut().expect("registry initialized");
    registry.replace(
        FeaturesTool {
            project_root: ctx.project_root.clone(),
            verify: ctx.verify.clone(),
            active_feature: ctx.picked_feature.id.clone(),
            default_timeout: env.timeout,
            guard: Arc::clone(&protected_guard),
            outcome: Arc::clone(&feature_outcome),
            stop_flag: Arc::clone(&stop_flag),
            evaluator_enabled,
            sandbox: Some(Arc::clone(&env.sandbox)),
        }
        .boxed(),
    );
    if let Some(sp) = sprint_paths
        && evaluator_enabled
    {
        registry.replace(
            SubmitReportTool {
                project_root: ctx.project_root.clone(),
                sprint_paths: sp.clone(),
                verify: ctx.verify.clone(),
                active_feature: ctx.picked_feature.clone(),
                round: eval_round,
                default_timeout: env.timeout,
                guard: Arc::clone(&protected_guard),
                outcome: Arc::clone(&feature_outcome),
                out: Arc::clone(&submitted_report),
                stop_flag: Arc::clone(&stop_flag),
                sandbox: Some(Arc::clone(&env.sandbox)),
            }
            .boxed(),
        );
    }
    if env.resets_enabled {
        registry.replace(
            HandoffTool {
                project_root: ctx.project_root.clone(),
                active_feature: ctx.picked_feature.id.clone(),
                startup_fingerprint: ctx.startup_fingerprint.clone(),
                reset_requested: Arc::clone(&reset_requested),
                guard: Arc::clone(&protected_guard),
                feature_outcome: Arc::clone(&feature_outcome),
                recorded_handoff: Arc::clone(&recorded_handoff),
                stop_flag: Arc::clone(&stop_flag),
                chain_id: state.chain_id.clone(),
                session_id: Some(session_id.clone()),
            }
            .boxed(),
        );
    }

    let path_guard = state
        .path_guard
        .as_ref()
        .expect("path_guard initialized")
        .clone();
    let (loaded_agents, agents_warning) =
        load_agents_with_notice(env.app_config, &path_guard, env.quiet_warnings);
    #[cfg(feature = "tui")]
    if let (Some(warn), Some(bridge)) = (agents_warning, env.tui_bridge.as_ref()) {
        bridge.notice(warn).await;
    }
    #[cfg(not(feature = "tui"))]
    let _ = agents_warning;
    #[cfg(feature = "codeintel")]
    let repo_map_text = crate::render_clamped_repo_map(state.codeintel.as_deref(), env.app_config);
    #[cfg(not(feature = "codeintel"))]
    let repo_map_text: Option<String> = None;
    let base_system = env.loaded_prompts.system_with_context(
        &ctx.project_root.display().to_string(),
        loaded_agents.as_ref().map(|a| a.text.as_str()),
        repo_map_text.as_deref(),
    );
    let system_prompt = compose_role_system_prompt(
        &base_system,
        Role::Generator,
        env.user_config_dir.as_deref(),
    );

    let mut messages = vec![
        message::Message::System(system_prompt),
        message::Message::User(effective_prompt),
    ];
    let mut context_mgr = build_context_manager_for_profile(
        env.app_config,
        &env.role_config.profile,
        env.loaded_prompts,
    );
    let agent_config = agent::Config {
        max_turns: env.role_config.max_turns,
        temperature: env.opts.temperature.or(env.role_config.temperature),
    };
    let gen_perms = generator_permissions(
        &env.app_config.permissions,
        &ctx.verify,
        &ctx.picked_feature,
    );
    let mut policy = policy::Policy::from_config(&gen_perms)
        .with_headless(env.opts.print)
        .with_allow_writes(env.opts.allow_writes)
        .with_override("features", policy::Decision::Allow)
        .with_override("handoff", policy::Decision::Allow)
        .with_override("submit_report", policy::Decision::Allow);

    let mut wrap_up_checker = FeatureWrapUpChecker::new(
        ctx.project_root.clone(),
        ctx.picked_feature.clone(),
        ctx.verify.clone(),
        env.timeout,
        Arc::clone(&protected_guard),
        Arc::clone(&feature_outcome),
        Arc::clone(&state.wrap_up_counter),
    )
    .with_evaluator_enabled(evaluator_enabled)
    .with_sandbox(Arc::clone(&env.sandbox));

    let phase = phase.begin_work()?;

    let (raw_tx, raw_rx) = mpsc::channel(64);
    let (fwd_tx, fwd_rx) = mpsc::channel(64);
    let tap_task = tokio::spawn(tap_files_seen(raw_rx, fwd_tx, Arc::clone(&files_seen)));

    let rt = agent::Runtime {
        provider: env.provider,
        config: &agent_config,
        registry: state.registry.as_ref().expect("registry initialized"),
    };
    let turn_state = agent::TurnState {
        policy: &mut policy,
        history: &mut messages,
        session: Some(&mut session_writer),
        context: &mut context_mgr,
    };
    let mut cp_hook = capy_replay::AgentCheckpointHook::new(
        crate::time_travel::checkpoint_manager_for(&ctx.project_root, env.app_config),
    );
    let hooks = agent::TurnHooks {
        stop_flag: Some(Arc::clone(&stop_flag)),
        reset_requested: Some(Arc::clone(&reset_requested)),
        reset_grace_turns: agent::DEFAULT_RESET_GRACE_TURNS,
        wrap_up_checker: Some(&mut wrap_up_checker),
        checkpoint_hook: Some(&mut cp_hook),
    };
    let meta = headless::RunMeta {
        session_id: Some(session_id.clone()),
        provider: env.provider.name().to_string(),
        model: env.provider.model().to_string(),
    };

    let emit_start = !*stream_started;
    *stream_started = true;

    let tap = TurnTapChannels {
        raw_tx,
        fwd_rx,
        tap_task,
    };
    let outcome = {
        #[cfg(feature = "tui")]
        if let Some(ref bridge) = env.tui_bridge {
            let agent_tx = bridge.agent_tx.clone();
            let fwd_rx = tap.fwd_rx;
            let fwd_task = tokio::spawn(async move {
                let mut rx = fwd_rx;
                while let Some(ev) = rx.recv().await {
                    if agent_tx.send(ev).await.is_err() {
                        break;
                    }
                }
            });
            let outcome = agent::run_cancellable_with_hooks(
                rt,
                turn_state,
                tap.raw_tx,
                bridge.cancel.notified(),
                hooks,
            )
            .await;
            let _ = tap.tap_task.await;
            let _ = fwd_task.await;
            outcome
        } else {
            run_plain_chain_attempt(
                env,
                &mut state.collector,
                rt,
                turn_state,
                tap,
                hooks,
                (&meta, emit_start),
            )
            .await?
        }
        #[cfg(not(feature = "tui"))]
        {
            run_plain_chain_attempt(
                env,
                &mut state.collector,
                rt,
                turn_state,
                tap,
                hooks,
                (&meta, emit_start),
            )
            .await?
        }
    };

    let cp_warnings = cp_hook.take_warnings();
    if !cp_warnings.is_empty() {
        #[cfg(feature = "tui")]
        if let Some(ref b) = env.tui_bridge {
            for w in &cp_warnings {
                b.notice(w.clone()).await;
            }
        }
        if !env.quiet_warnings {
            for w in &cp_warnings {
                eprintln!("{DIM}{}{RESET}", capy_core::text::sanitize_terminal_text(w));
            }
        }
    }

    let recorded = feature_outcome
        .lock()
        .expect("feature outcome mutex poisoned")
        .clone();
    let submitted = submitted_report
        .lock()
        .expect("submitted report mutex poisoned")
        .clone();
    let maybe_handoff = recorded_handoff
        .lock()
        .expect("recorded handoff mutex poisoned")
        .clone();
    let seen = files_seen
        .lock()
        .expect("files_seen mutex poisoned")
        .clone();

    Ok(AttemptResult {
        outcome,
        recorded,
        submitted_report: submitted,
        maybe_handoff,
        reset_was_requested: reset_requested.load(Ordering::SeqCst),
        files_seen: seen,
        session_id,
        session_writer,
        meta,
        phase,
    })
}

async fn run_plain_chain_attempt(
    env: &ChainEnv<'_>,
    collector: &mut headless::HeadlessCollector,
    rt: agent::Runtime<'_>,
    turn_state: agent::TurnState<'_>,
    tap: TurnTapChannels,
    hooks: agent::TurnHooks<'_>,
    stream_meta: (&headless::RunMeta, bool),
) -> anyhow::Result<agent::TurnOutcome> {
    let (meta, emit_start) = stream_meta;
    if env.opts.print {
        let run = agent::run_cancellable_with_hooks(
            rt,
            turn_state,
            tap.raw_tx,
            tokio::signal::ctrl_c(),
            hooks,
        );
        let render = async {
            match env.opts.output_format {
                headless::OutputFormat::Text => {
                    headless::render_text_into(tap.fwd_rx, env.price, collector).await
                }
                headless::OutputFormat::Json => {
                    headless::collect_json_into(tap.fwd_rx, env.price, collector).await
                }
                headless::OutputFormat::StreamJson => {
                    headless::render_stream_json_into(
                        tap.fwd_rx, meta, env.price, emit_start, collector,
                    )
                    .await
                }
            }
        };
        let (outcome, render_res) = tokio::join!(run, render);
        let _ = tap.tap_task.await;
        render_res?;
        Ok(outcome)
    } else {
        let interactive_stdin = std::io::stdin().is_terminal();
        let (outcome, render_res) = tokio::join!(
            agent::run_cancellable_with_hooks(
                rt,
                turn_state,
                tap.raw_tx,
                tokio::signal::ctrl_c(),
                hooks,
            ),
            cli::render_events(
                tap.fwd_rx,
                env.app_config.show_reasoning,
                env.price,
                move |preview, allow_session| {
                    if interactive_stdin {
                        repl::prompt_approval(preview, allow_session)
                    } else {
                        cli::prompt_approval(preview, allow_session)
                    }
                },
            ),
        );
        let _ = tap.tap_task.await;
        render_res?;
        Ok(outcome)
    }
}

async fn handle_terminal_outcome(
    env: &ChainEnv<'_>,
    state: &mut ChainState,
    ctx: &StartupContext,
    attempt: AttemptResult,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    let protected_guard = state
        .protected_guard
        .as_ref()
        .expect("protected_guard initialized");
    let chain_baseline = state
        .chain_start_fingerprint
        .as_ref()
        .expect("chain_start_fingerprint initialized");

    let end_reason = match &attempt.outcome {
        agent::TurnOutcome::EarlyWrapUp { .. } => SessionEndReason::EarlyWrapUp,
        agent::TurnOutcome::Cancelled => SessionEndReason::Cancelled,
        agent::TurnOutcome::Completed(Err(agent::AgentError::MaxTurns(_))) => {
            SessionEndReason::MaxTurns
        }
        agent::TurnOutcome::Completed(Err(_)) | agent::TurnOutcome::ResetForced { .. } => {
            SessionEndReason::Error
        }
        agent::TurnOutcome::Completed(Ok(())) => SessionEndReason::ModelStopped,
    };
    let phase_outcome = match &attempt.outcome {
        agent::TurnOutcome::EarlyWrapUp { .. } => SessionOutcome::EarlyWrapUp,
        _ => SessionOutcome::Stopped,
    };
    let _done = attempt.phase.finish(phase_outcome)?;

    let shutdown = finish_project_session(
        env,
        ctx,
        chain_baseline,
        &attempt.recorded,
        end_reason,
        protected_guard,
        final_commit_policy(&env.opts),
    )
    .await?;
    report_shutdown_for_env(env, shutdown).await;

    if env.opts.print {
        let (status, error, malformed) = headless::outcome_status_and_error(&attempt.outcome);
        let collector = std::mem::take(&mut state.collector);
        let result = collector.into_result(attempt.meta, status, error, malformed);
        emit_json_result(env.opts.output_format, result, emitted_json)?;
    }

    match attempt.outcome {
        agent::TurnOutcome::Completed(res) => res.map(|()| exit::EXIT_OK).map_err(Into::into),
        agent::TurnOutcome::Cancelled => Ok(exit::EXIT_CANCELLED),
        agent::TurnOutcome::EarlyWrapUp { attempts } => {
            if !env.quiet_warnings && !env.opts.print {
                eprintln!(
                    "{DIM}⚠ session ended with unresolved early wrap-up after {attempts} attempt(s) (`{}` still failing){RESET}",
                    ctx.picked_feature.id
                );
            }
            Ok(exit::EXIT_ERROR)
        }
        agent::TurnOutcome::ResetForced { .. } => Ok(exit::EXIT_ERROR),
    }
}

struct ProjectSessionRoles<'a> {
    generator: (
        &'a dyn capy_core::provider::Provider,
        &'a config::ResolvedRoleConfig,
    ),
    evaluator: Option<(
        &'a dyn capy_core::provider::Provider,
        &'a config::ResolvedRoleConfig,
    )>,
}

/// Runs a project-memory session chain for one feature (startup → optional sprint
/// contract → guarded Generator loop + in-process resets → optional Evaluator grading
/// loop up to `max_eval_rounds` → shutdown).
pub async fn run_project_session(
    cwd: &Path,
    app_config: &config::AppConfig,
    loaded_prompts: &prompts::Prompts,
    generator: (
        &dyn capy_core::provider::Provider,
        &config::ResolvedRoleConfig,
    ),
    evaluator: Option<(
        &dyn capy_core::provider::Provider,
        &config::ResolvedRoleConfig,
    )>,
    opts: ProjectSessionOptions,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    run_project_session_impl(
        cwd,
        app_config,
        loaded_prompts,
        ProjectSessionRoles {
            generator,
            evaluator,
        },
        opts,
        emitted_json,
        #[cfg(feature = "tui")]
        None,
    )
    .await
}

/// Runs a project-memory feature session bridged directly into the live TUI.
#[cfg(feature = "tui")]
pub async fn run_project_session_with_bridge(
    cwd: &Path,
    app_config: &config::AppConfig,
    loaded_prompts: &prompts::Prompts,
    generator: (
        &dyn capy_core::provider::Provider,
        &config::ResolvedRoleConfig,
    ),
    evaluator: Option<(
        &dyn capy_core::provider::Provider,
        &config::ResolvedRoleConfig,
    )>,
    opts: ProjectSessionOptions,
    bridge: TuiProjectBridge,
) -> anyhow::Result<u8> {
    let mut emitted_json = false;
    run_project_session_impl(
        cwd,
        app_config,
        loaded_prompts,
        ProjectSessionRoles {
            generator,
            evaluator,
        },
        opts,
        &mut emitted_json,
        Some(bridge),
    )
    .await
}

async fn run_project_session_impl(
    cwd: &Path,
    app_config: &config::AppConfig,
    loaded_prompts: &prompts::Prompts,
    roles: ProjectSessionRoles<'_>,
    opts: ProjectSessionOptions,
    emitted_json: &mut bool,
    #[cfg(feature = "tui")] tui_bridge: Option<TuiProjectBridge>,
) -> anyhow::Result<u8> {
    let (provider, role_config) = roles.generator;
    let evaluator = roles.evaluator;
    #[cfg(feature = "tui")]
    let in_tui = tui_bridge.is_some();
    #[cfg(not(feature = "tui"))]
    let in_tui = false;
    let quiet_banners = opts.print || in_tui;
    let quiet_warnings = opts.output_format.is_json() || in_tui;
    let sandbox_verbosity = if in_tui {
        SandboxVerbosity::Silent
    } else if quiet_banners {
        SandboxVerbosity::QuietBanners
    } else {
        SandboxVerbosity::Normal
    };
    let sandbox = crate::init_sandbox_runtime(
        cwd,
        app_config,
        None,
        opts.no_sandbox,
        opts.print,
        sandbox_verbosity,
    )?;
    #[cfg(feature = "tui")]
    if let Some(ref bridge) = tui_bridge {
        for w in sandbox.status().warnings() {
            bridge.notice(format!("warning: {w}")).await;
        }
    }
    let model_catalog = catalog::ModelCatalog::load_best();
    let price =
        app_config.price_for_with_catalog(role_config.provider, provider.model(), &model_catalog);
    let eval_price = evaluator.and_then(|(ep, er)| {
        app_config.price_for_with_catalog(er.provider, ep.model(), &model_catalog)
    });
    let env = ChainEnv {
        app_config,
        loaded_prompts,
        user_config_dir: config::user_config_dir(),
        provider,
        role_config,
        evaluator,
        price,
        eval_price,
        timeout: Duration::from_secs(app_config.timeout_secs),
        resets_enabled: role_config.profile.strategy == context::ContextStrategy::Reset,
        max_resets: app_config.max_resets,
        quiet_banners,
        quiet_warnings,
        opts,
        sandbox,
        #[cfg(feature = "tui")]
        tui_bridge,
    };

    #[cfg(feature = "tui")]
    let mut trust_verified_in_tui = false;
    #[cfg(not(feature = "tui"))]
    let trust_verified_in_tui = false;

    #[cfg(feature = "tui")]
    if let Some(ref bridge) = env.tui_bridge {
        if !env.opts.trust_override && !ensure_project_trust_via_tui(cwd, false, bridge).await? {
            bridge
                .notice("project verification commands were not trusted — cancelled")
                .await;
            return Ok(exit::EXIT_CANCELLED);
        }
        trust_verified_in_tui = true;
    }

    let locked_feature = env
        .opts
        .requested_feature
        .as_deref()
        .map(FeatureId::new)
        .transpose()?;
    let trust_store = TrustStore::default_store()?;

    let mut state = ChainState {
        locked_feature,
        chain_id: None,
        parent_session_id: None,
        chain_start_fingerprint: None,
        collector: headless::HeadlessCollector::default(),
        wrap_up_counter: Arc::new(AtomicU32::new(0)),
        protected_guard: None,
        path_guard: None,
        registry: None,
        #[cfg(feature = "mcp")]
        mcp_manager: None,
        #[cfg(feature = "codeintel")]
        codeintel: None,
    };
    state.collector.set_role_metadata(
        Some(env.evaluator.is_some()),
        env.evaluator.map(|(p, _)| p.model().to_string()),
    );

    let max_eval_rounds = if env.evaluator.is_some() {
        env.app_config.v2.max_eval_rounds
    } else {
        1
    };

    let run_result: anyhow::Result<u8> = async {
        let mut sprint_paths: Option<SprintPaths> = None;
        let mut agreed_contract: Option<SprintContract> = None;
        let mut previous_eval_feedback: Option<String> = None;
        let mut stream_started = false;
        let mut total_resets = 0u32;

        for eval_round in 1..=max_eval_rounds {
            for reset_index in 0..=env.max_resets {
                let startup_outcome = prepare_session(
                    cwd,
                    &trust_store,
                    StartupOptions {
                        requested_feature: state.locked_feature.clone(),
                        trust_override: env.opts.trust_override
                            || trust_verified_in_tui
                            || total_resets > 0
                            || eval_round > 1,
                        interactive: !env.opts.print && !in_tui,
                        default_timeout: env.timeout,
                        handoff_archive_dir: None,
                        handoff_archive_label: Some(format!(
                            "consumed-e{eval_round}-r{reset_index}-{}",
                            session::utc_now_rfc3339()
                        )),
                        resets_enabled: env.resets_enabled,
                        sandbox: Some(Arc::clone(&env.sandbox)),
                    },
                    |summary| {
                        eprintln!(
                            "\n{}",
                            capy_core::text::sanitize_terminal_text(summary)
                        );
                        prompt_yes_no("Approve and trust these verification commands?")
                    },
                )
                .await?;

                let ctx = match startup_outcome {
                    StartupOutcome::AllPassing { project, total } => {
                        return emit_all_passing(&project, total, &env, emitted_json).await;
                    }
                    StartupOutcome::Ready(ctx) => ctx,
                };

                if state.locked_feature.is_none() {
                    state.locked_feature = Some(ctx.picked_feature.id.clone());
                }
                if state.chain_start_fingerprint.is_none() {
                    state.chain_start_fingerprint = Some(ctx.startup_fingerprint.clone());
                }
                if state.chain_id.is_none() {
                    state.chain_id = ctx
                        .handoff
                        .as_ref()
                        .and_then(|h| h.chain_id().map(ToString::to_string))
                        .or_else(|| Some(session::new_chain_id()));
                }
                if state.parent_session_id.is_none() {
                    state.parent_session_id = ctx
                        .handoff
                        .as_ref()
                        .and_then(|h| h.source_session_id().map(ToString::to_string));
                }
                state.collector.set_chain_id(state.chain_id.clone());

                let protected_guard = state
                    .prepare_guards_and_registry(&env, &ctx.project_root)
                    .await?;

                // Allocate sprint dir + negotiate sprint contract once before eval round 1.
                if env.evaluator.is_some() && sprint_paths.is_none() {
                    let sp = SprintPaths::allocate(&ctx.project_root, &ctx.picked_feature.id)?;
                    let contract = match negotiate_sprint_contract(
                        &env,
                        &mut state,
                        &ctx,
                        &sp,
                        &protected_guard,
                        &mut stream_started,
                    )
                    .await?
                    {
                        ContractOutcome::Agreed(c) => c,
                        ContractOutcome::Cancelled => {
                            if env.opts.print {
                                let collector = std::mem::take(&mut state.collector);
                                let meta = headless::RunMeta {
                                    session_id: state.parent_session_id.clone(),
                                    provider: env.provider.name().to_string(),
                                    model: env.provider.model().to_string(),
                                };
                                let result = collector.into_result(
                                    meta,
                                    headless::RunStatus::Cancelled,
                                    Some("cancelled".into()),
                                    None,
                                );
                                emit_json_result(env.opts.output_format, result, emitted_json)?;
                            }
                            return Ok(exit::EXIT_CANCELLED);
                        }
                    };
                    sprint_paths = Some(sp);
                    agreed_contract = Some(contract);
                }

                if reset_index == 0 {
                    log_startup_banner(&env, &ctx).await;
                    emit_role_phase(
                        &env,
                        Role::Generator,
                        "implementing feature",
                        eval_round,
                        env.provider.model(),
                    )
                    .await?;
                }

                let mut attempt = run_chain_attempt(
                    &env,
                    &mut state,
                    &ctx,
                    AttemptParams {
                        reset_index,
                        eval_round,
                        sprint_paths: sprint_paths.as_ref(),
                        contract: agreed_contract.as_ref(),
                        previous_feedback: previous_eval_feedback.as_deref(),
                    },
                    &mut stream_started,
                )
                .await?;
                let protected_guard = state
                    .protected_guard
                    .as_ref()
                    .expect("protected_guard initialized")
                    .clone();
                let chain_baseline = state
                    .chain_start_fingerprint
                    .as_ref()
                    .expect("chain_start_fingerprint initialized")
                    .clone();

                // 1a. Evaluator disabled & feature passed → final shutdown + exit 0!
                if attempt.recorded.passed && env.evaluator.is_none() {
                    let _done = attempt.phase.finish(SessionOutcome::FeaturePassed)?;
                    let shutdown = finish_project_session(
                        &env,
                        &ctx,
                        &chain_baseline,
                        &attempt.recorded,
                        SessionEndReason::FeaturePassed,
                        &protected_guard,
                        final_commit_policy(&env.opts),
                    )
                    .await?;
                    report_shutdown_for_env(&env, shutdown).await;
                    if env.opts.print {
                        let collector = std::mem::take(&mut state.collector);
                        let result = collector.into_result(
                            attempt.meta,
                            headless::RunStatus::Ok,
                            None,
                            None,
                        );
                        emit_json_result(env.opts.output_format, result, emitted_json)?;
                    }
                    return Ok(exit::EXIT_OK);
                }

                // 1b. Evaluator enabled & Generator submitted report → run stub_scan + Evaluator!
                if attempt.recorded.submitted_for_eval && env.evaluator.is_some() {
                    state.parent_session_id = Some(attempt.session_id.clone());
                    let sp = sprint_paths.as_ref().expect("sprint paths allocated");
                    let contract = agreed_contract.as_ref().expect("contract agreed");
                    let (maybe_verdict, eval_cancelled, dirtied_tree) = run_evaluator_grade(
                        &env,
                        &mut state,
                        &ctx,
                        EvalGradeParams {
                            sprint_paths: sp,
                            contract,
                            report: attempt.submitted_report.as_ref(),
                            protected_guard: &protected_guard,
                            eval_round,
                        },
                    )
                    .await?;

                    if eval_cancelled {
                        let _done = attempt.phase.finish(SessionOutcome::Stopped)?;
                        let shutdown = finish_project_session(
                            &env,
                            &ctx,
                            &chain_baseline,
                            &attempt.recorded,
                            SessionEndReason::Cancelled,
                            &protected_guard,
                            final_commit_policy(&env.opts),
                        )
                        .await?;
                        report_shutdown_for_env(&env, shutdown).await;
                        if env.opts.print {
                            let collector = std::mem::take(&mut state.collector);
                            let result = collector.into_result(
                                attempt.meta,
                                headless::RunStatus::Cancelled,
                                Some("cancelled".into()),
                                None,
                            );
                            emit_json_result(env.opts.output_format, result, emitted_json)?;
                        }
                        return Ok(exit::EXIT_CANCELLED);
                    }

                    if !dirtied_tree
                        && let Some(verdict) = &maybe_verdict
                        && verdict.verdict == VerdictKind::Pass
                    {
                        attempt.recorded.passed = true;
                        let _done = attempt.phase.finish(SessionOutcome::FeaturePassed)?;
                        let shutdown = finish_project_session(
                            &env,
                            &ctx,
                            &chain_baseline,
                            &attempt.recorded,
                            SessionEndReason::FeaturePassed,
                            &protected_guard,
                            final_commit_policy(&env.opts),
                        )
                        .await?;
                        report_shutdown_for_env(&env, shutdown).await;
                        if env.opts.print {
                            let collector = std::mem::take(&mut state.collector);
                            let result = collector.into_result(
                                attempt.meta,
                                headless::RunStatus::Ok,
                                None,
                                None,
                            );
                            emit_json_result(env.opts.output_format, result, emitted_json)?;
                        }
                        return Ok(exit::EXIT_OK);
                    }

                    let feedback_md = if dirtied_tree {
                        "Evaluator modified repository files during grading; round invalidated."
                            .into()
                    } else if let Some(v) = &maybe_verdict {
                        v.render_markdown()
                    } else {
                        "Evaluator finished without calling `grade_sprint`.".into()
                    };

                    if eval_round < max_eval_rounds {
                        let msg = format!(
                            "[evaluator] round {eval_round}/{max_eval_rounds} FAILED — launching fresh [generator] round {}…",
                            eval_round + 1
                        );
                        #[cfg(feature = "tui")]
                        if let Some(ref bridge) = env.tui_bridge {
                            bridge.notice(msg.clone()).await;
                        }
                        if !env.quiet_banners {
                            eprintln!("{DIM}{msg}{RESET}");
                        }
                        previous_eval_feedback = Some(feedback_md);
                        break; // break inner reset loop → start next eval_round with fresh Generator session!
                    }

                    // Exhausted max_eval_rounds: leave passes=false, preserve tree + feedback.md, exit non-zero.
                    let _done = attempt.phase.finish(SessionOutcome::Stopped)?;
                    let shutdown = finish_project_session(
                        &env,
                        &ctx,
                        &chain_baseline,
                        &attempt.recorded,
                        SessionEndReason::EvalFailed,
                        &protected_guard,
                        CommitPolicy::Skip,
                    )
                    .await?;
                    report_shutdown_for_env(&env, shutdown).await;
                    let msg = format!(
                        "evaluator rejected feature `{}` after {max_eval_rounds} round(s); \
                         see {}/feedback.md for details",
                        ctx.picked_feature.id,
                        sp.rel_dir.display()
                    );
                    #[cfg(feature = "tui")]
                    if let Some(ref bridge) = env.tui_bridge {
                        bridge.notice(format!("warning: {msg}")).await;
                    }
                    if !env.quiet_warnings {
                        eprintln!("{DIM}⚠ {msg}{RESET}");
                    }
                    if env.opts.print {
                        let collector = std::mem::take(&mut state.collector);
                        let result = collector.into_result(
                            attempt.meta,
                            headless::RunStatus::Error,
                            Some(msg),
                            None,
                        );
                        emit_json_result(env.opts.output_format, result, emitted_json)?;
                    }
                    return Ok(exit::EXIT_ERROR);
                }

                // 2. Cooperative handoff OR forced reset → synthesize fallback if forced, then chain!
                let handoff_note: Option<HandoffNote> =
                    match (&attempt.outcome, attempt.maybe_handoff.take()) {
                        (_, Some(note)) => Some(note),
                        (agent::TurnOutcome::ResetForced { reason }, None) => Some(
                            synthesize_fallback_handoff(
                                FallbackHandoffContext {
                                    project_root: &ctx.project_root,
                                    feature: &ctx.picked_feature,
                                    reason,
                                    outcome: &attempt.recorded,
                                    files_seen: &attempt.files_seen,
                                    chain_id: state.chain_id.clone(),
                                    session_id: Some(attempt.session_id.clone()),
                                },
                                &protected_guard,
                            )
                            .await?,
                        ),
                        _ => None,
                    };

                if let Some(note) = handoff_note {
                    let synthesized = note.synthesized_flag();
                    let phase = if attempt.reset_was_requested {
                        attempt.phase.request_reset("reset trigger reached")?
                    } else {
                        attempt.phase
                    };
                    let _done = phase.hand_off(note)?.complete_handoff()?;

                    attempt
                        .session_writer
                        .append_or_warn(&session::SessionEvent::Handoff {
                            feature_id: ctx.picked_feature.id.as_str().to_string(),
                            synthesized,
                            ts: session::utc_now_rfc3339(),
                        });

                    if reset_index < env.max_resets {
                        let shutdown = finish_project_session(
                            &env,
                            &ctx,
                            &ctx.startup_fingerprint,
                            &attempt.recorded,
                            SessionEndReason::HandedOff,
                            &protected_guard,
                            CommitPolicy::DeferCommit,
                        )
                        .await?;
                        report_shutdown_for_env(&env, shutdown).await;
                        let mode = if synthesized {
                            "forced fallback"
                        } else {
                            "cooperative"
                        };
                        let reset_msg = format!(
                            "context reset {}/{max_resets} ({mode}); starting fresh session…",
                            reset_index + 1,
                            max_resets = env.max_resets
                        );
                        #[cfg(feature = "tui")]
                        if let Some(ref bridge) = env.tui_bridge {
                            bridge.notice(reset_msg.clone()).await;
                        }
                        if !env.quiet_banners {
                            eprintln!("{DIM}→ {reset_msg}{RESET}");
                        }
                        total_resets += 1;
                        state.collector.begin_reset_session();
                        state.parent_session_id = Some(attempt.session_id);
                        continue;
                    }

                    let shutdown = finish_project_session(
                        &env,
                        &ctx,
                        &chain_baseline,
                        &attempt.recorded,
                        SessionEndReason::MaxResets,
                        &protected_guard,
                        final_commit_policy(&env.opts),
                    )
                    .await?;
                    report_shutdown_for_env(&env, shutdown).await;
                    let msg = format!(
                        "reached max_resets limit ({}) on feature `{}`; \
                         final handoff saved to .capy/handoff.json — run `/feature` again to continue",
                        env.max_resets, ctx.picked_feature.id
                    );
                    #[cfg(feature = "tui")]
                    if let Some(ref bridge) = env.tui_bridge {
                        bridge.notice(format!("warning: {msg}")).await;
                    }
                    if !env.quiet_warnings {
                        eprintln!("{DIM}⚠ {msg}{RESET}");
                    }
                    if env.opts.print {
                        let collector = std::mem::take(&mut state.collector);
                        let result = collector.into_result(
                            attempt.meta,
                            headless::RunStatus::Error,
                            Some(msg),
                            None,
                        );
                        emit_json_result(env.opts.output_format, result, emitted_json)?;
                        return Ok(exit::EXIT_ERROR);
                    }
                    return Ok(exit::EXIT_OK);
                }

                // 3. Terminal non-passing outcomes (EarlyWrapUp, Cancelled, MaxTurns, Error, Stopped).
                return handle_terminal_outcome(&env, &mut state, &ctx, attempt, emitted_json).await;
            }
        }

        Ok(exit::EXIT_ERROR)
    }
    .await;

    #[cfg(feature = "mcp")]
    if let Some(manager) = state.mcp_manager {
        manager.shutdown_all().await;
    }
    #[cfg(feature = "codeintel")]
    if let Some(ci) = state.codeintel {
        ci.shutdown().await;
    }

    // Preserve collected headless turn/usage metrics if a sub-agent stage errored
    // after streaming events but before emitting the final JSON/stream-json result.
    if let Err(ref err) = run_result
        && env.opts.print
        && !*emitted_json
    {
        let is_max_turns = err.chain().any(|cause| {
            matches!(
                cause.downcast_ref::<agent::AgentError>(),
                Some(agent::AgentError::MaxTurns(_))
            )
        });
        let status = if is_max_turns {
            headless::RunStatus::MaxTurns
        } else {
            headless::RunStatus::Error
        };
        let meta = headless::RunMeta {
            session_id: state.parent_session_id.clone(),
            provider: env.provider.name().to_string(),
            model: env.provider.model().to_string(),
        };
        let collector = std::mem::take(&mut state.collector);
        let result = collector.into_result(meta, status, Some(format!("{err:#}")), None);
        let _ = emit_json_result(env.opts.output_format, result, emitted_json);
    }

    run_result
}
