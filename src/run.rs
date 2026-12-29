use crate::cli::{self, DIM, RESET};
use crate::{
    CliCodeIntelMode, CliContextStrategy, CliProvider, SandboxVerbosity,
    build_context_manager_for_profile, exit, project, repl,
};
use capy_core::catalog::ModelCatalog;
use capy_core::config::{self, RoleKind, format_usd, parse_duration_human};
use capy_core::{agent, policy, prompts, provider, session, tool};
use capy_harness::features::{FEATURES_REL_PATH, Feature, FeatureId};
use capy_harness::features_tool::{FeaturesTool, SessionFeatureOutcome};
use capy_harness::git;
use capy_harness::guard::{ProtectedFiles, protected_write_deny_patterns};
use capy_harness::handoff::{HANDOFF_REL_PATH, HandoffNote};
use capy_harness::handoff_tool::HandoffTool;
use capy_harness::lifecycle::{FallbackHandoffContext, synthesize_fallback_handoff};
use capy_harness::report::format_elapsed;
use capy_harness::roles::{
    Role, RoleRegistrySpec, SubAgentSpec, augment_generator_prompt, build_contract_proposal_prompt,
    build_contract_review_prompt, build_evaluator_grade_prompt, build_evaluator_policy,
    compose_role_system_prompt, registry_for_role, run_sub_agent,
};
use capy_harness::runner::{
    BuildOutcomeKind, BuildStageOutcome, BuildStageRequest, CommitStageOutcome, CommitStageRequest,
    ContractStageOutcome, ContractStageRequest, EvalOutcomeKind, EvalStageOutcome,
    EvalStageRequest, LiveBudget, PlanStageOutcome, RunBudgets, RunController, RunEvent,
    RunExecutor, RunFuture, RunState, RunStopSignal, SessionRef, StageUsage, StopReason,
    load_run_state, validate_run_safety,
};
use capy_harness::shutdown::{
    CommitPolicy, SessionEndReason, append_run_progress_note, build_feat_commit_message,
    build_wip_commit_message, finish_session_since,
};
use capy_harness::sprint::{
    ContractReview, GradeSprintTool, ProposeContractTool, ReviewContractTool, SPRINTS_REL_DIR,
    SprintContract, SprintPaths, SprintReport, SprintVerdict, SubmitReportTool, VerdictKind,
};
use capy_harness::startup::{StartupContext, StartupOptions, StartupOutcome, prepare_session};
use capy_harness::stub_scan::{compile_stub_patterns, stub_scan};
use capy_harness::trust::TrustStore;
use capy_harness::wrap_up::FeatureWrapUpChecker;
use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Default)]
pub struct RunArgs {
    /// One-paragraph project description (omit to run an existing .capy/features.json)
    pub goal: Option<String>,
    /// Resume a stopped or crashed run from .capy/run.json
    pub resume: bool,
    /// Override external drift or terminal-state checks when resuming
    pub force_resume: bool,
    /// Re-plan even when .capy/features.json already exists
    pub force: bool,
    /// Wall-clock budget for this run (e.g. 30m, 1h, 2h30m) [default: 1h]
    pub max_duration: Option<Duration>,
    /// Per-feature wall-clock budget before skipping (e.g. 15m) [default: 15m]
    pub max_feature_duration: Option<Duration>,
    /// Total token budget for this run
    pub max_tokens: Option<u64>,
    /// Per-feature token budget before skipping
    pub max_feature_tokens: Option<u64>,
    /// Optional USD cost cap for this run (requires [pricing] or catalog pricing for active models)
    pub max_cost_usd: Option<f64>,
    /// Explicitly permit attended runs longer than 1h (up to 4h max)
    pub allow_long_run: bool,
    /// Unattended multi-hour mode (requires verified MicroVM or full Linux isolation + explicit budget)
    pub yolo: bool,
    /// Isolation tier override: auto, sandbox, cow, or microvm
    pub isolation: Option<config::IsolationMode>,
    /// Send desktop notification on run completion
    pub notify: bool,
    /// Allow write_file and edit_file without prompting (deny rules still win)
    pub allow_writes: bool,
    /// Trust project .capy/verify.toml and .capy/features.json non-interactively
    pub trust: bool,
    /// Disable the Planner role
    pub no_planner: bool,
    /// Disable the Evaluator role
    pub no_evaluator: bool,
    /// Disable sprint contract negotiation
    pub no_contracts: bool,
    /// Override Evaluator role model
    pub evaluator_model: Option<String>,
    /// Model provider override
    pub provider: Option<CliProvider>,
    /// Provider API base URL override
    pub endpoint: Option<String>,
    /// Model name override
    pub model: Option<String>,
    /// Model calls per session turn loop
    pub max_turns: Option<u32>,
    /// Command timeout in seconds
    pub timeout: Option<u64>,
    /// Context window override in tokens
    pub context_window: Option<u32>,
    /// Maximum context resets per feature
    pub max_resets: Option<u32>,
    /// Context strategy override: compact or reset
    pub context_strategy: Option<CliContextStrategy>,
    /// Show dimmed model reasoning on stderr
    pub show_reasoning: Option<bool>,
    /// Path to a user config TOML file
    pub config: Option<PathBuf>,
    /// Optional TuningOverlay TOML file (prompt addenda, tool descriptions, context thresholds)
    pub overlay: Option<PathBuf>,
    /// Sampling temperature (0.0..=2.0)
    pub temperature: Option<f32>,
    /// Disable the OS sandbox (Seatbelt / Landlock)
    pub no_sandbox: bool,
    /// Optional code intelligence mode override (`--codeintel off|treesitter|full`)
    pub codeintel: Option<CliCodeIntelMode>,
    /// Headless (`-p`) execution: never prompt on stdin or enter raw terminal mode
    pub headless: bool,
}

/// Shared shutdown handles for background MCP, code intelligence, and isolated workspace handoff during `/run`.
#[derive(Clone, Default)]
pub struct RunResourceSlots {
    #[cfg(feature = "mcp")]
    pub mcp: Arc<tokio::sync::Mutex<Option<capy_mcp::McpManager>>>,
    #[cfg(feature = "codeintel")]
    pub codeintel: Arc<tokio::sync::Mutex<Option<Arc<capy_codeintel::CodeIntel>>>>,
    #[cfg(all(feature = "sandbox", feature = "tui"))]
    pub isolated_workspace:
        Arc<tokio::sync::Mutex<Option<(capy_sandbox::workspace::IsolatedWorkspace, String)>>>,
}

impl RunResourceSlots {
    pub async fn shutdown_all(&self) {
        #[cfg(feature = "mcp")]
        if let Some(manager) = self.mcp.lock().await.take() {
            manager.shutdown_all().await;
        }
        #[cfg(feature = "codeintel")]
        if let Some(ci) = self.codeintel.lock().await.take() {
            ci.shutdown().await;
        }
    }

    /// Saves any still-pending isolated workspace handoff (e.g. after TUI `ForceStop` or `Quit`)
    /// so non-empty diffs are never silently deleted when a `/run` future is aborted.
    #[cfg(all(feature = "sandbox", feature = "tui"))]
    pub async fn save_pending_isolated_workspace(
        &self,
    ) -> Option<Result<Option<capy_sandbox::workspace::SavedWorkspaceManifest>, String>> {
        let (ws, label) = self.isolated_workspace.lock().await.take()?;
        Some(save_or_cleanup_isolated_workspace_async(ws, label).await)
    }
}

#[cfg(feature = "sandbox")]
async fn save_or_cleanup_isolated_workspace_async(
    mut ws: capy_sandbox::workspace::IsolatedWorkspace,
    label: String,
) -> Result<Option<capy_sandbox::workspace::SavedWorkspaceManifest>, String> {
    tokio::task::spawn_blocking(move || match ws.diff() {
        Ok(diff) if diff.is_empty() => {
            ws.cleanup();
            Ok(None)
        }
        Ok(_) => ws
            .save_handoff(&label)
            .map(Some)
            .map_err(|e| format!("failed to save isolated workspace handoff: {e:#}")),
        Err(e) => Err(format!(
            "failed to compute diff for isolated workspace: {e:#}"
        )),
    })
    .await
    .map_err(|e| format!("isolated workspace handoff task failed: {e}"))?
}

/// Fills unset fields of `RunArgs` from the active interactive session configuration.
pub fn apply_session_defaults_to_run_args(
    run_args: &mut RunArgs,
    app_config: &config::AppConfig,
    allow_writes: bool,
    temperature: Option<f32>,
    show_reasoning: Option<bool>,
) {
    if run_args.provider.is_none() {
        run_args.provider = Some(app_config.provider.into());
    }
    if run_args.endpoint.is_none() {
        run_args.endpoint = Some(app_config.resolved_endpoint().to_string());
    }
    if run_args.model.is_none() {
        run_args.model = app_config.resolved_model().map(ToString::to_string);
    }
    if run_args.max_turns.is_none() {
        run_args.max_turns = Some(app_config.max_turns);
    }
    if run_args.timeout.is_none() {
        run_args.timeout = Some(app_config.timeout_secs);
    }
    if run_args.context_window.is_none() {
        run_args.context_window = app_config.cli_context_window;
    }
    if run_args.show_reasoning.is_none() {
        run_args.show_reasoning = show_reasoning.or(Some(app_config.show_reasoning));
    }
    if run_args.temperature.is_none() {
        run_args.temperature = temperature;
    }
    run_args.allow_writes |= allow_writes;
    run_args.no_sandbox |= !app_config.sandbox.enabled;
    if run_args.isolation.is_none() {
        run_args.isolation = Some(app_config.sandbox.isolation_mode);
    }
}

/// Parses slash-command arguments for `/run ...` (in TUI, `--no-tui` REPL, and `-p "/run ..."`).
pub fn parse_run_slash_args(raw: &str, config_path: Option<PathBuf>) -> Result<RunArgs, String> {
    let mut args = RunArgs {
        config: config_path,
        ..RunArgs::default()
    };
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    let mut i = 0;
    let mut goal_parts: Vec<&str> = Vec::new();
    while i < tokens.len() {
        let tok = tokens[i];
        if i == 0 && tok == "resume" {
            args.resume = true;
            i += 1;
            continue;
        }
        let (flag, inline_val) = match tok.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v)),
            _ => (tok, None),
        };
        let next_val = |idx: &mut usize, name: &str| -> Result<&str, String> {
            if let Some(v) = inline_val {
                return Ok(v);
            }
            *idx += 1;
            tokens
                .get(*idx)
                .copied()
                .ok_or_else(|| format!("{name} requires a value"))
        };
        match flag {
            "--resume" => args.resume = crate::parse_bool_flag(flag, inline_val)?,
            "--force" => args.force = crate::parse_bool_flag(flag, inline_val)?,
            "--force-resume" => {
                let enabled = crate::parse_bool_flag(flag, inline_val)?;
                args.force_resume = enabled;
                if enabled {
                    args.resume = true;
                }
            }
            "--allow-long-run" => args.allow_long_run = crate::parse_bool_flag(flag, inline_val)?,
            "--allow-writes" => args.allow_writes = crate::parse_bool_flag(flag, inline_val)?,
            "--trust" => args.trust = crate::parse_bool_flag(flag, inline_val)?,
            "--notify" => args.notify = crate::parse_bool_flag(flag, inline_val)?,
            "--no-planner" => args.no_planner = crate::parse_bool_flag(flag, inline_val)?,
            "--no-evaluator" => args.no_evaluator = crate::parse_bool_flag(flag, inline_val)?,
            "--no-contracts" => args.no_contracts = crate::parse_bool_flag(flag, inline_val)?,
            "--no-sandbox" => args.no_sandbox = crate::parse_bool_flag(flag, inline_val)?,
            "--yolo" => args.yolo = crate::parse_bool_flag(flag, inline_val)?,
            "--isolation" => {
                let v = next_val(&mut i, "--isolation")?;
                args.isolation = Some(v.parse::<config::IsolationMode>()?);
            }
            "--max-duration" => {
                let v = next_val(&mut i, "--max-duration")?;
                args.max_duration = Some(parse_duration_human(v).map_err(|e| e.to_string())?);
            }
            "--max-feature-duration" => {
                let v = next_val(&mut i, "--max-feature-duration")?;
                args.max_feature_duration =
                    Some(parse_duration_human(v).map_err(|e| e.to_string())?);
            }
            "--max-tokens" => {
                let v = next_val(&mut i, "--max-tokens")?;
                let n: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --max-tokens value: {v}"))?;
                if n == 0 {
                    return Err("--max-tokens must be >= 1".into());
                }
                args.max_tokens = Some(n);
            }
            "--max-feature-tokens" => {
                let v = next_val(&mut i, "--max-feature-tokens")?;
                let n: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --max-feature-tokens value: {v}"))?;
                if n == 0 {
                    return Err("--max-feature-tokens must be >= 1".into());
                }
                args.max_feature_tokens = Some(n);
            }
            "--max-cost-usd" => {
                let v = next_val(&mut i, "--max-cost-usd")?;
                let c: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --max-cost-usd value: {v}"))?;
                args.max_cost_usd = Some(c);
            }
            "--evaluator-model" => {
                let v = next_val(&mut i, "--evaluator-model")?;
                args.evaluator_model = Some(v.to_string());
            }
            "--context-strategy" => {
                let v = next_val(&mut i, "--context-strategy")?;
                args.context_strategy = Some(match v {
                    "compact" => CliContextStrategy::Compact,
                    "reset" => CliContextStrategy::Reset,
                    other => {
                        return Err(format!(
                            "invalid --context-strategy `{other}` (expected compact or reset)"
                        ));
                    }
                });
            }
            "--max-resets" => {
                let v = next_val(&mut i, "--max-resets")?;
                let n: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid --max-resets value: {v}"))?;
                args.max_resets = Some(n);
            }
            "--codeintel" => {
                let v = next_val(&mut i, "--codeintel")?;
                args.codeintel = Some(match v {
                    "off" => CliCodeIntelMode::Off,
                    "treesitter" => CliCodeIntelMode::Treesitter,
                    "full" => CliCodeIntelMode::Full,
                    other => {
                        return Err(format!(
                            "invalid --codeintel `{other}` (expected off, treesitter, or full)"
                        ));
                    }
                });
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown /run option: {other}"));
            }
            _ => goal_parts.push(tok),
        }
        i += 1;
    }

    if !goal_parts.is_empty() {
        args.goal = Some(goal_parts.join(" "));
    }
    if args.resume && args.goal.is_some() {
        return Err("/run resume cannot be combined with a <goal>".into());
    }
    if args.resume && args.force {
        return Err("/run --resume cannot be combined with --force".into());
    }
    Ok(args)
}

struct PreparedRunContext {
    app_config: config::AppConfig,
    model_catalog: ModelCatalog,
    sandbox: Arc<capy_core::sandbox::SandboxRuntime>,
    host_root: PathBuf,
    effective_cwd: PathBuf,
    #[cfg(feature = "sandbox")]
    isolated_workspace: Option<capy_sandbox::workspace::IsolatedWorkspace>,
    effective_allow_writes: bool,
    effective_trust: bool,
    #[cfg(feature = "tui")]
    will_plan: bool,
    resumed_state: Option<RunState>,
    gen_provider: Box<dyn provider::Provider>,
    gen_role: config::ResolvedRoleConfig,
    evaluator: Option<(Box<dyn provider::Provider>, config::ResolvedRoleConfig)>,
    user_config_dir: Option<PathBuf>,
    loaded_prompts: prompts::Prompts,
    budgets: RunBudgets,
    live_budget: Arc<LiveBudget>,
    init_template: InitTemplate,
}

async fn prepare_run_context(
    args: &RunArgs,
    cwd: &Path,
    sandbox_verbosity: SandboxVerbosity,
) -> anyhow::Result<PreparedRunContext> {
    let loaded = config::load(cwd, args.config.as_deref())?;
    let mut app_config = loaded.config;

    let v2 = (args.no_evaluator || args.no_contracts || args.no_planner).then_some(
        config::PartialV2Config {
            use_planner: args.no_planner.then_some(false),
            use_evaluator: args.no_evaluator.then_some(false),
            use_sprint_contracts: args.no_contracts.then_some(false),
            ..config::PartialV2Config::default()
        },
    );
    let roles = args.evaluator_model.as_ref().map(|m| config::RolesConfig {
        evaluator: config::RoleConfig {
            model: Some(m.clone()),
            ..config::RoleConfig::default()
        },
        ..config::RolesConfig::default()
    });
    let run_overrides = config::PartialRunConfig {
        max_duration_secs: args.max_duration.map(|d| d.as_secs()),
        max_feature_duration_secs: args.max_feature_duration.map(|d| d.as_secs()),
        max_tokens: args.max_tokens,
        max_feature_tokens: args.max_feature_tokens,
        max_cost_usd: args.max_cost_usd,
        notify: args.notify.then_some(true),
        ..config::PartialRunConfig::default()
    };
    app_config.apply_cli(config::PartialConfig {
        provider: args.provider.map(Into::into),
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        max_turns: args.max_turns,
        max_resets: args.max_resets,
        timeout_secs: args.timeout,
        show_reasoning: args.show_reasoning,
        context_window: args.context_window,
        context_strategy: args.context_strategy.map(Into::into),
        roles,
        v2,
        run: Some(run_overrides),
        sandbox: (args.no_sandbox || args.isolation.is_some()).then_some(
            config::PartialSandboxConfig {
                enabled: args.no_sandbox.then_some(false),
                isolation_mode: args.isolation,
                ..config::PartialSandboxConfig::default()
            },
        ),
        codeintel: args.codeintel.map(CliCodeIntelMode::to_partial_config),
        ..config::PartialConfig::default()
    });
    app_config.validate()?;

    let requested_mode = args.isolation.unwrap_or(app_config.sandbox.isolation_mode);
    let sandbox_enabled = app_config.sandbox.enabled && !args.no_sandbox;

    if !sandbox_enabled
        && matches!(
            args.isolation,
            Some(config::IsolationMode::Cow | config::IsolationMode::MicroVm)
        )
    {
        return Err(exit::UsageError::new(
            "cannot combine `--no-sandbox` (or `[sandbox] enabled = false`) with `--isolation cow|microvm`",
        )
        .into());
    }

    #[cfg(not(feature = "sandbox"))]
    if matches!(
        requested_mode,
        config::IsolationMode::Cow | config::IsolationMode::MicroVm
    ) && sandbox_enabled
    {
        return Err(exit::UsageError::new(
            "`--isolation cow|microvm` requires building capy with `--features sandbox`",
        )
        .into());
    }

    #[cfg(not(feature = "microvm"))]
    if requested_mode == config::IsolationMode::MicroVm && sandbox_enabled {
        return Err(exit::UsageError::new(
            "`--isolation microvm` requires building capy with `--features microvm`",
        )
        .into());
    }

    let model_catalog = ModelCatalog::load_best();
    let max_duration = args
        .max_duration
        .unwrap_or_else(|| Duration::from_secs(app_config.run.max_duration_secs));
    let max_feature_duration = args
        .max_feature_duration
        .unwrap_or_else(|| Duration::from_secs(app_config.run.max_feature_duration_secs));
    let max_cost_usd = args.max_cost_usd.or(app_config.run.max_cost_usd);

    let features_exist = cwd.join(FEATURES_REL_PATH).is_file();
    let will_plan = !args.resume && (!features_exist || args.force);

    // Collect any active role models missing pricing (explicit `[pricing]` or catalog) when `--max-cost-usd` is set.
    let mut unpriced_models = Vec::new();
    if max_cost_usd.is_some() {
        let mut active_roles = vec![RoleKind::Generator];
        if will_plan && app_config.v2.use_planner {
            active_roles.push(RoleKind::Planner);
        }
        if app_config.v2.use_evaluator {
            active_roles.push(RoleKind::Evaluator);
        }
        for role in active_roles {
            let resolved = app_config.resolve_role(role);
            if app_config
                .price_for_with_catalog(resolved.provider, &resolved.model, &model_catalog)
                .is_none()
                && !unpriced_models.contains(&resolved.model)
            {
                unpriced_models.push(resolved.model);
            }
        }
    }

    let has_explicit_budget =
        args.max_duration.is_some() || args.max_tokens.is_some() || args.max_cost_usd.is_some();

    // Fail fast on invalid budget, duration, pricing, or goal/resume preconditions BEFORE cloning
    // a CoW workspace or booting a microVM.
    let precheck_caps = capy_core::sandbox::IsolationCapabilities {
        microvm: true,
        ..capy_core::sandbox::IsolationCapabilities::default()
    };
    validate_run_safety(
        max_duration,
        args.allow_long_run,
        args.yolo,
        has_explicit_budget,
        &precheck_caps,
        max_cost_usd,
        &unpriced_models,
    )?;

    if !args.resume {
        if features_exist && args.goal.is_some() && !args.force {
            return Err(exit::UsageError::new(format!(
                "{FEATURES_REL_PATH} already exists; omit <goal> to run it, or pass --force to replan"
            ))
            .into());
        }
        if !features_exist
            && args
                .goal
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
        {
            return Err(exit::UsageError::new(
                "/run requires a <goal> description when .capy/features.json does not exist (or run /plan <goal> first)",
            )
            .into());
        }
        if cwd.join(".git").exists() {
            let dirty = git::committable_status_short(cwd).await?;
            if !dirty.trim().is_empty() {
                return Err(exit::UsageError::new(
                    "working tree has uncommitted changes; commit or stash them before starting \
                     /run (stalled features roll back with `git reset --hard`)",
                )
                .into());
            }
        }
    }

    let resumed_state = if args.resume {
        let Some(state) = load_run_state(cwd)? else {
            return Err(exit::UsageError::new(
                "no .capy/run.json found in this directory to resume",
            )
            .into());
        };
        Some(state)
    } else {
        None
    };

    // Explicit `--isolation sandbox` must not be silently upgraded to CoW when `--yolo` is passed.
    let wants_isolated_workspace = matches!(
        requested_mode,
        config::IsolationMode::Cow | config::IsolationMode::MicroVm
    ) || (args.yolo
        && requested_mode == config::IsolationMode::Auto);

    #[cfg(feature = "sandbox")]
    let isolated_workspace = if wants_isolated_workspace && sandbox_enabled {
        Some(capy_sandbox::workspace::IsolatedWorkspace::prepare(cwd)?)
    } else {
        None
    };

    #[cfg(feature = "sandbox")]
    let effective_cwd = isolated_workspace
        .as_ref()
        .map(|ws| ws.workspace_path().to_path_buf())
        .unwrap_or_else(|| cwd.to_path_buf());
    #[cfg(not(feature = "sandbox"))]
    let effective_cwd = {
        let _ = wants_isolated_workspace;
        cwd.to_path_buf()
    };

    // Autonomous `/run` fails closed if the OS sandbox cannot initialize unless
    // `--no-sandbox` or `[sandbox] enabled = false` is explicitly set.
    #[cfg_attr(not(feature = "sandbox"), allow(unused_mut))]
    let mut sandbox = crate::init_sandbox_runtime(
        &effective_cwd,
        &app_config,
        None,
        args.no_sandbox,
        true,
        sandbox_verbosity,
    )?;

    #[cfg(feature = "sandbox")]
    if isolated_workspace.is_some() {
        let mut caps = sandbox.capabilities().clone();
        caps.cow_workspace = true;
        sandbox = Arc::new((*sandbox).clone().with_capabilities(caps));
    }

    // Boot a hardware-virtualized MicroVM when `--isolation microvm` is requested (or when
    // `--yolo` runs in `auto` mode on macOS, where native OS lacks Linux cgroups v2).
    let wants_microvm = requested_mode == config::IsolationMode::MicroVm
        || (args.yolo
            && requested_mode == config::IsolationMode::Auto
            && !sandbox.capabilities().supports_yolo());
    if wants_microvm && sandbox_enabled {
        #[cfg(feature = "microvm")]
        {
            let vm =
                capy_sandbox::microvm::boot_native_microvm(&app_config.sandbox, &effective_cwd)
                    .await
                    .map_err(|e| anyhow::anyhow!("failed to start microVM isolation: {e}"))?;
            let policy = capy_core::sandbox::SandboxPolicy::from_config(
                &effective_cwd,
                &app_config.sandbox,
                None,
            )?;
            let vm_caps = capy_core::sandbox::IsolationCapabilities {
                filesystem_sandbox: true,
                egress_enforced: !app_config.sandbox.network,
                cow_workspace: true,
                resource_limits_enforced: true,
                microvm: true,
            };
            let vm_status = capy_core::sandbox::SandboxStatus::Active {
                backend: capy_core::sandbox::Sandbox::name(&vm),
                detail: if app_config.sandbox.allowed_hosts.is_empty() {
                    "zero-NIC offline microVM".into()
                } else {
                    "zero-NIC microVM + vsock egress proxy".into()
                },
                warnings: Vec::new(),
            };
            sandbox = Arc::new(
                capy_core::sandbox::SandboxRuntime::new(
                    Arc::new(vm),
                    policy,
                    app_config.sandbox.allow_network_for.clone(),
                    vm_status,
                )
                .with_capabilities(vm_caps),
            );
        }
    }

    // Verify full runtime isolation capabilities (critical for `--yolo`).
    validate_run_safety(
        max_duration,
        args.allow_long_run,
        args.yolo,
        has_explicit_budget,
        sandbox.capabilities(),
        max_cost_usd,
        &unpriced_models,
    )?;

    if !args.resume && !cwd.join(".git").exists() {
        let dirty = git::committable_status_short(cwd).await?;
        if !dirty.trim().is_empty() {
            return Err(exit::UsageError::new(
                "working tree has uncommitted changes; commit or stash them before starting \
                 /run (stalled features roll back with `git reset --hard`)",
            )
            .into());
        }
    }

    let effective_allow_writes = args.allow_writes || args.yolo;
    let effective_trust = args.trust || args.yolo;

    let user_config_dir = config::user_config_dir();
    let mut loaded_prompts = prompts::Prompts::load(user_config_dir.as_deref())?;
    if let Some(path) = &args.overlay {
        let ov = capy_eval::overlay::TuningOverlay::load(path)
            .map_err(|e| exit::UsageError::new(e.to_string()))?;
        crate::apply_tuning_overlay(&ov, Some(path), &mut loaded_prompts, &mut app_config)?;
    }
    let ((gen_provider, gen_role), evaluator) = project::build_feature_roles(&app_config)?;

    let budgets = RunBudgets {
        max_duration,
        max_tokens: args.max_tokens.or(app_config.run.max_tokens),
        max_cost_usd,
        max_feature_duration,
        max_feature_tokens: args
            .max_feature_tokens
            .or(app_config.run.max_feature_tokens),
        max_feature_attempts: app_config.run.max_feature_attempts,
        max_consecutive_skips: app_config.run.max_consecutive_skips,
        use_evaluator: app_config.v2.use_evaluator,
        use_sprint_contracts: app_config.v2.use_sprint_contracts,
    };
    let live_budget = LiveBudget::new(budgets.clone());

    let init_template = InitTemplate {
        provider: args.provider,
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        max_turns: args.max_turns,
        timeout: args.timeout,
        show_reasoning: args.show_reasoning,
        config: args.config.clone(),
        overlay: args.overlay.clone(),
        allow_writes: effective_allow_writes,
        temperature: args.temperature,
        no_planner: args.no_planner,
        no_sandbox: args.no_sandbox,
        codeintel: args.codeintel,
    };

    Ok(PreparedRunContext {
        app_config,
        model_catalog,
        sandbox,
        host_root: cwd.to_path_buf(),
        effective_cwd,
        #[cfg(feature = "sandbox")]
        isolated_workspace,
        effective_allow_writes,
        effective_trust,
        #[cfg(feature = "tui")]
        will_plan,
        resumed_state,
        gen_provider,
        gen_role,
        evaluator,
        user_config_dir,
        loaded_prompts,
        budgets,
        live_budget,
        init_template,
    })
}

/// Aborts a spawned Tokio task automatically when dropped (e.g. if `run_long_in_tui` is cancelled).
#[cfg(feature = "tui")]
struct AbortOnDrop(tokio::task::JoinHandle<()>);

#[cfg(feature = "tui")]
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Runs an autonomous multi-feature session inside an ALREADY-RUNNING interactive TUI,
/// switching live into the Run Dashboard via `DriverEvent::RunEntered` and forwarding
/// `RunEvent`s through `DriverEvent::RunEventPush`.
#[cfg(feature = "tui")]
pub async fn run_long_in_tui(
    args: RunArgs,
    cwd: &Path,
    agent_tx: mpsc::Sender<agent::AgentEvent>,
    driver_tx: mpsc::Sender<capy_tui::DriverEvent>,
    stop_signal: Arc<RunStopSignal>,
    cancel_plan: Arc<tokio::sync::Notify>,
    slots: RunResourceSlots,
) -> anyhow::Result<u8> {
    let PreparedRunContext {
        app_config,
        model_catalog,
        mut sandbox,
        host_root,
        effective_cwd,
        #[cfg(feature = "sandbox")]
        isolated_workspace,
        effective_allow_writes,
        effective_trust,
        will_plan,
        mut resumed_state,
        gen_provider,
        gen_role,
        evaluator,
        user_config_dir,
        loaded_prompts,
        budgets,
        live_budget,
        init_template,
    } = prepare_run_context(&args, cwd, SandboxVerbosity::Silent).await?;

    #[cfg(feature = "sandbox")]
    if let Some(ws) = isolated_workspace {
        let label = resumed_state
            .as_ref()
            .map(|s| s.run_id.clone())
            .unwrap_or_else(|| "interrupted".into());
        *slots.isolated_workspace.lock().await = Some((ws, label));
    }

    let bridge = project::TuiProjectBridge {
        agent_tx: agent_tx.clone(),
        driver_tx: driver_tx.clone(),
        cancel: cancel_plan,
    };
    for warning in sandbox.status().warnings() {
        bridge.notice(format!("warning: {warning}")).await;
    }

    let mut force_for_controller = args.force;
    let resuming_planning = resumed_state.as_ref().is_some_and(|s| {
        s.stage == capy_harness::runner::RunStage::Planning
            || s.paused_stage == Some(capy_harness::runner::RunStage::Planning)
    });

    if will_plan || resuming_planning {
        let init_args = project::InitArgs {
            description: resumed_state
                .as_ref()
                .map(|s| s.goal.clone())
                .or_else(|| args.goal.clone())
                .unwrap_or_default(),
            force: args.force,
            provider: init_template.provider,
            endpoint: init_template.endpoint.clone(),
            model: init_template.model.clone(),
            max_turns: init_template.max_turns,
            timeout: init_template.timeout,
            show_reasoning: init_template.show_reasoning,
            config: init_template.config.clone(),
            overlay: init_template.overlay.clone(),
            allow_writes: init_template.allow_writes,
            temperature: init_template.temperature,
            no_planner: init_template.no_planner,
            no_sandbox: init_template.no_sandbox,
            codeintel: init_template.codeintel,
            auto_approve: args.yolo,
            sandbox_override: Some(Arc::clone(&sandbox)),
            fail_closed_sandbox: true,
        };
        match project::run_init_with_bridge(init_args, &effective_cwd, Some(bridge.clone())).await?
        {
            project::InitOutcome::Approved {
                model,
                prompt_tokens,
                completion_tokens,
                cost_usd,
            } => {
                let _ = live_budget.record_turn_usage(prompt_tokens, completion_tokens, cost_usd);
                live_budget.record_session(SessionRef {
                    session_id: "planner".into(),
                    chain_id: None,
                    role: RoleKind::Planner,
                    feature_id: None,
                    model,
                    prompt_tokens,
                    completion_tokens,
                });
                let verify_path = effective_cwd.join(capy_harness::verify::VERIFY_REL_PATH);
                if let Ok(verify) = capy_harness::verify::load_verify_config(&verify_path)
                    && let Ok(updated) =
                        sandbox.with_language(&app_config.sandbox, Some(&verify.language))
                {
                    sandbox = Arc::new(updated);
                }
                if let Some(ref mut state) = resumed_state
                    && (state.stage == capy_harness::runner::RunStage::Planning
                        || state.paused_stage == Some(capy_harness::runner::RunStage::Planning))
                {
                    state.stage = capy_harness::runner::RunStage::Building;
                    state.paused_stage = None;
                }
                force_for_controller = false;
            }
            project::InitOutcome::Aborted | project::InitOutcome::Cancelled => {
                return Ok(exit::EXIT_CANCELLED);
            }
        }
    }

    if effective_cwd.join(FEATURES_REL_PATH).is_file()
        && !project::ensure_project_trust_via_tui(&effective_cwd, effective_trust, &bridge).await?
    {
        bridge
            .notice("project verification commands were not trusted — /run cancelled")
            .await;
        return Ok(exit::EXIT_CANCELLED);
    }

    let goal_label = resumed_state
        .as_ref()
        .map(|s| s.goal.clone())
        .or_else(|| args.goal.clone())
        .unwrap_or_default();

    let _ = driver_tx
        .send(capy_tui::DriverEvent::RunEntered {
            goal: goal_label,
            budgets: budgets.clone(),
        })
        .await;

    let executor = ProjectRunExecutor::new(ProjectRunExecutorSpec {
        host_root,
        project_root: effective_cwd.clone(),
        app_config: app_config.clone(),
        model_catalog,
        loaded_prompts,
        user_config_dir,
        gen_provider,
        gen_role,
        evaluator,
        allow_writes: effective_allow_writes,
        trust: true,
        headless: args.yolo,
        yolo: args.yolo,
        temperature: args.temperature,
        init_template,
        stop_signal: Arc::clone(&stop_signal),
        live_budget: Arc::clone(&live_budget),
        sandbox,
        quiet_stdio: true,
        tui_agent_tx: Some(agent_tx),
        tui_driver_tx: Some(driver_tx.clone()),
        slots: slots.clone(),
    })?;

    let (ev_tx, mut ev_rx) = mpsc::channel(128);
    let controller = RunController::new(
        &effective_cwd,
        budgets,
        executor,
        ev_tx,
        Arc::clone(&stop_signal),
    )
    .with_live_budget(live_budget);

    let fwd_driver = driver_tx.clone();
    let fwd_task = tokio::spawn(async move {
        while let Some(ev) = ev_rx.recv().await {
            if fwd_driver
                .send(capy_tui::DriverEvent::RunEventPush(ev))
                .await
                .is_err()
            {
                break;
            }
        }
    });

    let _sigterm_guard = AbortOnDrop(spawn_quiet_sigterm_watcher(Arc::clone(&stop_signal)));
    let goal_arg = args.goal.unwrap_or_default();
    let force_resume = args.force_resume;
    let run_res = if let Some(state) = resumed_state {
        controller.resume(state, force_resume).await
    } else {
        controller.run_new(goal_arg, force_for_controller).await
    };
    drop(_sigterm_guard);
    // `controller` was consumed by `run_new`/`resume`, closing `ev_tx` so `fwd_task` drains cleanly.
    let _ = fwd_task.await;

    slots.shutdown_all().await;

    #[cfg(feature = "sandbox")]
    if let Some((ws, _)) = slots.isolated_workspace.lock().await.take() {
        let run_id_label = run_res
            .as_ref()
            .map(|(st, _)| st.run_id.clone())
            .unwrap_or_else(|_| "error".into());
        match save_or_cleanup_isolated_workspace_async(ws, run_id_label).await {
            Ok(Some(manifest)) => {
                let _ = driver_tx
                    .send(capy_tui::DriverEvent::Notice(format!(
                        "isolated workspace saved ({}): run `capy apply {}` (or `capy apply --diff {}`) to review/apply",
                        capy_core::text::sanitize_terminal_text(&manifest.summary),
                        capy_core::text::sanitize_terminal_text(&manifest.id),
                        capy_core::text::sanitize_terminal_text(&manifest.id),
                    )))
                    .await;
            }
            Ok(None) => {}
            Err(err_msg) => {
                let _ = driver_tx.send(capy_tui::DriverEvent::Error(err_msg)).await;
            }
        }
    }

    let (final_state, report_path) = run_res?;
    let summary = format_run_summary(&final_state, report_path.as_deref());
    let _ = driver_tx
        .send(capy_tui::DriverEvent::Notice(summary.trim().to_string()))
        .await;
    let notify_enabled = args.notify || app_config.run.notify;
    notify_run_finished(
        &final_state,
        report_path.as_deref(),
        notify_enabled,
        false,
        true,
    )
    .await;

    Ok(exit_code_for_stop(final_state.stop_reason.as_ref()))
}

pub async fn run_long(args: RunArgs, cwd: &Path) -> anyhow::Result<u8> {
    let verbosity = if args.headless {
        SandboxVerbosity::QuietBanners
    } else {
        SandboxVerbosity::Normal
    };
    let PreparedRunContext {
        app_config,
        model_catalog,
        sandbox,
        host_root,
        effective_cwd,
        #[cfg(feature = "sandbox")]
        isolated_workspace,
        effective_allow_writes,
        effective_trust,
        #[cfg(feature = "tui")]
            will_plan: _,
        resumed_state,
        gen_provider,
        gen_role,
        evaluator,
        user_config_dir,
        loaded_prompts,
        budgets,
        live_budget,
        init_template,
    } = prepare_run_context(&args, cwd, verbosity).await?;

    let stop_signal = RunStopSignal::new();
    let slots = RunResourceSlots::default();

    let executor = ProjectRunExecutor::new(ProjectRunExecutorSpec {
        host_root,
        project_root: effective_cwd.clone(),
        app_config: app_config.clone(),
        model_catalog,
        loaded_prompts,
        user_config_dir,
        gen_provider,
        gen_role,
        evaluator,
        allow_writes: effective_allow_writes,
        trust: effective_trust,
        headless: args.headless || args.yolo,
        yolo: args.yolo,
        temperature: args.temperature,
        init_template,
        stop_signal: Arc::clone(&stop_signal),
        live_budget: Arc::clone(&live_budget),
        sandbox,
        quiet_stdio: false,
        tui_agent_tx: None,
        #[cfg(feature = "tui")]
        tui_driver_tx: None,
        slots: slots.clone(),
    })?;

    let (ev_tx, ev_rx) = mpsc::channel(128);
    let controller = RunController::new(
        &effective_cwd,
        budgets,
        executor,
        ev_tx,
        Arc::clone(&stop_signal),
    )
    .with_live_budget(live_budget);

    let run_res = run_plain_controller(
        controller,
        PlainRunParams {
            resumed_state,
            goal: args.goal.unwrap_or_default(),
            force_replan: args.force,
            force_resume: args.force_resume,
        },
        ev_rx,
        stop_signal,
        &slots,
    )
    .await;

    let (final_state, report_path) = match run_res {
        Ok(pair) => pair,
        Err(err) => {
            #[cfg(feature = "sandbox")]
            if let Some(ws) = isolated_workspace {
                match save_or_cleanup_isolated_workspace_async(ws, "error".into()).await {
                    Ok(Some(manifest)) => {
                        eprintln!(
                            "isolated workspace saved after error ({}):\n  review: capy apply --diff {}\n  apply:  capy apply {}",
                            capy_core::text::sanitize_terminal_text(&manifest.summary),
                            capy_core::text::sanitize_terminal_text(&manifest.id),
                            capy_core::text::sanitize_terminal_text(&manifest.id),
                        );
                    }
                    Ok(None) => {}
                    Err(save_err) => {
                        eprintln!("warning: {save_err}");
                    }
                }
            }
            return Err(err);
        }
    };

    #[cfg(feature = "sandbox")]
    if let Some(ws) = isolated_workspace {
        handle_isolated_workspace_handoff(ws, &final_state.run_id, args.headless || args.yolo)?;
    }

    let notify_enabled = args.notify || app_config.run.notify;
    notify_run_finished(
        &final_state,
        report_path.as_deref(),
        notify_enabled,
        !args.headless && io::stderr().is_terminal(),
        false,
    )
    .await;

    Ok(exit_code_for_stop(final_state.stop_reason.as_ref()))
}

fn exit_code_for_stop(reason: Option<&StopReason>) -> u8 {
    match reason {
        Some(StopReason::AllFeaturesPassed) => exit::EXIT_OK,
        Some(StopReason::UserCancelled | StopReason::PlanAborted) => exit::EXIT_CANCELLED,
        _ => exit::EXIT_ERROR,
    }
}

#[cfg(feature = "sandbox")]
fn handle_isolated_workspace_handoff(
    mut ws: capy_sandbox::workspace::IsolatedWorkspace,
    run_id: &str,
    non_interactive: bool,
) -> anyhow::Result<()> {
    let diff = ws.diff()?;
    if diff.is_empty() {
        eprintln!("{DIM}isolated workspace: no file changes to apply.{RESET}");
        ws.cleanup();
        return Ok(());
    }

    if non_interactive || !io::stdin().is_terminal() {
        let manifest = ws.save_handoff(run_id)?;
        let safe_summary = capy_core::text::sanitize_terminal_text(&manifest.summary);
        let safe_id = capy_core::text::sanitize_terminal_text(&manifest.id);
        eprintln!(
            "isolated workspace saved ({safe_summary}):\n  patch: {}\n  review: capy apply --diff {safe_id}\n  apply:  capy apply {safe_id}",
            capy_core::text::sanitize_terminal_text(&manifest.patch_path.display().to_string()),
        );
        return Ok(());
    }

    eprintln!(
        "isolated workspace summary: {}",
        capy_core::text::sanitize_terminal_text(&diff.summary_line())
    );
    loop {
        eprint!("Apply changes to real checkout? [a]pply / [d]iff / [k]eep / [r]eject: ");
        let _ = io::stderr().flush();
        let mut line = String::new();
        if io::stdin().read_line(&mut line)? == 0 {
            let manifest = ws.save_handoff(run_id)?;
            eprintln!(
                "saved isolated workspace for later: `capy apply {}`",
                capy_core::text::sanitize_terminal_text(&manifest.id)
            );
            return Ok(());
        }
        match line.trim().to_ascii_lowercase().as_str() {
            "a" | "apply" => {
                match ws.apply_to_original(&capy_sandbox::workspace::ApplyOptions::default()) {
                    Ok(report) => {
                        eprintln!(
                            "Applied {} file(s) updated, {} deleted to {}.",
                            report.applied_files,
                            report.deleted_files,
                            ws.original_root().display()
                        );
                        if !report.skipped_capy.is_empty() {
                            eprintln!(
                                "{DIM}Skipped {} runtime .capy/ file(s) (review with `capy apply --diff`).{RESET}",
                                report.skipped_capy.len()
                            );
                        }
                        ws.cleanup();
                        return Ok(());
                    }
                    Err(err) => {
                        eprintln!(
                            "Apply refused/failed: {err:#}\nChoose [d]iff, [k]eep (to save for manual `capy apply`), or [r]eject."
                        );
                    }
                }
            }
            "d" | "diff" => {
                if io::stdout().is_terminal() {
                    print!(
                        "{}",
                        capy_core::text::sanitize_terminal_text(&diff.unified_diff)
                    );
                } else {
                    print!("{}", diff.unified_diff);
                }
            }
            "k" | "keep" => {
                let manifest = ws.save_handoff(run_id)?;
                eprintln!(
                    "Kept isolated workspace `{}` (apply later with `capy apply {}`).",
                    capy_core::text::sanitize_terminal_text(
                        &manifest.workspace_path.display().to_string()
                    ),
                    capy_core::text::sanitize_terminal_text(&manifest.id)
                );
                return Ok(());
            }
            "r" | "reject" => {
                ws.cleanup();
                eprintln!("Discarded isolated workspace; real checkout untouched.");
                return Ok(());
            }
            _ => {
                eprintln!("Enter a, d, k, or r.");
            }
        }
    }
}

struct PlainRunParams {
    resumed_state: Option<RunState>,
    goal: String,
    force_replan: bool,
    force_resume: bool,
}

async fn run_plain_controller(
    controller: RunController<ProjectRunExecutor>,
    params: PlainRunParams,
    ev_rx: mpsc::Receiver<RunEvent>,
    stop_signal: Arc<RunStopSignal>,
    slots: &RunResourceSlots,
) -> anyhow::Result<(RunState, Option<PathBuf>)> {
    let signal_guard = spawn_signal_watcher(stop_signal);
    let render_task = tokio::spawn(cli::render_run_events(ev_rx));

    let run_res = if let Some(state) = params.resumed_state {
        controller.resume(state, params.force_resume).await
    } else {
        controller.run_new(params.goal, params.force_replan).await
    };

    signal_guard.abort();
    slots.shutdown_all().await;

    let out = run_res?;
    let _ = render_task.await;
    Ok(out)
}

#[cfg(feature = "tui")]
fn spawn_quiet_sigterm_watcher(stop_signal: Arc<RunStopSignal>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            if let Ok(mut sigterm) = signal(SignalKind::terminate()) {
                sigterm.recv().await;
                stop_signal.trigger();
            }
        }
        #[cfg(not(unix))]
        {
            let _ = stop_signal;
            std::future::pending::<()>().await;
        }
    })
}

fn spawn_signal_watcher(stop_signal: Arc<RunStopSignal>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let mut sigterm = signal(SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    eprintln!("\n{DIM}→ received Ctrl-C; saving WIP state cleanly (press Ctrl-C again to force exit){RESET}");
                    stop_signal.trigger();
                }
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    eprintln!("\n{DIM}→ received SIGTERM; saving WIP state cleanly{RESET}");
                    stop_signal.trigger();
                }
            }
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(exit::EXIT_CANCELLED as i32);
            }
        }
        #[cfg(not(unix))]
        {
            if tokio::signal::ctrl_c().await.is_ok() {
                eprintln!("\n{DIM}→ received Ctrl-C; saving WIP state cleanly{RESET}");
                stop_signal.trigger();
            }
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(exit::EXIT_CANCELLED as i32);
            }
        }
    })
}

struct InitTemplate {
    provider: Option<CliProvider>,
    endpoint: Option<String>,
    model: Option<String>,
    max_turns: Option<u32>,
    timeout: Option<u64>,
    show_reasoning: Option<bool>,
    config: Option<PathBuf>,
    overlay: Option<PathBuf>,
    allow_writes: bool,
    temperature: Option<f32>,
    no_planner: bool,
    no_sandbox: bool,
    codeintel: Option<CliCodeIntelMode>,
}

struct ProjectRunExecutorSpec {
    host_root: PathBuf,
    project_root: PathBuf,
    app_config: config::AppConfig,
    model_catalog: ModelCatalog,
    loaded_prompts: prompts::Prompts,
    user_config_dir: Option<PathBuf>,
    gen_provider: Box<dyn provider::Provider>,
    gen_role: config::ResolvedRoleConfig,
    evaluator: Option<(Box<dyn provider::Provider>, config::ResolvedRoleConfig)>,
    allow_writes: bool,
    trust: bool,
    headless: bool,
    yolo: bool,
    temperature: Option<f32>,
    init_template: InitTemplate,
    stop_signal: Arc<RunStopSignal>,
    live_budget: Arc<LiveBudget>,
    sandbox: Arc<capy_core::sandbox::SandboxRuntime>,
    quiet_stdio: bool,
    tui_agent_tx: Option<mpsc::Sender<agent::AgentEvent>>,
    #[cfg(feature = "tui")]
    tui_driver_tx: Option<mpsc::Sender<capy_tui::DriverEvent>>,
    slots: RunResourceSlots,
}

struct SubAgentRunParams<'a> {
    role: Role,
    provider: &'a dyn provider::Provider,
    role_cfg: &'a config::ResolvedRoleConfig,
    registry: &'a tool::Registry,
    policy: &'a mut policy::Policy,
    system_prompt: String,
    user_prompt: String,
    feature_id: Option<FeatureId>,
    hooks: agent::TurnHooks<'a>,
    events: &'a mpsc::Sender<RunEvent>,
}

struct ProjectRunExecutor {
    host_root: PathBuf,
    project_root: PathBuf,
    app_config: config::AppConfig,
    model_catalog: ModelCatalog,
    loaded_prompts: prompts::Prompts,
    user_config_dir: Option<PathBuf>,
    gen_provider: Box<dyn provider::Provider>,
    gen_role: config::ResolvedRoleConfig,
    evaluator: Option<(Box<dyn provider::Provider>, config::ResolvedRoleConfig)>,
    allow_writes: bool,
    trust: bool,
    headless: bool,
    yolo: bool,
    temperature: Option<f32>,
    init_template: InitTemplate,
    stop_signal: Arc<RunStopSignal>,
    live_budget: Arc<LiveBudget>,
    sandbox: Arc<capy_core::sandbox::SandboxRuntime>,
    quiet_stdio: bool,
    tui_agent_tx: Option<mpsc::Sender<agent::AgentEvent>>,
    #[cfg(feature = "tui")]
    tui_driver_tx: Option<mpsc::Sender<capy_tui::DriverEvent>>,
    protected_guard: Arc<Mutex<ProtectedFiles>>,
    generator_registry: Option<tool::Registry>,
    #[cfg_attr(not(any(feature = "mcp", feature = "codeintel")), allow(dead_code))]
    slots: RunResourceSlots,
    #[cfg(feature = "codeintel")]
    codeintel: Option<Arc<capy_codeintel::CodeIntel>>,
    #[cfg(not(feature = "mcp"))]
    mcp_warned: bool,
    active_ctx: Option<StartupContext>,
    active_baseline_fp: Option<git::TreeFingerprint>,
    active_chain_id: Option<String>,
    active_parent_session_id: Option<String>,
    active_files_seen: Vec<String>,
    active_last_check_output: Option<String>,
}

impl ProjectRunExecutor {
    fn new(spec: ProjectRunExecutorSpec) -> Result<Self, capy_harness::HarnessError> {
        let host_root = spec.host_root.canonicalize().unwrap_or(spec.host_root);
        let canonical = spec
            .project_root
            .canonicalize()
            .unwrap_or(spec.project_root);
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(&canonical)?));
        Ok(Self {
            host_root,
            project_root: canonical,
            app_config: spec.app_config,
            model_catalog: spec.model_catalog,
            loaded_prompts: spec.loaded_prompts,
            user_config_dir: spec.user_config_dir,
            gen_provider: spec.gen_provider,
            gen_role: spec.gen_role,
            evaluator: spec.evaluator,
            allow_writes: spec.allow_writes,
            trust: spec.trust,
            headless: spec.headless,
            yolo: spec.yolo,
            temperature: spec.temperature,
            init_template: spec.init_template,
            stop_signal: spec.stop_signal,
            live_budget: spec.live_budget,
            sandbox: spec.sandbox,
            quiet_stdio: spec.quiet_stdio,
            tui_agent_tx: spec.tui_agent_tx,
            #[cfg(feature = "tui")]
            tui_driver_tx: spec.tui_driver_tx,
            protected_guard: guard,
            generator_registry: None,
            slots: spec.slots,
            #[cfg(feature = "codeintel")]
            codeintel: None,
            #[cfg(not(feature = "mcp"))]
            mcp_warned: false,
            active_ctx: None,
            active_baseline_fp: None,
            active_chain_id: None,
            active_parent_session_id: None,
            active_files_seen: Vec::new(),
            active_last_check_output: None,
        })
    }

    fn is_interactive_stdin(&self) -> bool {
        !self.headless && !self.quiet_stdio && io::stdin().is_terminal()
    }

    fn is_policy_headless(&self) -> bool {
        self.headless || !io::stdin().is_terminal()
    }

    async fn ensure_generator_registry(
        &mut self,
        path_guard: &capy_tools::PathGuard,
    ) -> Result<(), capy_harness::HarnessError> {
        if self.generator_registry.is_some() {
            return Ok(());
        }
        #[cfg_attr(not(any(feature = "mcp", feature = "codeintel")), allow(unused_mut))]
        let mut registry = registry_for_role(RoleRegistrySpec {
            role: Role::Generator,
            path_guard,
            prompts: &self.loaded_prompts,
            timeout_secs: self.app_config.timeout_secs,
            protected_guard: Arc::clone(&self.protected_guard),
            evaluator_command_log: None,
            extra_tools: Vec::new(),
            sandbox: Some(Arc::clone(&self.sandbox)),
        });
        #[cfg(feature = "codeintel")]
        if self.app_config.codeintel.enabled {
            let mut ci_cfg = self.app_config.codeintel.clone();
            // Do not spawn unsandboxed host LSP subprocesses inside unattended `--yolo` runs.
            if self.yolo {
                ci_cfg.lsp = false;
            }
            match capy_codeintel::CodeIntel::start(&self.project_root, path_guard.clone(), ci_cfg)
                .await
            {
                Ok(ci) => {
                    crate::attach_codeintel_to_registry(
                        &ci,
                        &mut registry,
                        path_guard,
                        &self.loaded_prompts,
                        self.app_config.timeout_secs,
                        true,
                    );
                    *self.slots.codeintel.lock().await = Some(Arc::clone(&ci));
                    self.codeintel = Some(ci);
                }
                Err(err) => {
                    let msg = format!("warning: code intelligence unavailable: {err}");
                    #[cfg(feature = "tui")]
                    if let Some(tx) = &self.tui_driver_tx {
                        let _ = tx.send(capy_tui::DriverEvent::Notice(msg.clone())).await;
                    }
                    if !self.quiet_stdio {
                        eprintln!("{DIM}{msg}{RESET}");
                    }
                }
            }
        }
        #[cfg(feature = "mcp")]
        if self.yolo {
            if !self.app_config.mcp_servers.is_empty() {
                let msg = "notice: host MCP servers are disabled during `--yolo` isolated runs";
                #[cfg(feature = "tui")]
                if let Some(tx) = &self.tui_driver_tx {
                    let _ = tx.send(capy_tui::DriverEvent::Notice(msg.into())).await;
                }
                if !self.quiet_stdio {
                    eprintln!("{DIM}{msg}{RESET}");
                }
            }
        } else {
            let guard = Arc::clone(&self.protected_guard);
            let (manager, mcp_notices) = crate::connect_mcp_tools(
                &self.app_config,
                &mut registry,
                self.quiet_stdio,
                self.quiet_stdio,
                move |t| capy_harness::guard::GuardedTool::wrap(t, Arc::clone(&guard)),
            )
            .await;
            #[cfg(feature = "tui")]
            if let Some(tx) = &self.tui_driver_tx {
                for notice in mcp_notices {
                    let _ = tx.send(capy_tui::DriverEvent::Notice(notice)).await;
                }
            }
            #[cfg(not(feature = "tui"))]
            let _ = mcp_notices;
            if let Some(m) = manager {
                *self.slots.mcp.lock().await = Some(m);
            }
        }
        #[cfg(not(feature = "mcp"))]
        if !self.mcp_warned {
            self.mcp_warned = true;
            if let Some(warn) = crate::warn_disabled_mcp(&self.app_config, self.quiet_stdio) {
                #[cfg(feature = "tui")]
                if let Some(tx) = &self.tui_driver_tx {
                    let _ = tx.send(capy_tui::DriverEvent::Notice(warn)).await;
                }
                #[cfg(not(feature = "tui"))]
                let _ = warn;
            }
        }
        self.generator_registry = Some(registry);
        Ok(())
    }

    fn timeout(&self) -> Duration {
        Duration::from_secs(self.app_config.timeout_secs)
    }

    fn resets_enabled(&self) -> bool {
        self.gen_role.profile.strategy == capy_core::context::ContextStrategy::Reset
    }

    fn build_path_guard(&self) -> Result<capy_tools::PathGuard, capy_harness::HarnessError> {
        capy_tools::PathGuard::with_extra_denies(
            &self.project_root,
            &self.app_config.permissions.deny_paths,
        )
        .and_then(|pg| pg.with_write_denies(&protected_write_deny_patterns()))
        .map_err(capy_harness::HarnessError::from)
    }

    async fn prepare_for_feature(
        &mut self,
        feature_id: &FeatureId,
    ) -> Result<StartupContext, capy_harness::HarnessError> {
        let trust_store = TrustStore::default_store()?;
        let outcome = prepare_session(
            &self.project_root,
            &trust_store,
            StartupOptions {
                requested_feature: Some(feature_id.clone()),
                trust_override: self.trust,
                interactive: self.is_interactive_stdin(),
                default_timeout: self.timeout(),
                handoff_archive_dir: None,
                handoff_archive_label: None,
                resets_enabled: self.resets_enabled(),
                sandbox: Some(Arc::clone(&self.sandbox)),
            },
            |summary| {
                eprintln!("\n{}", capy_core::text::sanitize_terminal_text(summary));
                prompt_yes_no_stdin("Trust and run these verification commands?")
            },
        )
        .await?;

        let ctx = match outcome {
            StartupOutcome::Ready(ctx) => *ctx,
            StartupOutcome::AllPassing { .. } => {
                return Err(capy_harness::HarnessError::Validation(format!(
                    "feature `{feature_id}` is already passing"
                )));
            }
        };

        // Refresh ProtectedFiles after startup (which may have archived/removed handoff.json).
        *self
            .protected_guard
            .lock()
            .expect("protected files mutex poisoned") =
            ProtectedFiles::snapshot(&self.project_root)?;

        if self
            .active_ctx
            .as_ref()
            .is_none_or(|c| c.picked_feature.id != ctx.picked_feature.id)
        {
            self.active_baseline_fp = Some(ctx.startup_fingerprint.clone());
            self.active_chain_id = ctx
                .handoff
                .as_ref()
                .and_then(|h| h.chain_id().map(ToString::to_string))
                .or_else(|| Some(session::new_chain_id()));
            self.active_parent_session_id = ctx
                .handoff
                .as_ref()
                .and_then(|h| h.source_session_id().map(ToString::to_string));
            self.active_files_seen.clear();
            self.active_last_check_output = None;
        }
        self.active_ctx = Some(ctx.clone());
        Ok(ctx)
    }

    fn base_system_prompt(&self, path_guard: &capy_tools::PathGuard) -> String {
        let (loaded_agents, warning) =
            crate::load_agents_with_notice(&self.app_config, path_guard, self.quiet_stdio);
        #[cfg(feature = "tui")]
        if let (Some(warn), Some(tx)) = (warning, &self.tui_driver_tx) {
            let _ = tx.try_send(capy_tui::DriverEvent::Notice(warn));
        }
        #[cfg(not(feature = "tui"))]
        let _ = warning;
        #[cfg(feature = "codeintel")]
        let repo_map_text =
            crate::render_clamped_repo_map(self.codeintel.as_deref(), &self.app_config);
        #[cfg(not(feature = "codeintel"))]
        let repo_map_text: Option<String> = None;
        self.loaded_prompts.system_with_context(
            &self.project_root.display().to_string(),
            loaded_agents.as_ref().map(|a| a.text.as_str()),
            repo_map_text.as_deref(),
        )
    }

    async fn run_one_sub_agent(
        &self,
        params: SubAgentRunParams<'_>,
    ) -> Result<(agent::TurnOutcome, Vec<String>, String), capy_harness::HarnessError> {
        let SubAgentRunParams {
            role,
            provider,
            role_cfg,
            registry,
            policy,
            system_prompt,
            user_prompt,
            feature_id,
            hooks,
            events,
        } = params;
        let mut writer = session::SessionWriter::create_with_chain(
            &self.host_root,
            provider.model(),
            self.active_chain_id
                .as_ref()
                .map(|cid| session::SessionChainMeta {
                    chain_id: cid.clone(),
                    parent_session_id: self.active_parent_session_id.clone(),
                    role: Some(role.as_str().into()),
                }),
        )
        .map_err(|e| capy_harness::HarnessError::Validation(e.to_string()))?
        .with_quiet(self.quiet_stdio)
        .with_record_full_requests(self.app_config.checkpoints.record_full_requests);
        let sid = writer.id().to_string();

        let _ = events
            .send(RunEvent::RoleStarted {
                role,
                model: provider.model().to_string(),
                session_id: sid.clone(),
            })
            .await;

        let mut context_mgr = build_context_manager_for_profile(
            &self.app_config,
            &role_cfg.profile,
            &self.loaded_prompts,
        );
        let agent_cfg = agent::Config {
            max_turns: role_cfg.max_turns,
            temperature: self.temperature.or(role_cfg.temperature),
        };
        let price = self.app_config.price_for_with_catalog(
            role_cfg.provider,
            provider.model(),
            &self.model_catalog,
        );

        let (raw_tx, raw_rx) = mpsc::channel(64);
        let (fwd_tx, fwd_rx) = mpsc::channel(64);
        let usage_acc = Arc::new(Mutex::new((0u64, 0u64)));
        let files_seen = Arc::new(Mutex::new(Vec::<String>::new()));

        let tap_usage = Arc::clone(&usage_acc);
        let tap_files = Arc::clone(&files_seen);
        let tap_budget = Arc::clone(&self.live_budget);
        let tap_task = tokio::spawn(tap_run_events(
            raw_rx, fwd_tx, tap_usage, tap_files, price, tap_budget,
        ));

        let interactive_stdin = !self.headless && io::stdin().is_terminal();
        let stop_sig = Arc::clone(&self.stop_signal);
        let cancel_budget = Arc::clone(&self.live_budget);
        let tui_fwd = self.tui_agent_tx.clone();
        let (sub_res, render_res) = tokio::join!(
            run_sub_agent(
                SubAgentSpec {
                    role,
                    provider,
                    registry,
                    agent_config: &agent_cfg,
                    system_prompt,
                    user_prompt,
                },
                policy,
                &mut context_mgr,
                Some(&mut writer),
                raw_tx,
                async move {
                    tokio::select! {
                        _ = stop_sig.notified() => {}
                        _ = cancel_budget.hit_notified() => {}
                    }
                },
                hooks,
            ),
            async move {
                if let Some(tui_tx) = tui_fwd {
                    let mut fwd_rx = fwd_rx;
                    while let Some(ev) = fwd_rx.recv().await {
                        if tui_tx.send(ev).await.is_err() {
                            break;
                        }
                    }
                    Ok(())
                } else {
                    cli::render_events(
                        fwd_rx,
                        self.app_config.show_reasoning,
                        price,
                        move |preview, allow_session| {
                            if interactive_stdin {
                                repl::prompt_approval(preview, allow_session)
                            } else {
                                cli::prompt_approval(preview, allow_session)
                            }
                        },
                    )
                    .await
                }
            },
        );
        let _ = tap_task.await;
        if let Err(e) = render_res {
            return Err(capy_harness::HarnessError::io("event render failed", e));
        }

        let (prompt_tokens, completion_tokens) = *usage_acc.lock().expect("usage mutex poisoned");
        let seen = files_seen.lock().expect("files mutex poisoned").clone();
        self.live_budget.record_session(SessionRef {
            session_id: sid.clone(),
            chain_id: self.active_chain_id.clone(),
            role,
            feature_id,
            model: provider.model().to_string(),
            prompt_tokens,
            completion_tokens,
        });

        Ok((sub_res.outcome, seen, sid))
    }
}

async fn tap_run_events(
    mut rx: mpsc::Receiver<agent::AgentEvent>,
    tx: mpsc::Sender<agent::AgentEvent>,
    usage_acc: Arc<Mutex<(u64, u64)>>,
    files_seen: Arc<Mutex<Vec<String>>>,
    price: Option<config::ModelPrice>,
    live_budget: Arc<LiveBudget>,
) {
    let mut call_names: HashMap<String, String> = HashMap::new();
    while let Some(ev) = rx.recv().await {
        match &ev {
            agent::AgentEvent::Usage {
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                let p = u64::from(*prompt_tokens);
                let c = u64::from(*completion_tokens);
                {
                    let mut u = usage_acc.lock().expect("usage mutex poisoned");
                    u.0 = u.0.saturating_add(p);
                    u.1 = u.1.saturating_add(c);
                }
                let turn_cost = price.map(|pr| pr.cost_usd(p, c));
                let _ = live_budget.record_turn_usage(p, c, turn_cost);
            }
            agent::AgentEvent::ToolCallStarted { id, name } => {
                call_names.insert(id.clone(), name.clone());
            }
            agent::AgentEvent::ToolCallArguments { id, arguments } => {
                if let Some(name) = call_names.get(id)
                    && matches!(name.as_str(), "read_file" | "write_file" | "edit_file")
                    && let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments)
                    && let Some(path) = val.get("path").and_then(|v| v.as_str())
                {
                    let mut list = files_seen.lock().expect("files mutex poisoned");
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

impl RunExecutor for ProjectRunExecutor {
    fn plan<'a>(
        &'a mut self,
        goal: &'a str,
        force: bool,
        _events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<PlanStageOutcome, capy_harness::HarnessError>> {
        Box::pin(async move {
            if self.quiet_stdio {
                return Err(capy_harness::HarnessError::Validation(
                    "planning cannot prompt on stdin while the full-screen TUI is active; re-run with --no-tui".into(),
                ));
            }
            let init_args = project::InitArgs {
                description: goal.to_string(),
                force,
                provider: self.init_template.provider,
                endpoint: self.init_template.endpoint.clone(),
                model: self.init_template.model.clone(),
                max_turns: self.init_template.max_turns,
                timeout: self.init_template.timeout,
                show_reasoning: self.init_template.show_reasoning,
                config: self.init_template.config.clone(),
                overlay: self.init_template.overlay.clone(),
                allow_writes: self.init_template.allow_writes,
                temperature: self.init_template.temperature,
                no_planner: self.init_template.no_planner,
                no_sandbox: self.init_template.no_sandbox,
                codeintel: self.init_template.codeintel,
                auto_approve: self.headless && self.trust,
                sandbox_override: Some(Arc::clone(&self.sandbox)),
                fail_closed_sandbox: true,
            };
            match project::run_init_with_outcome(init_args, &self.project_root).await {
                Ok(project::InitOutcome::Approved {
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                }) => {
                    *self
                        .protected_guard
                        .lock()
                        .expect("protected files mutex poisoned") =
                        ProtectedFiles::snapshot(&self.project_root)?;
                    // Refresh sandbox language caches now that `.capy/verify.toml` exists
                    // (critical for greenfield `capy run` where language was unknown at startup).
                    let verify_path = self
                        .project_root
                        .join(capy_harness::verify::VERIFY_REL_PATH);
                    if let Ok(verify) = capy_harness::verify::load_verify_config(&verify_path)
                        && let Ok(updated) = self
                            .sandbox
                            .with_language(&self.app_config.sandbox, Some(&verify.language))
                    {
                        self.sandbox = Arc::new(updated);
                        self.generator_registry = None;
                    }
                    let _ = self.live_budget.record_turn_usage(
                        prompt_tokens,
                        completion_tokens,
                        cost_usd,
                    );
                    self.live_budget.record_session(SessionRef {
                        session_id: "planner".into(),
                        chain_id: None,
                        role: RoleKind::Planner,
                        feature_id: None,
                        model,
                        prompt_tokens,
                        completion_tokens,
                    });
                    Ok(PlanStageOutcome::Approved {
                        usage: StageUsage::default(),
                    })
                }
                Ok(project::InitOutcome::Aborted) => Ok(PlanStageOutcome::Aborted),
                Ok(project::InitOutcome::Cancelled) => Ok(PlanStageOutcome::Cancelled),
                Err(e) => Err(capy_harness::HarnessError::Validation(format!("{e:#}"))),
            }
        })
    }

    fn contract<'a>(
        &'a mut self,
        req: ContractStageRequest,
        events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<ContractStageOutcome, capy_harness::HarnessError>> {
        Box::pin(async move {
            let ctx = self.prepare_for_feature(&req.feature.id).await?;
            let sprint_paths = match &req.existing_sprint_id {
                Some(sid) => SprintPaths::open(&self.project_root, sid)?,
                None => SprintPaths::allocate(&self.project_root, &req.feature.id)?,
            };

            // If resuming after contract was already agreed on disk, reuse it immediately.
            if let Some(existing) = SprintContract::load(&sprint_paths)?
                && existing.agreed
            {
                return Ok(ContractStageOutcome::Agreed {
                    sprint_id: sprint_paths.sprint_id,
                    usage: StageUsage::default(),
                });
            }

            if !self.app_config.v2.use_sprint_contracts || self.evaluator.is_none() {
                let default_contract =
                    SprintContract::default_from_feature(&sprint_paths.sprint_id, &req.feature);
                default_contract.save(&sprint_paths, &self.protected_guard)?;
                return Ok(ContractStageOutcome::Agreed {
                    sprint_id: sprint_paths.sprint_id,
                    usage: StageUsage::default(),
                });
            }

            let path_guard = self.build_path_guard()?;
            let base_system = self.base_system_prompt(&path_guard);
            let gen_sys = compose_role_system_prompt(
                &base_system,
                Role::Generator,
                self.user_config_dir.as_deref(),
            );
            let eval_sys = compose_role_system_prompt(
                &base_system,
                Role::Evaluator,
                self.user_config_dir.as_deref(),
            );

            let max_rounds = self.app_config.v2.max_contract_rounds;
            let mut prev_feedback: Option<(String, Vec<String>)> = None;
            let mut latest_draft: Option<SprintContract> = None;

            for round in 1..=max_rounds {
                let draft_slot: Arc<Mutex<Option<SprintContract>>> = Arc::new(Mutex::new(None));
                let gen_stop = Arc::new(AtomicBool::new(false));
                #[cfg_attr(not(feature = "codeintel"), allow(unused_mut))]
                let mut gen_reg = registry_for_role(RoleRegistrySpec {
                    role: Role::Planner,
                    path_guard: &path_guard,
                    prompts: &self.loaded_prompts,
                    timeout_secs: self.app_config.timeout_secs,
                    protected_guard: Arc::clone(&self.protected_guard),
                    evaluator_command_log: None,
                    extra_tools: vec![
                        ProposeContractTool {
                            sprint_paths: sprint_paths.clone(),
                            feature_id: req.feature.id.clone(),
                            round,
                            guard: Arc::clone(&self.protected_guard),
                            out: Arc::clone(&draft_slot),
                            stop_flag: Arc::clone(&gen_stop),
                        }
                        .boxed(),
                    ],
                    sandbox: Some(Arc::clone(&self.sandbox)),
                });
                #[cfg(feature = "codeintel")]
                if let Some(ref ci) = self.codeintel {
                    ci.register_tools(
                        &mut gen_reg,
                        &self.loaded_prompts,
                        self.app_config.timeout_secs,
                    );
                }
                let mut gen_policy = policy::Policy::from_config(&self.app_config.permissions)
                    .with_headless(self.is_policy_headless())
                    .with_override("propose_contract", policy::Decision::Allow);
                let prop_prompt = build_contract_proposal_prompt(
                    &req.feature,
                    &ctx.verify,
                    round,
                    prev_feedback
                        .as_ref()
                        .map(|(fb, ch)| (fb.as_str(), ch.as_slice())),
                );
                let (gen_outcome, _, gen_sid) = self
                    .run_one_sub_agent(SubAgentRunParams {
                        role: Role::Generator,
                        provider: self.gen_provider.as_ref(),
                        role_cfg: &self.gen_role,
                        registry: &gen_reg,
                        policy: &mut gen_policy,
                        system_prompt: gen_sys.clone(),
                        user_prompt: prop_prompt,
                        feature_id: Some(req.feature.id.clone()),
                        hooks: agent::TurnHooks {
                            stop_flag: Some(gen_stop),
                            ..agent::TurnHooks::default()
                        },
                        events,
                    })
                    .await?;
                self.active_parent_session_id = Some(gen_sid);
                match gen_outcome {
                    agent::TurnOutcome::Cancelled => return Ok(ContractStageOutcome::Cancelled),
                    agent::TurnOutcome::Completed(Err(e)) => {
                        return Ok(ContractStageOutcome::Failed {
                            error: e.to_string(),
                            usage: StageUsage::default(),
                        });
                    }
                    _ => {}
                }
                let Some(draft) = draft_slot.lock().expect("draft mutex").clone() else {
                    return Ok(ContractStageOutcome::Failed {
                        error: format!(
                            "generator finished contract round {round} without calling `propose_contract`"
                        ),
                        usage: StageUsage::default(),
                    });
                };
                latest_draft = Some(draft.clone());

                let (eval_provider, eval_role) = self.evaluator.as_ref().expect("evaluator set");
                let review_slot: Arc<Mutex<Option<ContractReview>>> = Arc::new(Mutex::new(None));
                let eval_stop = Arc::new(AtomicBool::new(false));
                #[cfg_attr(not(feature = "codeintel"), allow(unused_mut))]
                let mut eval_reg = registry_for_role(RoleRegistrySpec {
                    role: Role::Planner,
                    path_guard: &path_guard,
                    prompts: &self.loaded_prompts,
                    timeout_secs: self.app_config.timeout_secs,
                    protected_guard: Arc::clone(&self.protected_guard),
                    evaluator_command_log: None,
                    extra_tools: vec![
                        ReviewContractTool {
                            sprint_paths: sprint_paths.clone(),
                            draft: draft.clone(),
                            guard: Arc::clone(&self.protected_guard),
                            out: Arc::clone(&review_slot),
                            stop_flag: Arc::clone(&eval_stop),
                        }
                        .boxed(),
                    ],
                    sandbox: Some(Arc::clone(&self.sandbox)),
                });
                #[cfg(feature = "codeintel")]
                if let Some(ref ci) = self.codeintel {
                    ci.register_tools(
                        &mut eval_reg,
                        &self.loaded_prompts,
                        self.app_config.timeout_secs,
                    );
                }
                let mut eval_policy = policy::Policy::from_config(&self.app_config.permissions)
                    .with_headless(self.is_policy_headless())
                    .with_override("review_contract", policy::Decision::Allow);
                let review_prompt = build_contract_review_prompt(&req.feature, &draft);
                let (eval_outcome, _, eval_sid) = self
                    .run_one_sub_agent(SubAgentRunParams {
                        role: Role::Evaluator,
                        provider: eval_provider.as_ref(),
                        role_cfg: eval_role,
                        registry: &eval_reg,
                        policy: &mut eval_policy,
                        system_prompt: eval_sys.clone(),
                        user_prompt: review_prompt,
                        feature_id: Some(req.feature.id.clone()),
                        hooks: agent::TurnHooks {
                            stop_flag: Some(eval_stop),
                            ..agent::TurnHooks::default()
                        },
                        events,
                    })
                    .await?;
                self.active_parent_session_id = Some(eval_sid);
                match eval_outcome {
                    agent::TurnOutcome::Cancelled => return Ok(ContractStageOutcome::Cancelled),
                    agent::TurnOutcome::Completed(Err(e)) => {
                        return Ok(ContractStageOutcome::Failed {
                            error: e.to_string(),
                            usage: StageUsage::default(),
                        });
                    }
                    _ => {}
                }
                let Some(review) = review_slot.lock().expect("review mutex").clone() else {
                    return Ok(ContractStageOutcome::Failed {
                        error: format!(
                            "evaluator finished contract round {round} without calling `review_contract`"
                        ),
                        usage: StageUsage::default(),
                    });
                };
                if review.accepted {
                    return Ok(ContractStageOutcome::Agreed {
                        sprint_id: sprint_paths.sprint_id,
                        usage: StageUsage::default(),
                    });
                }
                prev_feedback = Some((review.feedback, review.requested_changes));
            }

            // Escalate to human if interactive (never touch raw stdin inside active TUI or headless mode).
            let mut final_draft = latest_draft.expect("at least 1 contract round ran");
            if self.is_interactive_stdin() {
                eprintln!(
                    "\n{DIM}⚠ Sprint contract not agreed after {max_rounds} round(s).{RESET}\n{}",
                    final_draft.render_markdown()
                );
                if prompt_yes_no_stdin("Proceed with this latest sprint contract draft anyway?") {
                    final_draft.agreed = true;
                    final_draft.save(&sprint_paths, &self.protected_guard)?;
                    return Ok(ContractStageOutcome::Agreed {
                        sprint_id: sprint_paths.sprint_id,
                        usage: StageUsage::default(),
                    });
                }
            }
            Ok(ContractStageOutcome::Failed {
                error: format!("sprint contract unresolved after {max_rounds} round(s)"),
                usage: StageUsage::default(),
            })
        })
    }

    fn build<'a>(
        &'a mut self,
        req: BuildStageRequest,
        events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<BuildStageOutcome, capy_harness::HarnessError>> {
        Box::pin(async move {
            let evaluator_enabled = self.evaluator.is_some();
            let sprint_paths = if evaluator_enabled {
                Some(match &req.sprint_id {
                    Some(sid) => SprintPaths::open(&self.project_root, sid)?,
                    None => SprintPaths::allocate(&self.project_root, &req.feature.id)?,
                })
            } else {
                None
            };
            let contract = if let Some(sp) = &sprint_paths {
                match SprintContract::load(sp)? {
                    Some(c) => Some(c),
                    None => {
                        let c = SprintContract::default_from_feature(&sp.sprint_id, &req.feature);
                        c.save(sp, &self.protected_guard)?;
                        Some(c)
                    }
                }
            } else {
                None
            };

            let max_resets = if self.resets_enabled() {
                self.app_config.max_resets
            } else {
                0
            };
            let mut resets_done: u32 = 0;
            let mut any_flaky = false;
            let mut flaky_detail: Option<String> = None;

            for reset_index in 0..=max_resets {
                let ctx = self.prepare_for_feature(&req.feature.id).await?;
                let path_guard = self.build_path_guard()?;
                self.ensure_generator_registry(&path_guard).await?;
                let base_system = self.base_system_prompt(&path_guard);
                let gen_sys = compose_role_system_prompt(
                    &base_system,
                    Role::Generator,
                    self.user_config_dir.as_deref(),
                );
                let effective_prompt = augment_generator_prompt(
                    &ctx.initial_prompt,
                    contract.as_ref(),
                    req.previous_feedback.as_deref(),
                    evaluator_enabled,
                    req.eval_round,
                );

                let feature_outcome = Arc::new(Mutex::new(SessionFeatureOutcome::default()));
                let submitted_report: Arc<Mutex<Option<SprintReport>>> = Arc::new(Mutex::new(None));
                let recorded_handoff: Arc<Mutex<Option<HandoffNote>>> = Arc::new(Mutex::new(None));
                let stop_flag = Arc::new(AtomicBool::new(false));
                let reset_requested = Arc::new(AtomicBool::new(false));
                let wrap_up_counter = Arc::new(AtomicU32::new(0));

                let default_timeout = self.timeout();
                let resets_enabled = self.resets_enabled();
                {
                    let reg = self
                        .generator_registry
                        .as_mut()
                        .expect("generator registry initialized");
                    reg.replace(
                        FeaturesTool {
                            project_root: self.project_root.clone(),
                            verify: ctx.verify.clone(),
                            active_feature: req.feature.id.clone(),
                            default_timeout,
                            guard: Arc::clone(&self.protected_guard),
                            outcome: Arc::clone(&feature_outcome),
                            stop_flag: Arc::clone(&stop_flag),
                            evaluator_enabled,
                            sandbox: Some(Arc::clone(&self.sandbox)),
                        }
                        .boxed(),
                    );
                    if let Some(sp) = &sprint_paths
                        && evaluator_enabled
                    {
                        reg.replace(
                            SubmitReportTool {
                                project_root: self.project_root.clone(),
                                sprint_paths: sp.clone(),
                                verify: ctx.verify.clone(),
                                active_feature: req.feature.clone(),
                                round: req.eval_round,
                                default_timeout,
                                guard: Arc::clone(&self.protected_guard),
                                outcome: Arc::clone(&feature_outcome),
                                out: Arc::clone(&submitted_report),
                                stop_flag: Arc::clone(&stop_flag),
                                sandbox: Some(Arc::clone(&self.sandbox)),
                            }
                            .boxed(),
                        );
                    }
                    if resets_enabled {
                        reg.replace(
                            HandoffTool {
                                project_root: self.project_root.clone(),
                                active_feature: req.feature.id.clone(),
                                startup_fingerprint: ctx.startup_fingerprint.clone(),
                                reset_requested: Arc::clone(&reset_requested),
                                guard: Arc::clone(&self.protected_guard),
                                feature_outcome: Arc::clone(&feature_outcome),
                                recorded_handoff: Arc::clone(&recorded_handoff),
                                stop_flag: Arc::clone(&stop_flag),
                                chain_id: self.active_chain_id.clone(),
                                session_id: self.active_parent_session_id.clone(),
                            }
                            .boxed(),
                        );
                    }
                }

                let mut gen_perms = self.app_config.permissions.clone();
                for cmd in [
                    &ctx.verify.build,
                    &ctx.verify.test,
                    &ctx.verify.smoke,
                    &req.feature.check,
                ] {
                    if !cmd.is_empty() && !gen_perms.allow_run.contains(cmd) {
                        gen_perms.allow_run.push(cmd.clone());
                    }
                }
                let mut policy = policy::Policy::from_config(&gen_perms)
                    .with_headless(self.is_policy_headless())
                    .with_allow_writes(self.allow_writes)
                    .with_sandboxed_worktree(self.yolo)
                    .with_override("features", policy::Decision::Allow)
                    .with_override("handoff", policy::Decision::Allow)
                    .with_override("submit_report", policy::Decision::Allow);

                let mut wrap_up_checker = FeatureWrapUpChecker::new(
                    self.project_root.clone(),
                    req.feature.clone(),
                    ctx.verify.clone(),
                    self.timeout(),
                    Arc::clone(&self.protected_guard),
                    Arc::clone(&feature_outcome),
                    wrap_up_counter,
                )
                .with_evaluator_enabled(evaluator_enabled)
                .with_sandbox(Arc::clone(&self.sandbox));

                let registry = self
                    .generator_registry
                    .as_ref()
                    .expect("generator registry initialized");
                let mut cp_hook = capy_replay::AgentCheckpointHook::new(
                    crate::time_travel::checkpoint_manager_for(
                        &self.project_root,
                        &self.app_config,
                    ),
                );
                let (outcome, seen, sid) = self
                    .run_one_sub_agent(SubAgentRunParams {
                        role: Role::Generator,
                        provider: self.gen_provider.as_ref(),
                        role_cfg: &self.gen_role,
                        registry,
                        policy: &mut policy,
                        system_prompt: gen_sys,
                        user_prompt: effective_prompt,
                        feature_id: Some(req.feature.id.clone()),
                        hooks: agent::TurnHooks {
                            stop_flag: Some(Arc::clone(&stop_flag)),
                            reset_requested: Some(Arc::clone(&reset_requested)),
                            reset_grace_turns: agent::DEFAULT_RESET_GRACE_TURNS,
                            wrap_up_checker: Some(&mut wrap_up_checker),
                            checkpoint_hook: Some(&mut cp_hook),
                        },
                        events,
                    })
                    .await?;
                for w in cp_hook.take_warnings() {
                    if !self.quiet_stdio {
                        eprintln!(
                            "{DIM}{}{RESET}",
                            capy_core::text::sanitize_terminal_text(&w)
                        );
                    }
                    #[cfg(feature = "tui")]
                    if let Some(tx) = &self.tui_driver_tx {
                        let _ = tx.send(capy_tui::DriverEvent::Notice(w)).await;
                    }
                }
                self.active_parent_session_id = Some(sid.clone());
                for f in seen {
                    if !self.active_files_seen.contains(&f) {
                        self.active_files_seen.push(f);
                    }
                }

                let recorded = feature_outcome.lock().expect("feature outcome").clone();
                if let Some(out) = &recorded.last_check_output {
                    self.active_last_check_output = Some(out.clone());
                }
                if recorded.flaky_detected {
                    any_flaky = true;
                    flaky_detail = recorded
                        .last_check_output
                        .clone()
                        .or_else(|| Some("passed run 1, failed run 2".into()));
                }

                if recorded.passed && !evaluator_enabled {
                    return Ok(BuildStageOutcome {
                        kind: BuildOutcomeKind::MarkedPassing {
                            summary: recorded.summary,
                        },
                        resets: resets_done,
                        flaky_detected: any_flaky,
                        flaky_detail,
                        usage: StageUsage::default(),
                    });
                }

                if recorded.submitted_for_eval && evaluator_enabled {
                    let sp = sprint_paths.as_ref().expect("sprint paths allocated");
                    return Ok(BuildStageOutcome {
                        kind: BuildOutcomeKind::SubmittedForEval {
                            sprint_id: sp.sprint_id.clone(),
                            summary: recorded.summary,
                        },
                        resets: resets_done,
                        flaky_detected: any_flaky,
                        flaky_detail,
                        usage: StageUsage::default(),
                    });
                }

                if let Some((kind, detail)) = self.live_budget.budget_hit() {
                    return Ok(BuildStageOutcome {
                        kind: BuildOutcomeKind::BudgetHit { kind, detail },
                        resets: resets_done,
                        flaky_detected: any_flaky,
                        flaky_detail,
                        usage: StageUsage::default(),
                    });
                }

                if matches!(outcome, agent::TurnOutcome::Cancelled)
                    || self.stop_signal.is_triggered()
                {
                    return Ok(BuildStageOutcome {
                        kind: BuildOutcomeKind::Cancelled,
                        resets: resets_done,
                        flaky_detected: any_flaky,
                        flaky_detail,
                        usage: StageUsage::default(),
                    });
                }

                // Cooperative or forced context reset
                let handed_off = recorded_handoff.lock().expect("handoff").is_some();
                let forced_reset = matches!(outcome, agent::TurnOutcome::ResetForced { .. });
                if self.resets_enabled() && (handed_off || forced_reset) && reset_index < max_resets
                {
                    if forced_reset && !handed_off {
                        let _ = synthesize_fallback_handoff(
                            FallbackHandoffContext {
                                project_root: &self.project_root,
                                feature: &req.feature,
                                reason: "context reset threshold reached",
                                outcome: &recorded,
                                files_seen: &self.active_files_seen,
                                chain_id: self.active_chain_id.clone(),
                                session_id: Some(sid.clone()),
                            },
                            &self.protected_guard,
                        )
                        .await?;
                    }
                    resets_done = resets_done.saturating_add(1);
                    let reason = if forced_reset {
                        "context threshold (forced fallback)"
                    } else {
                        "cooperative handoff"
                    };
                    let _ = events
                        .send(RunEvent::ResetTriggered {
                            count: resets_done,
                            reason: reason.into(),
                        })
                        .await;
                    let baseline = self
                        .active_baseline_fp
                        .as_ref()
                        .unwrap_or(&ctx.startup_fingerprint);
                    let _ = finish_session_since(
                        &ctx,
                        baseline,
                        &recorded,
                        SessionEndReason::HandedOff,
                        &self.protected_guard,
                        CommitPolicy::DeferCommit,
                        |_, _| false,
                    )
                    .await?;
                    continue;
                }

                let err_msg = match outcome {
                    agent::TurnOutcome::Completed(Err(e)) => e.to_string(),
                    agent::TurnOutcome::EarlyWrapUp { attempts } => recorded
                        .last_check_output
                        .unwrap_or_else(|| format!("early wrap-up after {attempts} nudge(s)")),
                    _ => recorded
                        .last_check_output
                        .unwrap_or_else(|| "generator ended without completing feature".into()),
                };
                return Ok(BuildStageOutcome {
                    kind: BuildOutcomeKind::Failed { error: err_msg },
                    resets: resets_done,
                    flaky_detected: any_flaky,
                    flaky_detail,
                    usage: StageUsage::default(),
                });
            }

            Ok(BuildStageOutcome {
                kind: BuildOutcomeKind::Failed {
                    error: format!("exhausted max_resets ({max_resets}) without passing"),
                },
                resets: resets_done,
                flaky_detected: any_flaky,
                flaky_detail,
                usage: StageUsage::default(),
            })
        })
    }

    fn evaluate<'a>(
        &'a mut self,
        req: EvalStageRequest,
        events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<EvalStageOutcome, capy_harness::HarnessError>> {
        Box::pin(async move {
            let ctx = match &self.active_ctx {
                Some(c) if c.picked_feature.id == req.feature.id => c.clone(),
                _ => self.prepare_for_feature(&req.feature.id).await?,
            };
            let (eval_provider, eval_role) = self.evaluator.as_ref().ok_or_else(|| {
                capy_harness::HarnessError::Validation("evaluator is disabled".into())
            })?;
            let sprint_paths = SprintPaths::open(&self.project_root, &req.sprint_id)?;
            let contract = match SprintContract::load(&sprint_paths)? {
                Some(c) => c,
                None => {
                    let c = SprintContract::default_from_feature(&req.sprint_id, &req.feature);
                    c.save(&sprint_paths, &self.protected_guard)?;
                    c
                }
            };
            let report = SprintReport::load(&sprint_paths)?;

            let diff =
                git::unified_diff_since(&self.project_root, req.base_commit.as_deref()).await?;
            let diff_stat =
                git::diff_stat_since(&self.project_root, req.base_commit.as_deref()).await?;
            let compiled_pats = compile_stub_patterns(&ctx.verify.stub_patterns)?;
            let stub_matches = stub_scan(&diff, &compiled_pats);
            let stub_flags: Vec<String> = stub_matches
                .iter()
                .map(|m| format!("{}:{} ({}) — {}", m.file, m.line, m.pattern, m.snippet))
                .collect();

            let before_fp = git::non_capy_tree_fingerprint(&self.project_root).await?;
            let features_before = std::fs::read(self.project_root.join(FEATURES_REL_PATH)).ok();
            let diff_excerpt = if diff.len() <= 8_000 {
                diff
            } else {
                let cut = diff.floor_char_boundary(8_000);
                format!(
                    "{}\n... [diff truncated; use `read_file` or `git diff` to inspect more]",
                    &diff[..cut]
                )
            };

            let path_guard = self.build_path_guard()?;
            let base_system = self.base_system_prompt(&path_guard);
            let eval_sys = compose_role_system_prompt(
                &base_system,
                Role::Evaluator,
                self.user_config_dir.as_deref(),
            );
            let cmd_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let verdict_slot: Arc<Mutex<Option<SprintVerdict>>> = Arc::new(Mutex::new(None));
            let stop_flag = Arc::new(AtomicBool::new(false));

            #[cfg_attr(not(feature = "codeintel"), allow(unused_mut))]
            let mut eval_reg = registry_for_role(RoleRegistrySpec {
                role: Role::Evaluator,
                path_guard: &path_guard,
                prompts: &self.loaded_prompts,
                timeout_secs: self.app_config.timeout_secs,
                protected_guard: Arc::clone(&self.protected_guard),
                evaluator_command_log: Some(Arc::clone(&cmd_log)),
                extra_tools: vec![
                    GradeSprintTool {
                        project_root: self.project_root.clone(),
                        sprint_paths: sprint_paths.clone(),
                        feature: req.feature.clone(),
                        contract: contract.clone(),
                        round: req.eval_round,
                        stub_flags,
                        executed_commands: Arc::clone(&cmd_log),
                        guard: Arc::clone(&self.protected_guard),
                        out: Arc::clone(&verdict_slot),
                        stop_flag: Arc::clone(&stop_flag),
                    }
                    .boxed(),
                ],
                sandbox: Some(Arc::clone(&self.sandbox)),
            });
            #[cfg(feature = "codeintel")]
            if let Some(ref ci) = self.codeintel {
                ci.register_tools(
                    &mut eval_reg,
                    &self.loaded_prompts,
                    self.app_config.timeout_secs,
                );
            }
            let mut eval_policy = build_evaluator_policy(
                &self.app_config.permissions,
                &ctx.verify,
                &req.feature,
                self.is_policy_headless(),
            );
            let prompt = build_evaluator_grade_prompt(
                &req.feature,
                &contract,
                report.as_ref(),
                &stub_matches,
                &diff_stat,
                &diff_excerpt,
                req.eval_round,
            );

            let (outcome, _, eval_sid) = self
                .run_one_sub_agent(SubAgentRunParams {
                    role: Role::Evaluator,
                    provider: eval_provider.as_ref(),
                    role_cfg: eval_role,
                    registry: &eval_reg,
                    policy: &mut eval_policy,
                    system_prompt: eval_sys,
                    user_prompt: prompt,
                    feature_id: Some(req.feature.id.clone()),
                    hooks: agent::TurnHooks {
                        stop_flag: Some(stop_flag),
                        ..agent::TurnHooks::default()
                    },
                    events,
                })
                .await?;
            self.active_parent_session_id = Some(eval_sid);

            if let Some((kind, detail)) = self.live_budget.budget_hit() {
                return Ok(EvalStageOutcome {
                    kind: EvalOutcomeKind::BudgetHit { kind, detail },
                    flaky_detected: false,
                    flaky_detail: None,
                    usage: StageUsage::default(),
                });
            }

            if matches!(outcome, agent::TurnOutcome::Cancelled) || self.stop_signal.is_triggered() {
                return Ok(EvalStageOutcome {
                    kind: EvalOutcomeKind::Cancelled,
                    flaky_detected: false,
                    flaky_detail: None,
                    usage: StageUsage::default(),
                });
            }

            let after_fp = git::non_capy_tree_fingerprint(&self.project_root).await?;
            if after_fp != before_fp {
                if let Some(orig_bytes) = features_before {
                    let _ = capy_tools::write_atomic(
                        &self.project_root.join(FEATURES_REL_PATH),
                        &orig_bytes,
                    );
                    let _ = self
                        .protected_guard
                        .lock()
                        .expect("protected guard")
                        .refresh_path(FEATURES_REL_PATH);
                }
                return Ok(EvalStageOutcome {
                    kind: EvalOutcomeKind::Failed {
                        feedback: "evaluator modified working tree during grading".into(),
                        summary: "evaluator side-effect violation".into(),
                    },
                    flaky_detected: false,
                    flaky_detail: None,
                    usage: StageUsage::default(),
                });
            }

            let maybe_verdict = verdict_slot.lock().expect("verdict").clone();
            match maybe_verdict {
                Some(v) if v.verdict == VerdictKind::Pass => Ok(EvalStageOutcome {
                    kind: EvalOutcomeKind::Passed { summary: v.summary },
                    flaky_detected: false,
                    flaky_detail: None,
                    usage: StageUsage::default(),
                }),
                Some(v) => Ok(EvalStageOutcome {
                    kind: EvalOutcomeKind::Failed {
                        feedback: v.render_markdown(),
                        summary: v.summary,
                    },
                    flaky_detected: false,
                    flaky_detail: None,
                    usage: StageUsage::default(),
                }),
                None => Ok(EvalStageOutcome {
                    kind: EvalOutcomeKind::Failed {
                        feedback: "evaluator finished without calling `grade_sprint`".into(),
                        summary: "missing evaluator verdict".into(),
                    },
                    flaky_detected: false,
                    flaky_detail: None,
                    usage: StageUsage::default(),
                }),
            }
        })
    }

    fn commit<'a>(
        &'a mut self,
        req: CommitStageRequest,
    ) -> RunFuture<'a, Result<CommitStageOutcome, capy_harness::HarnessError>> {
        Box::pin(async move {
            let status = git::committable_status_short(&self.project_root).await?;
            if status.trim().is_empty() {
                return Ok(CommitStageOutcome { commit_hash: None });
            }
            let ctx = match &self.active_ctx {
                Some(c) if c.picked_feature.id == req.feature.id => c.clone(),
                _ => {
                    // Crash-resume directly into Committing when feature is already marked passing.
                    let summary = req.summary.as_deref().unwrap_or(&req.feature.description);
                    let msg = build_feat_commit_message(&req.feature.id, summary);
                    append_run_progress_note(
                        &self.project_root,
                        Some(&self.protected_guard),
                        &req.feature.id,
                        "PASS",
                        summary,
                    )?;
                    let hash = git::commit_all(&self.project_root, &msg).await?;
                    *self.protected_guard.lock().expect("protected guard") =
                        ProtectedFiles::snapshot(&self.project_root)?;
                    return Ok(CommitStageOutcome {
                        commit_hash: Some(hash),
                    });
                }
            };
            let baseline = self
                .active_baseline_fp
                .clone()
                .unwrap_or_else(|| ctx.startup_fingerprint.clone());
            let outcome = SessionFeatureOutcome {
                passed: true,
                summary: req.summary,
                ..SessionFeatureOutcome::default()
            };
            let shutdown = finish_session_since(
                &ctx,
                &baseline,
                &outcome,
                SessionEndReason::FeaturePassed,
                &self.protected_guard,
                CommitPolicy::AutoCommit,
                |_, _| true,
            )
            .await?;
            let commit_hash = match shutdown {
                capy_harness::shutdown::ShutdownOutcome::Committed { commit_hash, .. } => {
                    Some(commit_hash)
                }
                _ => None,
            };
            self.active_ctx = None;
            self.active_baseline_fp = None;
            Ok(CommitStageOutcome { commit_hash })
        })
    }

    fn save_wip<'a>(
        &'a mut self,
        feature: &'a Feature,
        reason: &'a str,
        budget_exceeded: bool,
    ) -> RunFuture<'a, Result<(), capy_harness::HarnessError>> {
        Box::pin(async move {
            // Ensure a handoff note is on disk for seamless `--resume`.
            let handoff_path = self.project_root.join(HANDOFF_REL_PATH);
            let wip_outcome = SessionFeatureOutcome {
                passed: false,
                summary: Some(reason.to_string()),
                last_check_output: self.active_last_check_output.clone(),
                ..SessionFeatureOutcome::default()
            };
            if !handoff_path.exists() {
                let _ = synthesize_fallback_handoff(
                    FallbackHandoffContext {
                        project_root: &self.project_root,
                        feature,
                        reason,
                        outcome: &wip_outcome,
                        files_seen: &self.active_files_seen,
                        chain_id: self.active_chain_id.clone(),
                        session_id: self.active_parent_session_id.clone(),
                    },
                    &self.protected_guard,
                )
                .await?;
            }

            if let Some(ctx) = self
                .active_ctx
                .as_ref()
                .filter(|c| c.picked_feature.id == feature.id)
                .cloned()
            {
                let baseline = self
                    .active_baseline_fp
                    .clone()
                    .unwrap_or_else(|| ctx.startup_fingerprint.clone());
                let end_reason = if budget_exceeded {
                    SessionEndReason::BudgetExceeded
                } else {
                    SessionEndReason::Cancelled
                };
                let _ = finish_session_since(
                    &ctx,
                    &baseline,
                    &wip_outcome,
                    end_reason,
                    &self.protected_guard,
                    CommitPolicy::AutoCommit,
                    |_, _| true,
                )
                .await?;
            } else {
                // Paused before `prepare_for_feature` ran (e.g. immediately after `--resume`):
                // commit any dirty work directly without running the smoke test during shutdown.
                let status = git::committable_status_short(&self.project_root).await?;
                if !status.trim().is_empty() {
                    let badge = if budget_exceeded {
                        "BUDGET_EXCEEDED"
                    } else {
                        "CANCELLED"
                    };
                    append_run_progress_note(
                        &self.project_root,
                        Some(&self.protected_guard),
                        &feature.id,
                        badge,
                        reason,
                    )?;
                    let msg = build_wip_commit_message(&feature.id, reason);
                    let _ = git::commit_all(&self.project_root, &msg).await?;
                    *self.protected_guard.lock().expect("protected guard") =
                        ProtectedFiles::snapshot(&self.project_root)?;
                }
            }
            Ok(())
        })
    }

    fn rollback_feature<'a>(
        &'a mut self,
        feature: &'a Feature,
        base_commit: Option<&'a str>,
        sprint_id: Option<&'a str>,
        reason: &'a str,
    ) -> RunFuture<'a, Result<Option<String>, capy_harness::HarnessError>> {
        Box::pin(async move {
            let mut saved_patch = None;
            if let Some(base) = base_commit {
                let rel_patch = match sprint_id {
                    Some(sid) => format!("{SPRINTS_REL_DIR}/{sid}/failed.patch"),
                    None => format!("{SPRINTS_REL_DIR}/skipped-{}.patch", feature.id),
                };
                let abs_patch = self.project_root.join(&rel_patch);
                if git::save_failed_patch(&self.project_root, base, &abs_patch).await? {
                    saved_patch = Some(rel_patch);
                }
                git::rollback_to_commit(&self.project_root, base).await?;
            }
            let handoff_path = self.project_root.join(HANDOFF_REL_PATH);
            if handoff_path.exists() {
                let _ = std::fs::remove_file(&handoff_path);
            }
            append_run_progress_note(
                &self.project_root,
                Some(&self.protected_guard),
                &feature.id,
                "SKIPPED",
                reason,
            )?;
            *self.protected_guard.lock().expect("protected guard") =
                ProtectedFiles::snapshot(&self.project_root)?;
            self.active_ctx = None;
            self.active_baseline_fp = None;
            Ok(saved_patch)
        })
    }

    fn synthesize_crash_handoff<'a>(
        &'a mut self,
        feature: &'a Feature,
    ) -> RunFuture<'a, Result<(), capy_harness::HarnessError>> {
        Box::pin(async move {
            let handoff_path = self.project_root.join(HANDOFF_REL_PATH);
            if handoff_path.exists() {
                return Ok(());
            }
            let status = git::committable_status_short(&self.project_root).await?;
            if status.trim().is_empty() {
                return Ok(());
            }
            let _ctx = self.prepare_for_feature(&feature.id).await?;
            let empty_outcome = SessionFeatureOutcome::default();
            let _ = synthesize_fallback_handoff(
                FallbackHandoffContext {
                    project_root: &self.project_root,
                    feature,
                    reason: "resuming after crash mid-build with uncommitted changes",
                    outcome: &empty_outcome,
                    files_seen: &[],
                    chain_id: self.active_chain_id.clone(),
                    session_id: self.active_parent_session_id.clone(),
                },
                &self.protected_guard,
            )
            .await?;
            Ok(())
        })
    }

    fn refresh_protected(&mut self) -> Result<(), capy_harness::HarnessError> {
        *self.protected_guard.lock().expect("protected guard") =
            ProtectedFiles::snapshot(&self.project_root)?;
        Ok(())
    }
}

fn prompt_yes_no_stdin(prompt: &str) -> bool {
    eprint!("{prompt} [y/N] ");
    let _ = io::stderr().flush();
    let mut input = String::new();
    if io::stdin().read_line(&mut input).is_err() {
        return false;
    }
    let trimmed = input.trim();
    trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes")
}

pub fn format_run_summary(state: &RunState, report_path: Option<&Path>) -> String {
    let passed = state.feature_attempts.values().filter(|s| s.passed).count();
    let skipped = state.skipped_features.len();
    let stop = state
        .stop_reason
        .as_ref()
        .map(StopReason::display_summary)
        .unwrap_or_else(|| "finished".into());
    let cost_part = state
        .budget_used
        .cost_usd
        .map(|c| format!(" ({})", format_usd(c)))
        .unwrap_or_default();
    let report_line = report_path
        .map(|p| format!("\n  report:  {}", p.display()))
        .unwrap_or_default();
    format!(
        "\n=== capy run complete ({}) ===\n  status:  {stop}\n  passed:  {passed} (skipped: {skipped}, resets: {})\n  elapsed: {}\n  tokens:  {} ({} in, {} out){cost_part}{report_line}",
        state.run_id,
        state.resets,
        format_elapsed(state.budget_used.elapsed_secs),
        state.budget_used.total_tokens(),
        state.budget_used.prompt_tokens,
        state.budget_used.completion_tokens,
    )
}

pub fn build_desktop_notification_command(
    title: &str,
    body: &str,
) -> Option<(String, Vec<String>)> {
    #[cfg(target_os = "macos")]
    {
        Some((
            "osascript".into(),
            vec![
                "-e".into(),
                "on run argv".into(),
                "-e".into(),
                "display notification (item 1 of argv) with title (item 2 of argv)".into(),
                "-e".into(),
                "end run".into(),
                "--".into(),
                body.to_string(),
                title.to_string(),
            ],
        ))
    }
    #[cfg(target_os = "linux")]
    {
        Some((
            "notify-send".into(),
            vec!["--".into(), title.to_string(), body.to_string()],
        ))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (title, body);
        None
    }
}

async fn notify_run_finished(
    state: &RunState,
    report_path: Option<&Path>,
    enable_desktop: bool,
    ring_bell: bool,
    quiet_stdio: bool,
) {
    if !quiet_stdio {
        let summary = format_run_summary(state, report_path);
        eprintln!("{summary}");
        if ring_bell {
            eprint!("\x07");
            let _ = io::stderr().flush();
        }
    }
    if enable_desktop {
        let stop = state
            .stop_reason
            .as_ref()
            .map(StopReason::display_summary)
            .unwrap_or_else(|| "finished".into());
        let title = "capy run complete";
        let body = format!(
            "{stop} — {} elapsed, {} tokens",
            format_elapsed(state.budget_used.elapsed_secs),
            state.budget_used.total_tokens()
        );
        if let Some((prog, argv)) = build_desktop_notification_command(title, &body) {
            let mut cmd = tokio::process::Command::new(prog);
            cmd.args(argv)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            let _ = tokio::time::timeout(Duration::from_secs(3), cmd.status()).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_harness::runner::{BudgetUsage, FeatureStats};

    #[test]
    fn summary_formats_cleanly_with_and_without_cost() {
        let mut state = RunState::new("Build demo");
        state.stop_reason = Some(StopReason::AllFeaturesPassed);
        state.budget_used = BudgetUsage {
            elapsed_secs: 125,
            prompt_tokens: 1000,
            completion_tokens: 250,
            cost_usd: Some(0.0125),
        };
        state.feature_attempts.insert(
            FeatureId::new("F001").unwrap(),
            FeatureStats {
                passed: true,
                attempts: 1,
                ..FeatureStats::default()
            },
        );
        let text = format_run_summary(&state, Some(Path::new(".capy/reports/run.md")));
        assert!(text.contains("all features passed"), "{text}");
        assert!(text.contains("2m 05s"), "{text}");
        assert!(text.contains("$0.0125"), "{text}");
        assert!(text.contains(".capy/reports/run.md"), "{text}");
    }

    #[test]
    fn desktop_notification_passes_body_via_argv_never_interpolated() {
        let malicious = "\" & do shell script \"id\" & \"";
        if let Some((prog, argv)) = build_desktop_notification_command("capy", malicious) {
            assert!(!prog.is_empty());
            assert!(argv.iter().any(|a| a == malicious));
            // None of the script `-e` arguments contain user text.
            for pair in argv.windows(2) {
                if pair[0] == "-e" {
                    assert!(!pair[1].contains("do shell script"));
                }
            }
        }
    }

    #[test]
    fn parse_run_slash_args_handles_bool_values_and_budgets() {
        let parsed = parse_run_slash_args(
            "--trust=false --allow-writes=true --max-duration=45m --max-feature-duration 10m --max-tokens=50000 --max-feature-tokens 5000 --max-cost-usd=2.5 build demo app",
            None,
        )
        .unwrap();
        assert!(!parsed.trust);
        assert!(parsed.allow_writes);
        assert_eq!(parsed.max_duration, Some(Duration::from_secs(45 * 60)));
        assert_eq!(
            parsed.max_feature_duration,
            Some(Duration::from_secs(10 * 60))
        );
        assert_eq!(parsed.max_tokens, Some(50_000));
        assert_eq!(parsed.max_feature_tokens, Some(5_000));
        assert_eq!(parsed.max_cost_usd, Some(2.5));
        assert_eq!(parsed.goal.as_deref(), Some("build demo app"));

        let no_force = parse_run_slash_args("--force-resume=false", None).unwrap();
        assert!(!no_force.force_resume);
        assert!(!no_force.resume);

        let err = parse_run_slash_args("--trust=maybe", None).unwrap_err();
        assert!(err.contains("expected `true` or `false`"), "{err}");

        let yolo = parse_run_slash_args(
            "--yolo --isolation microvm --max-duration 8h overnight refactor",
            None,
        )
        .unwrap();
        assert!(yolo.yolo);
        assert_eq!(yolo.isolation, Some(config::IsolationMode::MicroVm));
        assert_eq!(yolo.max_duration, Some(Duration::from_secs(8 * 3600)));
        assert_eq!(yolo.goal.as_deref(), Some("overnight refactor"));

        assert!(parse_run_slash_args("--unattended", None).is_err());
    }

    #[test]
    fn apply_session_defaults_preserves_and_propagates_isolation_mode() {
        let mut cfg = config::AppConfig::default();
        cfg.sandbox.isolation_mode = config::IsolationMode::MicroVm;

        let mut unset = RunArgs::default();
        apply_session_defaults_to_run_args(&mut unset, &cfg, false, None, None);
        assert_eq!(unset.isolation, Some(config::IsolationMode::MicroVm));
        assert_eq!(
            unset.context_window, None,
            "unset CLI context window must not clobber catalog/profile windows to 32k"
        );

        let mut cli_override_cfg = cfg.clone();
        cli_override_cfg.cli_context_window = Some(128_000);
        let mut with_cli = RunArgs::default();
        apply_session_defaults_to_run_args(&mut with_cli, &cli_override_cfg, false, None, None);
        assert_eq!(with_cli.context_window, Some(128_000));

        let mut explicit = RunArgs {
            isolation: Some(config::IsolationMode::Cow),
            ..RunArgs::default()
        };
        apply_session_defaults_to_run_args(&mut explicit, &cfg, false, None, None);
        assert_eq!(explicit.isolation, Some(config::IsolationMode::Cow));
    }
}
