use crate::cli::{DIM, RESET};
use crate::{
    CliProvider, HeadlessTurnOptions, build_context_manager, build_provider, emit_headless_json,
    exit, headless, load_agents_with_warning, open_session_writer, parse_temperature,
    register_builtin_tools, run_headless_turn, run_interactive_turn,
};
use capy_core::{agent, config, message, policy, prompts, session, tool};
use capy_harness::features::{FEATURES_REL_PATH, FeatureId};
use capy_harness::features_tool::{FeaturesTool, SessionFeatureOutcome};
use capy_harness::guard::{GuardedTool, ProtectedFiles, protected_write_deny_patterns};
use capy_harness::init::{
    InitDraft, ProposeInitTool, build_init_prompt, render_approval_summary, write_init_files,
};
use capy_harness::shutdown::{CommitPolicy, SessionEndReason, ShutdownOutcome, finish_session};
use capy_harness::startup::{StartupContext, StartupOptions, StartupOutcome, prepare_session};
use capy_harness::trust::TrustStore;
use clap::Args as ClapArgs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(ClapArgs, Debug)]
pub struct InitArgs {
    /// One-paragraph description of the project to initialize
    pub description: String,

    /// Overwrite an existing .capy/features.json
    #[arg(long)]
    pub force: bool,

    /// Model provider to use [default: ollama]
    #[arg(long, value_enum)]
    pub provider: Option<CliProvider>,

    /// Provider API base URL (defaults per provider)
    #[arg(short, long)]
    pub endpoint: Option<String>,

    /// Model name (required here or in config)
    #[arg(short, long)]
    pub model: Option<String>,

    /// Model calls before capy gives up [default: 20]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub max_turns: Option<u32>,

    /// Command timeout in seconds [default: 30]
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub timeout: Option<u64>,

    /// Show dimmed model reasoning on stderr
    #[arg(long, action = clap::ArgAction::Set)]
    pub show_reasoning: Option<bool>,

    /// Path to a user config TOML file
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Allow write_file and edit_file without prompting during scaffolding
    #[arg(long)]
    pub allow_writes: bool,

    /// Sampling temperature forwarded to the provider (0.0..=2.0)
    #[arg(long, value_parser = parse_temperature)]
    pub temperature: Option<f32>,
}

pub struct ProjectSessionOptions {
    pub requested_feature: Option<String>,
    pub trust_override: bool,
    pub auto_commit: bool,
    pub allow_writes: bool,
    pub print: bool,
    pub output_format: headless::OutputFormat,
    pub temperature: Option<f32>,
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

/// Runs `capy init "<description>"`.
pub async fn run_init(args: InitArgs, cwd: &Path) -> anyhow::Result<u8> {
    if args.description.trim().is_empty() {
        return Err(exit::UsageError::new("capy init requires a non-empty description").into());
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
        providers: None,
        pricing: None,
        mcp_servers: None,
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        max_turns: args.max_turns,
        timeout_secs: args.timeout,
        show_reasoning: args.show_reasoning,
        load_agents_md: None,
        context_window: None,
        reserve_output_tokens: None,
        compact_threshold_pct: None,
        permissions: None,
    });
    app_config.validate()?;

    let loaded_prompts = prompts::Prompts::load(config::user_config_dir().as_deref())?;
    let path_guard =
        capy_tools::PathGuard::with_extra_denies(cwd, &app_config.permissions.deny_paths)?
            .with_write_denies(&protected_write_deny_patterns())?;
    let protected_guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(cwd)?));

    let draft_slot: Arc<Mutex<Option<InitDraft>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));

    let mut registry = tool::Registry::new();
    register_builtin_tools(
        &mut registry,
        &path_guard,
        &loaded_prompts,
        app_config.timeout_secs,
        |t| GuardedTool::wrap(t, Arc::clone(&protected_guard)),
    );
    registry.register(ProposeInitTool::boxed(
        Arc::clone(&draft_slot),
        Arc::clone(&stop_flag),
    ));

    let provider = build_provider(&app_config, false)?;
    let price = app_config.price_for(provider.model());
    let agent_config = agent::Config {
        max_turns: app_config.max_turns,
        temperature: args.temperature,
    };

    let loaded_agents = load_agents_with_warning(&app_config, &path_guard, false);
    let system_prompt = loaded_prompts.system_with_agents(
        &cwd.display().to_string(),
        loaded_agents.as_ref().map(|a| a.text.as_str()),
    );
    let mut messages = vec![
        message::Message::System(system_prompt),
        message::Message::User(build_init_prompt(cwd, &args.description)),
    ];
    let mut context = build_context_manager(&app_config, &loaded_prompts);

    let mut policy = policy::Policy::from_config(&app_config.permissions)
        .with_allow_writes(args.allow_writes)
        .with_override("propose_init", policy::Decision::Allow);

    let trust_store = TrustStore::default_store()?;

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

        let outcome = run_interactive_turn(
            rt,
            state,
            app_config.show_reasoning,
            price,
            Some(Arc::clone(&stop_flag)),
        )
        .await?;

        match outcome {
            agent::TurnOutcome::Cancelled => {
                eprintln!("\n{DIM}[cancelled]{RESET}");
                return Ok(exit::EXIT_CANCELLED);
            }
            agent::TurnOutcome::Completed(Err(err)) => return Err(err.into()),
            agent::TurnOutcome::Completed(Ok(())) => {}
        }

        let maybe_draft = draft_slot.lock().expect("init draft lock").clone();
        let Some(draft) = maybe_draft else {
            return Err(anyhow::anyhow!(
                "the model finished without calling `propose_init`; no .capy/ files were written"
            ));
        };

        eprintln!("\n{}", render_approval_summary(&draft));
        match prompt_init_approval() {
            InitApprovalChoice::Approve => {
                write_init_files(cwd, &draft, &trust_store)?;
                eprintln!(
                    "Wrote .capy/{{features.json,verify.toml,progress.md}} and recorded project trust.\n\
                     Review and commit when ready, then run `capy` to start `{}`.",
                    draft
                        .features
                        .pick_next()
                        .map(|f| f.id.as_str())
                        .unwrap_or("the first feature")
                );
                return Ok(exit::EXIT_OK);
            }
            InitApprovalChoice::Revise(feedback) => {
                messages.push(message::Message::User(format!(
                    "Please revise your `propose_init` draft based on this feedback and call `propose_init` again:\n{feedback}"
                )));
            }
            InitApprovalChoice::Abort => {
                eprintln!("Aborted; no .capy/ files were written.");
                return Ok(exit::EXIT_OK);
            }
        }
    }
}

fn emit_all_passing(
    project: &str,
    total: usize,
    provider: &dyn capy_core::provider::Provider,
    opts: &ProjectSessionOptions,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    let msg = format!("All {total} feature(s) in `{project}` are already passing.");
    if opts.print && opts.output_format.is_json() {
        let res = headless::JsonResult {
            schema_version: headless::OUTPUT_SCHEMA_VERSION,
            status: headless::RunStatus::Ok,
            session_id: None,
            provider: provider.name().to_string(),
            model: provider.model().to_string(),
            answer: Some(msg),
            turns: 0,
            tool_calls: Vec::new(),
            usage: headless::UsageRecord::default(),
            error: None,
            malformed_kind: None,
        };
        match opts.output_format {
            headless::OutputFormat::Json => headless::write_json_result(&res)?,
            headless::OutputFormat::StreamJson => headless::write_stream_result(res)?,
            headless::OutputFormat::Text => {}
        }
        *emitted_json = true;
    } else {
        println!("{msg}");
    }
    Ok(exit::EXIT_OK)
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

fn session_end_reason(
    outcome: &agent::TurnOutcome,
    recorded: &SessionFeatureOutcome,
) -> SessionEndReason {
    match outcome {
        agent::TurnOutcome::Cancelled => SessionEndReason::Cancelled,
        agent::TurnOutcome::Completed(Ok(())) => {
            if recorded.passed {
                SessionEndReason::FeaturePassed
            } else {
                SessionEndReason::ModelStopped
            }
        }
        agent::TurnOutcome::Completed(Err(agent::AgentError::MaxTurns(_))) => {
            SessionEndReason::MaxTurns
        }
        agent::TurnOutcome::Completed(Err(_)) => SessionEndReason::Error,
    }
}

async fn finish_project_session(
    ctx: &StartupContext,
    recorded: &SessionFeatureOutcome,
    end_reason: SessionEndReason,
    protected_guard: &Arc<Mutex<ProtectedFiles>>,
    opts: &ProjectSessionOptions,
) -> anyhow::Result<ShutdownOutcome> {
    let commit_policy = if opts.print {
        if opts.auto_commit {
            CommitPolicy::AutoCommit
        } else {
            CommitPolicy::Skip
        }
    } else {
        CommitPolicy::Prompt
    };

    Ok(finish_session(
        ctx,
        recorded,
        end_reason,
        protected_guard,
        commit_policy,
        |status, suggested_msg| {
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

/// Runs a single-feature project-memory session (startup → guarded agent loop → shutdown).
pub async fn run_project_session(
    cwd: &Path,
    app_config: &config::AppConfig,
    loaded_prompts: &prompts::Prompts,
    provider: &dyn capy_core::provider::Provider,
    opts: ProjectSessionOptions,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    let price = app_config.price_for(provider.model());
    let quiet_banners = opts.print;
    let quiet_warnings = opts.output_format.is_json();
    let timeout = Duration::from_secs(app_config.timeout_secs);

    let requested_feature = opts
        .requested_feature
        .as_deref()
        .map(FeatureId::new)
        .transpose()?;

    let trust_store = TrustStore::default_store()?;
    let startup_outcome = prepare_session(
        cwd,
        &trust_store,
        StartupOptions {
            requested_feature,
            trust_override: opts.trust_override,
            interactive: !opts.print,
            default_timeout: timeout,
        },
        |summary| {
            eprintln!("\n{summary}");
            prompt_yes_no("Approve and trust these verification commands?")
        },
    )
    .await?;

    let ctx = match startup_outcome {
        StartupOutcome::AllPassing { project, total } => {
            return emit_all_passing(&project, total, provider, &opts, emitted_json);
        }
        StartupOutcome::Ready(ctx) => ctx,
    };

    if !quiet_banners {
        let smoke_badge = match &ctx.smoke {
            Some(s) if s.passed => "smoke: PASS",
            Some(_) => "smoke: FAIL (fix baseline first)",
            None => "smoke: none",
        };
        eprintln!(
            "{DIM}→ project `{}` · active feature {} (P{}) · {smoke_badge}{RESET}",
            ctx.features.project, ctx.picked_feature.id, ctx.picked_feature.priority
        );
    }

    let protected_guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(&ctx.project_root)?));
    let feature_outcome = Arc::new(Mutex::new(SessionFeatureOutcome::default()));
    let stop_flag = Arc::new(AtomicBool::new(false));

    let path_guard = capy_tools::PathGuard::with_extra_denies(
        &ctx.project_root,
        &app_config.permissions.deny_paths,
    )?
    .with_write_denies(&protected_write_deny_patterns())?;

    let mut registry = tool::Registry::new();
    register_builtin_tools(
        &mut registry,
        &path_guard,
        loaded_prompts,
        app_config.timeout_secs,
        |t| GuardedTool::wrap(t, Arc::clone(&protected_guard)),
    );
    registry.register(
        FeaturesTool {
            project_root: ctx.project_root.clone(),
            verify: ctx.verify.clone(),
            active_feature: ctx.picked_feature.id.clone(),
            default_timeout: timeout,
            guard: Arc::clone(&protected_guard),
            outcome: Arc::clone(&feature_outcome),
            stop_flag: Arc::clone(&stop_flag),
        }
        .boxed(),
    );

    #[cfg(feature = "mcp")]
    let mcp_manager = crate::connect_mcp_tools(
        app_config,
        &mut registry,
        quiet_banners,
        quiet_warnings,
        |t| GuardedTool::wrap(t, Arc::clone(&protected_guard)),
    )
    .await;

    #[cfg(not(feature = "mcp"))]
    crate::warn_disabled_mcp(app_config, quiet_warnings);

    // Run inside an async block so `?` never bypasses `mcp_manager.shutdown_all()`.
    let run_result: anyhow::Result<u8> = async {
        let loaded_agents = load_agents_with_warning(app_config, &path_guard, quiet_warnings);
        let system_prompt = loaded_prompts.system_with_agents(
            &ctx.project_root.display().to_string(),
            loaded_agents.as_ref().map(|a| a.text.as_str()),
        );

        let mut session =
            open_session_writer(None, &ctx.project_root, provider.model(), quiet_warnings)?;
        session.append_or_warn(&session::SessionEvent::UserMessage {
            text: ctx.initial_prompt.clone(),
            ts: session::utc_now_rfc3339(),
        });

        let mut messages = vec![
            message::Message::System(system_prompt),
            message::Message::User(ctx.initial_prompt.clone()),
        ];
        let mut context = build_context_manager(app_config, loaded_prompts);
        let agent_config = agent::Config {
            max_turns: app_config.max_turns,
            temperature: opts.temperature,
        };
        let mut policy = policy::Policy::from_config(&app_config.permissions)
            .with_headless(opts.print)
            .with_allow_writes(opts.allow_writes)
            .with_override("features", policy::Decision::Allow);

        let session_id = session.id().to_string();
        let rt = agent::Runtime {
            provider,
            config: &agent_config,
            registry: &registry,
        };
        let turn_state = agent::TurnState {
            policy: &mut policy,
            history: &mut messages,
            session: Some(&mut session),
            context: &mut context,
        };

        let (outcome, pending_json) = if opts.print {
            let meta = headless::RunMeta {
                session_id: Some(session_id),
                provider: provider.name().to_string(),
                model: provider.model().to_string(),
            };
            let (outcome, collector) = run_headless_turn(
                rt,
                turn_state,
                &meta,
                HeadlessTurnOptions {
                    format: opts.output_format,
                    price,
                    stop_flag: Some(Arc::clone(&stop_flag)),
                },
            )
            .await?;
            (outcome, Some((meta, collector)))
        } else {
            let outcome = run_interactive_turn(
                rt,
                turn_state,
                app_config.show_reasoning,
                price,
                Some(Arc::clone(&stop_flag)),
            )
            .await?;
            (outcome, None)
        };

        let recorded = feature_outcome
            .lock()
            .expect("feature outcome mutex poisoned")
            .clone();
        let end_reason = session_end_reason(&outcome, &recorded);
        let shutdown =
            finish_project_session(&ctx, &recorded, end_reason, &protected_guard, &opts).await?;
        report_shutdown(shutdown, quiet_banners, quiet_warnings);

        if let Some((meta, collector)) = pending_json {
            emit_headless_json(opts.output_format, meta, &outcome, collector, emitted_json)?;
        }

        match outcome {
            agent::TurnOutcome::Completed(res) => res.map(|()| exit::EXIT_OK).map_err(Into::into),
            agent::TurnOutcome::Cancelled => Ok(exit::EXIT_CANCELLED),
        }
    }
    .await;

    #[cfg(feature = "mcp")]
    if let Some(manager) = mcp_manager {
        manager.shutdown_all().await;
    }

    run_result
}
