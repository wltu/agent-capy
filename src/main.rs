mod cli;
mod eval;
mod exit;
mod headless;
mod repl;

use capy_core::{agent, config, context, message, policy, prompts, provider, session, tool};
#[cfg(feature = "anthropic")]
use capy_providers::anthropic;
#[cfg(feature = "gemini")]
use capy_providers::gemini;
use capy_providers::ollama;
#[cfg(feature = "openai")]
use capy_providers::openai;
use capy_tools as tools;
use clap::{Parser, Subcommand};
use cli::{DIM, RESET};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

#[derive(Subcommand, Debug)]
enum Command {
    /// List saved sessions for the current project
    Sessions,
    /// Run the cheat-proof eval suite or compare saved eval runs
    Eval(Box<eval::EvalArgs>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CliProvider {
    Ollama,
    Anthropic,
    #[value(name = "openai")]
    OpenAi,
    Gemini,
}

impl From<CliProvider> for config::ProviderKind {
    fn from(value: CliProvider) -> Self {
        match value {
            CliProvider::Ollama => Self::Ollama,
            CliProvider::Anthropic => Self::Anthropic,
            CliProvider::OpenAi => Self::OpenAi,
            CliProvider::Gemini => Self::Gemini,
        }
    }
}

/// capy: a small coding agent that drives local or cloud models
#[derive(Parser, Debug)]
#[command(author, version, args_conflicts_with_subcommands = true)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// Model provider to use [default: ollama]
    #[arg(long, value_enum)]
    provider: Option<CliProvider>,

    /// Provider API base URL (defaults per provider)
    #[arg(short, long)]
    endpoint: Option<String>,

    /// Model name (required here or in config)
    #[arg(short, long)]
    model: Option<String>,

    /// Model calls before capy gives up on the task [default: 20]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    max_turns: Option<u32>,

    /// Command timeout in seconds [default: 30]
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    timeout: Option<u64>,

    /// Show dimmed model reasoning on stderr (pass --show-reasoning=false to hide) [default: true]
    #[arg(long, action = clap::ArgAction::Set)]
    show_reasoning: Option<bool>,

    /// Load project AGENTS.md into the system prompt (pass --load-agents-md=false to skip) [default: true]
    #[arg(long, action = clap::ArgAction::Set)]
    load_agents_md: Option<bool>,

    /// Model context window in tokens [default: 32768]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1024..))]
    context_window: Option<u32>,

    /// Output tokens reserved inside the context window [default: min(4096, context_window / 4)]
    #[arg(long)]
    reserve_output: Option<u32>,

    /// Path to a user config TOML file (replaces ~/.config/capy/config.toml)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Resume the most recent saved session for this project
    #[arg(short = 'c', long, conflicts_with = "resume")]
    r#continue: bool,

    /// Resume a specific saved session by full ID or unique prefix
    #[arg(long, value_name = "ID", conflicts_with = "continue")]
    resume: Option<String>,

    #[arg(long, requires = "task")]
    dry_run: bool,

    /// Run headlessly without prompts or REPL, printing the answer to stdout
    #[arg(short = 'p', long = "print")]
    print: bool,

    /// Allow write_file and edit_file without prompting (deny rules still win)
    #[arg(long)]
    allow_writes: bool,

    /// Sampling temperature forwarded to the provider (0.0..=2.0)
    #[arg(long, value_parser = parse_temperature)]
    temperature: Option<f32>,

    /// Output format in headless (-p) mode: text, json, or stream-json
    #[arg(long, value_enum, default_value_t = headless::OutputFormat::Text)]
    output_format: headless::OutputFormat,

    /// The task for capy, e.g. "what does this repo do?" (omit to start the REPL)
    task: Option<String>,
}

pub fn parse_temperature(raw: &str) -> Result<f32, String> {
    let val: f32 = raw.parse().map_err(|_| {
        format!("invalid temperature `{raw}` (expected a number between 0.0 and 2.0)")
    })?;
    if !val.is_finite() || !(0.0..=2.0).contains(&val) {
        return Err(format!(
            "temperature must be between 0.0 and 2.0, got {val}"
        ));
    }
    Ok(val)
}

fn resolve_headless_task(
    task: Option<String>,
    stdin_is_tty: bool,
    mut stdin: impl Read,
) -> anyhow::Result<String> {
    match task {
        Some(t) => {
            if t.trim().is_empty() {
                return Err(
                    exit::UsageError::new("headless mode (-p) requires a non-empty task").into(),
                );
            }
            Ok(t)
        }
        None => {
            if stdin_is_tty {
                return Err(exit::UsageError::new(
                    "headless mode (-p) requires a task argument or piped stdin",
                )
                .into());
            }
            let mut buf = String::new();
            stdin.read_to_string(&mut buf)?;
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                return Err(
                    exit::UsageError::new("headless mode (-p) received empty stdin").into(),
                );
            }
            Ok(trimmed.to_string())
        }
    }
}

fn cli_overrides(args: &Args) -> config::PartialConfig {
    config::PartialConfig {
        provider: args.provider.map(Into::into),
        providers: None,
        pricing: None,
        mcp_servers: None,
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        max_turns: args.max_turns,
        timeout_secs: args.timeout,
        show_reasoning: args.show_reasoning,
        load_agents_md: args.load_agents_md,
        context_window: args.context_window,
        reserve_output_tokens: args.reserve_output,
        compact_threshold_pct: None,
        permissions: None,
    }
}

fn build_provider(
    app_config: &config::AppConfig,
    dry_run: bool,
) -> anyhow::Result<Box<dyn provider::Provider>> {
    let model = app_config
        .resolved_model()
        .expect("validate() ensures model is set")
        .to_string();
    let endpoint = app_config.resolved_endpoint();
    let max_tokens = app_config.resolved_max_tokens();

    match app_config.provider {
        config::ProviderKind::Ollama => Ok(Box::new(ollama::OllamaProvider::new(endpoint, model))),
        #[cfg(feature = "openai")]
        config::ProviderKind::OpenAi => {
            let api_key = if dry_run {
                openai::api_key_from_env().unwrap_or_default()
            } else {
                openai::api_key_from_env()?
            };
            Ok(Box::new(openai::OpenAiProvider::new(
                endpoint,
                model,
                api_key,
                Some(max_tokens),
            )))
        }
        #[cfg(not(feature = "openai"))]
        config::ProviderKind::OpenAi => {
            let _ = (endpoint, model, max_tokens, dry_run);
            Err(exit::UsageError::new(
                "this capy binary was built without the `openai` feature; \
                 rebuild with `--features openai`",
            )
            .into())
        }
        #[cfg(feature = "anthropic")]
        config::ProviderKind::Anthropic => {
            let api_key = if dry_run {
                anthropic::api_key_from_env().unwrap_or_default()
            } else {
                anthropic::api_key_from_env()?
            };
            Ok(Box::new(anthropic::AnthropicProvider::new(
                endpoint, model, api_key, max_tokens,
            )))
        }
        #[cfg(not(feature = "anthropic"))]
        config::ProviderKind::Anthropic => {
            let _ = (endpoint, model, max_tokens, dry_run);
            Err(exit::UsageError::new(
                "this capy binary was built without the `anthropic` feature; \
                 rebuild with `--features anthropic`",
            )
            .into())
        }
        #[cfg(feature = "gemini")]
        config::ProviderKind::Gemini => {
            let api_key = if dry_run {
                gemini::api_key_from_env().unwrap_or_default()
            } else {
                gemini::api_key_from_env()?
            };
            Ok(Box::new(gemini::GeminiProvider::new(
                endpoint, model, api_key, max_tokens,
            )))
        }
        #[cfg(not(feature = "gemini"))]
        config::ProviderKind::Gemini => {
            let _ = (endpoint, model, max_tokens, dry_run);
            Err(exit::UsageError::new(
                "this capy binary was built without the `gemini` feature; \
                 rebuild with `--features gemini`",
            )
            .into())
        }
    }
}

fn print_sessions(cwd: &Path) -> anyhow::Result<()> {
    let (sessions, warnings) = session::list(cwd)?;
    for warning in warnings {
        eprintln!("{DIM}warning: {warning}{RESET}");
    }
    if sessions.is_empty() {
        println!("No saved sessions for this project.");
        return Ok(());
    }
    for s in sessions {
        let ts = s
            .updated_at
            .as_deref()
            .or(s.started_at.as_deref())
            .unwrap_or("-");
        let model = s.model.as_deref().unwrap_or("-");
        let prompt = s.first_prompt.as_deref().unwrap_or("(empty)");
        let turn_word = if s.turns == 1 { "turn" } else { "turns" };
        println!(
            "{}  {}  {:>2} {:<5}  {}  {}",
            session::short_id_str(&s.id),
            ts,
            s.turns,
            turn_word,
            model,
            prompt
        );
    }
    Ok(())
}

fn provider_name_for_cli(provider: Option<CliProvider>) -> &'static str {
    provider_kind_name(provider.map(Into::into).unwrap_or_default())
}

pub(crate) fn provider_kind_name(kind: config::ProviderKind) -> &'static str {
    match kind {
        config::ProviderKind::Ollama => "ollama",
        config::ProviderKind::Anthropic => "anthropic",
        config::ProviderKind::OpenAi => "openai",
        config::ProviderKind::Gemini => "gemini",
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = Args::parse();
    let format = args.output_format;
    let json_output = args.print && format.is_json();
    let mut fallback_provider = provider_name_for_cli(args.provider).to_string();
    let mut fallback_model = args.model.clone().unwrap_or_default();

    let mut emitted_json = false;
    match run_cli(
        args,
        &mut emitted_json,
        &mut fallback_provider,
        &mut fallback_model,
    )
    .await
    {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            let code = exit::exit_code_for_error(&err);
            if json_output {
                if !emitted_json {
                    let _ = headless::write_startup_error(
                        format,
                        fallback_provider,
                        fallback_model,
                        format!("{err:#}"),
                    );
                }
            } else {
                eprintln!("Error: {err:#}");
            }
            ExitCode::from(code)
        }
    }
}

struct AppRuntime {
    cwd_path: PathBuf,
    app_config: config::AppConfig,
    registry: tool::Registry,
    provider: Box<dyn provider::Provider>,
    agent_config: agent::Config,
    system_prompt: String,
    messages: Vec<message::Message>,
    context: context::ContextManager,
    resumed: Option<session::LoadedSession>,
    price: Option<config::ModelPrice>,
    quiet_banners: bool,
    quiet_warnings: bool,
    #[cfg(feature = "mcp")]
    mcp_manager: Option<capy_mcp::McpManager>,
}

async fn build_runtime(
    args: &Args,
    cwd_path: PathBuf,
    has_task: bool,
    fallback_provider: &mut String,
    fallback_model: &mut String,
) -> anyhow::Result<AppRuntime> {
    let quiet_banners = args.print;
    let quiet_warnings = args.output_format.is_json();

    let loaded = config::load(&cwd_path, args.config.as_deref())?;
    let mut app_config = loaded.config;
    app_config.apply_cli(cli_overrides(args));
    *fallback_provider = provider_kind_name(app_config.provider).to_string();
    if let Some(m) = app_config.resolved_model() {
        *fallback_model = m.to_string();
    }
    app_config.validate()?;

    if loaded.project_file.is_some() && !quiet_banners {
        eprintln!("{DIM}→ config: .capy/config.toml{RESET}");
    }

    let timeout = Duration::from_secs(app_config.timeout_secs);
    let timeout_secs = app_config.timeout_secs;
    let loaded_prompts = prompts::Prompts::load(config::user_config_dir().as_deref())?;
    if !quiet_banners {
        for path in loaded_prompts.overrides() {
            eprintln!("{DIM}→ prompt override: {}{RESET}", path.display());
        }
    }

    let guard = tools::PathGuard::with_extra_denies(&cwd_path, &app_config.permissions.deny_paths)?;
    let mut registry = tool::Registry::new();
    registry.register(tools::ReadFileTool::boxed_with_description(
        guard.clone(),
        loaded_prompts.tool("read_file", timeout_secs),
    ));
    registry.register(tools::RunTool::boxed_with_description(
        timeout,
        loaded_prompts.tool("run", timeout_secs),
    ));
    registry.register(tools::BashTool::boxed_with_description(
        timeout,
        loaded_prompts.tool("bash", timeout_secs),
    ));
    registry.register(tools::GlobTool::boxed_with_description(
        guard.clone(),
        loaded_prompts.tool("glob", timeout_secs),
    ));
    registry.register(tools::GrepTool::boxed_with_description(
        guard.clone(),
        loaded_prompts.tool("grep", timeout_secs),
    ));
    registry.register(tools::WriteFileTool::boxed_with_description(
        guard.clone(),
        loaded_prompts.tool("write_file", timeout_secs),
    ));
    let loaded_agents = if app_config.load_agents_md {
        match tools::load_agents_md(&guard) {
            Ok(loaded) => loaded,
            Err(warning) => {
                if !quiet_warnings {
                    eprintln!("{DIM}warning: {warning}{RESET}");
                }
                None
            }
        }
    } else {
        None
    };
    registry.register(tools::EditFileTool::boxed_with_description(
        guard,
        loaded_prompts.tool("edit_file", timeout_secs),
    ));

    let reserve_output_tokens = app_config.effective_reserve_output_tokens();
    let provider = build_provider(&app_config, args.dry_run)?;
    let price = app_config.price_for(provider.model());
    let agent_config = agent::Config {
        max_turns: app_config.max_turns,
        temperature: args.temperature,
    };

    if !args.print && !has_task && !std::io::stdin().is_terminal() {
        return Err(
            exit::UsageError::new("pass a task argument when stdin is not a terminal").into(),
        );
    }

    let resumed = if args.r#continue {
        let (path, warnings) = session::find_latest(&cwd_path)?;
        if !quiet_warnings {
            for warning in warnings {
                eprintln!("{DIM}warning: {warning}{RESET}");
            }
        }
        Some(session::load_session(&path)?)
    } else if let Some(prefix) = args.resume.as_deref() {
        let path = session::resolve_id(&cwd_path, prefix)?;
        Some(session::load_session(&path)?)
    } else {
        None
    };

    #[cfg(feature = "mcp")]
    let mcp_manager = if !app_config.mcp_servers.is_empty() {
        let log_dir = config::user_data_dir()
            .unwrap_or_else(|| std::env::temp_dir().join("capy"))
            .join("logs");
        let existing_names = registry.names();
        let report = capy_mcp::McpManager::connect_all(
            &app_config.mcp_servers,
            &log_dir,
            Duration::from_secs(15),
            timeout,
            &existing_names,
        )
        .await;
        if !quiet_banners {
            for srv in &report.connected {
                let word = if srv.tool_count == 1 { "tool" } else { "tools" };
                eprintln!(
                    "{DIM}→ mcp: connected `{}` ({} {word}){RESET}",
                    srv.name, srv.tool_count
                );
            }
        }
        if !quiet_warnings {
            for warn in &report.warnings {
                eprintln!(
                    "{DIM}⚠ MCP server `{}`: {} (log: {}){RESET}",
                    warn.server,
                    warn.message,
                    warn.log_path.display()
                );
            }
        }
        for mcp_tool in report.tools {
            registry.register(mcp_tool);
        }
        Some(report.manager)
    } else {
        None
    };

    #[cfg(not(feature = "mcp"))]
    if !app_config.mcp_servers.is_empty() && !quiet_warnings {
        eprintln!(
            "{DIM}⚠ this capy binary was built without the `mcp` feature; \
             ignoring [mcp_servers.*] (rebuild with `--features mcp`){RESET}"
        );
    }

    if !quiet_banners && let Some(ref agents) = loaded_agents {
        let note = if agents.truncated { ", truncated" } else { "" };
        eprintln!(
            "{DIM}→ project instructions: AGENTS.md ({} bytes{note}){RESET}",
            agents.total_bytes
        );
    }
    let system_prompt = loaded_prompts.system_with_agents(
        &cwd_path.display().to_string(),
        loaded_agents.as_ref().map(|a| a.text.as_str()),
    );

    if let Some(ref loaded_session) = resumed {
        if !quiet_banners {
            let msg_count = loaded_session.messages.len();
            eprintln!(
                "{DIM}→ resumed session {} ({msg_count} messages){RESET}",
                session::short_id_str(&loaded_session.id)
            );
            if loaded_session.usage.model_calls > 0 {
                eprintln!("{DIM}→ prior {}{RESET}", loaded_session.usage);
            }
        }
        if !quiet_warnings {
            for warning in &loaded_session.warnings {
                eprintln!("{DIM}warning: {warning}{RESET}");
            }
        }
        if !quiet_banners
            && let Some(prev_model) = loaded_session.model.as_deref()
            && prev_model != provider.model()
        {
            eprintln!(
                "{DIM}→ note: session last used `{prev_model}`, now using `{}`{RESET}",
                provider.model()
            );
        }
    }

    let mut messages = vec![message::Message::System(system_prompt.clone())];
    if let Some(ref loaded_session) = resumed {
        messages.extend(loaded_session.messages.iter().cloned());
    }

    let context = context::ContextManager::new(context::ContextBudget {
        context_window: app_config.context_window,
        reserve_output_tokens,
        compact_threshold_pct: app_config.compact_threshold_pct,
    })
    .with_compact_prompt(loaded_prompts.compact().to_string());

    Ok(AppRuntime {
        cwd_path,
        app_config,
        registry,
        provider,
        agent_config,
        system_prompt,
        messages,
        context,
        resumed,
        price,
        quiet_banners,
        quiet_warnings,
        #[cfg(feature = "mcp")]
        mcp_manager,
    })
}

fn open_session_writer(
    resumed: Option<&session::LoadedSession>,
    cwd: &Path,
    model: &str,
    quiet: bool,
) -> Result<session::SessionWriter, session::SessionError> {
    let writer = match resumed {
        Some(loaded_session) => session::SessionWriter::open_append(loaded_session, model)?,
        None => session::SessionWriter::create(cwd, model)?,
    };
    Ok(writer.with_quiet(quiet))
}

async fn run_headless(
    app: &mut AppRuntime,
    task: String,
    output_format: headless::OutputFormat,
    allow_writes: bool,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    let mut session = open_session_writer(
        app.resumed.as_ref(),
        &app.cwd_path,
        app.provider.model(),
        app.quiet_warnings,
    )?;
    session.append_or_warn(&session::SessionEvent::UserMessage {
        text: task,
        ts: session::utc_now_rfc3339(),
    });

    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let mut policy = policy::Policy::from_config(&app.app_config.permissions)
        .with_headless(true)
        .with_allow_writes(allow_writes);
    let rt = agent::Runtime {
        provider: &*app.provider,
        config: &app.agent_config,
        registry: &app.registry,
    };
    let session_id = session.id().to_string();
    let turn_state = agent::TurnState {
        policy: &mut policy,
        history: &mut app.messages,
        session: Some(&mut session),
        context: &mut app.context,
    };
    let meta = headless::RunMeta {
        session_id: Some(session_id),
        provider: app.provider.name().to_string(),
        model: app.provider.model().to_string(),
    };
    let (outcome, collector) = match output_format {
        headless::OutputFormat::Text => {
            let (outcome, render_res) = tokio::join!(
                agent::run_cancellable(rt, turn_state, tx, tokio::signal::ctrl_c()),
                headless::render_text(rx, app.price),
            );
            (outcome, render_res?)
        }
        headless::OutputFormat::Json => {
            let (outcome, render_res) = tokio::join!(
                agent::run_cancellable(rt, turn_state, tx, tokio::signal::ctrl_c()),
                headless::collect_json(rx, app.price),
            );
            (outcome, render_res?)
        }
        headless::OutputFormat::StreamJson => {
            let (outcome, render_res) = tokio::join!(
                agent::run_cancellable(rt, turn_state, tx, tokio::signal::ctrl_c()),
                headless::render_stream_json(rx, &meta, app.price),
            );
            (outcome, render_res?)
        }
    };
    if output_format.is_json() {
        let (status, error, malformed) = headless::outcome_status_and_error(&outcome);
        let result = collector.into_result(meta, status, error, malformed);
        match output_format {
            headless::OutputFormat::Json => headless::write_json_result(&result)?,
            headless::OutputFormat::StreamJson => headless::write_stream_result(result)?,
            headless::OutputFormat::Text => {}
        }
        *emitted_json = true;
    }
    match outcome {
        agent::TurnOutcome::Completed(res) => res.map(|()| exit::EXIT_OK).map_err(Into::into),
        agent::TurnOutcome::Cancelled => Ok(exit::EXIT_CANCELLED),
    }
}

async fn run_oneshot(app: &mut AppRuntime, task: String, allow_writes: bool) -> anyhow::Result<u8> {
    let mut session = open_session_writer(
        app.resumed.as_ref(),
        &app.cwd_path,
        app.provider.model(),
        false,
    )?;
    // Diagnostics go to stderr, so stdout holds only the answer.
    eprintln!(
        "{DIM}→ [{}] {} @ {} · session {}{RESET}",
        app.provider.name(),
        app.provider.model(),
        app.provider.endpoint_display(),
        session.short_id()
    );
    session.append_or_warn(&session::SessionEvent::UserMessage {
        text: task,
        ts: session::utc_now_rfc3339(),
    });

    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let interactive = std::io::stdin().is_terminal();
    let mut policy =
        policy::Policy::from_config(&app.app_config.permissions).with_allow_writes(allow_writes);
    let rt = agent::Runtime {
        provider: &*app.provider,
        config: &app.agent_config,
        registry: &app.registry,
    };
    let turn_state = agent::TurnState {
        policy: &mut policy,
        history: &mut app.messages,
        session: Some(&mut session),
        context: &mut app.context,
    };
    let (outcome, render_res) = tokio::join!(
        agent::run_cancellable(rt, turn_state, tx, tokio::signal::ctrl_c()),
        cli::render_events(
            rx,
            app.app_config.show_reasoning,
            app.price,
            move |preview, allow_session| {
                if interactive {
                    repl::prompt_approval(preview, allow_session)
                } else {
                    cli::prompt_approval(preview, allow_session)
                }
            },
        ),
    );
    render_res?;
    if session.usage().model_calls > 0 {
        eprintln!(
            "{DIM}{}{RESET}",
            session.usage().format_with_price(app.price)
        );
    }
    match outcome {
        agent::TurnOutcome::Completed(res) => res.map(|()| exit::EXIT_OK).map_err(Into::into),
        agent::TurnOutcome::Cancelled => {
            eprintln!("\n{DIM}[cancelled]{RESET}");
            Ok(exit::EXIT_CANCELLED)
        }
    }
}

async fn run_cli(
    args: Args,
    emitted_json: &mut bool,
    fallback_provider: &mut String,
    fallback_model: &mut String,
) -> anyhow::Result<u8> {
    let cwd_path = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    match args.command {
        Some(Command::Sessions) => {
            print_sessions(&cwd_path)?;
            return Ok(exit::EXIT_OK);
        }
        Some(Command::Eval(eval_args)) => {
            return eval::run_command(*eval_args, &cwd_path).await;
        }
        None => {}
    }

    if args.output_format.is_json() && !args.print {
        return Err(exit::UsageError::new(
            "--output-format json and stream-json require -p / --print",
        )
        .into());
    }

    let resolved_task = if args.print {
        Some(resolve_headless_task(
            args.task.clone(),
            std::io::stdin().is_terminal(),
            std::io::stdin(),
        )?)
    } else {
        args.task.clone()
    };

    let mut app = build_runtime(
        &args,
        cwd_path,
        resolved_task.is_some(),
        fallback_provider,
        fallback_model,
    )
    .await?;

    #[cfg(feature = "mcp")]
    let mcp_manager = app.mcp_manager.take();

    // Run inside an async block so `?` never bypasses `mcp_manager.shutdown_all()`.
    let run_result: anyhow::Result<u8> = async {
        match resolved_task {
            Some(task) => {
                app.messages.push(message::Message::User(task.clone()));
                if args.dry_run {
                    if !app.quiet_banners {
                        eprintln!(
                            "{DIM}→ {} @ {}{RESET}",
                            app.provider.model(),
                            app.provider.endpoint_display()
                        );
                    }
                    let specs = app.registry.specs();
                    let payload = app.provider.dry_run_request(&app.messages, &specs);
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                    Ok(exit::EXIT_OK)
                } else if args.print {
                    run_headless(
                        &mut app,
                        task,
                        args.output_format,
                        args.allow_writes,
                        emitted_json,
                    )
                    .await
                } else {
                    run_oneshot(&mut app, task, args.allow_writes).await
                }
            }
            None => {
                let session = app
                    .resumed
                    .as_ref()
                    .map(|loaded_session| {
                        session::SessionWriter::open_append(loaded_session, app.provider.model())
                    })
                    .transpose()?;
                let rt = agent::Runtime {
                    provider: &*app.provider,
                    config: &app.agent_config,
                    registry: &app.registry,
                };
                let state = repl::ReplState {
                    policy: policy::Policy::from_config(&app.app_config.permissions)
                        .with_allow_writes(args.allow_writes),
                    system_prompt: app.system_prompt.clone(),
                    history: std::mem::take(&mut app.messages),
                    session,
                    context: app.context,
                };
                repl::run(
                    rt,
                    &app.cwd_path,
                    state,
                    app.app_config.show_reasoning,
                    app.price,
                )
                .await
                .map(|()| exit::EXIT_OK)
            }
        }
    }
    .await;

    #[cfg(feature = "mcp")]
    if let Some(manager) = mcp_manager {
        manager.shutdown_all().await;
    }

    run_result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn show_reasoning_flag_defaults_none_and_accepts_bool() {
        let default_args = Args::try_parse_from(["capy", "say hi"]).unwrap();
        assert_eq!(default_args.show_reasoning, None);

        let hidden = Args::try_parse_from(["capy", "--show-reasoning=false", "say hi"]).unwrap();
        assert_eq!(hidden.show_reasoning, Some(false));

        let shown = Args::try_parse_from(["capy", "--show-reasoning=true", "say hi"]).unwrap();
        assert_eq!(shown.show_reasoning, Some(true));
    }

    #[test]
    fn cli_overrides_win_without_clobbering_unset_fields() {
        let mut cfg = config::AppConfig {
            endpoint: "http://repo.local/v1".into(),
            model: Some("repo-model".into()),
            max_turns: 15,
            timeout_secs: 60,
            show_reasoning: false,
            ..config::AppConfig::default()
        };

        let args = Args::try_parse_from(["capy", "--model", "cli-model", "--timeout", "90", "hi"])
            .unwrap();
        cfg.apply(cli_overrides(&args));

        assert_eq!(cfg.model.as_deref(), Some("cli-model"));
        assert_eq!(cfg.timeout_secs, 90);
        assert_eq!(cfg.endpoint, "http://repo.local/v1");
        assert_eq!(cfg.max_turns, 15);
        assert!(!cfg.show_reasoning);

        let all_other = Args::try_parse_from([
            "capy",
            "--endpoint",
            "http://cli.local/v1",
            "--max-turns",
            "7",
            "--show-reasoning=true",
            "hi",
        ])
        .unwrap();
        cfg.apply(cli_overrides(&all_other));

        assert_eq!(cfg.endpoint, "http://cli.local/v1");
        assert_eq!(cfg.max_turns, 7);
        assert!(cfg.show_reasoning);
        assert_eq!(cfg.model.as_deref(), Some("cli-model"));
        assert_eq!(cfg.timeout_secs, 90);
    }

    #[test]
    fn timeout_max_turns_and_config_flags_parse_and_validate() {
        assert!(Args::try_parse_from(["capy", "--timeout", "0", "hi"]).is_err());
        assert!(Args::try_parse_from(["capy", "--max-turns", "0", "hi"]).is_err());

        let args = Args::try_parse_from(["capy", "--config", "custom.toml", "hi"]).unwrap();
        assert_eq!(args.config, Some(PathBuf::from("custom.toml")));
    }

    #[test]
    fn task_is_optional_and_dry_run_requires_task() {
        let repl_args = Args::try_parse_from(["capy"]).unwrap();
        assert_eq!(repl_args.task, None);
        assert!(!repl_args.dry_run);

        let one_shot = Args::try_parse_from(["capy", "hi"]).unwrap();
        assert_eq!(one_shot.task.as_deref(), Some("hi"));

        assert!(Args::try_parse_from(["capy", "--dry-run", "hi"]).is_ok());
        assert!(Args::try_parse_from(["capy", "--dry-run"]).is_err());
    }

    #[test]
    fn sessions_subcommand_and_resume_flags_parse_and_reject_conflicts() {
        let sessions = Args::try_parse_from(["capy", "sessions"]).unwrap();
        assert!(matches!(sessions.command, Some(Command::Sessions)));

        let cont = Args::try_parse_from(["capy", "--continue"]).unwrap();
        assert!(cont.r#continue);
        assert_eq!(cont.task, None);

        let cont_task = Args::try_parse_from(["capy", "-c", "follow up"]).unwrap();
        assert!(cont_task.r#continue);
        assert_eq!(cont_task.task.as_deref(), Some("follow up"));

        let resume = Args::try_parse_from(["capy", "--resume", "019b"]).unwrap();
        assert_eq!(resume.resume.as_deref(), Some("019b"));
        assert!(!resume.r#continue);

        let resume_task = Args::try_parse_from(["capy", "--resume", "019b", "next"]).unwrap();
        assert_eq!(resume_task.resume.as_deref(), Some("019b"));
        assert_eq!(resume_task.task.as_deref(), Some("next"));

        assert!(Args::try_parse_from(["capy", "--continue", "--resume", "019b"]).is_err());
        assert!(Args::try_parse_from(["capy", "sessions", "--continue"]).is_err());
    }

    #[test]
    fn context_window_and_reserve_output_flags_parse_and_validate() {
        let ok = Args::try_parse_from([
            "capy",
            "--context-window",
            "8192",
            "--reserve-output",
            "1024",
            "hi",
        ])
        .unwrap();
        assert_eq!(ok.context_window, Some(8192));
        assert_eq!(ok.reserve_output, Some(1024));

        assert!(Args::try_parse_from(["capy", "--context-window", "512", "hi"]).is_err());
    }

    #[test]
    fn load_agents_md_flag_defaults_none_and_accepts_bool() {
        let default_args = Args::try_parse_from(["capy", "hi"]).unwrap();
        assert_eq!(default_args.load_agents_md, None);

        let disabled = Args::try_parse_from(["capy", "--load-agents-md=false", "hi"]).unwrap();
        assert_eq!(disabled.load_agents_md, Some(false));

        let enabled = Args::try_parse_from(["capy", "--load-agents-md=true", "hi"]).unwrap();
        assert_eq!(enabled.load_agents_md, Some(true));
    }

    #[test]
    fn provider_flag_parses_all_four_providers() {
        for (flag, expected) in [
            ("ollama", CliProvider::Ollama),
            ("anthropic", CliProvider::Anthropic),
            ("openai", CliProvider::OpenAi),
            ("gemini", CliProvider::Gemini),
        ] {
            let parsed = Args::try_parse_from(["capy", "--provider", flag, "hi"]).unwrap();
            assert_eq!(parsed.provider, Some(expected));
        }
        let parsed = Args::try_parse_from(["capy", "--provider", "unknown", "hi"]);
        assert!(parsed.is_err());
    }

    #[test]
    fn headless_flags_parse_correctly() {
        let short = Args::try_parse_from(["capy", "-p", "hi"]).unwrap();
        assert!(short.print);
        assert!(!short.allow_writes);
        assert_eq!(short.task.as_deref(), Some("hi"));

        let long = Args::try_parse_from(["capy", "--print"]).unwrap();
        assert!(long.print);
        assert_eq!(long.task, None);

        let writes = Args::try_parse_from(["capy", "-p", "--allow-writes", "fix"]).unwrap();
        assert!(writes.print);
        assert!(writes.allow_writes);
        assert_eq!(writes.task.as_deref(), Some("fix"));

        let cont = Args::try_parse_from(["capy", "-p", "--continue", "next"]).unwrap();
        assert!(cont.print);
        assert!(cont.r#continue);
        assert_eq!(cont.task.as_deref(), Some("next"));

        let json_fmt =
            Args::try_parse_from(["capy", "-p", "--output-format", "json", "hi"]).unwrap();
        assert_eq!(json_fmt.output_format, headless::OutputFormat::Json);

        let stream_fmt =
            Args::try_parse_from(["capy", "-p", "--output-format", "stream-json", "hi"]).unwrap();
        assert_eq!(stream_fmt.output_format, headless::OutputFormat::StreamJson);

        assert!(Args::try_parse_from(["capy", "-p", "--output-format", "yaml", "hi"]).is_err());
    }

    #[test]
    fn resolve_headless_task_handles_arg_stdin_and_errors() {
        // Explicit task ignores stdin completely
        let t = resolve_headless_task(Some("hi".into()), false, &b""[..]).unwrap();
        assert_eq!(t, "hi");

        // Piped stdin works when task is omitted
        let t = resolve_headless_task(None, false, &b"  from pipe \n"[..]).unwrap();
        assert_eq!(t, "from pipe");

        // Empty stdin fails
        assert!(resolve_headless_task(None, false, &b"   \n"[..]).is_err());

        // TTY with no task fails
        assert!(resolve_headless_task(None, true, &b""[..]).is_err());

        // Empty task arg fails
        assert!(resolve_headless_task(Some("   ".into()), false, &b"ignored"[..]).is_err());
    }

    #[cfg(not(feature = "openai"))]
    #[test]
    fn disabled_openai_feature_returns_actionable_error() {
        let cfg = config::AppConfig {
            provider: config::ProviderKind::OpenAi,
            model: Some("gpt-4o".into()),
            ..config::AppConfig::default()
        };
        let err = build_provider(&cfg, true).err().unwrap();
        assert!(err.to_string().contains("--features openai"), "{err}");
    }

    #[cfg(not(feature = "anthropic"))]
    #[test]
    fn disabled_anthropic_feature_returns_actionable_error() {
        let cfg = config::AppConfig {
            provider: config::ProviderKind::Anthropic,
            model: Some("claude-sonnet-4-6".into()),
            ..config::AppConfig::default()
        };
        let err = build_provider(&cfg, true).err().unwrap();
        assert!(err.to_string().contains("--features anthropic"), "{err}");
    }

    #[cfg(not(feature = "gemini"))]
    #[test]
    fn disabled_gemini_feature_returns_actionable_error() {
        let cfg = config::AppConfig {
            provider: config::ProviderKind::Gemini,
            model: Some("gemini-2.5-pro".into()),
            ..config::AppConfig::default()
        };
        let err = build_provider(&cfg, true).err().unwrap();
        assert!(err.to_string().contains("--features gemini"), "{err}");
    }
}
