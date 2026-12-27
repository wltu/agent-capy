mod cli;
mod eval;
mod exit;
mod headless;
mod project;
mod repl;
mod run;
#[cfg(feature = "tui")]
mod tui;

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
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

#[derive(Subcommand, Debug)]
enum Command {
    /// Initialize durable project memory (.capy/features.json, verify.toml, progress.md)
    Init(Box<project::InitArgs>),
    /// List saved sessions for the current project (or inspect a session chain)
    Sessions {
        /// Inspect all sessions in a specific chain chronologically
        #[arg(long, value_name = "ID")]
        chain: Option<String>,
    },
    /// Run the cheat-proof eval suite or compare saved eval runs
    Eval(Box<eval::EvalArgs>),
    /// Drive a crash-resumable multi-feature long run
    Run(Box<run::RunArgs>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CliContextStrategy {
    Compact,
    Reset,
}

impl From<CliContextStrategy> for context::ContextStrategy {
    fn from(value: CliContextStrategy) -> Self {
        match value {
            CliContextStrategy::Compact => Self::Compact,
            CliContextStrategy::Reset => Self::Reset,
        }
    }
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

    /// Disable automatic project-memory mode even when .capy/features.json exists
    #[arg(long)]
    no_project: bool,

    /// Target a specific failing feature ID in project-memory mode (e.g. F002)
    #[arg(long, value_name = "ID")]
    feature: Option<String>,

    /// Trust project .capy/verify.toml and .capy/features.json non-interactively
    #[arg(long)]
    trust: bool,

    /// Context strategy override for project-memory sessions: compact or reset
    #[arg(long, value_enum)]
    context_strategy: Option<CliContextStrategy>,

    /// Maximum in-process context resets per feature in project-memory mode [default: 5]
    #[arg(long)]
    max_resets: Option<u32>,

    /// Commit changed files automatically at shutdown in headless (-p) project mode
    #[arg(long)]
    auto_commit: bool,

    /// Disable the Evaluator sub-agent role (overrides `[v2] use_evaluator`)
    #[arg(long)]
    no_evaluator: bool,

    /// Disable Generator–Evaluator sprint contract negotiation (overrides `[v2] use_sprint_contracts`)
    #[arg(long)]
    no_contracts: bool,

    /// Disable the Planner sub-agent role (overrides `[v2] use_planner`)
    #[arg(long)]
    no_planner: bool,

    /// Override the Evaluator role model (overrides `[roles.evaluator].model`)
    #[arg(long, value_name = "MODEL")]
    evaluator_model: Option<String>,

    /// Disable the OS sandbox (Seatbelt / Landlock) and run commands without kernel isolation
    #[arg(long)]
    no_sandbox: bool,

    /// Disable the full-screen TUI and use the plain line REPL
    #[arg(long)]
    no_tui: bool,

    /// Use pure 7-bit ASCII characters in the TUI (helpful over SSH)
    #[arg(long)]
    ascii: bool,

    /// Enable mouse-wheel scrolling in the TUI (disables native terminal click-drag copy)
    #[arg(long)]
    mouse: bool,

    /// The task for capy, e.g. "what does this repo do?" (omit to start project mode or REPL)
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
    config::PartialConfig {
        provider: args.provider.map(Into::into),
        providers: None,
        pricing: None,
        mcp_servers: None,
        profiles: None,
        roles,
        v2,
        run: None,
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        max_turns: args.max_turns,
        max_resets: args.max_resets,
        timeout_secs: args.timeout,
        show_reasoning: args.show_reasoning,
        load_agents_md: args.load_agents_md,
        context_window: args.context_window,
        reserve_output_tokens: args.reserve_output,
        compact_threshold_pct: None,
        context_strategy: args.context_strategy.map(Into::into),
        permissions: None,
        sandbox: args.no_sandbox.then_some(config::PartialSandboxConfig {
            enabled: Some(false),
            ..config::PartialSandboxConfig::default()
        }),
    }
}

pub(crate) fn build_provider(
    app_config: &config::AppConfig,
    dry_run: bool,
) -> anyhow::Result<Box<dyn provider::Provider>> {
    let model = app_config
        .resolved_model()
        .expect("validate() ensures model is set")
        .to_string();
    let endpoint = app_config.resolved_endpoint();
    let max_tokens = app_config.resolved_max_tokens();
    build_provider_from_parts(app_config.provider, endpoint, model, max_tokens, dry_run)
}

pub(crate) fn build_provider_for_role(
    app_config: &config::AppConfig,
    role: config::RoleKind,
    dry_run: bool,
) -> anyhow::Result<(Box<dyn provider::Provider>, config::ResolvedRoleConfig)> {
    let resolved = app_config.resolve_role(role);
    let provider = build_provider_from_parts(
        resolved.provider,
        &resolved.endpoint,
        resolved.model.clone(),
        resolved.max_tokens,
        dry_run,
    )?;
    Ok((provider, resolved))
}

fn build_provider_from_parts(
    provider_kind: config::ProviderKind,
    endpoint: &str,
    model: String,
    max_tokens: u32,
    dry_run: bool,
) -> anyhow::Result<Box<dyn provider::Provider>> {
    match provider_kind {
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

fn print_sessions(cwd: &Path, chain_filter: Option<&str>) -> anyhow::Result<()> {
    if let Some(chain_prefix) = chain_filter {
        let chain = session::list_chain(cwd, chain_prefix)?;
        let chain_id = chain
            .first()
            .and_then(|s| s.chain_id.as_deref())
            .unwrap_or(chain_prefix);
        println!(
            "Chain {} ({} session(s), oldest → newest):",
            session::short_id_str(chain_id),
            chain.len()
        );
        for (idx, s) in chain.iter().enumerate() {
            let ts = s
                .updated_at
                .as_deref()
                .or(s.started_at.as_deref())
                .unwrap_or("-");
            let model = s.model.as_deref().unwrap_or("-");
            let parent = s
                .parent_session_id
                .as_deref()
                .map(|p| format!("parent {}", session::short_id_str(p)))
                .unwrap_or_else(|| "root".into());
            let prompt = s.first_prompt.as_deref().unwrap_or("(empty)");
            let turn_word = if s.turns == 1 { "turn" } else { "turns" };
            let role_badge = s
                .role
                .as_deref()
                .map(|r| format!(" [{r}]"))
                .unwrap_or_default();
            println!(
                "  #{:<2} {}  {}  {:>2} {:<5}  {}{role_badge}  ({parent})  {}",
                idx + 1,
                session::short_id_str(&s.id),
                ts,
                s.turns,
                turn_word,
                model,
                prompt
            );
        }
        return Ok(());
    }

    let (sessions, warnings) = session::list(cwd)?;
    for warning in warnings {
        eprintln!("{DIM}warning: {warning}{RESET}");
    }
    if sessions.is_empty() {
        println!("No saved sessions for this project.");
        return Ok(());
    }

    // Compute per-chain totals and 1-based chronological positions for chain annotations.
    let mut chain_members: std::collections::HashMap<&str, Vec<&str>> =
        std::collections::HashMap::new();
    for s in &sessions {
        if let Some(cid) = s.chain_id.as_deref() {
            chain_members.entry(cid).or_default().push(&s.id);
        }
    }
    for members in chain_members.values_mut() {
        members.sort_unstable();
    }

    for s in &sessions {
        let ts = s
            .updated_at
            .as_deref()
            .or(s.started_at.as_deref())
            .unwrap_or("-");
        let model = s.model.as_deref().unwrap_or("-");
        let prompt = s.first_prompt.as_deref().unwrap_or("(empty)");
        let turn_word = if s.turns == 1 { "turn" } else { "turns" };
        let chain_badge = s
            .chain_id
            .as_deref()
            .and_then(|cid| {
                let members = chain_members.get(cid)?;
                let pos = members.iter().position(|id| *id == s.id.as_str())? + 1;
                Some(format!(
                    "  [chain {} {pos}/{}]",
                    session::short_id_str(cid),
                    members.len()
                ))
            })
            .unwrap_or_default();
        let role_badge = s
            .role
            .as_deref()
            .map(|r| format!(" [{r}]"))
            .unwrap_or_default();
        println!(
            "{}  {}  {:>2} {:<5}  {}{role_badge}{chain_badge}  {}",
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

/// Emits startup status/warnings for `status` and enforces fail-closed behavior in
/// non-interactive modes when the OS sandbox fell back due to a runtime probe failure.
#[cfg(any(feature = "sandbox", test))]
fn report_and_check_sandbox_status(
    status: &capy_core::sandbox::SandboxStatus,
    fail_closed_on_fallback: bool,
    quiet_banners: bool,
) -> anyhow::Result<()> {
    use capy_core::sandbox::SandboxStatus;

    if !quiet_banners && let Some(line) = status.startup_line() {
        eprintln!("{DIM}→ {line}{RESET}");
    }
    // High-visibility runtime warnings are never silenced, even under `-p` quiet mode.
    for warning in status.warnings() {
        eprintln!("{}⚠ {warning}{RESET}", cli::RED);
    }

    if fail_closed_on_fallback && matches!(status, SandboxStatus::Fallback { .. }) {
        anyhow::bail!(
            "OS sandbox could not initialize in non-interactive mode; pass --no-sandbox or set `[sandbox] enabled = false` in user config to proceed without kernel isolation"
        );
    }
    Ok(())
}

pub(crate) fn init_sandbox_runtime(
    project_root: &Path,
    app_config: &config::AppConfig,
    explicit_language: Option<&str>,
    no_sandbox_flag: bool,
    fail_closed_on_fallback: bool,
    quiet_banners: bool,
) -> anyhow::Result<std::sync::Arc<capy_core::sandbox::SandboxRuntime>> {
    let resolved_lang: Option<String> = explicit_language
        .map(ToString::to_string)
        .or_else(|| {
            let verify_path = project_root.join(capy_harness::verify::VERIFY_REL_PATH);
            capy_harness::verify::load_verify_config(&verify_path)
                .ok()
                .map(|v| v.language)
        })
        .or_else(
            || match capy_harness::verify::detect_language(project_root) {
                capy_harness::verify::Detection::Detected(lang, _) => {
                    Some(lang.as_str().to_string())
                }
                capy_harness::verify::Detection::Ambiguous(_)
                | capy_harness::verify::Detection::Unknown => None,
            },
        );

    let disable_reason = no_sandbox_flag.then_some("--no-sandbox");

    #[cfg(feature = "sandbox")]
    {
        let runtime = capy_sandbox::init_sandbox(
            project_root,
            &app_config.sandbox,
            resolved_lang.as_deref(),
            disable_reason,
        )?;
        report_and_check_sandbox_status(runtime.status(), fail_closed_on_fallback, quiet_banners)?;
        Ok(std::sync::Arc::new(runtime))
    }

    #[cfg(not(feature = "sandbox"))]
    {
        use capy_core::sandbox::{SandboxRuntime, SandboxStatus};

        let _ = (resolved_lang, fail_closed_on_fallback);
        let status = if let Some(reason) = disable_reason {
            SandboxStatus::Disabled {
                reason: reason.to_string(),
            }
        } else if !app_config.sandbox.enabled {
            SandboxStatus::Disabled {
                reason: "[sandbox] enabled = false in user config".into(),
            }
        } else {
            // Compiled explicitly without the `sandbox` feature (e.g. `--no-default-features`).
            // Warn in interactive mode without breaking minimal-feature headless builds.
            if !quiet_banners {
                eprintln!(
                    "{DIM}⚠ this capy binary was built without the `sandbox` feature; \
                     running commands without kernel isolation (rebuild with `--features sandbox`){RESET}"
                );
            }
            SandboxStatus::Disabled {
                reason: "built without the `sandbox` feature".into(),
            }
        };
        let runtime = SandboxRuntime::passthrough(project_root, status)?;
        Ok(std::sync::Arc::new(runtime))
    }
}

pub(crate) fn register_builtin_tools(
    registry: &mut tool::Registry,
    guard: &tools::PathGuard,
    loaded_prompts: &prompts::Prompts,
    timeout_secs: u64,
    sandbox: std::sync::Arc<capy_core::sandbox::SandboxRuntime>,
    wrap_cmd: impl Fn(Box<dyn tool::Tool>) -> Box<dyn tool::Tool>,
) {
    let timeout = Duration::from_secs(timeout_secs);
    let root = guard.root().to_path_buf();
    registry.register(tools::ReadFileTool::boxed_with_description(
        guard.clone(),
        loaded_prompts.tool("read_file", timeout_secs),
    ));
    registry.register(wrap_cmd(tools::RunTool::boxed_in_dir_sandboxed(
        root.clone(),
        timeout,
        loaded_prompts.tool("run", timeout_secs),
        std::sync::Arc::clone(&sandbox),
    )));
    registry.register(wrap_cmd(tools::BashTool::boxed_in_dir_sandboxed(
        root,
        timeout,
        loaded_prompts.tool("bash", timeout_secs),
        sandbox,
    )));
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
    registry.register(tools::EditFileTool::boxed_with_description(
        guard.clone(),
        loaded_prompts.tool("edit_file", timeout_secs),
    ));
}

pub(crate) fn load_agents_with_notice(
    app_config: &config::AppConfig,
    guard: &tools::PathGuard,
    quiet_warnings: bool,
) -> (Option<tools::LoadedAgentsMd>, Option<String>) {
    if !app_config.load_agents_md {
        return (None, None);
    }
    match tools::load_agents_md(guard) {
        Ok(loaded) => (loaded, None),
        Err(warning) => {
            if !quiet_warnings {
                eprintln!("{DIM}warning: {warning}{RESET}");
            }
            (None, Some(format!("warning: {warning}")))
        }
    }
}

pub(crate) fn load_agents_with_warning(
    app_config: &config::AppConfig,
    guard: &tools::PathGuard,
    quiet_warnings: bool,
) -> Option<tools::LoadedAgentsMd> {
    load_agents_with_notice(app_config, guard, quiet_warnings).0
}

pub(crate) fn build_context_manager(
    app_config: &config::AppConfig,
    loaded_prompts: &prompts::Prompts,
) -> context::ContextManager {
    let profile = app_config
        .resolved_model()
        .map(|m| app_config.resolve_profile(m));
    let (context_window, reserve_output_tokens) = match profile {
        Some(p) => (p.context_window, p.reserve_output_tokens),
        None => (
            app_config.context_window,
            app_config.effective_reserve_output_tokens(),
        ),
    };
    context::ContextManager::new(context::ContextBudget {
        context_window,
        reserve_output_tokens,
        compact_threshold_pct: app_config.compact_threshold_pct,
    })
    .with_compact_prompt(loaded_prompts.compact().to_string())
    .with_strategy(context::ContextStrategy::Compact)
}

pub(crate) fn build_context_manager_for_profile(
    app_config: &config::AppConfig,
    profile: &config::ResolvedProfile,
    loaded_prompts: &prompts::Prompts,
) -> context::ContextManager {
    context::ContextManager::new(context::ContextBudget {
        context_window: profile.context_window,
        reserve_output_tokens: profile.reserve_output_tokens,
        compact_threshold_pct: app_config.compact_threshold_pct,
    })
    .with_compact_prompt(loaded_prompts.compact().to_string())
    .with_strategy(profile.strategy)
    .with_reset_threshold_pct(profile.reset_threshold_pct)
    .with_reset_max_turns(profile.reset_max_turns)
}

#[cfg(feature = "mcp")]
pub(crate) async fn connect_mcp_tools(
    app_config: &config::AppConfig,
    registry: &mut tool::Registry,
    quiet_banners: bool,
    quiet_warnings: bool,
    wrap_tool: impl Fn(Box<dyn tool::Tool>) -> Box<dyn tool::Tool>,
) -> (Option<capy_mcp::McpManager>, Vec<String>) {
    if app_config.mcp_servers.is_empty() {
        return (None, Vec::new());
    }
    let log_dir = config::user_data_dir()
        .unwrap_or_else(|| std::env::temp_dir().join("capy"))
        .join("logs");
    let existing_names = registry.names();
    let timeout = Duration::from_secs(app_config.timeout_secs);
    let report = capy_mcp::McpManager::connect_all(
        &app_config.mcp_servers,
        &log_dir,
        Duration::from_secs(15),
        timeout,
        &existing_names,
    )
    .await;
    let mut notices = Vec::new();
    for srv in &report.connected {
        let word = if srv.tool_count == 1 { "tool" } else { "tools" };
        let msg = format!("mcp: connected `{}` ({} {word})", srv.name, srv.tool_count);
        if !quiet_banners {
            eprintln!("{DIM}→ {msg}{RESET}");
        }
        notices.push(msg);
    }
    for warn in &report.warnings {
        let msg = format!(
            "MCP server `{}`: {} (log: {})",
            warn.server,
            warn.message,
            warn.log_path.display()
        );
        if !quiet_warnings {
            eprintln!("{DIM}⚠ {msg}{RESET}");
        }
        notices.push(format!("warning: {msg}"));
    }
    for mcp_tool in report.tools {
        registry.register(wrap_tool(mcp_tool));
    }
    (Some(report.manager), notices)
}

#[cfg(not(feature = "mcp"))]
pub(crate) fn warn_disabled_mcp(
    app_config: &config::AppConfig,
    quiet_warnings: bool,
) -> Option<String> {
    if app_config.mcp_servers.is_empty() {
        return None;
    }
    let msg = "this capy binary was built without the `mcp` feature; \
               ignoring [mcp_servers.*] (rebuild with `--features mcp`)";
    if !quiet_warnings {
        eprintln!("{DIM}⚠ {msg}{RESET}");
    }
    Some(format!("warning: {msg}"))
}

pub(crate) struct HeadlessTurnOptions {
    pub format: headless::OutputFormat,
    pub price: Option<config::ModelPrice>,
    pub stop_flag: Option<Arc<AtomicBool>>,
}

pub(crate) async fn run_headless_turn(
    rt: agent::Runtime<'_>,
    turn_state: agent::TurnState<'_>,
    meta: &headless::RunMeta,
    opts: HeadlessTurnOptions,
) -> anyhow::Result<(agent::TurnOutcome, headless::HeadlessCollector)> {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let run = agent::run_cancellable_with_stop(
        rt,
        turn_state,
        tx,
        tokio::signal::ctrl_c(),
        opts.stop_flag,
    );
    match opts.format {
        headless::OutputFormat::Text => {
            let (outcome, render_res) = tokio::join!(run, headless::render_text(rx, opts.price));
            Ok((outcome, render_res?))
        }
        headless::OutputFormat::Json => {
            let (outcome, render_res) = tokio::join!(run, headless::collect_json(rx, opts.price));
            Ok((outcome, render_res?))
        }
        headless::OutputFormat::StreamJson => {
            let (outcome, render_res) =
                tokio::join!(run, headless::render_stream_json(rx, meta, opts.price));
            Ok((outcome, render_res?))
        }
    }
}

pub(crate) fn emit_json_result(
    format: headless::OutputFormat,
    result: headless::JsonResult,
    emitted_json: &mut bool,
) -> anyhow::Result<()> {
    if !format.is_json() {
        return Ok(());
    }
    match format {
        headless::OutputFormat::Json => headless::write_json_result(&result)?,
        headless::OutputFormat::StreamJson => headless::write_stream_result(result)?,
        headless::OutputFormat::Text => {}
    }
    *emitted_json = true;
    Ok(())
}

pub(crate) fn emit_headless_json(
    format: headless::OutputFormat,
    meta: headless::RunMeta,
    outcome: &agent::TurnOutcome,
    collector: headless::HeadlessCollector,
    emitted_json: &mut bool,
) -> anyhow::Result<()> {
    if !format.is_json() {
        return Ok(());
    }
    let (status, error, malformed) = headless::outcome_status_and_error(outcome);
    let result = collector.into_result(meta, status, error, malformed);
    emit_json_result(format, result, emitted_json)
}

pub(crate) async fn run_interactive_turn(
    rt: agent::Runtime<'_>,
    turn_state: agent::TurnState<'_>,
    show_reasoning: bool,
    price: Option<config::ModelPrice>,
    stop_flag: Option<Arc<AtomicBool>>,
) -> anyhow::Result<agent::TurnOutcome> {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let interactive = std::io::stdin().is_terminal();
    let (outcome, render_res) = tokio::join!(
        agent::run_cancellable_with_stop(rt, turn_state, tx, tokio::signal::ctrl_c(), stop_flag),
        cli::render_events(rx, show_reasoning, price, move |preview, allow_session| {
            if interactive {
                repl::prompt_approval(preview, allow_session)
            } else {
                cli::prompt_approval(preview, allow_session)
            }
        },),
    );
    render_res?;
    Ok(outcome)
}

#[derive(Debug, PartialEq, Eq)]
enum ProjectModeDecision {
    Project,
    Standard { piped_task: Option<String> },
}

fn resolve_project_mode(
    args: &Args,
    has_project_features: bool,
    stdin_is_tty: bool,
    mut stdin: impl Read,
) -> anyhow::Result<ProjectModeDecision> {
    if args.auto_commit && !args.print {
        return Err(exit::UsageError::new(
            "--auto-commit requires -p / --print (interactive mode always prompts before committing)",
        )
        .into());
    }

    let has_project_flags = args.feature.is_some()
        || args.trust
        || args.auto_commit
        || args.context_strategy.is_some()
        || args.max_resets.is_some()
        || args.no_evaluator
        || args.no_contracts
        || args.no_planner
        || args.evaluator_model.is_some();
    let resuming = args.r#continue || args.resume.is_some();

    let mut piped_task = None;
    let use_project =
        if !args.no_project && !resuming && args.task.is_none() && has_project_features {
            if args.print {
                if args.feature.is_some() || stdin_is_tty {
                    true
                } else {
                    let mut buf = String::new();
                    stdin.read_to_string(&mut buf)?;
                    let trimmed = buf.trim().to_string();
                    if trimmed.is_empty() {
                        true
                    } else {
                        piped_task = Some(trimmed);
                        false
                    }
                }
            } else {
                true
            }
        } else {
            false
        };

    if use_project {
        return Ok(ProjectModeDecision::Project);
    }

    if has_project_flags {
        let flags = "--feature, --trust, --auto-commit, --context-strategy, --max-resets, --no-evaluator, --no-contracts, --no-planner, and --evaluator-model";
        let reason = if !has_project_features {
            format!(
                "{flags} require project memory (.capy/features.json not found in this directory)"
            )
        } else if args.no_project {
            format!("{flags} cannot be used with --no-project")
        } else if resuming {
            format!("{flags} cannot be combined with --continue or --resume")
        } else {
            format!("{flags} cannot be used with an ad-hoc task")
        };
        return Err(exit::UsageError::new(reason).into());
    }

    Ok(ProjectModeDecision::Standard { piped_task })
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
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    startup_notices: Vec<String>,
    #[cfg(feature = "mcp")]
    mcp_manager: Option<capy_mcp::McpManager>,
}

async fn build_runtime(
    args: &Args,
    cwd_path: PathBuf,
    has_task: bool,
    collect_notices: bool,
    fallback_provider: &mut String,
    fallback_model: &mut String,
) -> anyhow::Result<AppRuntime> {
    let quiet_banners = args.print || collect_notices;
    let quiet_warnings = args.output_format.is_json() || collect_notices;
    let mut startup_notices = Vec::new();
    let emit_notice = |notices: &mut Vec<String>, msg: String| {
        if collect_notices {
            notices.push(msg);
        } else if !quiet_banners {
            eprintln!("{DIM}→ {msg}{RESET}");
        }
    };
    let emit_warning = |notices: &mut Vec<String>, msg: String| {
        if collect_notices {
            notices.push(format!("warning: {msg}"));
        } else if !quiet_warnings {
            eprintln!("{DIM}warning: {msg}{RESET}");
        }
    };

    let loaded = config::load(&cwd_path, args.config.as_deref())?;
    let mut app_config = loaded.config;
    app_config.apply_cli(cli_overrides(args));
    *fallback_provider = provider_kind_name(app_config.provider).to_string();
    if let Some(m) = app_config.resolved_model() {
        *fallback_model = m.to_string();
    }
    app_config.validate()?;

    if loaded.project_file.is_some() {
        emit_notice(&mut startup_notices, "config: .capy/config.toml".into());
    }

    let timeout_secs = app_config.timeout_secs;
    let loaded_prompts = prompts::Prompts::load(config::user_config_dir().as_deref())?;
    for path in loaded_prompts.overrides() {
        emit_notice(
            &mut startup_notices,
            format!("prompt override: {}", path.display()),
        );
    }

    let sandbox = init_sandbox_runtime(
        &cwd_path,
        &app_config,
        None,
        args.no_sandbox,
        args.print && !args.dry_run,
        quiet_banners,
    )?;
    if collect_notices {
        if let Some(line) = sandbox.status().startup_line() {
            startup_notices.push(line);
        }
        for warning in sandbox.status().warnings() {
            startup_notices.push(format!("warning: {warning}"));
        }
    }

    let guard = tools::PathGuard::with_extra_denies(&cwd_path, &app_config.permissions.deny_paths)?;
    let mut registry = tool::Registry::new();
    register_builtin_tools(
        &mut registry,
        &guard,
        &loaded_prompts,
        timeout_secs,
        sandbox,
        |t| t,
    );
    let (loaded_agents, agents_warning) =
        load_agents_with_notice(&app_config, &guard, quiet_warnings);
    if collect_notices && let Some(warn) = agents_warning {
        startup_notices.push(warn);
    }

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
        for warning in warnings {
            emit_warning(&mut startup_notices, warning);
        }
        Some(session::load_session(&path)?)
    } else if let Some(prefix) = args.resume.as_deref() {
        let path = session::resolve_id(&cwd_path, prefix)?;
        Some(session::load_session(&path)?)
    } else {
        None
    };

    #[cfg(feature = "mcp")]
    let mcp_manager = {
        let (manager, mcp_notices) = connect_mcp_tools(
            &app_config,
            &mut registry,
            quiet_banners,
            quiet_warnings,
            |t| t,
        )
        .await;
        if collect_notices {
            startup_notices.extend(mcp_notices);
        }
        manager
    };

    #[cfg(not(feature = "mcp"))]
    if let Some(warn) = warn_disabled_mcp(&app_config, quiet_warnings)
        && collect_notices
    {
        startup_notices.push(warn);
    }

    if let Some(ref agents) = loaded_agents {
        let note = if agents.truncated { ", truncated" } else { "" };
        emit_notice(
            &mut startup_notices,
            format!(
                "project instructions: AGENTS.md ({} bytes{note})",
                agents.total_bytes
            ),
        );
    }
    let system_prompt = loaded_prompts.system_with_agents(
        &cwd_path.display().to_string(),
        loaded_agents.as_ref().map(|a| a.text.as_str()),
    );

    if let Some(ref loaded_session) = resumed {
        let msg_count = loaded_session.messages.len();
        emit_notice(
            &mut startup_notices,
            format!(
                "resumed session {} ({msg_count} messages)",
                session::short_id_str(&loaded_session.id)
            ),
        );
        if loaded_session.usage.model_calls > 0 {
            emit_notice(
                &mut startup_notices,
                format!("prior {}", loaded_session.usage),
            );
        }
        for warning in &loaded_session.warnings {
            emit_warning(&mut startup_notices, warning.clone());
        }
        if let Some(prev_model) = loaded_session.model.as_deref()
            && prev_model != provider.model()
        {
            emit_notice(
                &mut startup_notices,
                format!(
                    "note: session last used `{prev_model}`, now using `{}`",
                    provider.model()
                ),
            );
        }
    }

    let mut messages = vec![message::Message::System(system_prompt.clone())];
    if let Some(ref loaded_session) = resumed {
        messages.extend(loaded_session.messages.iter().cloned());
    }

    let context = build_context_manager(&app_config, &loaded_prompts);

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
        startup_notices,
        #[cfg(feature = "mcp")]
        mcp_manager,
    })
}

pub(crate) fn open_session_writer(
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
    let (outcome, collector) = run_headless_turn(
        rt,
        turn_state,
        &meta,
        HeadlessTurnOptions {
            format: output_format,
            price: app.price,
            stop_flag: None,
        },
    )
    .await?;
    emit_headless_json(output_format, meta, &outcome, collector, emitted_json)?;
    match outcome {
        agent::TurnOutcome::Completed(res) => res.map(|()| exit::EXIT_OK).map_err(Into::into),
        agent::TurnOutcome::Cancelled => Ok(exit::EXIT_CANCELLED),
        agent::TurnOutcome::ResetForced { .. } | agent::TurnOutcome::EarlyWrapUp { .. } => {
            Ok(exit::EXIT_ERROR)
        }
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
    let outcome = run_interactive_turn(
        rt,
        turn_state,
        app.app_config.show_reasoning,
        app.price,
        None,
    )
    .await?;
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
        agent::TurnOutcome::ResetForced { .. } | agent::TurnOutcome::EarlyWrapUp { .. } => {
            Ok(exit::EXIT_ERROR)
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
        Some(Command::Init(init_args)) => {
            return project::run_init(*init_args, &cwd_path).await;
        }
        Some(Command::Sessions { chain }) => {
            print_sessions(&cwd_path, chain.as_deref())?;
            return Ok(exit::EXIT_OK);
        }
        Some(Command::Eval(eval_args)) => {
            return eval::run_command(*eval_args, &cwd_path).await;
        }
        Some(Command::Run(run_args)) => {
            return run::run_long(*run_args, &cwd_path).await;
        }
        None => {}
    }

    if args.output_format.is_json() && !args.print {
        return Err(exit::UsageError::new(
            "--output-format json and stream-json require -p / --print",
        )
        .into());
    }

    let has_project_features = cwd_path
        .join(capy_harness::features::FEATURES_REL_PATH)
        .is_file();

    let piped_task_override = match resolve_project_mode(
        &args,
        has_project_features,
        std::io::stdin().is_terminal(),
        std::io::stdin(),
    )? {
        ProjectModeDecision::Project => {
            let loaded = config::load(&cwd_path, args.config.as_deref())?;
            let mut app_config = loaded.config;
            app_config.apply_cli(cli_overrides(&args));
            *fallback_provider = provider_kind_name(app_config.provider).to_string();
            if let Some(m) = app_config.resolved_model() {
                *fallback_model = m.to_string();
            }
            app_config.validate()?;
            let loaded_prompts = prompts::Prompts::load(config::user_config_dir().as_deref())?;
            let (gen_provider, gen_role) =
                build_provider_for_role(&app_config, config::RoleKind::Generator, false)?;
            let eval_role_pair = if app_config.v2.use_evaluator {
                Some(build_provider_for_role(
                    &app_config,
                    config::RoleKind::Evaluator,
                    false,
                )?)
            } else {
                None
            };
            return project::run_project_session(
                &cwd_path,
                &app_config,
                &loaded_prompts,
                (&*gen_provider, &gen_role),
                eval_role_pair.as_ref().map(|(p, r)| (p.as_ref(), r)),
                project::ProjectSessionOptions {
                    requested_feature: args.feature.clone(),
                    trust_override: args.trust,
                    auto_commit: args.auto_commit,
                    allow_writes: args.allow_writes,
                    print: args.print,
                    output_format: args.output_format,
                    temperature: args.temperature,
                    no_sandbox: args.no_sandbox,
                },
                emitted_json,
            )
            .await;
        }
        ProjectModeDecision::Standard { piped_task } => piped_task,
    };

    let resolved_task = if let Some(piped) = piped_task_override {
        Some(piped)
    } else if args.print {
        Some(resolve_headless_task(
            args.task.clone(),
            std::io::stdin().is_terminal(),
            std::io::stdin(),
        )?)
    } else {
        args.task.clone()
    };

    #[cfg(feature = "tui")]
    let use_tui = resolved_task.is_none()
        && !args.no_tui
        && !args.print
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal();
    #[cfg(not(feature = "tui"))]
    let use_tui = false;

    let mut app = build_runtime(
        &args,
        cwd_path,
        resolved_task.is_some(),
        use_tui,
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
                            .map(|w| w.with_quiet(use_tui))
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
                #[cfg(feature = "tui")]
                if use_tui {
                    return tui::run_repl_tui(
                        rt,
                        &app.cwd_path,
                        state,
                        tui::ReplTuiOptions {
                            show_reasoning: app.app_config.show_reasoning,
                            price: app.price,
                            ascii: args.ascii,
                            mouse: args.mouse,
                            initial_notices: app.startup_notices,
                        },
                    )
                    .await
                    .map(|()| exit::EXIT_OK);
                }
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
        assert!(matches!(
            sessions.command,
            Some(Command::Sessions { chain: None })
        ));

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

    #[test]
    fn project_memory_and_init_flags_parse_cleanly() {
        let init = Args::try_parse_from([
            "capy",
            "init",
            "Build a CLI todo app",
            "--force",
            "--model",
            "qwen3",
            "--allow-writes",
        ])
        .unwrap();
        match init.command {
            Some(Command::Init(init_args)) => {
                assert_eq!(init_args.description, "Build a CLI todo app");
                assert!(init_args.force);
                assert_eq!(init_args.model.as_deref(), Some("qwen3"));
                assert!(init_args.allow_writes);
            }
            other => panic!("expected Command::Init, got {other:?}"),
        }

        let work = Args::try_parse_from([
            "capy",
            "-p",
            "--trust",
            "--auto-commit",
            "--allow-writes",
            "--feature",
            "F002",
        ])
        .unwrap();
        assert!(work.print);
        assert!(work.trust);
        assert!(work.auto_commit);
        assert!(work.allow_writes);
        assert_eq!(work.feature.as_deref(), Some("F002"));
        assert!(!work.no_project);

        let opt_out = Args::try_parse_from(["capy", "--no-project"]).unwrap();
        assert!(opt_out.no_project);
    }

    #[test]
    fn resolve_project_mode_respects_resume_and_rejects_misused_project_flags() {
        // `--continue` and `--resume` bypass project mode so saved sessions still resume.
        let cont = Args::try_parse_from(["capy", "--continue"]).unwrap();
        assert_eq!(
            resolve_project_mode(&cont, true, true, &b""[..]).unwrap(),
            ProjectModeDecision::Standard { piped_task: None }
        );
        let res = Args::try_parse_from(["capy", "--resume", "abc"]).unwrap();
        assert_eq!(
            resolve_project_mode(&res, true, true, &b""[..]).unwrap(),
            ProjectModeDecision::Standard { piped_task: None }
        );

        // Project flags fail with a usage error when project mode is inactive or incompatible.
        for (argv, has_features) in [
            (&["capy", "--feature", "F001"][..], false),
            (&["capy", "--trust"][..], false),
            (&["capy", "--context-strategy", "reset"][..], false),
            (&["capy", "--max-resets", "2"][..], false),
            (
                &["capy", "--context-strategy", "reset", "ad-hoc task"][..],
                true,
            ),
            (&["capy", "--no-project", "--max-resets", "2"][..], true),
            (&["capy", "--no-project", "--feature", "F001"][..], true),
            (&["capy", "--continue", "--feature", "F001"][..], true),
            (&["capy", "--feature", "F001", "ad-hoc task"][..], true),
            (&["capy", "--auto-commit"][..], true),
        ] {
            let parsed = Args::try_parse_from(argv).unwrap();
            let err = resolve_project_mode(&parsed, has_features, true, &b""[..]).unwrap_err();
            assert_eq!(
                exit::exit_code_for_error(&err),
                exit::EXIT_USAGE,
                "expected usage error for {argv:?}, got {err:#}"
            );
        }

        // Valid headless project mode with `--auto-commit` and `--feature` activates project mode.
        let ok =
            Args::try_parse_from(["capy", "-p", "--auto-commit", "--feature", "F001"]).unwrap();
        assert_eq!(
            resolve_project_mode(&ok, true, true, &b""[..]).unwrap(),
            ProjectModeDecision::Project
        );
    }

    #[test]
    fn role_ablation_flags_and_per_role_provider_factory_work() {
        let parsed = Args::try_parse_from([
            "capy",
            "-p",
            "--no-evaluator",
            "--no-contracts",
            "--no-planner",
            "--evaluator-model",
            "qwen3:70b",
            "--model",
            "qwen3:27b",
        ])
        .unwrap();
        let mut cfg = config::AppConfig::default();
        cfg.apply_cli(cli_overrides(&parsed));
        cfg.validate().unwrap();

        assert!(!cfg.v2.use_evaluator);
        assert!(!cfg.v2.use_sprint_contracts);
        assert!(!cfg.v2.use_planner);

        let (gen_prov, gen_role) =
            build_provider_for_role(&cfg, config::RoleKind::Generator, true).unwrap();
        let (eval_prov, eval_role) =
            build_provider_for_role(&cfg, config::RoleKind::Evaluator, true).unwrap();
        assert_eq!(gen_prov.model(), "qwen3:27b");
        assert_eq!(gen_role.model, "qwen3:27b");
        assert_eq!(eval_prov.model(), "qwen3:70b");
        assert_eq!(eval_role.model, "qwen3:70b");

        #[cfg(feature = "anthropic")]
        {
            cfg.roles.evaluator.provider = Some(config::ProviderKind::Anthropic);
            cfg.roles.evaluator.model = Some("claude-sonnet-4-5".into());
            cfg.validate().unwrap();
            let (cloud_eval, cloud_role) =
                build_provider_for_role(&cfg, config::RoleKind::Evaluator, true).unwrap();
            assert_eq!(cloud_eval.name(), "anthropic");
            assert_eq!(cloud_eval.model(), "claude-sonnet-4-5");
            assert_eq!(cloud_role.provider, config::ProviderKind::Anthropic);
        }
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

    #[test]
    fn no_sandbox_flag_parses_across_commands_and_overrides_config() {
        let top = Args::try_parse_from(["capy", "--no-sandbox", "hi"]).unwrap();
        assert!(top.no_sandbox);
        let mut cfg = config::AppConfig::default();
        assert!(cfg.sandbox.enabled);
        cfg.apply_cli(cli_overrides(&top));
        assert!(!cfg.sandbox.enabled);

        let init = Args::try_parse_from(["capy", "init", "--no-sandbox", "demo"]).unwrap();
        match init.command {
            Some(Command::Init(a)) => assert!(a.no_sandbox),
            other => panic!("expected Init, got {other:?}"),
        }

        let run = Args::try_parse_from(["capy", "run", "--no-sandbox", "goal"]).unwrap();
        match run.command {
            Some(Command::Run(a)) => assert!(a.no_sandbox),
            other => panic!("expected Run, got {other:?}"),
        }
    }

    #[test]
    fn init_sandbox_runtime_respects_no_sandbox_and_config_disabled() {
        let dir = tempfile::TempDir::new().unwrap();
        let cfg = config::AppConfig::default();

        // Explicit `--no-sandbox` succeeds even when fail_closed_on_fallback is true.
        let rt = init_sandbox_runtime(dir.path(), &cfg, None, true, true, true).unwrap();
        assert!(!rt.is_enforcing());
        assert!(matches!(
            rt.status(),
            capy_core::sandbox::SandboxStatus::Disabled { .. }
        ));

        // Explicit `[sandbox] enabled = false` also succeeds with fail_closed_on_fallback = true.
        let mut cfg_off = config::AppConfig::default();
        cfg_off.sandbox.enabled = false;
        let rt2 = init_sandbox_runtime(dir.path(), &cfg_off, None, false, true, true).unwrap();
        assert!(!rt2.is_enforcing());
        assert!(matches!(
            rt2.status(),
            capy_core::sandbox::SandboxStatus::Disabled { .. }
        ));
    }

    #[test]
    fn fallback_status_allows_interactive_and_fails_closed_when_requested() {
        let fallback = capy_core::sandbox::SandboxStatus::Fallback {
            reason: "sandbox binary unavailable".into(),
        };
        assert!(report_and_check_sandbox_status(&fallback, false, true).is_ok());
        let err = report_and_check_sandbox_status(&fallback, true, true).unwrap_err();
        assert!(err.to_string().contains("--no-sandbox"), "{err}");

        let disabled = capy_core::sandbox::SandboxStatus::Disabled {
            reason: "--no-sandbox".into(),
        };
        assert!(report_and_check_sandbox_status(&disabled, true, true).is_ok());

        let active = capy_core::sandbox::SandboxStatus::Active {
            backend: "macOS Seatbelt",
            detail: "network off".into(),
            warnings: vec![],
        };
        assert!(report_and_check_sandbox_status(&active, true, true).is_ok());
    }

    #[test]
    fn tui_flags_parse_on_root_and_run_subcommand() {
        let root = Args::try_parse_from(["capy", "--no-tui", "--ascii", "--mouse"]).unwrap();
        assert!(root.no_tui);
        assert!(root.ascii);
        assert!(root.mouse);

        let run = Args::try_parse_from(["capy", "run", "--no-tui", "--ascii", "--mouse", "goal"])
            .unwrap();
        match run.command {
            Some(Command::Run(a)) => {
                assert!(a.no_tui);
                assert!(a.ascii);
                assert!(a.mouse);
            }
            other => panic!("expected Run, got {other:?}"),
        }
    }
}
