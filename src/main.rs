mod apply;
mod cli;
mod diagnostics;
mod ide;
mod parallel;
mod project;
mod repl;
mod run;
mod setup;
mod time_travel;
#[cfg(feature = "tui")]
mod tui;

pub(crate) use agent_capy::{
    CliCodeIntelMode, CliContextStrategy, CliProvider, apply_tuning_overlay, build_provider,
    build_provider_for_role, exit, headless, parse_temperature, provider_kind_name,
};
use capy_core::{agent, config, context, message, policy, prompts, provider, session, tool};
use capy_tools as tools;
use clap::Parser;
use cli::{DIM, RESET};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// capy: a small coding agent that drives local or cloud models
///
/// Run `capy` with no arguments for the interactive TUI (or first-run setup wizard).
/// Use slash commands inside chat (`/setup`, `/model`, `/theme`, `/plan`, `/features`,
/// `/feature`, `/run`, `/sessions`, `/doctor`), or pass `-p` for headless one-shot runs.
#[derive(Parser, Debug)]
#[command(author, version)]
struct Args {
    /// Run headlessly without TUI/REPL, printing the answer to stdout (supports `/plan`, `/features`, `/feature`, `/run`, `/sessions`)
    #[arg(short = 'p', long = "print")]
    print: bool,

    /// Output format in headless (-p) mode: text, json, or stream-json
    #[arg(long, value_enum, default_value_t = headless::OutputFormat::Text)]
    output_format: headless::OutputFormat,

    /// Allow write_file and edit_file without prompting (deny rules still win)
    #[arg(long)]
    allow_writes: bool,

    /// Auto-allow writes, `run`, and `bash` in headless (-p) mode (deny rules still win; use only inside disposable containers/sandboxes)
    #[arg(long, requires = "print")]
    dangerously_allow_all: bool,

    /// Allow file tools (`read_file`, `write_file`, `edit_file`, `glob`, `grep`) to access paths outside the project root in headless (-p) mode (also implied by `--no-sandbox --dangerously-allow-all`)
    #[arg(long, requires = "print")]
    allow_outside_root: bool,

    /// Trust project .capy/verify.toml and .capy/features.json non-interactively (headless -p only)
    #[arg(long, requires = "print")]
    trust: bool,

    /// Trust a specific WASM tool digest (`<name>=<64-hex-sha256>`) without interactive prompting
    #[arg(long = "trust-wasm", value_name = "NAME=SHA256")]
    trust_wasm: Vec<String>,

    /// Print the provider request payload JSON without calling the model (headless -p only)
    #[arg(long, requires = "print")]
    dry_run: bool,

    /// Run N isolated parallel attempts in detached git worktrees and pick the winner (-p only)
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    attempts: u32,

    /// Maximum concurrent active worktrees for `--attempts > 1` [default: 1 for Ollama, min(attempts, 4) for cloud]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    concurrency: Option<u32>,

    /// Maximum concurrent in-flight model requests for `--attempts > 1` [default: 1 for Ollama, min(attempts, 4) for cloud]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    model_concurrency: Option<u32>,

    /// Verification shell command run inside each attempt's worktree & sandbox (`--attempts > 1`)
    #[arg(long, value_name = "CMD")]
    check: Option<String>,

    /// How attempts 1..N diversify from baseline attempt 0: both, temp, prompt, or none
    #[arg(long, default_value = "both", value_parser = capy_harness::parallel::DiversityMode::parse)]
    diversity: capy_harness::parallel::DiversityMode,

    /// Finish all N attempts instead of cancelling siblings on first passing check (`--attempts > 1`)
    #[arg(long)]
    wait_all: bool,

    /// Use an LLM judge to pick among eligible candidates when no check is set or on ties (`--attempts > 1`)
    #[arg(long)]
    model_judge: bool,

    /// Override the model used by `--model-judge` (`provider:model` or `model`)
    #[arg(long, value_name = "MODEL")]
    judge_model: Option<String>,

    /// Apply the winning attempt's diff directly to the workspace without prompting (`--attempts > 1`)
    #[arg(long)]
    apply: bool,

    /// Write the winning attempt's unified patch to a file instead of mutating the workspace (`--attempts > 1`)
    #[arg(long, value_name = "PATH")]
    output_patch: Option<PathBuf>,

    /// Share main repo's `CARGO_TARGET_DIR` across worktrees (saves disk; serializes Cargo locks)
    #[arg(long)]
    shared_target: bool,

    /// Resume the most recent saved session for this project
    #[arg(short = 'c', long, conflicts_with = "resume")]
    r#continue: bool,

    /// Resume a specific saved session by name, full ID, or unique prefix
    #[arg(long, value_name = "NAME_OR_ID", conflicts_with = "continue")]
    resume: Option<String>,

    /// Model provider override [default: ollama]
    #[arg(long, value_enum)]
    provider: Option<CliProvider>,

    /// Model name override (takes priority over saved config)
    #[arg(short, long)]
    model: Option<String>,

    /// Provider API base URL override
    #[arg(short, long)]
    endpoint: Option<String>,

    /// Sampling temperature forwarded to the provider (0.0..=2.0)
    #[arg(long, value_parser = parse_temperature)]
    temperature: Option<f32>,

    /// Model calls before capy gives up on a turn [default: 20]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    max_turns: Option<u32>,

    /// Command timeout in seconds [default: 30]
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    timeout: Option<u64>,

    /// Model context window override in tokens
    #[arg(long, value_parser = clap::value_parser!(u32).range(1024..))]
    context_window: Option<u32>,

    /// Output tokens reserved inside the context window
    #[arg(long)]
    reserve_output: Option<u32>,

    /// Path to a user config TOML file (replaces ~/.config/capy/config.toml)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Path to a TuningOverlay TOML file (prompt addenda, tool descriptions, context thresholds)
    #[arg(long, value_name = "PATH")]
    overlay: Option<PathBuf>,

    /// Disable the OS sandbox (Seatbelt / Landlock) and run commands without kernel isolation
    #[arg(long)]
    no_sandbox: bool,

    /// Code intelligence mode: off, treesitter (repo map + AST tools), or full (+ LSP diagnostics)
    #[arg(long, value_enum)]
    codeintel: Option<CliCodeIntelMode>,

    /// Isolation tier override: auto, sandbox, cow, or microvm
    #[arg(long)]
    isolation: Option<config::IsolationMode>,

    /// Load project AGENTS.md into the system prompt (pass --load-agents-md=false to skip) [default: true]
    #[arg(long, action = clap::ArgAction::Set)]
    load_agents_md: Option<bool>,

    /// Show model reasoning (pass --show-reasoning=false to hide) [default: true]
    #[arg(long, action = clap::ArgAction::Set)]
    show_reasoning: Option<bool>,

    /// Disable the full-screen TUI and use the plain line REPL
    #[arg(long)]
    no_tui: bool,

    /// Use pure 7-bit ASCII characters in the TUI (helpful over SSH)
    #[arg(long)]
    ascii: bool,

    /// Enable mouse-wheel scrolling in the TUI (now enabled by default; kept for compatibility)
    #[arg(long, hide = true)]
    mouse: bool,

    /// Disable mouse-wheel scrolling and drag-to-copy in the TUI
    #[arg(long)]
    no_mouse: bool,

    /// Prompt for headless (-p) one-shot execution (omit to start interactive TUI)
    #[arg(value_name = "PROMPT")]
    task: Option<String>,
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
        theme: None,
        theme_colors: None,
        providers: None,
        pricing: None,
        mcp_servers: None,
        profiles: None,
        roles: None,
        v2: None,
        run: None,
        checkpoints: None,
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        max_turns: args.max_turns,
        max_resets: None,
        timeout_secs: args.timeout,
        show_reasoning: args.show_reasoning,
        load_agents_md: args.load_agents_md,
        context_window: args.context_window,
        reserve_output_tokens: args.reserve_output,
        compact_threshold_pct: None,
        context_strategy: None,
        permissions: None,
        sandbox: (args.no_sandbox || args.isolation.is_some()).then_some(
            config::PartialSandboxConfig {
                enabled: args.no_sandbox.then_some(false),
                isolation_mode: args.isolation,
                ..config::PartialSandboxConfig::default()
            },
        ),
        codeintel: args.codeintel.map(CliCodeIntelMode::to_partial_config),
    }
}

fn print_sessions(
    cwd: &Path,
    chain_filter: Option<&str>,
    output_format: headless::OutputFormat,
) -> anyhow::Result<()> {
    use capy_core::text::sanitize_terminal_text;

    if let Some(chain_prefix) = chain_filter {
        let chain = session::list_chain(cwd, chain_prefix)?;
        if output_format.is_json() {
            let encoded = match output_format {
                headless::OutputFormat::StreamJson => serde_json::to_string(&chain)?,
                _ => serde_json::to_string_pretty(&chain)?,
            };
            println!("{encoded}");
            return Ok(());
        }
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
            let model = sanitize_terminal_text(s.model.as_deref().unwrap_or("-"));
            let parent = s
                .parent_session_id
                .as_deref()
                .map(|p| format!("parent {}", session::short_id_str(p)))
                .unwrap_or_else(|| "root".into());
            let prompt = sanitize_terminal_text(s.first_prompt.as_deref().unwrap_or("(empty)"));
            let turn_word = if s.turns == 1 { "turn" } else { "turns" };
            let role_badge = s
                .role
                .as_deref()
                .map(|r| format!(" [{}]", sanitize_terminal_text(r)))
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
    if output_format.is_json() {
        let encoded = match output_format {
            headless::OutputFormat::StreamJson => serde_json::to_string(&sessions)?,
            _ => serde_json::to_string_pretty(&sessions)?,
        };
        println!("{encoded}");
        return Ok(());
    }
    for warning in warnings {
        eprintln!("{DIM}warning: {}{RESET}", sanitize_terminal_text(&warning));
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
        let model = sanitize_terminal_text(s.model.as_deref().unwrap_or("-"));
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
            .map(|r| format!(" [{}]", sanitize_terminal_text(r)))
            .unwrap_or_default();
        let label = s
            .name
            .as_deref()
            .map(|n| {
                format!(
                    "[{}] {}",
                    sanitize_terminal_text(n),
                    sanitize_terminal_text(s.first_prompt.as_deref().unwrap_or(""))
                )
            })
            .unwrap_or_else(|| {
                sanitize_terminal_text(s.first_prompt.as_deref().unwrap_or("(empty)"))
            });
        println!(
            "{}  {}  {:>2} {:<5}  {}{role_badge}{chain_badge}  {}",
            session::short_id_str(&s.id),
            ts,
            s.turns,
            turn_word,
            model,
            label.trim()
        );
    }
    Ok(())
}

fn provider_name_for_cli(provider: Option<CliProvider>) -> &'static str {
    provider_kind_name(provider.map(Into::into).unwrap_or_default())
}

fn main() -> ExitCode {
    let first_arg = std::env::args_os().nth(1);

    // Dispatch internal single-threaded Linux namespace trampoline BEFORE Tokio spawns threads.
    #[cfg(feature = "sandbox")]
    if first_arg.as_deref() == Some(std::ffi::OsStr::new(capy_sandbox::netns::TRAMPOLINE_ARG)) {
        let code = capy_sandbox::netns::run_trampoline_from_env();
        return ExitCode::from(u8::try_from(code).unwrap_or(1));
    }

    // Dispatch `capy apply ...` subcommand without clashing with `-p "<PROMPT>"` positional args.
    if first_arg.as_deref() == Some(std::ffi::OsStr::new("apply")) {
        let sub_args = std::env::args_os().skip(1);
        let apply_args = apply::ApplyArgs::parse_from(sub_args);
        return match apply::run(apply_args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("Error: {err:#}");
                ExitCode::from(exit::exit_code_for_error(&err))
            }
        };
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");
    rt.block_on(async_main())
}

async fn async_main() -> ExitCode {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SandboxVerbosity {
    /// Emit startup line and warnings to stderr (normal REPL/CLI).
    Normal,
    /// Hide startup line, still emit warnings to stderr (headless `-p`).
    QuietBanners,
    /// Write nothing to stderr (live alternate-screen TUI; caller routes `runtime.status().warnings()`).
    Silent,
}

/// Emits startup status/warnings for `status` and enforces fail-closed behavior in
/// non-interactive modes when the OS sandbox fell back due to a runtime probe failure.
#[cfg(any(feature = "sandbox", test))]
fn report_and_check_sandbox_status(
    status: &capy_core::sandbox::SandboxStatus,
    fail_closed_on_fallback: bool,
    verbosity: SandboxVerbosity,
) -> anyhow::Result<()> {
    use capy_core::sandbox::SandboxStatus;

    if verbosity == SandboxVerbosity::Normal
        && let Some(line) = status.startup_line()
    {
        eprintln!("{DIM}→ {line}{RESET}");
    }
    if verbosity != SandboxVerbosity::Silent {
        for warning in status.warnings() {
            eprintln!("{}⚠ {warning}{RESET}", cli::RED);
        }
    }

    if fail_closed_on_fallback && matches!(status, SandboxStatus::Fallback { .. }) {
        anyhow::bail!(
            "OS sandbox could not initialize in non-interactive mode; pass --no-sandbox or set `[sandbox] enabled = false` in user config to proceed without kernel isolation"
        );
    }
    Ok(())
}

pub(crate) fn resolve_denied_read_paths(
    project_root: &Path,
    extra_root: Option<&Path>,
    deny_paths: &[String],
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for raw in deny_paths {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.contains('*')
            || trimmed.contains('?')
            || trimmed.contains('[')
        {
            continue;
        }
        let p = Path::new(trimmed);
        if p.is_absolute() {
            out.push(p.to_path_buf());
        } else {
            out.push(project_root.join(p));
            if let Some(other) = extra_root
                && other != project_root
            {
                out.push(other.join(p));
            }
        }
    }
    out
}

pub(crate) fn init_sandbox_runtime(
    project_root: &Path,
    app_config: &config::AppConfig,
    explicit_language: Option<&str>,
    no_sandbox_flag: bool,
    fail_closed_on_fallback: bool,
    verbosity: SandboxVerbosity,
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
    let extra_denied =
        resolve_denied_read_paths(project_root, None, &app_config.permissions.deny_paths);

    #[cfg(feature = "sandbox")]
    {
        let mut runtime = capy_sandbox::init_sandbox(
            project_root,
            &app_config.sandbox,
            resolved_lang.as_deref(),
            disable_reason,
        )?;
        if !extra_denied.is_empty() {
            runtime = runtime.with_denied_read_paths(&extra_denied);
        }
        report_and_check_sandbox_status(runtime.status(), fail_closed_on_fallback, verbosity)?;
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
            if verbosity == SandboxVerbosity::Normal {
                eprintln!(
                    "{DIM}⚠ this capy binary was built without the `sandbox` feature; \
                     running commands without kernel isolation (rebuild with `--features sandbox`){RESET}"
                );
            }
            SandboxStatus::Disabled {
                reason: "built without the `sandbox` feature".into(),
            }
        };
        let mut runtime = SandboxRuntime::passthrough(project_root, status)?;
        if !extra_denied.is_empty() {
            runtime = runtime.with_denied_read_paths(&extra_denied);
        }
        Ok(std::sync::Arc::new(runtime))
    }
}

pub(crate) struct BuiltinToolsConfig<'a> {
    pub guard: &'a tools::PathGuard,
    pub prompts: &'a prompts::Prompts,
    pub timeout_secs: u64,
    pub sandbox: std::sync::Arc<capy_core::sandbox::SandboxRuntime>,
    pub extra_env: &'a [(String, String)],
    pub post_edit: Option<Arc<dyn tool::PostEditHook>>,
    pub bg_jobs: Option<tools::BackgroundJobManager>,
}

pub(crate) fn register_builtin_tools(
    registry: &mut tool::Registry,
    cfg: BuiltinToolsConfig<'_>,
    wrap_cmd: impl Fn(Box<dyn tool::Tool>) -> Box<dyn tool::Tool>,
) -> tools::TodoState {
    let timeout = Duration::from_secs(cfg.timeout_secs);
    let root = cfg.guard.root().to_path_buf();
    let todo_state = tools::TodoState::new();
    let bg_jobs = cfg.bg_jobs.unwrap_or_default();
    registry.replace(tools::ReadFileTool::boxed_with_description(
        cfg.guard.clone(),
        cfg.prompts.tool("read_file", cfg.timeout_secs),
    ));
    registry.replace(wrap_cmd(tools::RunTool::boxed_in_dir_sandboxed_with_env(
        root.clone(),
        timeout,
        cfg.prompts.tool("run", cfg.timeout_secs),
        std::sync::Arc::clone(&cfg.sandbox),
        cfg.extra_env.to_vec(),
    )));
    registry.replace(wrap_cmd(
        tools::BashTool::boxed_in_dir_sandboxed_with_env_and_bg(
            root,
            timeout,
            cfg.prompts.tool("bash", cfg.timeout_secs),
            cfg.sandbox,
            cfg.extra_env.to_vec(),
            bg_jobs.clone(),
        ),
    ));
    registry.replace(wrap_cmd(tools::BashJobTool::boxed_with_description(
        bg_jobs,
        cfg.prompts.tool("bash_job", cfg.timeout_secs),
    )));
    registry.replace(tools::GlobTool::boxed_with_description(
        cfg.guard.clone(),
        cfg.prompts.tool("glob", cfg.timeout_secs),
    ));
    registry.replace(tools::GrepTool::boxed_with_description(
        cfg.guard.clone(),
        cfg.prompts.tool("grep", cfg.timeout_secs),
    ));
    registry.replace(tools::WriteFileTool::boxed_with_description_and_hook(
        cfg.guard.clone(),
        cfg.prompts.tool("write_file", cfg.timeout_secs),
        cfg.post_edit.clone(),
    ));
    registry.replace(tools::EditFileTool::boxed_with_description_and_hook(
        cfg.guard.clone(),
        cfg.prompts.tool("edit_file", cfg.timeout_secs),
        cfg.post_edit,
    ));
    registry.replace(tools::TodoWriteTool::boxed_with_state(
        cfg.prompts.tool("todo_write", cfg.timeout_secs),
        todo_state.clone(),
    ));
    todo_state
}

#[cfg(feature = "codeintel")]
pub(crate) fn effective_repo_map_budget(app_config: &config::AppConfig) -> u32 {
    let catalog = capy_core::catalog::ModelCatalog::load_best();
    let (context_window, reserve_output_tokens) = match app_config
        .resolved_model()
        .map(|m| app_config.resolve_profile_with_catalog(app_config.provider, m, None, &catalog))
    {
        Some(p) => (p.context_window, p.reserve_output_tokens),
        None => (
            app_config.context_window,
            app_config.effective_reserve_output_tokens(),
        ),
    };
    let usable = context_window.saturating_sub(reserve_output_tokens);
    app_config.codeintel.repo_map_tokens.min(usable / 4)
}

#[cfg(feature = "codeintel")]
pub(crate) fn render_clamped_repo_map(
    codeintel: Option<&capy_codeintel::CodeIntel>,
    app_config: &config::AppConfig,
) -> Option<String> {
    let budget = effective_repo_map_budget(app_config);
    codeintel
        .and_then(|ci| ci.render_repo_map_with_budget(&[], budget))
        .map(|m| m.content)
}

#[cfg(feature = "codeintel")]
pub(crate) fn attach_codeintel_to_registry(
    ci: &Arc<capy_codeintel::CodeIntel>,
    registry: &mut tool::Registry,
    guard: &tools::PathGuard,
    loaded_prompts: &prompts::Prompts,
    timeout_secs: u64,
    with_write_hooks: bool,
) {
    ci.register_tools(registry, loaded_prompts, timeout_secs);
    if with_write_hooks {
        let hook = Some(ci.post_edit_hook());
        registry.replace(tools::WriteFileTool::boxed_with_description_and_hook(
            guard.clone(),
            loaded_prompts.tool("write_file", timeout_secs),
            hook.clone(),
        ));
        registry.replace(tools::EditFileTool::boxed_with_description_and_hook(
            guard.clone(),
            loaded_prompts.tool("edit_file", timeout_secs),
            hook,
        ));
    }
}

#[cfg(feature = "codeintel")]
pub(crate) fn remove_codeintel_tools(registry: &mut tool::Registry) {
    for name in ["outline", "find_definition", "find_references"] {
        registry.remove(name);
    }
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

pub(crate) fn build_context_manager(
    app_config: &config::AppConfig,
    loaded_prompts: &prompts::Prompts,
) -> context::ContextManager {
    let catalog = capy_core::catalog::ModelCatalog::load_best();
    let profile = app_config
        .resolved_model()
        .map(|m| app_config.resolve_profile_with_catalog(app_config.provider, m, None, &catalog));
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

pub(crate) struct HeadlessTurnOptions<'a> {
    pub format: headless::OutputFormat,
    pub price: Option<config::ModelPrice>,
    pub stop_flag: Option<Arc<AtomicBool>>,
    pub wrap_up_checker: Option<&'a mut dyn agent::WrapUpChecker>,
    pub checkpoint_hook: Option<&'a mut dyn agent::CheckpointHook>,
}

pub(crate) async fn run_headless_turn(
    rt: agent::Runtime<'_>,
    turn_state: agent::TurnState<'_>,
    meta: &headless::RunMeta,
    opts: HeadlessTurnOptions<'_>,
) -> anyhow::Result<(agent::TurnOutcome, headless::HeadlessCollector)> {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let hooks = agent::TurnHooks {
        stop_flag: opts.stop_flag,
        wrap_up_checker: opts.wrap_up_checker,
        checkpoint_hook: opts.checkpoint_hook,
        ..agent::TurnHooks::default()
    };
    let run = agent::run_cancellable_with_hooks(rt, turn_state, tx, tokio::signal::ctrl_c(), hooks);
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

#[derive(Debug, PartialEq, Eq)]
enum HeadlessSlashCommand<'a> {
    Plan(&'a str),
    Features,
    Feature(&'a str),
    Run(&'a str),
    Sessions(&'a str),
    Attach(&'a str),
}

fn parse_headless_slash_command(task: &str) -> Option<HeadlessSlashCommand<'_>> {
    let trimmed = task.trim();
    if !trimmed.starts_with('/') {
        return None;
    }
    let mut parts = trimmed.split_whitespace();
    let cmd = parts.next()?;
    let rest = trimmed[cmd.len()..].trim();
    match cmd {
        "/plan" => Some(HeadlessSlashCommand::Plan(rest)),
        "/features" => Some(HeadlessSlashCommand::Features),
        "/feature" => Some(HeadlessSlashCommand::Feature(rest)),
        "/run" => Some(HeadlessSlashCommand::Run(rest)),
        "/sessions" => Some(HeadlessSlashCommand::Sessions(rest)),
        "/attach" => Some(HeadlessSlashCommand::Attach(rest)),
        "/attach-zed" => Some(HeadlessSlashCommand::Attach("--zed")),
        _ => None,
    }
}

pub(crate) fn parse_bool_flag(flag: &str, inline_val: Option<&str>) -> Result<bool, String> {
    match inline_val {
        None => Ok(true),
        Some("true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(format!(
            "invalid boolean value `{other}` for {flag} (expected `true` or `false`)"
        )),
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ParsedFeatureSlashArgs {
    pub(crate) feature_id: Option<String>,
    pub(crate) auto_commit: bool,
    pub(crate) no_evaluator: bool,
    pub(crate) no_contracts: bool,
    pub(crate) evaluator_model: Option<String>,
    pub(crate) context_strategy: Option<CliContextStrategy>,
    pub(crate) max_resets: Option<u32>,
}

pub(crate) fn parse_feature_slash_args(raw: &str) -> Result<ParsedFeatureSlashArgs, String> {
    let mut out = ParsedFeatureSlashArgs::default();
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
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
            "--auto-commit" => out.auto_commit = parse_bool_flag(flag, inline_val)?,
            "--no-evaluator" => out.no_evaluator = parse_bool_flag(flag, inline_val)?,
            "--no-contracts" => out.no_contracts = parse_bool_flag(flag, inline_val)?,
            "--evaluator-model" => {
                out.evaluator_model = Some(next_val(&mut i, "--evaluator-model")?.to_string());
            }
            "--context-strategy" => {
                let v = next_val(&mut i, "--context-strategy")?;
                out.context_strategy = Some(match v {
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
                out.max_resets = Some(n);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown /feature option: {other}"));
            }
            id => {
                if out.feature_id.is_some() {
                    return Err(format!("unexpected extra /feature argument: {id}"));
                }
                out.feature_id = Some(id.to_string());
            }
        }
        i += 1;
    }
    Ok(out)
}

pub(crate) fn apply_feature_slash_overrides(
    app_config: &mut config::AppConfig,
    feat_args: &ParsedFeatureSlashArgs,
) {
    let mut overrides = config::PartialConfig::default();
    if feat_args.no_evaluator || feat_args.no_contracts {
        overrides.v2 = Some(config::PartialV2Config {
            use_evaluator: feat_args.no_evaluator.then_some(false),
            use_sprint_contracts: feat_args.no_contracts.then_some(false),
            ..config::PartialV2Config::default()
        });
    }
    if let Some(em) = &feat_args.evaluator_model {
        overrides.roles = Some(config::RolesConfig {
            evaluator: config::RoleConfig {
                model: Some(em.clone()),
                ..config::RoleConfig::default()
            },
            ..config::RolesConfig::default()
        });
    }
    if let Some(strat) = feat_args.context_strategy {
        overrides.context_strategy = Some(strat.into());
    }
    if let Some(mr) = feat_args.max_resets {
        overrides.max_resets = Some(mr);
    }
    app_config.apply_cli(overrides);
}

struct AppRuntime {
    cwd_path: PathBuf,
    app_config: config::AppConfig,
    loaded_prompts: prompts::Prompts,
    registry: tool::Registry,
    bg_jobs: tools::BackgroundJobManager,
    todo_state: tools::TodoState,
    provider: Option<Box<dyn provider::Provider>>,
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
    sandbox_backend: String,
    #[cfg(feature = "tui")]
    initial_setup: Option<Box<capy_tui::SetupSnapshot>>,
    #[cfg(feature = "mcp")]
    mcp_manager: Option<capy_mcp::McpManager>,
    #[cfg(feature = "codeintel")]
    codeintel: Option<Arc<capy_codeintel::CodeIntel>>,
    #[cfg(feature = "wasm")]
    wasm_manager: Option<capy_wasm::WasmManager>,
}

fn check_strong_isolation_unsupported(
    app_config: &config::AppConfig,
    cli_isolation: Option<config::IsolationMode>,
    is_headless: bool,
) -> anyhow::Result<bool> {
    let explicit = matches!(
        cli_isolation,
        Some(config::IsolationMode::Cow | config::IsolationMode::MicroVm)
    );
    let configured = matches!(
        app_config.sandbox.isolation_mode,
        config::IsolationMode::Cow | config::IsolationMode::MicroVm
    );
    if explicit || (is_headless && configured) {
        return Err(exit::UsageError::new(
            "`--isolation cow|microvm` is currently supported for `/run` sessions \
             (e.g. `capy -p \"/run --isolation microvm ...\"`); use `--isolation sandbox` \
             or `--isolation auto` for interactive or single-turn sessions",
        )
        .into());
    }
    Ok(configured)
}

async fn build_runtime(
    args: &Args,
    cwd_path: PathBuf,
    has_task: bool,
    collect_notices: bool,
    allow_unconfigured_tui: bool,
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
    let needs_first_run_setup = allow_unconfigured_tui && app_config.resolved_model().is_none();
    if !needs_first_run_setup {
        app_config.validate()?;
    }

    let configured_strong_isolation =
        check_strong_isolation_unsupported(&app_config, args.isolation, args.print)?;
    if configured_strong_isolation {
        emit_warning(
            &mut startup_notices,
            format!(
                "[sandbox] isolation_mode = \"{}\" applies to `/run` sessions; standard interactive turns use the OS sandbox",
                app_config.sandbox.isolation_mode
            ),
        );
    }

    if loaded.project_file.is_some() {
        emit_notice(&mut startup_notices, "config: .capy/config.toml".into());
    }
    let features_path = cwd_path.join(capy_harness::features::FEATURES_REL_PATH);
    if !args.print
        && features_path.is_file()
        && let Ok(list) = capy_harness::features::load_features(&features_path)
    {
        let passed = list.features.iter().filter(|f| f.passes()).count();
        let total = list.features.len();
        emit_notice(
            &mut startup_notices,
            format!(
                "project '{}': {passed}/{total} features passing — use /features, /feature [id], or /run",
                list.project
            ),
        );
    }

    let loaded_overlay = match &args.overlay {
        Some(path) => Some((
            path.clone(),
            capy_eval::overlay::TuningOverlay::load(path)
                .map_err(|e| exit::UsageError::new(e.to_string()))?,
        )),
        None => None,
    };

    let timeout_secs = app_config.timeout_secs;
    let mut loaded_prompts = prompts::Prompts::load(config::user_config_dir().as_deref())?;
    if let Some((path, ov)) = &loaded_overlay {
        apply_tuning_overlay(ov, Some(path), &mut loaded_prompts, &mut app_config)?;
    }
    for path in loaded_prompts.overrides() {
        emit_notice(
            &mut startup_notices,
            format!("prompt override: {}", path.display()),
        );
    }

    let sandbox_verbosity = if collect_notices {
        SandboxVerbosity::Silent
    } else if quiet_banners {
        SandboxVerbosity::QuietBanners
    } else {
        SandboxVerbosity::Normal
    };
    let sandbox = init_sandbox_runtime(
        &cwd_path,
        &app_config,
        None,
        args.no_sandbox,
        args.print && !args.dry_run,
        sandbox_verbosity,
    )?;
    let sandbox_backend = sandbox
        .status()
        .startup_line()
        .unwrap_or_else(|| "disabled".into());
    if collect_notices {
        if let Some(line) = sandbox.status().startup_line() {
            startup_notices.push(line);
        }
        for warning in sandbox.status().warnings() {
            startup_notices.push(format!("warning: {warning}"));
        }
    }

    let allow_outside_root =
        args.allow_outside_root || (args.no_sandbox && args.dangerously_allow_all);
    let guard = tools::PathGuard::with_extra_denies(&cwd_path, &app_config.permissions.deny_paths)?
        .with_allow_outside_root(allow_outside_root);

    #[cfg(not(feature = "codeintel"))]
    if matches!(
        args.codeintel,
        Some(CliCodeIntelMode::Treesitter | CliCodeIntelMode::Full)
    ) {
        emit_warning(
            &mut startup_notices,
            "--codeintel requested, but this binary was built without `--features codeintel`"
                .into(),
        );
    }

    #[cfg(feature = "codeintel")]
    let codeintel = if app_config.codeintel.enabled && !(args.print && args.attempts > 1) {
        let mut ci_cfg = app_config.codeintel.clone();
        // Keep the filesystem watcher active whenever not in `--dry-run` so multi-turn
        // headless `-p` sessions stay fresh after `bash`/`run` file edits, creations, or deletes.
        let watch = !args.dry_run;
        if args.dry_run {
            ci_cfg.lsp = false;
        }
        let min_files = ci_cfg.min_files;
        match capy_codeintel::CodeIntel::start_if_eligible(&cwd_path, guard.clone(), ci_cfg, watch)
            .await
        {
            Ok(Some(ci)) => {
                emit_notice(&mut startup_notices, ci.startup_summary());
                Some(ci)
            }
            Ok(None) => {
                emit_notice(
                    &mut startup_notices,
                    format!("codeintel: skipped (< {min_files} source files)"),
                );
                None
            }
            Err(err) => {
                emit_warning(
                    &mut startup_notices,
                    format!("code intelligence unavailable: {err}"),
                );
                None
            }
        }
    } else {
        None
    };

    #[cfg(feature = "codeintel")]
    let post_edit_hook = codeintel.as_ref().map(|ci| ci.post_edit_hook());
    #[cfg(not(feature = "codeintel"))]
    let post_edit_hook: Option<Arc<dyn tool::PostEditHook>> = None;

    let mut registry = tool::Registry::new();
    let bg_jobs = tools::BackgroundJobManager::new();
    let todo_state = register_builtin_tools(
        &mut registry,
        BuiltinToolsConfig {
            guard: &guard,
            prompts: &loaded_prompts,
            timeout_secs,
            sandbox,
            extra_env: &[],
            post_edit: post_edit_hook,
            bg_jobs: Some(bg_jobs.clone()),
        },
        |t| t,
    );
    #[cfg(feature = "codeintel")]
    if let Some(ref ci) = codeintel {
        ci.register_tools(&mut registry, &loaded_prompts, timeout_secs);
    }
    let (loaded_agents, agents_warning) =
        load_agents_with_notice(&app_config, &guard, quiet_warnings);
    if collect_notices && let Some(warn) = agents_warning {
        startup_notices.push(warn);
    }

    let (provider, price) = if needs_first_run_setup {
        (None, None)
    } else {
        let built = build_provider(&app_config, args.dry_run)?;
        let catalog = capy_core::catalog::ModelCatalog::load_best();
        let p = app_config.price_for_with_catalog(app_config.provider, built.model(), &catalog);
        (Some(built), p)
    };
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
    let mcp_manager = if args.print && args.attempts > 1 {
        // Parallel attempts run isolated builtin tools inside throwaway worktrees
        // without host MCP servers.
        None
    } else {
        // Always emit MCP startup warnings to stderr outside the TUI (stderr is separate from
        // JSON stdout, so suppressing them in `--output-format stream-json` would hide failed
        // server connections).
        let (manager, mcp_notices) = connect_mcp_tools(
            &app_config,
            &mut registry,
            quiet_banners,
            collect_notices,
            |t| t,
        )
        .await;
        if collect_notices {
            startup_notices.extend(mcp_notices);
        }
        manager
    };

    #[cfg(not(feature = "mcp"))]
    if let Some(warn) = warn_disabled_mcp(&app_config, collect_notices)
        && collect_notices
    {
        startup_notices.push(warn);
    }

    #[cfg(feature = "wasm")]
    let wasm_manager = if args.print && args.attempts > 1 {
        None
    } else {
        let mut grants = Vec::with_capacity(args.trust_wasm.len());
        for raw in &args.trust_wasm {
            let parsed = capy_wasm::TrustedWasmGrant::parse(raw)
                .map_err(|e| exit::UsageError::new(e.to_string()))?;
            grants.push(parsed);
        }
        match capy_wasm::WasmManager::new(guard.clone(), grants, args.print) {
            Ok(mut manager) => {
                if !collect_notices {
                    let report = manager
                        .sync_registry(&mut registry, |pending| {
                            Box::pin(async move {
                                tokio::task::spawn_blocking(move || {
                                    matches!(
                                        repl::prompt_approval(&pending.prompt, false),
                                        agent::ApprovalDecision::Approve
                                    )
                                })
                                .await
                                .unwrap_or(false)
                            })
                        })
                        .await;
                    for n in report.notices {
                        emit_notice(&mut startup_notices, n);
                    }
                    for w in report.warnings {
                        emit_warning(&mut startup_notices, w);
                    }
                }
                Some(manager)
            }
            Err(err) => {
                emit_warning(
                    &mut startup_notices,
                    format!("failed to initialize WASM tool runtime: {err}"),
                );
                None
            }
        }
    };

    #[cfg(not(feature = "wasm"))]
    if !args.trust_wasm.is_empty() {
        emit_warning(
            &mut startup_notices,
            "this capy binary was built without the `wasm` feature; ignoring --trust-wasm (rebuild with `--features wasm`)".into(),
        );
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
    #[cfg(feature = "codeintel")]
    let repo_map_text = render_clamped_repo_map(codeintel.as_deref(), &app_config);
    #[cfg(not(feature = "codeintel"))]
    let repo_map_text: Option<String> = None;

    let system_prompt = loaded_prompts.system_with_context(
        &cwd_path.display().to_string(),
        loaded_agents.as_ref().map(|a| a.text.as_str()),
        repo_map_text.as_deref(),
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
            && let Some(active_provider) = provider.as_deref()
            && prev_model != active_provider.model()
        {
            emit_notice(
                &mut startup_notices,
                format!(
                    "note: session last used `{prev_model}`, now using `{}`",
                    active_provider.model()
                ),
            );
        }
    }

    let mut messages = vec![message::Message::System(system_prompt.clone())];
    if let Some(ref loaded_session) = resumed {
        messages.extend(loaded_session.messages.iter().cloned());
    }

    let context = build_context_manager(&app_config, &loaded_prompts);

    #[cfg(feature = "tui")]
    let initial_setup = if needs_first_run_setup {
        Some(Box::new(setup::build_setup_snapshot(
            true,
            args.config.as_deref(),
            args.provider.map(Into::into),
            &cwd_path,
            sandbox_backend.clone(),
        )?))
    } else {
        None
    };

    Ok(AppRuntime {
        cwd_path,
        app_config,
        loaded_prompts,
        registry,
        bg_jobs,
        todo_state,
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
        sandbox_backend,
        #[cfg(feature = "tui")]
        initial_setup,
        #[cfg(feature = "mcp")]
        mcp_manager,
        #[cfg(feature = "codeintel")]
        codeintel,
        #[cfg(feature = "wasm")]
        wasm_manager,
    })
}

pub(crate) fn open_session_writer(
    resumed: Option<&session::LoadedSession>,
    cwd: &Path,
    model: &str,
    quiet: bool,
    record_full_requests: bool,
) -> Result<session::SessionWriter, session::SessionError> {
    let writer = match resumed {
        Some(loaded_session) => session::SessionWriter::open_append(loaded_session, model)?,
        None => session::SessionWriter::create(cwd, model)?,
    };
    Ok(writer
        .with_quiet(quiet)
        .with_record_full_requests(record_full_requests))
}

fn build_headless_policy(app: &AppRuntime, allow_writes: bool, allow_all: bool) -> policy::Policy {
    #[cfg_attr(not(feature = "wasm"), allow(unused_mut))]
    let mut policy = policy::Policy::from_config(&app.app_config.permissions)
        .with_headless(true)
        .with_allow_writes(allow_writes || allow_all)
        .with_sandboxed_worktree(allow_all)
        .with_allow_mcp(allow_all);
    #[cfg(feature = "wasm")]
    if let Some(ref wasm_mgr) = app.wasm_manager {
        for full_name in wasm_mgr.cli_trusted_loaded_tools() {
            if !app
                .app_config
                .permissions
                .deny_tools
                .iter()
                .any(|d| d == &full_name)
            {
                policy = policy.with_override(full_name, policy::Decision::Allow);
            }
        }
    }
    policy
}

async fn run_headless(
    app: &mut AppRuntime,
    task: String,
    output_format: headless::OutputFormat,
    allow_writes: bool,
    allow_all: bool,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    let active_provider = app
        .provider
        .as_deref()
        .expect("headless mode validates model before run_headless");
    let mut session = open_session_writer(
        app.resumed.as_ref(),
        &app.cwd_path,
        active_provider.model(),
        app.quiet_warnings,
        app.app_config.checkpoints.record_full_requests,
    )?;
    session.append_or_warn(&session::SessionEvent::UserMessage {
        text: task,
        ts: session::utc_now_rfc3339(),
    });

    let mut policy = build_headless_policy(app, allow_writes, allow_all);
    let rt = agent::Runtime {
        provider: active_provider,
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
        provider: active_provider.name().to_string(),
        model: active_provider.model().to_string(),
    };
    let mut todo_checker = tools::TodoWrapUpChecker::new(app.todo_state.clone());
    let mut cp_hook = capy_replay::AgentCheckpointHook::new(time_travel::checkpoint_manager_for(
        &app.cwd_path,
        &app.app_config,
    ));
    let (outcome, collector) = run_headless_turn(
        rt,
        turn_state,
        &meta,
        HeadlessTurnOptions {
            format: output_format,
            price: app.price,
            stop_flag: None,
            wrap_up_checker: Some(&mut todo_checker),
            checkpoint_hook: Some(&mut cp_hook),
        },
    )
    .await?;
    if !app.quiet_warnings {
        for w in cp_hook.take_warnings() {
            eprintln!(
                "{DIM}{}{RESET}",
                capy_core::text::sanitize_terminal_text(&w)
            );
        }
    }
    emit_headless_json(output_format, meta, &outcome, collector, emitted_json)?;
    match outcome {
        agent::TurnOutcome::Completed(res) => res.map(|()| exit::EXIT_OK).map_err(Into::into),
        agent::TurnOutcome::Cancelled => Ok(exit::EXIT_CANCELLED),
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

    if args.attempts > 1 && !args.print {
        return Err(exit::UsageError::new(
            "--attempts > 1 requires -p / --print (or use `/parallel` inside interactive chat)",
        )
        .into());
    }

    let has_parallel_only_flags = args.concurrency.is_some()
        || args.model_concurrency.is_some()
        || args.check.is_some()
        || args.wait_all
        || args.model_judge
        || args.judge_model.is_some()
        || args.apply
        || args.output_patch.is_some()
        || args.shared_target;
    if args.attempts == 1 && has_parallel_only_flags {
        return Err(exit::UsageError::new(
            "parallel options (--check, --concurrency, --model-concurrency, --wait-all, \
             --model-judge, --judge-model, --apply, --output-patch, --shared-target) \
             require `--attempts > 1`",
        )
        .into());
    }
    if args.attempts > 1 && args.dry_run {
        return Err(
            exit::UsageError::new("--dry-run cannot be combined with --attempts > 1").into(),
        );
    }
    if args.attempts > 1 && !args.trust_wasm.is_empty() {
        return Err(
            exit::UsageError::new("--trust-wasm cannot be combined with --attempts > 1").into(),
        );
    }

    if args.output_format.is_json() && !args.print {
        return Err(exit::UsageError::new(
            "--output-format json and stream-json require -p / --print",
        )
        .into());
    }

    if args.task.is_some() && !args.print {
        return Err(exit::UsageError::new(
            "one-shot prompts require -p / --print (e.g. `capy -p \"your prompt\"`); \
             run `capy` with no arguments for interactive chat",
        )
        .into());
    }

    let has_project_features = cwd_path
        .join(capy_harness::features::FEATURES_REL_PATH)
        .is_file();

    let resolved_task = if args.print {
        Some(resolve_headless_task(
            args.task.clone(),
            std::io::stdin().is_terminal(),
            std::io::stdin(),
        )?)
    } else {
        None
    };

    // Headless slash-command dispatch: `capy -p "/feature F001"`, `capy -p "/run ..."`, etc.
    // Unrecognized `/` prefixes (e.g. `capy -p "/src/main.rs"`) fall through as normal prompts.
    if args.print
        && !args.dry_run
        && let Some(slash) = resolved_task
            .as_deref()
            .and_then(parse_headless_slash_command)
    {
        if args.attempts > 1 {
            return Err(exit::UsageError::new(
                "--attempts > 1 cannot be combined with headless slash commands",
            )
            .into());
        }
        if !args.trust_wasm.is_empty() {
            return Err(exit::UsageError::new(
                "--trust-wasm cannot be combined with headless slash commands",
            )
            .into());
        }
        match slash {
            HeadlessSlashCommand::Attach(raw) => {
                let msg = ide::handle_headless_attach(raw).await?;
                match args.output_format {
                    headless::OutputFormat::Text => println!("{msg}"),
                    headless::OutputFormat::Json => {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "ok": true,
                                "message": msg
                            }))?
                        );
                    }
                    headless::OutputFormat::StreamJson => {
                        println!(
                            "{}",
                            serde_json::to_string(&serde_json::json!({
                                "ok": true,
                                "message": msg
                            }))?
                        );
                    }
                }
                return Ok(exit::EXIT_OK);
            }
            HeadlessSlashCommand::Sessions(raw) => {
                let mut parts = raw.split_whitespace();
                let chain = match (parts.next(), parts.next()) {
                    (Some("chain" | "--chain"), Some(id)) => Some(id),
                    (Some("chain" | "--chain"), None) => {
                        return Err(exit::UsageError::new(
                            "/sessions chain requires a chain ID or prefix",
                        )
                        .into());
                    }
                    (None, _) => None,
                    (Some(other), _) => {
                        return Err(exit::UsageError::new(format!(
                            "unknown /sessions argument `{other}` (expected empty or `chain <ID>`)"
                        ))
                        .into());
                    }
                };
                print_sessions(&cwd_path, chain, args.output_format)?;
                return Ok(exit::EXIT_OK);
            }
            HeadlessSlashCommand::Features => {
                let path = cwd_path.join(capy_harness::features::FEATURES_REL_PATH);
                if !path.is_file() {
                    return Err(exit::UsageError::new(
                        "no .capy/features.json found in this directory",
                    )
                    .into());
                }
                let list = capy_harness::features::load_features(&path)?;
                match args.output_format {
                    headless::OutputFormat::StreamJson => {
                        println!("{}", serde_json::to_string(&list)?);
                    }
                    headless::OutputFormat::Json => {
                        println!("{}", serde_json::to_string_pretty(&list)?);
                    }
                    headless::OutputFormat::Text => {
                        println!("{}", diagnostics::format_features_plain(&list));
                    }
                }
                return Ok(exit::EXIT_OK);
            }
            HeadlessSlashCommand::Plan(_)
            | HeadlessSlashCommand::Feature(_)
            | HeadlessSlashCommand::Run(_)
                if args.dangerously_allow_all =>
            {
                return Err(exit::UsageError::new(
                    "--dangerously-allow-all is only supported for direct headless prompts \
                     (and --attempts); use --allow-writes (or `/run --yolo` with verified isolation) \
                     for project slash commands",
                )
                .into());
            }
            HeadlessSlashCommand::Plan(raw) => {
                if args.output_format.is_json() {
                    return Err(exit::UsageError::new(
                        "/plan does not support --output-format json/stream-json",
                    )
                    .into());
                }
                if !args.trust {
                    return Err(exit::UsageError::new(
                        "/plan in headless (-p) mode requires --trust to approve writing .capy/ files without interactive prompts",
                    )
                    .into());
                }
                let mut force = false;
                let mut no_planner = false;
                let mut goal_parts = Vec::new();
                for tok in raw.split_whitespace() {
                    match tok {
                        "--force" | "-f" => force = true,
                        "--no-planner" => no_planner = true,
                        other if other.starts_with("--") => {
                            return Err(exit::UsageError::new(format!(
                                "unknown /plan option: {other}"
                            ))
                            .into());
                        }
                        _ => goal_parts.push(tok),
                    }
                }
                let goal = goal_parts.join(" ");
                if goal.is_empty() {
                    return Err(exit::UsageError::new(
                        "/plan requires a project goal description (e.g. capy -p --trust \"/plan Build a CLI\")",
                    )
                    .into());
                }
                let plan_cfg = config::load(&cwd_path, args.config.as_deref())?.config;
                check_strong_isolation_unsupported(&plan_cfg, args.isolation, true)?;
                let init_args = project::InitArgs {
                    description: goal,
                    force,
                    provider: args.provider,
                    endpoint: args.endpoint.clone(),
                    model: args.model.clone(),
                    max_turns: args.max_turns,
                    timeout: args.timeout,
                    show_reasoning: args.show_reasoning,
                    config: args.config.clone(),
                    overlay: args.overlay.clone(),
                    allow_writes: args.allow_writes,
                    temperature: args.temperature,
                    no_planner,
                    no_sandbox: args.no_sandbox,
                    codeintel: args.codeintel,
                    auto_approve: true,
                    ..project::InitArgs::default()
                };
                return project::run_init(init_args, &cwd_path).await;
            }
            HeadlessSlashCommand::Feature(raw) => {
                if !has_project_features {
                    return Err(exit::UsageError::new(
                        "no .capy/features.json found in this directory — run /plan <goal> first",
                    )
                    .into());
                }
                let feat_args = parse_feature_slash_args(raw).map_err(exit::UsageError::new)?;
                let loaded = config::load(&cwd_path, args.config.as_deref())?;
                let mut app_config = loaded.config;
                app_config.apply_cli(cli_overrides(&args));
                apply_feature_slash_overrides(&mut app_config, &feat_args);
                *fallback_provider = provider_kind_name(app_config.provider).to_string();
                if let Some(m) = app_config.resolved_model() {
                    *fallback_model = m.to_string();
                }
                app_config.validate()?;
                check_strong_isolation_unsupported(&app_config, args.isolation, true)?;
                let mut loaded_prompts =
                    prompts::Prompts::load(config::user_config_dir().as_deref())?;
                if let Some(path) = &args.overlay {
                    let ov = capy_eval::overlay::TuningOverlay::load(path)
                        .map_err(|e| exit::UsageError::new(e.to_string()))?;
                    apply_tuning_overlay(&ov, Some(path), &mut loaded_prompts, &mut app_config)?;
                }
                let ((gen_provider, gen_role), eval_role_pair) =
                    project::build_feature_roles(&app_config)?;
                return project::run_project_session(
                    &cwd_path,
                    &app_config,
                    &loaded_prompts,
                    (&*gen_provider, &gen_role),
                    eval_role_pair.as_ref().map(|(p, r)| (p.as_ref(), r)),
                    project::ProjectSessionOptions {
                        requested_feature: feat_args.feature_id,
                        trust_override: args.trust,
                        auto_commit: feat_args.auto_commit,
                        allow_writes: args.allow_writes,
                        print: true,
                        output_format: args.output_format,
                        temperature: args.temperature,
                        no_sandbox: args.no_sandbox,
                    },
                    emitted_json,
                )
                .await;
            }
            HeadlessSlashCommand::Run(raw) => {
                if args.output_format.is_json() {
                    return Err(exit::UsageError::new(
                        "/run does not support --output-format json/stream-json",
                    )
                    .into());
                }
                let mut run_args = run::parse_run_slash_args(raw, args.config.clone())
                    .map_err(exit::UsageError::new)?;
                run_args.headless = true;
                if run_args.provider.is_none() {
                    run_args.provider = args.provider;
                }
                if run_args.endpoint.is_none() {
                    run_args.endpoint = args.endpoint.clone();
                }
                if run_args.model.is_none() {
                    run_args.model = args.model.clone();
                }
                if run_args.max_turns.is_none() {
                    run_args.max_turns = args.max_turns;
                }
                if run_args.timeout.is_none() {
                    run_args.timeout = args.timeout;
                }
                if run_args.context_window.is_none() {
                    run_args.context_window = args.context_window;
                }
                if run_args.show_reasoning.is_none() {
                    run_args.show_reasoning = args.show_reasoning;
                }
                if run_args.temperature.is_none() {
                    run_args.temperature = args.temperature;
                }
                run_args.allow_writes |= args.allow_writes;
                run_args.trust |= args.trust;
                run_args.no_sandbox |= args.no_sandbox;
                if run_args.codeintel.is_none() {
                    run_args.codeintel = args.codeintel;
                }
                if run_args.isolation.is_none() {
                    run_args.isolation = args.isolation;
                }
                if run_args.overlay.is_none() {
                    run_args.overlay = args.overlay.clone();
                }
                return run::run_long(run_args, &cwd_path).await;
            }
        }
    }

    let interactive_tty = !args.print && !args.dry_run && std::io::stdin().is_terminal();
    if interactive_tty {
        setup::spawn_daily_catalog_refresh();
    }

    #[cfg(feature = "tui")]
    let use_tui = resolved_task.is_none()
        && !args.no_tui
        && !args.print
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal();
    #[cfg(not(feature = "tui"))]
    let use_tui = false;

    // Plain-terminal first-run wizard when `--no-tui` (or non-TUI build) is launched
    // interactively with no configured model and no `--model` override.
    if !use_tui && interactive_tty && resolved_task.is_none() && args.model.is_none() {
        let preview_cfg = config::load(&cwd_path, args.config.as_deref())?;
        let mut preview = preview_cfg.config;
        preview.apply_cli(cli_overrides(&args));
        if preview.resolved_model().is_none() {
            let saved = setup::run_plain_terminal_setup(
                args.config.as_deref(),
                args.provider.map(Into::into),
                &cwd_path,
            )
            .await?;
            if !saved {
                return Ok(exit::EXIT_OK);
            }
        }
    }

    if args.print && args.attempts > 1 {
        let resolved_check =
            parallel::resolve_check_command(&cwd_path, args.check.as_deref(), args.trust)?;
        if resolved_check.is_none() && !(args.model_judge || args.judge_model.is_some()) {
            return Err(exit::UsageError::new(
                "parallel attempts in headless (-p) mode require `--check <cmd>`, \
                 a trusted `.capy/verify.toml` (pass `--trust`), or `--model-judge`",
            )
            .into());
        }
    }

    let mut app = build_runtime(
        &args,
        cwd_path,
        resolved_task.is_some(),
        use_tui,
        use_tui,
        fallback_provider,
        fallback_model,
    )
    .await?;

    #[cfg(feature = "mcp")]
    let mcp_manager = app.mcp_manager.take();
    #[cfg(feature = "codeintel")]
    let codeintel = app.codeintel.clone();

    // Run inside an async block so `?` never bypasses `mcp_manager.shutdown_all()`.
    let run_result: anyhow::Result<u8> = async {
        match resolved_task {
            Some(task) => {
                if args.dry_run {
                    app.messages.push(message::Message::User(task));
                    let active_provider = app
                        .provider
                        .as_deref()
                        .expect("dry-run requires configured provider");
                    if !app.quiet_banners {
                        eprintln!(
                            "{DIM}→ {} @ {}{RESET}",
                            active_provider.model(),
                            active_provider.endpoint_display()
                        );
                    }
                    let policy =
                        build_headless_policy(&app, args.allow_writes, args.dangerously_allow_all);
                    let specs = app.registry.specs_for_policy(&policy);
                    let payload = active_provider.dry_run_request(&app.messages, &specs);
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                    Ok(exit::EXIT_OK)
                } else if args.attempts > 1 {
                    let active_provider: Arc<dyn provider::Provider> = Arc::from(
                        app.provider
                            .take()
                            .expect("parallel mode requires configured provider"),
                    );
                    let seed_history = std::mem::take(&mut app.messages);
                    parallel::run_headless_parallel(
                        &app.cwd_path,
                        &app.app_config,
                        &app.loaded_prompts,
                        active_provider,
                        app.price,
                        parallel::HeadlessParallelOptions {
                            task,
                            attempts: args.attempts as usize,
                            concurrency: args.concurrency.map(|v| v as usize),
                            model_concurrency: args.model_concurrency.map(|v| v as usize),
                            check: args.check.clone(),
                            diversity: args.diversity,
                            wait_all: args.wait_all,
                            model_judge: args.model_judge || args.judge_model.is_some(),
                            judge_model: args.judge_model.clone(),
                            apply: args.apply,
                            output_patch: args.output_patch.clone(),
                            shared_target: args.shared_target,
                            allow_writes: args.allow_writes,
                            dangerously_allow_all: args.dangerously_allow_all,
                            trust: args.trust,
                            no_sandbox: args.no_sandbox,
                            temperature: args.temperature,
                            output_format: args.output_format,
                            seed_history,
                        },
                        emitted_json,
                    )
                    .await
                } else {
                    app.messages.push(message::Message::User(task.clone()));
                    run_headless(
                        &mut app,
                        task,
                        args.output_format,
                        args.allow_writes,
                        args.dangerously_allow_all,
                        emitted_json,
                    )
                    .await
                }
            }
            None => {
                let session = match (app.resumed.as_ref(), app.provider.as_deref()) {
                    (Some(loaded_session), Some(active_provider)) => Some(
                        session::SessionWriter::open_append(
                            loaded_session,
                            active_provider.model(),
                        )?
                        .with_quiet(use_tui)
                        .with_record_full_requests(app.app_config.checkpoints.record_full_requests),
                    ),
                    _ => None,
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
                        app.provider.take(),
                        &app.cwd_path,
                        state,
                        tui::ReplTuiOptions {
                            app_config: app.app_config,
                            explicit_config_path: args.config.clone(),
                            loaded_prompts: app.loaded_prompts,
                            registry: app.registry,
                            bg_jobs: app.bg_jobs.clone(),
                            allow_writes: args.allow_writes,
                            temperature: args.temperature,
                            price: app.price,
                            ascii: args.ascii,
                            mouse: !args.no_mouse,
                            initial_notices: app.startup_notices,
                            initial_setup: app.initial_setup.take(),
                            sandbox_backend: app.sandbox_backend,
                            cli_no_sandbox: args.no_sandbox,
                            #[cfg(feature = "codeintel")]
                            codeintel: app.codeintel.clone(),
                            #[cfg(feature = "wasm")]
                            wasm_manager: app.wasm_manager.take(),
                        },
                    )
                    .await
                    .map(|()| exit::EXIT_OK);
                }
                let active_provider = app
                    .provider
                    .take()
                    .expect("plain REPL requires configured provider");
                repl::run(
                    repl::ReplRuntime {
                        provider: active_provider,
                        agent_config: app.agent_config,
                        registry: app.registry,
                        bg_jobs: app.bg_jobs.clone(),
                        app_config: app.app_config,
                        loaded_prompts: app.loaded_prompts,
                        explicit_config_path: args.config.clone(),
                        sandbox_backend: app.sandbox_backend,
                        price: app.price,
                        cli_no_sandbox: args.no_sandbox,
                        #[cfg(feature = "codeintel")]
                        codeintel: app.codeintel.clone(),
                        #[cfg(feature = "wasm")]
                        wasm_manager: app.wasm_manager.take(),
                    },
                    &app.cwd_path,
                    state,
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
    #[cfg(feature = "codeintel")]
    if let Some(ci) = codeintel {
        ci.shutdown().await;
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
    fn task_is_optional_and_dry_run_and_trust_require_print() {
        let repl_args = Args::try_parse_from(["capy"]).unwrap();
        assert_eq!(repl_args.task, None);
        assert!(!repl_args.dry_run);
        assert!(!repl_args.print);

        let one_shot = Args::try_parse_from(["capy", "-p", "hi"]).unwrap();
        assert!(one_shot.print);
        assert_eq!(one_shot.task.as_deref(), Some("hi"));

        assert!(Args::try_parse_from(["capy", "-p", "--dry-run", "hi"]).is_ok());
        assert!(Args::try_parse_from(["capy", "--dry-run", "hi"]).is_err());
        assert!(Args::try_parse_from(["capy", "-p", "--trust", "/feature"]).is_ok());
        assert!(Args::try_parse_from(["capy", "--trust"]).is_err());

        assert!(repl_args.trust_wasm.is_empty());
        let wasm_args = Args::try_parse_from([
            "capy",
            "-p",
            "--trust-wasm",
            "word-count=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "hi",
        ])
        .unwrap();
        assert_eq!(wasm_args.trust_wasm.len(), 1);
    }

    #[test]
    fn resume_flags_parse_and_reject_conflicts() {
        let cont = Args::try_parse_from(["capy", "--continue"]).unwrap();
        assert!(cont.r#continue);
        assert_eq!(cont.task, None);

        let cont_task = Args::try_parse_from(["capy", "-p", "-c", "follow up"]).unwrap();
        assert!(cont_task.r#continue);
        assert!(cont_task.print);
        assert_eq!(cont_task.task.as_deref(), Some("follow up"));

        let resume = Args::try_parse_from(["capy", "--resume", "019b"]).unwrap();
        assert_eq!(resume.resume.as_deref(), Some("019b"));
        assert!(!resume.r#continue);

        let resume_task = Args::try_parse_from(["capy", "-p", "--resume", "019b", "next"]).unwrap();
        assert_eq!(resume_task.resume.as_deref(), Some("019b"));
        assert_eq!(resume_task.task.as_deref(), Some("next"));

        assert!(Args::try_parse_from(["capy", "--continue", "--resume", "019b"]).is_err());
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
    fn headless_slash_parser_and_workflow_arg_parsers_work() {
        assert_eq!(
            parse_headless_slash_command("/plan Build a CLI"),
            Some(HeadlessSlashCommand::Plan("Build a CLI"))
        );
        assert_eq!(
            parse_headless_slash_command("/features"),
            Some(HeadlessSlashCommand::Features)
        );
        assert_eq!(
            parse_headless_slash_command("/feature"),
            Some(HeadlessSlashCommand::Feature(""))
        );
        assert_eq!(
            parse_headless_slash_command("/feature F003 --auto-commit --no-evaluator"),
            Some(HeadlessSlashCommand::Feature(
                "F003 --auto-commit --no-evaluator"
            ))
        );
        assert_eq!(
            parse_headless_slash_command("/run resume --force-resume"),
            Some(HeadlessSlashCommand::Run("resume --force-resume"))
        );
        assert_eq!(
            parse_headless_slash_command("/sessions chain abc123"),
            Some(HeadlessSlashCommand::Sessions("chain abc123"))
        );
        // Paths or unknown `/` strings stay normal prompts!
        assert_eq!(parse_headless_slash_command("/src/main.rs"), None);
        assert_eq!(parse_headless_slash_command("/usr/local/bin"), None);
        assert_eq!(parse_headless_slash_command("explain /feature"), None);

        let f_args = parse_feature_slash_args(
            "F002 --auto-commit --no-evaluator --context-strategy reset --max-resets 3",
        )
        .unwrap();
        assert_eq!(f_args.feature_id.as_deref(), Some("F002"));
        assert!(f_args.auto_commit);
        assert!(f_args.no_evaluator);
        assert_eq!(f_args.context_strategy, Some(CliContextStrategy::Reset));
        assert_eq!(f_args.max_resets, Some(3));
        assert!(parse_feature_slash_args("--bogus").is_err());

        let parsed = run::parse_run_slash_args(
            "--max-duration 30m --max-tokens=50000 --context-strategy reset --max-resets 4 --allow-writes Build todo app",
            None,
        )
        .unwrap();
        assert_eq!(parsed.max_duration, Some(Duration::from_secs(1800)));
        assert_eq!(parsed.max_tokens, Some(50_000));
        assert_eq!(parsed.context_strategy, Some(CliContextStrategy::Reset));
        assert_eq!(parsed.max_resets, Some(4));
        assert!(parsed.allow_writes);
        assert_eq!(parsed.goal.as_deref(), Some("Build todo app"));
        assert!(!parsed.resume);

        let resumed = run::parse_run_slash_args("resume --force-resume", None).unwrap();
        assert!(resumed.resume);
        assert!(resumed.force_resume);
        assert!(resumed.goal.is_none());

        assert!(run::parse_run_slash_args("resume build app", None).is_err());
        assert!(run::parse_run_slash_args("--unknown-flag", None).is_err());
    }

    #[test]
    fn per_role_provider_factory_resolves_generator_and_evaluator_from_config() {
        let mut cfg = config::AppConfig {
            model: Some("qwen3:27b".into()),
            ..config::AppConfig::default()
        };
        cfg.roles.evaluator.model = Some("qwen3:70b".into());
        cfg.validate().unwrap();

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
    fn no_sandbox_flag_overrides_config() {
        let top = Args::try_parse_from(["capy", "-p", "--no-sandbox", "hi"]).unwrap();
        assert!(top.no_sandbox);
        let mut cfg = config::AppConfig::default();
        assert!(cfg.sandbox.enabled);
        cfg.apply_cli(cli_overrides(&top));
        assert!(!cfg.sandbox.enabled);
    }

    #[test]
    fn init_sandbox_runtime_respects_no_sandbox_and_config_disabled() {
        let dir = tempfile::TempDir::new().unwrap();
        let cfg = config::AppConfig::default();

        // Explicit `--no-sandbox` succeeds even when fail_closed_on_fallback is true.
        let rt = init_sandbox_runtime(dir.path(), &cfg, None, true, true, SandboxVerbosity::Silent)
            .unwrap();
        assert!(!rt.is_enforcing());
        assert!(matches!(
            rt.status(),
            capy_core::sandbox::SandboxStatus::Disabled { .. }
        ));

        // Explicit `[sandbox] enabled = false` also succeeds with fail_closed_on_fallback = true.
        let mut cfg_off = config::AppConfig::default();
        cfg_off.sandbox.enabled = false;
        let rt2 = init_sandbox_runtime(
            dir.path(),
            &cfg_off,
            None,
            false,
            true,
            SandboxVerbosity::Silent,
        )
        .unwrap();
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
        assert!(
            report_and_check_sandbox_status(&fallback, false, SandboxVerbosity::Silent).is_ok()
        );
        let err =
            report_and_check_sandbox_status(&fallback, true, SandboxVerbosity::Silent).unwrap_err();
        assert!(err.to_string().contains("--no-sandbox"), "{err}");

        let disabled = capy_core::sandbox::SandboxStatus::Disabled {
            reason: "--no-sandbox".into(),
        };
        assert!(report_and_check_sandbox_status(&disabled, true, SandboxVerbosity::Silent).is_ok());

        let active = capy_core::sandbox::SandboxStatus::Active {
            backend: "macOS Seatbelt",
            detail: "network off".into(),
            warnings: vec![],
        };
        assert!(report_and_check_sandbox_status(&active, true, SandboxVerbosity::Silent).is_ok());
    }

    #[test]
    fn tui_flags_parse_on_root() {
        let default_root = Args::try_parse_from(["capy"]).unwrap();
        assert!(!default_root.no_mouse);

        let root = Args::try_parse_from(["capy", "--no-tui", "--ascii", "--mouse"]).unwrap();
        assert!(root.no_tui);
        assert!(root.ascii);
        assert!(root.mouse);

        let no_mouse = Args::try_parse_from(["capy", "--no-mouse"]).unwrap();
        assert!(no_mouse.no_mouse);
    }

    #[test]
    fn strong_isolation_check_rejects_cow_and_microvm_outside_run() {
        let mut cfg = config::AppConfig::default();
        assert!(
            !check_strong_isolation_unsupported(&cfg, None, true).unwrap(),
            "auto mode should be allowed"
        );
        assert!(
            check_strong_isolation_unsupported(&cfg, Some(config::IsolationMode::Cow), true)
                .is_err()
        );
        assert!(
            check_strong_isolation_unsupported(&cfg, Some(config::IsolationMode::MicroVm), false)
                .is_err()
        );
        cfg.sandbox.isolation_mode = config::IsolationMode::MicroVm;
        assert!(
            check_strong_isolation_unsupported(&cfg, None, true).is_err(),
            "headless configured microvm must fail closed outside /run"
        );
        assert!(
            check_strong_isolation_unsupported(&cfg, None, false).unwrap(),
            "interactive configured microvm warns instead of failing"
        );
    }

    #[test]
    fn cli_codeintel_treesitter_and_full_override_min_files_to_zero() {
        let ts = CliCodeIntelMode::Treesitter.to_partial_config();
        assert_eq!(ts.enabled, Some(true));
        assert_eq!(ts.min_files, Some(0));
        assert_eq!(ts.lsp, Some(false));

        let full = CliCodeIntelMode::Full.to_partial_config();
        assert_eq!(full.enabled, Some(true));
        assert_eq!(full.min_files, Some(0));
        assert_eq!(full.lsp, Some(true));

        let off = CliCodeIntelMode::Off.to_partial_config();
        assert_eq!(off.enabled, Some(false));
    }

    #[test]
    fn dangerously_allow_all_requires_print_and_preserves_explicit_denies() {
        assert!(Args::try_parse_from(["capy", "--dangerously-allow-all"]).is_err());
        let parsed = Args::try_parse_from(["capy", "-p", "--dangerously-allow-all", "hi"]).unwrap();
        assert!(parsed.dangerously_allow_all);

        let perms = config::PermissionsConfig {
            deny_tools: vec!["write_file".into(), "mcp__playwright__blocked".into()],
            deny_bash: vec!["rm -rf".into()],
            ..config::PermissionsConfig::default()
        };
        let policy = policy::Policy::from_config(&perms)
            .with_headless(true)
            .with_allow_writes(true)
            .with_sandboxed_worktree(true)
            .with_allow_mcp(true);
        assert_eq!(
            policy.decide(
                "edit_file",
                &serde_json::json!({"path": "a.rs", "old_string": "a", "new_string": "b"})
            ),
            policy::Decision::Allow
        );
        assert_eq!(
            policy.decide("bash", &serde_json::json!({"command": "echo ok"})),
            policy::Decision::Allow
        );
        assert_eq!(
            policy.decide(
                "mcp__playwright__browser_navigate",
                &serde_json::json!({"url": "http://localhost:8080"})
            ),
            policy::Decision::Allow
        );
        assert!(matches!(
            policy.decide("mcp__playwright__blocked", &serde_json::json!({})),
            policy::Decision::Deny(_)
        ));
        assert!(matches!(
            policy.decide(
                "write_file",
                &serde_json::json!({"path": "a.rs", "content": "x"})
            ),
            policy::Decision::Deny(_)
        ));
        assert!(matches!(
            policy.decide("bash", &serde_json::json!({"command": "rm -rf /tmp/x"})),
            policy::Decision::Deny(_)
        ));
    }
}
