use crate::cli::{self, DIM, RED, RESET};
use crate::diagnostics;
use crate::project;
use crate::run;
use crate::time_travel;
use capy_core::agent::{self, ApprovalDecision, TurnOutcome};
use capy_core::catalog::ModelCatalog;
use capy_core::config::{AppConfig, ModelPrice};
use capy_core::context::ContextManager;
use capy_core::message::Message;
use capy_core::policy;
use capy_core::prompts::Prompts;
use capy_core::provider::Provider;
use capy_core::session::{self, SessionEvent, SessionWriter};
use capy_core::text::sanitize_terminal_text;
use capy_core::tool::Registry;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use reedline::{Prompt, PromptEditMode, PromptHistorySearch, Reedline, Signal};
use std::borrow::Cow;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use tokio::sync::mpsc;

struct CapyPrompt {
    label: String,
}

impl CapyPrompt {
    fn from_cwd(cwd: &Path) -> Self {
        Self {
            label: prompt_label(cwd),
        }
    }
}

fn prompt_label(cwd: &Path) -> String {
    let dir = cwd
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .map(Cow::Borrowed)
        .unwrap_or_else(|| cwd.to_string_lossy());
    format!("capy ({dir})> ")
}

impl Prompt for CapyPrompt {
    fn render_prompt_left(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.label)
    }

    fn render_prompt_right(&self) -> Cow<'_, str> {
        Cow::Borrowed("")
    }

    fn render_prompt_indicator(&self, _prompt_mode: PromptEditMode) -> Cow<'_, str> {
        Cow::Borrowed("")
    }

    fn render_prompt_multiline_indicator(&self) -> Cow<'_, str> {
        Cow::Borrowed("... ")
    }

    fn render_prompt_history_search_indicator(
        &self,
        _history_search: PromptHistorySearch,
    ) -> Cow<'_, str> {
        Cow::Borrowed("(search)> ")
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ReplInput<'a> {
    Empty,
    Exit,
    Clear,
    Usage,
    Setup,
    Help(Option<&'a str>),
    Model(&'a str),
    Sessions(&'a str),
    Resume(&'a str),
    Continue,
    Undo(&'a str),
    Redo(&'a str),
    Fork(&'a str),
    Replay(&'a str),
    Checkpoints(&'a str),
    Rename(&'a str),
    Compact,
    Config,
    Doctor,
    Mcp,
    Wasm,
    Sandbox,
    CodeIntel(&'a str),
    Permissions,
    Ide(&'a str),
    Reasoning,
    Plan(&'a str),
    Features,
    Feature(&'a str),
    Run(&'a str),
    Parallel(&'a str),
    Task(&'a str),
}

fn classify_input(line: &str) -> ReplInput<'_> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return ReplInput::Empty;
    }
    let mut parts = trimmed.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let rest = trimmed[cmd.len()..].trim();
    match cmd {
        "/exit" | "/quit" => ReplInput::Exit,
        "/clear" | "/new" => ReplInput::Clear,
        "/usage" => ReplInput::Usage,
        "/setup" => ReplInput::Setup,
        "/help" => ReplInput::Help((!rest.is_empty()).then_some(rest)),
        "/model" => ReplInput::Model(rest),
        "/sessions" => ReplInput::Sessions(rest),
        "/resume" => ReplInput::Resume(rest),
        "/continue" => ReplInput::Continue,
        "/undo" => ReplInput::Undo(rest),
        "/redo" => ReplInput::Redo(rest),
        "/fork" => ReplInput::Fork(rest),
        "/replay" => ReplInput::Replay(rest),
        "/checkpoints" => ReplInput::Checkpoints(rest),
        "/rename" | "/name" => ReplInput::Rename(rest),
        "/compact" => ReplInput::Compact,
        "/config" => ReplInput::Config,
        "/doctor" => ReplInput::Doctor,
        "/mcp" => ReplInput::Mcp,
        "/wasm" => ReplInput::Wasm,
        "/sandbox" => ReplInput::Sandbox,
        "/codeintel" => ReplInput::CodeIntel(rest),
        "/permissions" => ReplInput::Permissions,
        "/ide" => ReplInput::Ide(rest),
        "/reasoning" => ReplInput::Reasoning,
        "/plan" => ReplInput::Plan(rest),
        "/features" => ReplInput::Features,
        "/feature" => ReplInput::Feature(rest),
        "/run" => ReplInput::Run(rest),
        "/parallel" => ReplInput::Parallel(rest),
        _ => ReplInput::Task(trimmed),
    }
}

pub(crate) async fn format_codeintel_command(
    #[cfg(feature = "codeintel")] codeintel: Option<&std::sync::Arc<capy_codeintel::CodeIntel>>,
    #[cfg(feature = "codeintel")] ci_cfg: &capy_core::config::CodeIntelConfig,
    raw_args: &str,
) -> String {
    #[cfg(not(feature = "codeintel"))]
    {
        let _ = raw_args;
        "Code intelligence is disabled in this build (rebuild with `--features codeintel`).".into()
    }
    #[cfg(feature = "codeintel")]
    {
        let Some(ci) = codeintel else {
            if ci_cfg.enabled {
                return format!(
                    "Code intelligence was skipped (repository has fewer than {} supported source files; \
                     set `[codeintel] min_files = 0` or pass `--codeintel treesitter` / `--codeintel full` to force).",
                    ci_cfg.min_files
                );
            }
            return "Code intelligence is disabled (enable `[codeintel] enabled = true` or omit `--codeintel off`)."
                .into();
        };
        let sub = raw_args.trim();
        match sub {
            "" | "status" => ci.format_status(),
            "map" => match ci.render_repo_map_async(Vec::new()).await {
                Some(map) => format!(
                    "Repo map ({} / {} files, ~{} / {} tokens):\n\n{}",
                    map.files_included,
                    map.files_total,
                    map.estimated_tokens,
                    ci.config().repo_map_tokens,
                    map.content
                ),
                None => "Repo map is empty or disabled (`[codeintel] repo_map = false`).".into(),
            },
            other => format!(
                "unknown /codeintel subcommand `{other}` (expected empty, `status`, or `map`)"
            ),
        }
    }
}

// Restores cooked terminal mode on drop, including early returns or panics.
struct RawModeGuard;

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
    }
}

fn key_to_decision(key: KeyEvent, allow_session: bool) -> Option<ApprovalDecision> {
    if key.kind != KeyEventKind::Press {
        return None;
    }
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return match key.code {
            KeyCode::Char('c' | 'C') => Some(ApprovalDecision::Cancel),
            KeyCode::Char('d' | 'D') => Some(ApprovalDecision::Decline),
            _ => None,
        };
    }
    if !(key.modifiers - KeyModifiers::SHIFT).is_empty() {
        return None;
    }
    match key.code {
        KeyCode::Char('y' | 'Y') => Some(ApprovalDecision::Approve),
        KeyCode::Char('a' | 'A') if allow_session => Some(ApprovalDecision::ApproveSession),
        KeyCode::Char('n' | 'N') | KeyCode::Enter | KeyCode::Esc => Some(ApprovalDecision::Decline),
        _ => None,
    }
}

// Single-keypress approval prompt in raw mode so Ctrl-C cancels immediately
// instead of blocking inside std::io::stdin().read_line() after SIGINT is installed.
pub fn prompt_approval(preview: &str, allow_session: bool) -> ApprovalDecision {
    let suffix = if allow_session { "[y/N/a]" } else { "[y/N]" };
    eprint!("{}\nApprove? {suffix} ", cli::format_preview(preview));
    let _ = io::stderr().flush();

    if let Err(e) = enable_raw_mode() {
        eprintln!("\n{DIM}Failed to enter raw mode for approval: {e:#}{RESET}");
        return ApprovalDecision::Decline;
    }
    let guard = RawModeGuard;

    // Discard any type-ahead keys queued before the prompt appeared.
    while event::poll(std::time::Duration::ZERO).unwrap_or(false) {
        if event::read().is_err() {
            break;
        }
    }

    let decision = loop {
        match event::read() {
            Ok(Event::Key(key)) => {
                if let Some(d) = key_to_decision(key, allow_session) {
                    break d;
                }
            }
            Ok(_) => {}
            Err(e) => {
                drop(guard);
                eprintln!("\n{DIM}Failed to read approval input: {e:#}{RESET}");
                return ApprovalDecision::Decline;
            }
        }
    };
    drop(guard);

    match decision {
        ApprovalDecision::Approve => eprintln!("yes"),
        ApprovalDecision::ApproveSession => eprintln!("always"),
        ApprovalDecision::Decline => eprintln!("no"),
        ApprovalDecision::Cancel => eprintln!("^C"),
    }
    decision
}

pub struct ReplState {
    pub policy: policy::Policy,
    pub system_prompt: String,
    pub history: Vec<Message>,
    pub session: Option<SessionWriter>,
    pub context: ContextManager,
}

pub struct ReplRuntime {
    pub provider: Box<dyn Provider>,
    pub agent_config: agent::Config,
    pub registry: Registry,
    pub bg_jobs: capy_tools::BackgroundJobManager,
    pub app_config: AppConfig,
    pub loaded_prompts: Prompts,
    pub explicit_config_path: Option<PathBuf>,
    pub sandbox_backend: String,
    pub price: Option<ModelPrice>,
    pub cli_no_sandbox: bool,
    #[cfg(feature = "codeintel")]
    pub codeintel: Option<std::sync::Arc<capy_codeintel::CodeIntel>>,
    #[cfg(feature = "wasm")]
    pub wasm_manager: Option<capy_wasm::WasmManager>,
}

#[cfg(feature = "wasm")]
async fn sync_wasm_repl(
    manager: &mut Option<capy_wasm::WasmManager>,
    registry: &mut Registry,
    specs: &mut Vec<capy_core::tool::ToolSpec>,
) {
    let Some(mgr) = manager.as_mut() else {
        return;
    };
    let report = mgr
        .sync_registry(registry, |pending| {
            Box::pin(async move {
                tokio::task::spawn_blocking(move || {
                    matches!(
                        prompt_approval(&pending.prompt, false),
                        ApprovalDecision::Approve
                    )
                })
                .await
                .unwrap_or(false)
            })
        })
        .await;
    if report.has_changes() {
        *specs = registry.specs();
    }
    for notice in report.notices {
        eprintln!("{DIM}→ {}{RESET}", sanitize_terminal_text(&notice));
    }
    for warn in report.warnings {
        eprintln!("{DIM}⚠ {}{RESET}", sanitize_terminal_text(&warn));
    }
}

pub async fn run(mut env: ReplRuntime, cwd: &Path, mut state: ReplState) -> anyhow::Result<()> {
    let prompt = CapyPrompt::from_cwd(cwd);
    let mut specs = env.registry.specs();
    let mut show_reasoning = env.app_config.show_reasoning;
    time_travel::spawn_startup_checkpoint_gc(cwd.to_path_buf(), env.app_config.checkpoints);
    let mut last_parallel: Option<crate::parallel::LastParallelRun> = None;

    match &state.session {
        Some(session) => eprintln!(
            "{DIM}→ {} @ {} ({}) · session {} · /help for commands · Ctrl-C cancels · Ctrl-D exits{RESET}",
            env.provider.model(),
            env.provider.endpoint_display(),
            cwd.display(),
            session.short_id()
        ),
        None => eprintln!(
            "{DIM}→ {} @ {} ({}) · /help for commands · Ctrl-C cancels · Ctrl-D exits{RESET}",
            env.provider.model(),
            env.provider.endpoint_display(),
            cwd.display(),
        ),
    }

    let mut line_editor = Reedline::create();

    loop {
        match line_editor.read_line(&prompt) {
            Ok(Signal::CtrlD) => {
                eprintln!();
                break;
            }
            Ok(Signal::CtrlC(_)) => continue,
            Ok(Signal::Success(line)) => match classify_input(&line) {
                ReplInput::Empty => continue,
                ReplInput::Exit => break,
                ReplInput::Clear => {
                    state.history = vec![Message::System(state.system_prompt.clone())];
                    state.policy.clear_session_approvals();
                    last_parallel = None;
                    state.context.invalidate_anchor();
                    state.session = None;
                    eprintln!("{DIM}started a fresh session{RESET}");
                }
                ReplInput::Usage => {
                    let usage = state
                        .session
                        .as_ref()
                        .map(SessionWriter::usage)
                        .unwrap_or_default();
                    let status = state.context.status(&state.history, &specs);
                    eprintln!(
                        "{DIM}{}{RESET}",
                        diagnostics::format_usage_summary(&usage, env.price, &status)
                    );
                }
                ReplInput::Help(_) => {
                    eprintln!(
                        "{DIM}Commands: /setup  /plan <goal> [--force]  /features  /feature [id]  /run [goal|resume]  /model [provider:model] [--global]  /sessions [chain <id>]  /rename <name>  /resume <name-or-id>  /continue  /undo [n] [--steps]  /redo  /fork [session] --at <step>  /replay [session] [--strict]  /checkpoints [list|gc]  /new  /compact  /usage  /config  /doctor  /mcp  /wasm  /sandbox  /codeintel [status|map]  /permissions  /reasoning  /exit{RESET}"
                    );
                }
                ReplInput::Reasoning => {
                    show_reasoning = !show_reasoning;
                    eprintln!(
                        "{DIM}reasoning {}{RESET}",
                        if show_reasoning { "visible" } else { "hidden" }
                    );
                }
                ReplInput::Setup => {
                    match crate::setup::run_plain_terminal_setup(
                        env.explicit_config_path.as_deref(),
                        None,
                        cwd,
                    )
                    .await
                    {
                        Ok(true) => {
                            let reload = (|| -> anyhow::Result<_> {
                                let loaded = capy_core::config::load(
                                    cwd,
                                    env.explicit_config_path.as_deref(),
                                )?;
                                let mut effective = loaded.config;
                                if env.cli_no_sandbox {
                                    effective.sandbox.enabled = false;
                                }
                                effective.validate()?;
                                let new_provider = crate::build_provider(&effective, false)?;
                                let sandbox = crate::init_sandbox_runtime(
                                    cwd,
                                    &effective,
                                    None,
                                    env.cli_no_sandbox,
                                    false,
                                    crate::SandboxVerbosity::Normal,
                                )?;
                                let guard = capy_tools::PathGuard::with_extra_denies(
                                    cwd,
                                    &effective.permissions.deny_paths,
                                )?;
                                Ok((effective, new_provider, sandbox, guard))
                            })();
                            match reload {
                                Ok((effective, new_provider, sandbox, guard)) => {
                                    let catalog = ModelCatalog::load_best();
                                    env.price = effective.price_for_with_catalog(
                                        effective.provider,
                                        new_provider.model(),
                                        &catalog,
                                    );
                                    env.agent_config.max_turns = effective.max_turns;
                                    show_reasoning = effective.show_reasoning;
                                    state.policy.set_rules(effective.permissions.clone());
                                    state.context = crate::build_context_manager(
                                        &effective,
                                        &env.loaded_prompts,
                                    );
                                    env.sandbox_backend = sandbox
                                        .status()
                                        .startup_line()
                                        .unwrap_or_else(|| "disabled".into());
                                    #[cfg(feature = "codeintel")]
                                    {
                                        let ci_needs_rebuild = effective.permissions.deny_paths
                                            != env.app_config.permissions.deny_paths
                                            || effective.codeintel != env.app_config.codeintel;
                                        if ci_needs_rebuild {
                                            if let Some(old_ci) = env.codeintel.take() {
                                                old_ci.shutdown().await;
                                            }
                                            crate::remove_codeintel_tools(&mut env.registry);
                                            if effective.codeintel.enabled
                                                && let Ok(Some(new_ci)) =
                                                    capy_codeintel::CodeIntel::start_if_eligible(
                                                        cwd,
                                                        guard.clone(),
                                                        effective.codeintel.clone(),
                                                        true,
                                                    )
                                                    .await
                                            {
                                                new_ci.register_tools(
                                                    &mut env.registry,
                                                    &env.loaded_prompts,
                                                    effective.timeout_secs,
                                                );
                                                env.codeintel = Some(new_ci);
                                            }
                                        }
                                    }
                                    #[cfg(feature = "codeintel")]
                                    let post_edit =
                                        env.codeintel.as_ref().map(|ci| ci.post_edit_hook());
                                    #[cfg(not(feature = "codeintel"))]
                                    let post_edit = None;
                                    crate::register_builtin_tools(
                                        &mut env.registry,
                                        crate::BuiltinToolsConfig {
                                            guard: &guard,
                                            prompts: &env.loaded_prompts,
                                            timeout_secs: effective.timeout_secs,
                                            sandbox,
                                            extra_env: &[],
                                            post_edit,
                                            bg_jobs: Some(env.bg_jobs.clone()),
                                        },
                                        |t| t,
                                    );
                                    specs = env.registry.specs();
                                    eprintln!(
                                        "{DIM}→ applied live: {} @ {}{RESET}",
                                        sanitize_terminal_text(new_provider.model()),
                                        sanitize_terminal_text(new_provider.endpoint_display())
                                    );
                                    env.provider = new_provider;
                                    env.app_config = effective;
                                }
                                Err(err) => {
                                    eprintln!(
                                        "{DIM}saved, but live reload failed ({err:#}); restart to apply.{RESET}"
                                    );
                                }
                            }
                        }
                        Ok(false) => {
                            eprintln!("{DIM}setup cancelled{RESET}");
                        }
                        Err(err) => {
                            eprintln!("{RED}setup error: {err:#}{RESET}");
                        }
                    }
                }
                ReplInput::Model(raw) => {
                    if raw.is_empty() {
                        eprintln!(
                            "{DIM}active: {}:{} · usage: /model [provider:]<model> [--global]{RESET}",
                            env.app_config.provider.as_str(),
                            env.provider.model()
                        );
                        continue;
                    }
                    let mut global = false;
                    let mut parts = Vec::new();
                    for tok in raw.split_whitespace() {
                        if tok == "--global" || tok == "-g" {
                            global = true;
                        } else {
                            parts.push(tok);
                        }
                    }
                    if parts.is_empty() {
                        eprintln!("{RED}usage: /model [provider:]<model> [--global]{RESET}");
                        continue;
                    }
                    let (target_provider, target_model) =
                        diagnostics::parse_model_spec(&parts.join(" "));
                    let next_kind = target_provider.unwrap_or(env.app_config.provider);
                    let mut candidate = env.app_config.clone();
                    candidate.provider = next_kind;
                    candidate.providers.get_mut(next_kind).model = Some(target_model.clone());
                    match candidate
                        .validate()
                        .map_err(anyhow::Error::from)
                        .and_then(|()| crate::build_provider(&candidate, false))
                    {
                        Ok(new_provider) => {
                            let catalog = ModelCatalog::load_best();
                            env.price = candidate.price_for_with_catalog(
                                candidate.provider,
                                new_provider.model(),
                                &catalog,
                            );
                            state.context =
                                crate::build_context_manager(&candidate, &env.loaded_prompts);
                            state.context.invalidate_anchor();
                            if let Some(s) = state.session.as_mut() {
                                s.append_or_warn(&SessionEvent::SessionResumed {
                                    model: new_provider.model().to_string(),
                                    ts: session::utc_now_rfc3339(),
                                });
                            }
                            let msg = diagnostics::persist_model_switch(
                                cwd,
                                env.explicit_config_path.as_deref(),
                                next_kind,
                                new_provider.model(),
                                global,
                            )
                            .unwrap_or_else(|e| format!("switched (save warning: {e:#})"));
                            env.provider = new_provider;
                            env.app_config = candidate;
                            eprintln!("{DIM}→ {}{RESET}", sanitize_terminal_text(&msg));
                        }
                        Err(err) => eprintln!("{RED}cannot switch model: {err:#}{RESET}"),
                    }
                }
                ReplInput::Sessions(rest) => {
                    let mut args = rest.split_whitespace();
                    if args.next() == Some("chain") {
                        if let Some(cid) = args.next() {
                            match diagnostics::format_session_chain(cwd, cid) {
                                Ok(report) => eprintln!("{DIM}{report}{RESET}"),
                                Err(err) => eprintln!("{RED}{err:#}{RESET}"),
                            }
                        } else {
                            eprintln!("{RED}usage: /sessions chain <id-or-prefix>{RESET}");
                        }
                    } else {
                        match session::list(cwd) {
                            Ok((list, _)) if list.is_empty() => {
                                eprintln!("{DIM}no saved sessions for this project{RESET}");
                            }
                            Ok((list, _)) => {
                                for s in list.iter().take(20) {
                                    let label = s
                                        .name
                                        .as_deref()
                                        .map(|n| format!("[{}]", sanitize_terminal_text(n)))
                                        .or_else(|| {
                                            s.first_prompt.as_deref().map(sanitize_terminal_text)
                                        })
                                        .unwrap_or_else(|| "(empty)".into());
                                    let model =
                                        sanitize_terminal_text(s.model.as_deref().unwrap_or("-"));
                                    let fork_badge = s
                                        .forked_from
                                        .as_ref()
                                        .map(|f| {
                                            format!(
                                                "  [forked from {}@s{}]",
                                                sanitize_terminal_text(session::short_id_str(
                                                    &f.session_id
                                                )),
                                                f.step
                                            )
                                        })
                                        .unwrap_or_default();
                                    eprintln!(
                                        "{DIM}  {}  {:>2}t  {model}{fork_badge}  {label}{RESET}",
                                        session::short_id_str(&s.id),
                                        s.turns,
                                    );
                                }
                            }
                            Err(err) => eprintln!("{RED}{err:#}{RESET}"),
                        }
                    }
                }
                ReplInput::Resume(query) => {
                    if query.is_empty() {
                        eprintln!("{RED}usage: /resume <name-or-id>{RESET}");
                        continue;
                    }
                    let res =
                        session::resolve_id(cwd, query).and_then(|p| session::load_session(&p));
                    apply_repl_resume(
                        res,
                        Vec::new(),
                        &mut state,
                        &mut last_parallel,
                        env.provider.model(),
                        "session",
                        env.app_config.checkpoints.record_full_requests,
                    );
                }
                ReplInput::Continue => match session::find_latest(cwd) {
                    Ok((p, find_warns)) => {
                        let res = session::load_session(&p);
                        apply_repl_resume(
                            res,
                            find_warns,
                            &mut state,
                            &mut last_parallel,
                            env.provider.model(),
                            "latest session",
                            env.app_config.checkpoints.record_full_requests,
                        );
                    }
                    Err(err) => eprintln!("{RED}{err:#}{RESET}"),
                },
                ReplInput::Undo(raw) => {
                    let args = match time_travel::parse_undo_args(raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    let Some(writer) = state.session.as_mut() else {
                        eprintln!("{RED}no active session to undo{RESET}");
                        continue;
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &env.app_config);
                    let path = writer.path().to_path_buf();
                    match capy_replay::plan_undo(&path, args.count, args.granularity, Some(&mgr))
                        .await
                    {
                        Ok(plan) => {
                            if let Some(warn) = plan.warning_message() {
                                eprintln!("{RED}{}{RESET}", sanitize_terminal_text(&warn));
                            }
                            if plan.needs_confirmation()
                                && !args.force
                                && !confirm_repl_action("Proceed with /undo?")
                            {
                                eprintln!("{DIM}undo cancelled{RESET}");
                                continue;
                            }
                            match capy_replay::apply_undo(writer, &plan, Some(&mgr)).await {
                                Ok(applied) => {
                                    state.history = time_travel::rebuild_history_from_loaded(
                                        &state.system_prompt,
                                        &applied.loaded,
                                    );
                                    state.context.invalidate_anchor();
                                    let file_note = if applied.restored_files {
                                        " + restored workspace files"
                                    } else {
                                        ""
                                    };
                                    eprintln!(
                                        "{DIM}→ undone step {} → {}{file_note} (use /redo to re-apply){RESET}",
                                        applied.from_step, applied.to_step
                                    );
                                }
                                Err(err) => eprintln!("{RED}/undo failed: {err:#}{RESET}"),
                            }
                        }
                        Err(err) => eprintln!("{RED}/undo: {err:#}{RESET}"),
                    }
                }
                ReplInput::Redo(raw) => {
                    let args = match time_travel::parse_redo_args(raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    let Some(writer) = state.session.as_mut() else {
                        eprintln!("{RED}no active session to redo{RESET}");
                        continue;
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &env.app_config);
                    let path = writer.path().to_path_buf();
                    match capy_replay::plan_redo(&path, Some(&mgr)).await {
                        Ok(plan) => {
                            if let Some(warn) = plan.warning_message() {
                                eprintln!("{RED}{}{RESET}", sanitize_terminal_text(&warn));
                            }
                            if plan.needs_confirmation()
                                && !args.force
                                && !confirm_repl_action("Proceed with /redo?")
                            {
                                eprintln!("{DIM}redo cancelled{RESET}");
                                continue;
                            }
                            match capy_replay::apply_redo(writer, &plan, Some(&mgr)).await {
                                Ok(applied) => {
                                    state.history = time_travel::rebuild_history_from_loaded(
                                        &state.system_prompt,
                                        &applied.loaded,
                                    );
                                    state.context.invalidate_anchor();
                                    let file_note = if applied.restored_files {
                                        " + restored workspace files"
                                    } else {
                                        ""
                                    };
                                    eprintln!(
                                        "{DIM}→ redone step {} → {}{file_note}{RESET}",
                                        applied.from_step, applied.to_step
                                    );
                                }
                                Err(err) => eprintln!("{RED}/redo failed: {err:#}{RESET}"),
                            }
                        }
                        Err(err) => eprintln!("{RED}/redo: {err:#}{RESET}"),
                    }
                }
                ReplInput::Fork(raw) => {
                    let args = match time_travel::parse_fork_args(raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    let source_path = match time_travel::resolve_target_session_path(
                        cwd,
                        args.session.as_deref(),
                        state.session.as_ref().map(SessionWriter::path),
                        false,
                        "/fork",
                    ) {
                        Ok(p) => p,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    let prepared_model = match args.model.as_deref() {
                        Some(spec) => {
                            match time_travel::prepare_fork_model(&env.app_config, spec) {
                                Ok(pm) => Some(pm),
                                Err(msg) => {
                                    eprintln!("{RED}{msg}{RESET}");
                                    continue;
                                }
                            }
                        }
                        None => None,
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &env.app_config);
                    let data_dir = time_travel::data_dir_or_fallback();
                    match capy_replay::plan_fork(
                        &source_path,
                        args.at_step,
                        args.restore_files,
                        prepared_model.as_ref().map(|pm| pm.model_name.as_str()),
                        Some(&mgr),
                    )
                    .await
                    {
                        Ok(plan) => {
                            if let Some(warn) = plan.warning_message() {
                                eprintln!("{RED}{}{RESET}", sanitize_terminal_text(&warn));
                            }
                            if plan.needs_confirmation()
                                && !args.force
                                && !confirm_repl_action("Proceed with /fork and restore files?")
                            {
                                eprintln!("{DIM}fork cancelled{RESET}");
                                continue;
                            }
                            match capy_replay::apply_fork(&data_dir, cwd, &plan, Some(&mgr)).await {
                                Ok(applied) => {
                                    let new_short = applied.writer.short_id().to_string();
                                    let src_short =
                                        session::short_id_str(&plan.source_session_id).to_string();
                                    state.history = time_travel::rebuild_history_from_loaded(
                                        &state.system_prompt,
                                        &applied.loaded,
                                    );
                                    state.context.invalidate_anchor();
                                    state.session = Some(applied.writer.with_record_full_requests(
                                        env.app_config.checkpoints.record_full_requests,
                                    ));
                                    if let Some(pm) = prepared_model {
                                        env.price = pm.price;
                                        state.context = crate::build_context_manager(
                                            &pm.config,
                                            &env.loaded_prompts,
                                        );
                                        env.provider = pm.provider;
                                        env.app_config = pm.config;
                                    }
                                    let file_note = if applied.restored_files {
                                        " + restored workspace files"
                                    } else {
                                        " (transcript only)"
                                    };
                                    eprintln!(
                                        "{DIM}→ forked {src_short}@s{} → session {new_short}{file_note}{RESET}",
                                        plan.at_step
                                    );
                                }
                                Err(err) => eprintln!("{RED}/fork failed: {err:#}{RESET}"),
                            }
                        }
                        Err(err) => eprintln!("{RED}/fork: {err:#}{RESET}"),
                    }
                }
                ReplInput::Replay(raw) => {
                    let args = match time_travel::parse_replay_args(raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    let target_path = match time_travel::resolve_target_session_path(
                        cwd,
                        args.session.as_deref(),
                        state.session.as_ref().map(SessionWriter::path),
                        true,
                        "/replay",
                    ) {
                        Ok(p) => p,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    match capy_replay::replay_transcript(
                        &target_path,
                        capy_replay::ReplayOptions {
                            strict: args.strict,
                            overrides: capy_replay::ReplayOverrides::default(),
                        },
                    )
                    .await
                    {
                        Ok(report) => {
                            let summary = sanitize_terminal_text(&report.format_summary());
                            if report.matched {
                                eprintln!("{DIM}→ {summary}{RESET}");
                            } else {
                                eprintln!("{RED}{summary}{RESET}");
                            }
                        }
                        Err(err) => eprintln!("{RED}/replay failed: {err:#}{RESET}"),
                    }
                }
                ReplInput::Checkpoints(raw) => {
                    let args = match time_travel::parse_checkpoints_args(
                        raw,
                        env.app_config.checkpoints.ttl_days,
                    ) {
                        Ok(a) => a,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &env.app_config);
                    match args {
                        time_travel::CheckpointsCmdArgs::List { session: filter } => {
                            match time_travel::format_checkpoints_report(
                                cwd,
                                &mgr,
                                state.session.as_ref().map(SessionWriter::path),
                                filter.as_deref(),
                            )
                            .await
                            {
                                Ok(report) => {
                                    eprintln!("{DIM}{}{RESET}", sanitize_terminal_text(&report))
                                }
                                Err(err) => eprintln!("{RED}/checkpoints: {err:#}{RESET}"),
                            }
                        }
                        time_travel::CheckpointsCmdArgs::Gc { older_than } => {
                            match mgr.prune_older_than(older_than).await {
                                Ok(pruned) => eprintln!(
                                    "{DIM}→ {}{RESET}",
                                    time_travel::format_prune_summary(&pruned)
                                ),
                                Err(err) => {
                                    eprintln!("{RED}/checkpoints gc failed: {err:#}{RESET}")
                                }
                            }
                        }
                    }
                }
                ReplInput::Rename(name) => {
                    if name.is_empty() {
                        eprintln!("{RED}usage: /rename <name>{RESET}");
                        continue;
                    }
                    if state.session.is_none() {
                        match SessionWriter::create(cwd, env.provider.model()) {
                            Ok(new_s) => {
                                state.session = Some(new_s.with_record_full_requests(
                                    env.app_config.checkpoints.record_full_requests,
                                ))
                            }
                            Err(err) => {
                                eprintln!("{RED}failed to create session file: {err:#}{RESET}");
                                continue;
                            }
                        }
                    }
                    if let Some(s) = state.session.as_mut() {
                        match s.rename(name) {
                            Ok(cleaned) => {
                                eprintln!(
                                    "{DIM}→ session renamed to \"{}\"{RESET}",
                                    sanitize_terminal_text(&cleaned)
                                );
                            }
                            Err(err) => eprintln!("{RED}{err:#}{RESET}"),
                        }
                    }
                }
                ReplInput::Compact => {
                    match diagnostics::compact_now(
                        &*env.provider,
                        &mut state.context,
                        &mut state.history,
                        state.session.as_mut(),
                        &specs,
                        None,
                    )
                    .await
                    {
                        Ok(msg) => eprintln!("{DIM}→ {msg}{RESET}"),
                        Err(err) => eprintln!("{RED}compact failed: {err:#}{RESET}"),
                    }
                }
                ReplInput::Config => {
                    let report = diagnostics::format_config_report(
                        cwd,
                        env.explicit_config_path.as_deref(),
                        &env.app_config,
                        env.provider.model(),
                        env.provider.endpoint_display(),
                    );
                    eprintln!("{DIM}{report}{RESET}");
                }
                ReplInput::Doctor => {
                    let names = env.registry.names();
                    let mcp_summary = diagnostics::mcp_server_summaries(&env.app_config, &names);
                    let report = diagnostics::run_doctor_report(
                        cwd,
                        env.explicit_config_path.as_deref(),
                        &env.app_config,
                        &env.sandbox_backend,
                        &mcp_summary,
                    )
                    .await;
                    eprintln!("{DIM}{report}{RESET}");
                }
                ReplInput::Mcp => {
                    let names = env.registry.names();
                    eprintln!(
                        "{DIM}{}{RESET}",
                        diagnostics::format_mcp_report(&env.app_config, &names)
                    );
                }
                ReplInput::Wasm => {
                    #[cfg(feature = "wasm")]
                    {
                        sync_wasm_repl(&mut env.wasm_manager, &mut env.registry, &mut specs).await;
                        if let Some(ref mgr) = env.wasm_manager {
                            eprintln!(
                                "{DIM}{}{RESET}",
                                sanitize_terminal_text(&mgr.format_status_report())
                            );
                        } else {
                            eprintln!("{DIM}WASM tool runtime unavailable{RESET}");
                        }
                    }
                    #[cfg(not(feature = "wasm"))]
                    {
                        eprintln!(
                            "{DIM}WASM tools disabled (rebuild with `--features wasm`){RESET}"
                        );
                    }
                }
                ReplInput::Sandbox => {
                    eprintln!(
                        "{DIM}{}{RESET}",
                        diagnostics::format_sandbox_report(&env.app_config, &env.sandbox_backend)
                    );
                }
                ReplInput::CodeIntel(args) => {
                    let report = format_codeintel_command(
                        #[cfg(feature = "codeintel")]
                        env.codeintel.as_ref(),
                        #[cfg(feature = "codeintel")]
                        &env.app_config.codeintel,
                        args,
                    )
                    .await;
                    eprintln!("{DIM}{}{RESET}", sanitize_terminal_text(&report));
                }
                ReplInput::Permissions => {
                    eprintln!(
                        "{DIM}{}{RESET}",
                        diagnostics::format_permissions_report(&state.policy)
                    );
                }
                ReplInput::Ide(raw) => {
                    match crate::ide::handle_ide_slash_command(raw, cwd, None, None, false) {
                        Ok(outcome) => eprintln!("{DIM}{}{RESET}", outcome.message),
                        Err(err) => eprintln!("{RED}{err:#}{RESET}"),
                    }
                }
                ReplInput::Plan(raw) => {
                    let mut force = false;
                    let mut goal_parts = Vec::new();
                    for tok in raw.split_whitespace() {
                        if tok == "--force" || tok == "-f" {
                            force = true;
                        } else {
                            goal_parts.push(tok);
                        }
                    }
                    let goal = goal_parts.join(" ");
                    if goal.is_empty() {
                        eprintln!("{RED}usage: /plan <goal> [--force]{RESET}");
                        continue;
                    }
                    let init_args = project::InitArgs {
                        description: goal,
                        force,
                        provider: Some(env.app_config.provider.into()),
                        endpoint: Some(env.app_config.resolved_endpoint().to_string()),
                        model: env.app_config.resolved_model().map(ToString::to_string),
                        max_turns: Some(env.app_config.max_turns),
                        timeout: Some(env.app_config.timeout_secs),
                        show_reasoning: Some(show_reasoning),
                        config: env.explicit_config_path.clone(),
                        allow_writes: state.policy.allow_writes(),
                        temperature: env.agent_config.temperature,
                        no_planner: !env.app_config.v2.use_planner,
                        no_sandbox: !env.app_config.sandbox.enabled,
                        codeintel: None,
                        auto_approve: false,
                        ..project::InitArgs::default()
                    };
                    if let Err(err) = project::run_init(init_args, cwd).await {
                        eprintln!("{RED}/plan error: {err:#}{RESET}");
                    }
                }
                ReplInput::Features => {
                    let path = cwd.join(capy_harness::features::FEATURES_REL_PATH);
                    if !path.is_file() {
                        eprintln!(
                            "{RED}no .capy/features.json found — run /plan <goal> first{RESET}"
                        );
                        continue;
                    }
                    match capy_harness::features::load_features(&path) {
                        Ok(list) => {
                            eprintln!("{DIM}{}{RESET}", diagnostics::format_features_plain(&list));
                        }
                        Err(err) => eprintln!("{RED}{err:#}{RESET}"),
                    }
                }
                ReplInput::Feature(raw) => {
                    let feat_args = match crate::parse_feature_slash_args(raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            eprintln!("{RED}{msg}{RESET}");
                            continue;
                        }
                    };
                    let mut feature_cfg = env.app_config.clone();
                    crate::apply_feature_slash_overrides(&mut feature_cfg, &feat_args);
                    match project::build_feature_roles(&feature_cfg) {
                        Ok(((gen_p, gen_r), eval_pair)) => {
                            let mut emitted = false;
                            if let Err(err) = project::run_project_session(
                                cwd,
                                &feature_cfg,
                                &env.loaded_prompts,
                                (&*gen_p, &gen_r),
                                eval_pair.as_ref().map(|(p, r)| (p.as_ref(), r)),
                                project::ProjectSessionOptions {
                                    requested_feature: feat_args.feature_id,
                                    trust_override: false,
                                    auto_commit: feat_args.auto_commit,
                                    allow_writes: state.policy.allow_writes(),
                                    print: false,
                                    output_format: crate::headless::OutputFormat::Text,
                                    temperature: env.agent_config.temperature,
                                    no_sandbox: !feature_cfg.sandbox.enabled,
                                },
                                &mut emitted,
                            )
                            .await
                            {
                                eprintln!("{RED}/feature error: {err:#}{RESET}");
                            }
                        }
                        Err(err) => eprintln!("{RED}/feature error: {err:#}{RESET}"),
                    }
                }
                ReplInput::Run(raw) => {
                    match run::parse_run_slash_args(raw, env.explicit_config_path.clone()) {
                        Ok(mut run_args) => {
                            run::apply_session_defaults_to_run_args(
                                &mut run_args,
                                &env.app_config,
                                state.policy.allow_writes(),
                                env.agent_config.temperature,
                                Some(show_reasoning),
                            );
                            if let Err(err) = run::run_long(run_args, cwd).await {
                                eprintln!("{RED}/run error: {err:#}{RESET}");
                            }
                        }
                        Err(msg) => eprintln!("{RED}{msg}{RESET}"),
                    }
                }
                ReplInput::Parallel(raw) => match crate::parallel::parse_parallel_slash_args(raw) {
                    Ok(parsed) => {
                        if state.session.is_none()
                            && parsed.diff_attempt.is_none()
                            && parsed.apply_attempt.is_none()
                            && let Ok(new_session) =
                                SessionWriter::create(cwd, env.provider.model())
                        {
                            eprintln!("{DIM}→ session {}{RESET}", new_session.short_id());
                            state.session = Some(new_session.with_record_full_requests(
                                env.app_config.checkpoints.record_full_requests,
                            ));
                        }
                        match crate::build_provider(&env.app_config, false) {
                            Ok(fresh_prov) => {
                                let shared_prov: std::sync::Arc<dyn Provider> =
                                    std::sync::Arc::from(fresh_prov);
                                if let Err(err) = crate::parallel::run_repl_parallel(
                                    crate::parallel::ReplParallelContext {
                                        cwd,
                                        app_config: &env.app_config,
                                        loaded_prompts: &env.loaded_prompts,
                                        provider: shared_prov,
                                        price: env.price,
                                        allow_writes: state.policy.allow_writes(),
                                        no_sandbox: env.cli_no_sandbox,
                                        temperature: env.agent_config.temperature,
                                    },
                                    parsed,
                                    &mut state.history,
                                    state.session.as_mut(),
                                    &mut last_parallel,
                                )
                                .await
                                {
                                    eprintln!(
                                        "{RED}/parallel error: {}{RESET}",
                                        sanitize_terminal_text(&format!("{err:#}"))
                                    );
                                }
                            }
                            Err(err) => eprintln!(
                                "{RED}/parallel error: {}{RESET}",
                                sanitize_terminal_text(&format!("{err:#}"))
                            ),
                        }
                    }
                    Err(msg) => eprintln!("{RED}{}{RESET}", sanitize_terminal_text(&msg)),
                },
                ReplInput::Task(task) => {
                    #[cfg(feature = "wasm")]
                    sync_wasm_repl(&mut env.wasm_manager, &mut env.registry, &mut specs).await;

                    if state.session.is_none() {
                        match SessionWriter::create(cwd, env.provider.model()) {
                            Ok(new_session) => {
                                eprintln!("{DIM}→ session {}{RESET}", new_session.short_id());
                                state.session = Some(new_session.with_record_full_requests(
                                    env.app_config.checkpoints.record_full_requests,
                                ));
                            }
                            Err(err) => {
                                eprintln!(
                                    "{DIM}warning: couldn't start session file: {err}{RESET}"
                                );
                            }
                        }
                    }
                    state.history.push(Message::User(task.to_string()));
                    if let Some(session) = state.session.as_mut() {
                        session.append_or_warn(&SessionEvent::UserMessage {
                            text: task.to_string(),
                            ts: session::utc_now_rfc3339(),
                        });
                    }
                    let (tx, rx) = mpsc::channel(64);
                    let rt = agent::Runtime {
                        provider: &*env.provider,
                        config: &env.agent_config,
                        registry: &env.registry,
                    };
                    let turn_state = agent::TurnState {
                        policy: &mut state.policy,
                        history: &mut state.history,
                        session: state.session.as_mut(),
                        context: &mut state.context,
                    };
                    let mut cp_hook = capy_replay::AgentCheckpointHook::new(
                        time_travel::checkpoint_manager_for(cwd, &env.app_config),
                    );
                    let hooks = agent::TurnHooks {
                        checkpoint_hook: Some(&mut cp_hook),
                        ..agent::TurnHooks::default()
                    };
                    let (outcome, render_res) = tokio::join!(
                        agent::run_cancellable_with_hooks(
                            rt,
                            turn_state,
                            tx,
                            tokio::signal::ctrl_c(),
                            hooks,
                        ),
                        cli::render_events(rx, show_reasoning, env.price, prompt_approval),
                    );
                    for w in cp_hook.take_warnings() {
                        eprintln!("{DIM}{}{RESET}", sanitize_terminal_text(&w));
                    }
                    if let Err(e) = render_res {
                        eprintln!("\n{RED}output error: {e:#}{RESET}");
                    }
                    match outcome {
                        TurnOutcome::Completed(Ok(())) => {}
                        TurnOutcome::Cancelled => eprintln!("\n{DIM}[cancelled]{RESET}"),
                        TurnOutcome::ResetForced { reason } => {
                            eprintln!("\n{DIM}[reset forced: {reason}]{RESET}")
                        }
                        TurnOutcome::EarlyWrapUp { attempts } => {
                            eprintln!("\n{DIM}[early wrap-up after {attempts} attempt(s)]{RESET}")
                        }
                        TurnOutcome::Completed(Err(e)) => {
                            eprintln!("\n{RED}error: {:#}{RESET}", anyhow::Error::from(e));
                        }
                    }
                }
            },
            Ok(_) => continue,
            Err(e) => return Err(e.into()),
        }
    }
    #[cfg(feature = "codeintel")]
    if let Some(ci) = env.codeintel.take() {
        ci.shutdown().await;
    }
    if let Some(session) = state.session.as_ref()
        && session.usage().model_calls > 0
    {
        eprintln!(
            "{DIM}{}{RESET}",
            session.usage().format_with_price(env.price)
        );
    }
    Ok(())
}

fn confirm_repl_action(prompt: &str) -> bool {
    eprint!("{prompt} [y/N] ");
    let _ = io::stderr().flush();
    let mut buf = String::new();
    if io::stdin().read_line(&mut buf).is_err() {
        return false;
    }
    matches!(buf.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

fn apply_repl_resume(
    loaded: Result<session::LoadedSession, session::SessionError>,
    extra_warnings: Vec<String>,
    state: &mut ReplState,
    last_parallel: &mut Option<crate::parallel::LastParallelRun>,
    active_model: &str,
    label: &str,
    record_full_requests: bool,
) {
    match loaded {
        Ok(loaded) => match SessionWriter::open_append(&loaded, active_model) {
            Ok(writer) => {
                let short = writer.short_id().to_string();
                state.history =
                    time_travel::rebuild_history_from_loaded(&state.system_prompt, &loaded);
                state.policy.clear_session_approvals();
                *last_parallel = None;
                state.context.invalidate_anchor();
                state.session = Some(writer.with_record_full_requests(record_full_requests));
                eprintln!(
                    "{DIM}→ resumed {label} {short} ({} messages){RESET}",
                    loaded.messages.len()
                );
                for w in extra_warnings.into_iter().chain(loaded.warnings) {
                    eprintln!("{DIM}warning: {}{RESET}", sanitize_terminal_text(&w));
                }
            }
            Err(err) => eprintln!("{RED}{err:#}{RESET}"),
        },
        Err(err) => eprintln!("{RED}{err:#}{RESET}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_shows_project_folder_basename() {
        assert_eq!(
            prompt_label(Path::new("/Users/wltu/workspace/agent-capy")),
            "capy (agent-capy)> "
        );
        assert_eq!(prompt_label(Path::new("/")), "capy (/)> ");
        assert_eq!(
            CapyPrompt::from_cwd(Path::new("/tmp/tally")).render_prompt_left(),
            "capy (tally)> "
        );
    }

    #[test]
    fn classifies_repl_inputs() {
        assert_eq!(classify_input(""), ReplInput::Empty);
        assert_eq!(classify_input("   \t "), ReplInput::Empty);
        assert_eq!(classify_input("/exit"), ReplInput::Exit);
        assert_eq!(classify_input(" /quit "), ReplInput::Exit);
        assert_eq!(classify_input("/clear"), ReplInput::Clear);
        assert_eq!(classify_input("/new"), ReplInput::Clear);
        assert_eq!(classify_input("/usage"), ReplInput::Usage);
        assert_eq!(classify_input("/setup"), ReplInput::Setup);
        assert_eq!(classify_input("/model gpt-4o"), ReplInput::Model("gpt-4o"));
        assert_eq!(
            classify_input("/sessions chain abc"),
            ReplInput::Sessions("chain abc")
        );
        assert_eq!(classify_input("/resume auth"), ReplInput::Resume("auth"));
        assert_eq!(classify_input("/continue"), ReplInput::Continue);
        assert_eq!(classify_input("/rename fix"), ReplInput::Rename("fix"));
        assert_eq!(classify_input("/compact"), ReplInput::Compact);
        assert_eq!(classify_input("/config"), ReplInput::Config);
        assert_eq!(classify_input("/doctor"), ReplInput::Doctor);
        assert_eq!(classify_input("/mcp"), ReplInput::Mcp);
        assert_eq!(classify_input("/wasm"), ReplInput::Wasm);
        assert_eq!(classify_input("/sandbox"), ReplInput::Sandbox);
        assert_eq!(classify_input("/codeintel"), ReplInput::CodeIntel(""));
        assert_eq!(
            classify_input("/codeintel map"),
            ReplInput::CodeIntel("map")
        );
        assert_eq!(classify_input("/permissions"), ReplInput::Permissions);
        assert_eq!(classify_input("/reasoning"), ReplInput::Reasoning);
        assert_eq!(
            classify_input("/plan Build CLI"),
            ReplInput::Plan("Build CLI")
        );
        assert_eq!(classify_input("/features"), ReplInput::Features);
        assert_eq!(
            classify_input("/feature F001 --auto-commit"),
            ReplInput::Feature("F001 --auto-commit")
        );
        assert_eq!(classify_input("/run --trust"), ReplInput::Run("--trust"));
        assert_eq!(
            classify_input("  read Cargo.toml  "),
            ReplInput::Task("read Cargo.toml")
        );
    }

    #[test]
    fn maps_approval_keys_properly() {
        let press = |code, modifiers| KeyEvent::new(code, modifiers);
        let release =
            |code| KeyEvent::new_with_kind(code, KeyModifiers::NONE, KeyEventKind::Release);

        assert_eq!(
            key_to_decision(press(KeyCode::Char('y'), KeyModifiers::NONE), true),
            Some(ApprovalDecision::Approve)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('Y'), KeyModifiers::SHIFT), false),
            Some(ApprovalDecision::Approve)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('a'), KeyModifiers::NONE), true),
            Some(ApprovalDecision::ApproveSession)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('A'), KeyModifiers::SHIFT), true),
            Some(ApprovalDecision::ApproveSession)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('a'), KeyModifiers::NONE), false),
            None
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('n'), KeyModifiers::NONE), true),
            Some(ApprovalDecision::Decline)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Enter, KeyModifiers::NONE), true),
            Some(ApprovalDecision::Decline)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Esc, KeyModifiers::NONE), true),
            Some(ApprovalDecision::Decline)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('c'), KeyModifiers::CONTROL), true),
            Some(ApprovalDecision::Cancel)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('d'), KeyModifiers::CONTROL), true),
            Some(ApprovalDecision::Decline)
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('x'), KeyModifiers::NONE), true),
            None
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('y'), KeyModifiers::ALT), true),
            None
        );
        assert_eq!(
            key_to_decision(press(KeyCode::Char('y'), KeyModifiers::SUPER), true),
            None
        );
        assert_eq!(key_to_decision(release(KeyCode::Char('y')), true), None);
    }
}
