use crate::cli::{DIM, RESET};
use crate::diagnostics;
use crate::exit;
use crate::project;
use crate::repl;
use crate::run;
use crate::setup;
use crate::time_travel;
use capy_core::agent::{self, TurnOutcome};
use capy_core::catalog::ModelCatalog;
use capy_core::config::{self, AppConfig, ModelPrice};
use capy_core::config_store::save_user_config;
use capy_core::message::Message;
use capy_core::project_prefs::{self, ProjectPrefs};
use capy_core::prompts::Prompts;
use capy_core::provider::Provider;
use capy_core::session::{self, SessionEvent, SessionWriter};
use capy_core::tool::{Registry, ToolSpec};
use capy_providers::discovery;
use capy_tui::{
    ContextMeter, DriverEvent, FeatureBoardItem, HistorySeed, ProbeApiKey, SetupSnapshot,
    TuiChannels, TuiConfig, UiCommand, UiMode, init_file_logging, run_tui, should_use_ascii,
};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinSet;

pub struct ReplTuiOptions {
    pub app_config: AppConfig,
    pub explicit_config_path: Option<PathBuf>,
    pub loaded_prompts: Prompts,
    pub registry: Registry,
    pub bg_jobs: capy_tools::BackgroundJobManager,
    pub allow_writes: bool,
    pub temperature: Option<f32>,
    pub price: Option<ModelPrice>,
    pub ascii: bool,
    pub mouse: bool,
    pub initial_notices: Vec<String>,
    pub initial_setup: Option<Box<SetupSnapshot>>,
    pub sandbox_backend: String,
    pub cli_no_sandbox: bool,
    #[cfg(feature = "codeintel")]
    pub codeintel: Option<Arc<capy_codeintel::CodeIntel>>,
    #[cfg(feature = "wasm")]
    pub wasm_manager: Option<capy_wasm::WasmManager>,
}

#[cfg(feature = "wasm")]
async fn sync_wasm_tui(
    manager: &mut Option<capy_wasm::WasmManager>,
    registry: &mut Registry,
    specs: &mut Vec<ToolSpec>,
    agent_tx: &mpsc::Sender<agent::AgentEvent>,
    driver_tx: &mpsc::Sender<DriverEvent>,
) {
    let Some(mgr) = manager.as_mut() else {
        return;
    };
    let report = mgr
        .sync_registry(registry, |pending| {
            let tx = agent_tx.clone();
            Box::pin(async move {
                let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
                if tx
                    .send(agent::AgentEvent::ApprovalNeeded {
                        tool: pending.full_name,
                        preview: pending.prompt,
                        allow_session: false,
                        respond: resp_tx,
                    })
                    .await
                    .is_err()
                {
                    return false;
                }
                matches!(resp_rx.await, Ok(agent::ApprovalDecision::Approve))
            })
        })
        .await;
    if report.has_changes() {
        *specs = registry.specs();
    }
    for notice in report.notices {
        let _ = driver_tx.send(DriverEvent::Notice(notice)).await;
    }
    for warn in report.warnings {
        let _ = driver_tx
            .send(DriverEvent::Notice(format!("warning: {warn}")))
            .await;
    }
}

fn context_meter(state: &repl::ReplState, specs: &[ToolSpec]) -> ContextMeter {
    let status = state.context.status(&state.history, specs);
    ContextMeter {
        estimated_tokens: status.estimated_tokens,
        threshold_tokens: status.threshold_tokens,
        context_window: status.context_window,
    }
}

fn spawn_setup_discovery(
    bg_tasks: &mut JoinSet<()>,
    tx: mpsc::Sender<DriverEvent>,
    kind: config::ProviderKind,
    endpoint: String,
    ollama_ep: String,
) {
    bg_tasks.spawn(async move {
        let result = setup::discover_models_for_setup(
            config::ProviderKind::Ollama,
            &ollama_ep,
            &ProbeApiKey::Stored,
        )
        .await;
        let _ = tx
            .send(DriverEvent::ModelsDiscovered {
                provider: config::ProviderKind::Ollama,
                result,
            })
            .await;
        if kind != config::ProviderKind::Ollama {
            let result =
                setup::discover_models_for_setup(kind, &endpoint, &ProbeApiKey::Stored).await;
            let _ = tx
                .send(DriverEvent::ModelsDiscovered {
                    provider: kind,
                    result,
                })
                .await;
        }
    });
}

/// Polls `fut` alongside `cmd_rx`, signaling `cancel` on CancelTurn/Quit/ForceStop/EOF.
/// Guards `cmd_rx.recv()` with `if cmd_open` so dropping `cmd_tx` never spins the CPU.
async fn run_cancellable_with_cmds<F, T>(
    fut: F,
    cmd_rx: &mut mpsc::Receiver<UiCommand>,
    cancel: &Notify,
    quit_requested: &mut bool,
) -> T
where
    F: Future<Output = T>,
{
    let mut fut = std::pin::pin!(fut);
    let mut cmd_open = true;
    loop {
        tokio::select! {
            res = &mut fut => return res,
            maybe_cmd = cmd_rx.recv(), if cmd_open => {
                match maybe_cmd {
                    Some(UiCommand::CancelTurn) => {
                        cancel.notify_one();
                    }
                    Some(UiCommand::Quit | UiCommand::ForceStop) => {
                        *quit_requested = true;
                        cancel.notify_one();
                    }
                    None => {
                        cmd_open = false;
                        *quit_requested = true;
                        cancel.notify_one();
                    }
                    Some(_) => {}
                }
            }
        }
    }
}

struct ResumeSessionOpts<'a> {
    label: &'a str,
    extra_warnings: Vec<String>,
    record_full_requests: bool,
}

async fn load_and_open_session(
    loaded: Result<session::LoadedSession, session::SessionError>,
    opts: ResumeSessionOpts<'_>,
    provider: Option<&dyn Provider>,
    state: &mut repl::ReplState,
    last_parallel: &mut Option<crate::parallel::LastParallelRun>,
    specs: &[ToolSpec],
    driver_tx: &mpsc::Sender<DriverEvent>,
) {
    match loaded {
        Ok(loaded_session) => {
            let active_model = provider
                .map(|p| p.model().to_string())
                .unwrap_or_else(|| loaded_session.model.clone().unwrap_or_default());
            match SessionWriter::open_append(&loaded_session, &active_model) {
                Ok(writer) => {
                    let short = writer.short_id().to_string();
                    let name = writer.name().map(ToString::to_string);
                    let usage = writer.usage();
                    let msgs = time_travel::rebuild_history_from_loaded(
                        &state.system_prompt,
                        &loaded_session,
                    );
                    let seeds = history_seeds(&msgs);
                    state.history = msgs;
                    state.policy.clear_session_approvals();
                    *last_parallel = None;
                    state.context.invalidate_anchor();
                    state.session = Some(
                        writer
                            .with_quiet(true)
                            .with_record_full_requests(opts.record_full_requests),
                    );
                    let meter = context_meter(state, specs);
                    let mut notices = vec![format!(
                        "resumed {} {}{} ({} message(s))",
                        opts.label,
                        short,
                        name.as_deref()
                            .map(|n| format!(" \"{n}\""))
                            .unwrap_or_default(),
                        loaded_session.messages.len()
                    )];
                    for w in opts
                        .extra_warnings
                        .into_iter()
                        .chain(loaded_session.warnings)
                    {
                        notices.push(format!("warning: {w}"));
                    }
                    let _ = driver_tx
                        .send(DriverEvent::SessionLoaded {
                            short_id: short,
                            name,
                            history: seeds,
                            context: meter,
                            prompt_tokens: usage.prompt_tokens,
                            completion_tokens: usage.completion_tokens,
                            model_calls: usage.model_calls,
                            notices,
                        })
                        .await;
                }
                Err(err) => {
                    let _ = driver_tx
                        .send(DriverEvent::Error(format!(
                            "failed to open {}: {err:#}",
                            opts.label
                        )))
                        .await;
                }
            }
        }
        Err(err) => {
            let _ = driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
        }
    }
}

pub fn init_tui_logging() {
    let log_dir = config::user_data_dir()
        .unwrap_or_else(|| std::env::temp_dir().join("capy"))
        .join("logs");
    let _ = init_file_logging(&log_dir);
}

fn cwd_label(cwd: &Path) -> String {
    cwd.file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| cwd.display().to_string())
}

fn history_seeds(messages: &[Message]) -> Vec<HistorySeed> {
    let mut seeds = Vec::new();
    for msg in messages {
        match msg {
            Message::User(text) => seeds.push(HistorySeed::User(text.clone())),
            Message::Assistant {
                text: Some(text), ..
            } if !text.trim().is_empty() => seeds.push(HistorySeed::Assistant(text.clone())),
            _ => {}
        }
    }
    seeds
}

pub async fn run_repl_tui(
    mut provider: Option<Box<dyn Provider>>,
    cwd: &Path,
    mut state: repl::ReplState,
    mut opts: ReplTuiOptions,
) -> anyhow::Result<()> {
    init_tui_logging();

    let mut specs = opts.registry.specs();
    let initial_context = Some(context_meter(&state, &specs));

    let initial_setup_provider = opts
        .initial_setup
        .as_ref()
        .map(|s| (s.config.provider, s.config.resolved_endpoint().to_string()));

    let tui_config = TuiConfig {
        mode: UiMode::Repl,
        model: provider
            .as_ref()
            .map(|p| p.model().to_string())
            .unwrap_or_else(|| "(unconfigured)".into()),
        endpoint: provider
            .as_ref()
            .map(|p| p.endpoint_display().to_string())
            .unwrap_or_default(),
        cwd_label: cwd_label(cwd),
        session_short_id: state.session.as_ref().map(|s| s.short_id().to_string()),
        session_name: state
            .session
            .as_ref()
            .and_then(|s| s.name().map(ToString::to_string)),
        show_reasoning: opts.app_config.show_reasoning,
        price: opts.price,
        ascii_only: should_use_ascii(opts.ascii),
        mouse_capture: opts.mouse,
        theme: opts.app_config.theme,
        theme_colors: opts.app_config.theme_colors.clone(),
        initial_notices: std::mem::take(&mut opts.initial_notices),
        initial_history: history_seeds(&state.history),
        initial_context,
        initial_setup: opts.initial_setup.take(),
    };

    let (agent_tx, agent_rx) = mpsc::channel(128);
    let (driver_tx, driver_rx) = mpsc::channel(64);
    let (cmd_tx, mut cmd_rx) = mpsc::channel(32);

    let initial_ollama_ep = opts
        .app_config
        .resolved_endpoint_for(config::ProviderKind::Ollama)
        .to_string();

    let channels = TuiChannels {
        agent_rx,
        driver_rx,
        cmd_tx,
    };

    let mut price = opts.price;
    let mut agent_config = agent::Config {
        max_turns: opts.app_config.max_turns,
        temperature: opts.temperature,
    };
    let explicit_config_path = opts.explicit_config_path.clone();
    let mut sandbox_backend = opts.sandbox_backend.clone();
    let allow_writes = opts.allow_writes;
    let cli_no_sandbox = opts.cli_no_sandbox;
    #[cfg(feature = "codeintel")]
    let mut codeintel = opts.codeintel;
    let loaded_prompts = opts.loaded_prompts;
    let mut registry = opts.registry;
    let bg_jobs = opts.bg_jobs;
    #[cfg(feature = "wasm")]
    let mut wasm_manager = opts.wasm_manager;
    let cwd_buf = cwd.to_path_buf();
    let mut app_config = opts.app_config;
    let cli_temperature = opts.temperature;

    // Run the driver on its own Tokio task so blocking modal callbacks inside
    // harness shutdown hooks never starve the TUI event loop.
    let driver_handle = tokio::spawn(async move {
        let cwd = cwd_buf.as_path();
        let mut bg_tasks: JoinSet<()> = JoinSet::new();
        time_travel::spawn_startup_checkpoint_gc(cwd.to_path_buf(), app_config.checkpoints);
        let mut last_parallel: Option<crate::parallel::LastParallelRun> = None;

        // Start local same-user Unix socket IPC bridge for VS Code / Cursor / Zed selections.
        let mut ide_live_enabled = true;
        let (ide_bridge, ide_socket_path, ide_bridge_error) =
            match capy_tools::PathGuard::with_extra_denies(cwd, &app_config.permissions.deny_paths)
                .map_err(anyhow::Error::from)
                .and_then(|guard| crate::ide::IdeBridgeHandle::start(cwd.to_path_buf(), guard))
            {
                Ok((handle, mut ide_rx)) => {
                    let sock = handle.socket_path().map(Path::to_path_buf);
                    let tx = driver_tx.clone();
                    bg_tasks.spawn(async move {
                        while let Some(ev) = ide_rx.recv().await {
                            match ev {
                                crate::ide::IdeIncomingEvent::Pinned(sel) => {
                                    if tx
                                        .send(DriverEvent::SelectionPinned(sel.into()))
                                        .await
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                                crate::ide::IdeIncomingEvent::Live(opt) => {
                                    if tx
                                        .send(DriverEvent::LiveSelectionChanged(
                                            opt.map(Into::into),
                                        ))
                                        .await
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                                crate::ide::IdeIncomingEvent::Warning(msg) => {
                                    if tx.send(DriverEvent::Notice(msg)).await.is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    });
                    (Some(handle), sock, None)
                }
                Err(err) => (None, None, Some(format!("{err:#}"))),
            };

        if let Some((kind, endpoint)) = initial_setup_provider {
            spawn_setup_discovery(
                &mut bg_tasks,
                driver_tx.clone(),
                kind,
                endpoint,
                initial_ollama_ep,
            );
        } else {
            #[cfg(feature = "wasm")]
            sync_wasm_tui(
                &mut wasm_manager,
                &mut registry,
                &mut specs,
                &agent_tx,
                &driver_tx,
            )
            .await;
        }
        let mut quit_requested = false;
        while let Some(cmd) = cmd_rx.recv().await {
            // Reap completed background probes so JoinSet stays bounded.
            while bg_tasks.try_join_next().is_some() {}
            match cmd {
                UiCommand::Quit | UiCommand::ForceStop => break,
                UiCommand::CancelTurn => {}
                UiCommand::OpenSetup => {
                    match setup::build_setup_snapshot(
                        false,
                        explicit_config_path.as_deref(),
                        None,
                        cwd,
                        sandbox_backend.clone(),
                    ) {
                        Ok(snap) => {
                            let kind = snap.config.provider;
                            let endpoint = snap.config.resolved_endpoint().to_string();
                            let ollama_ep = snap
                                .config
                                .resolved_endpoint_for(config::ProviderKind::Ollama)
                                .to_string();
                            let _ = driver_tx
                                .send(DriverEvent::SetupOpened(Box::new(snap)))
                                .await;
                            spawn_setup_discovery(
                                &mut bg_tasks,
                                driver_tx.clone(),
                                kind,
                                endpoint,
                                ollama_ep,
                            );
                        }
                        Err(err) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!(
                                    "failed to open /setup: {err:#}"
                                )))
                                .await;
                        }
                    }
                }
                UiCommand::DiscoverModels {
                    provider: kind,
                    endpoint,
                    api_key,
                } => {
                    let tx = driver_tx.clone();
                    bg_tasks.spawn(async move {
                        let result =
                            setup::discover_models_for_setup(kind, &endpoint, &api_key).await;
                        let _ = tx
                            .send(DriverEvent::ModelsDiscovered {
                                provider: kind,
                                result,
                            })
                            .await;
                    });
                }
                UiCommand::TestProvider {
                    provider: kind,
                    endpoint,
                    api_key,
                } => {
                    let tx = driver_tx.clone();
                    bg_tasks.spawn(async move {
                        let status =
                            setup::test_provider_for_setup(kind, &endpoint, &api_key).await;
                        let _ = tx
                            .send(DriverEvent::ProviderTested {
                                provider: kind,
                                status,
                            })
                            .await;
                    });
                }
                UiCommand::RefreshCatalog => {
                    let tx = driver_tx.clone();
                    bg_tasks.spawn(async move {
                        let (catalog, message) = match discovery::refresh_models_dev_catalog().await
                        {
                            Ok(cat) => {
                                let count = cat.models.len();
                                (
                                    Some(cat),
                                    format!("refreshed {count} models from models.dev"),
                                )
                            }
                            Err(err) => (None, format!("catalog refresh failed: {err}")),
                        };
                        let _ = tx
                            .send(DriverEvent::CatalogRefreshed { catalog, message })
                            .await;
                    });
                }
                UiCommand::SetTheme(theme) => {
                    let baseline = match config::load(cwd, explicit_config_path.as_deref()) {
                        Ok(loaded) => loaded.user_config,
                        Err(_) => app_config.clone(),
                    };
                    let mut updated = baseline.clone();
                    updated.theme = theme;
                    match save_user_config(explicit_config_path.as_deref(), &baseline, &updated) {
                        Ok(_) => {
                            app_config.theme = theme;
                            let _ = driver_tx.send(DriverEvent::ThemeSaved(theme)).await;
                        }
                        Err(err) => {
                            app_config.theme = theme;
                            let _ = driver_tx
                                .send(DriverEvent::Notice(format!(
                                    "theme switched to {} (could not persist to config.toml: {err:#})",
                                    theme.display_name()
                                )))
                                .await;
                        }
                    }
                }
                UiCommand::OpenModelPicker => {
                    let active_model = provider
                        .as_deref()
                        .map(|p| p.model().to_string())
                        .or_else(|| app_config.resolved_model().map(ToString::to_string))
                        .unwrap_or_default();
                    let snap = diagnostics::build_model_switch_snapshot(&app_config, &active_model);
                    let _ = driver_tx
                        .send(DriverEvent::ModelPickerOpened(Box::new(snap)))
                        .await;
                    // Probe all configured providers concurrently in tracked background tasks.
                    for kind in config::ProviderKind::ALL {
                        let ep = app_config.resolved_endpoint_for(kind).to_string();
                        let has_auth = kind.is_local()
                            || capy_core::credentials::resolve_api_key(kind).is_some();
                        if !has_auth {
                            continue;
                        }
                        let tx = driver_tx.clone();
                        bg_tasks.spawn(async move {
                            let res =
                                setup::discover_models_for_setup(kind, &ep, &ProbeApiKey::Stored)
                                    .await;
                            let _ = tx
                                .send(DriverEvent::ModelsDiscovered {
                                    provider: kind,
                                    result: res,
                                })
                                .await;
                        });
                    }
                }
                UiCommand::SwitchModel {
                    provider: target_provider,
                    model: target_model,
                    global,
                } => {
                    let next_provider_kind = target_provider.unwrap_or(app_config.provider);
                    let mut candidate = app_config.clone();
                    candidate.provider = next_provider_kind;
                    candidate.providers.get_mut(next_provider_kind).model =
                        Some(target_model.clone());
                    let build_res = candidate
                        .validate()
                        .map_err(anyhow::Error::from)
                        .and_then(|()| crate::build_provider(&candidate, false));
                    match build_res {
                        Ok(new_provider) => {
                            let catalog = ModelCatalog::load_best();
                            let new_price = candidate.price_for_with_catalog(
                                candidate.provider,
                                new_provider.model(),
                                &catalog,
                            );
                            let new_model = new_provider.model().to_string();
                            let new_endpoint = new_provider.endpoint_display().to_string();
                            let mut new_context =
                                crate::build_context_manager(&candidate, &loaded_prompts);
                            new_context.invalidate_anchor();

                            if let Some(session) = state.session.as_mut() {
                                session.append_or_warn(&SessionEvent::SessionResumed {
                                    model: new_model.clone(),
                                    ts: session::utc_now_rfc3339(),
                                });
                            }

                            let notice = match diagnostics::persist_model_switch(
                                cwd,
                                explicit_config_path.as_deref(),
                                next_provider_kind,
                                &new_model,
                                global,
                            ) {
                                Ok(msg) => msg,
                                Err(err) => format!(
                                    "switched to {}:{} (warning: could not persist: {err:#})",
                                    next_provider_kind.as_str(),
                                    new_model
                                ),
                            };

                            provider = Some(new_provider);
                            price = new_price;
                            state.context = new_context;
                            app_config = candidate;

                            let meter = context_meter(&state, &specs);
                            let _ = driver_tx
                                .send(DriverEvent::ModelSwitched {
                                    model: new_model,
                                    endpoint: new_endpoint,
                                    price: new_price,
                                    context: meter,
                                    notice,
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!("cannot switch model: {err:#}")))
                                .await;
                        }
                    }
                }
                UiCommand::OpenSessionsPicker => match diagnostics::list_session_items(cwd) {
                    Ok(items) => {
                        let _ = driver_tx
                            .send(DriverEvent::SessionsPickerOpened(items))
                            .await;
                    }
                    Err(err) => {
                        let _ = driver_tx
                            .send(DriverEvent::Error(format!(
                                "failed to list sessions: {err:#}"
                            )))
                            .await;
                    }
                },
                UiCommand::ShowSessionChain(cid) => {
                    match diagnostics::format_session_chain(cwd, &cid) {
                        Ok(report) => {
                            let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                        }
                        Err(err) => {
                            let _ = driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
                        }
                    }
                }
                UiCommand::ResumeSession(query) => {
                    let load_res =
                        session::resolve_id(cwd, &query).and_then(|p| session::load_session(&p));
                    load_and_open_session(
                        load_res,
                        ResumeSessionOpts {
                            label: "session",
                            extra_warnings: Vec::new(),
                            record_full_requests: app_config.checkpoints.record_full_requests,
                        },
                        provider.as_deref(),
                        &mut state,
                        &mut last_parallel,
                        &specs,
                        &driver_tx,
                    )
                    .await;
                }
                UiCommand::ContinueLatestSession => match session::find_latest(cwd) {
                    Ok((path, find_warns)) => {
                        load_and_open_session(
                            session::load_session(&path),
                            ResumeSessionOpts {
                                label: "latest session",
                                extra_warnings: find_warns,
                                record_full_requests: app_config.checkpoints.record_full_requests,
                            },
                            provider.as_deref(),
                            &mut state,
                            &mut last_parallel,
                            &specs,
                            &driver_tx,
                        )
                        .await;
                    }
                    Err(err) => {
                        let _ = driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
                    }
                },
                UiCommand::UndoTurn(raw) => {
                    let args = match time_travel::parse_undo_args(&raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                            continue;
                        }
                    };
                    let Some(writer) = state.session.as_mut() else {
                        let _ = driver_tx
                            .send(DriverEvent::Error("no active session to undo".into()))
                            .await;
                        continue;
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &app_config);
                    let path = writer.path().to_path_buf();
                    match capy_replay::plan_undo(&path, args.count, args.granularity, Some(&mgr))
                        .await
                    {
                        Ok(plan) => {
                            if plan.needs_confirmation() && !args.force {
                                let body = plan.warning_message().unwrap_or_else(|| {
                                    format!("Roll back step {} → {}?", plan.from_step, plan.to_step)
                                });
                                let (tx, rx) = tokio::sync::oneshot::channel();
                                let _ = driver_tx
                                    .send(DriverEvent::ConfirmNeeded {
                                        title: format!(
                                            "Confirm /undo (step {} → {})",
                                            plan.from_step, plan.to_step
                                        ),
                                        body,
                                        respond: tx,
                                    })
                                    .await;
                                if !rx.await.unwrap_or(false) {
                                    let _ = driver_tx
                                        .send(DriverEvent::Notice("undo cancelled".into()))
                                        .await;
                                    continue;
                                }
                            }
                            match capy_replay::apply_undo(writer, &plan, Some(&mgr)).await {
                                Ok(applied) => {
                                    let short = writer.short_id().to_string();
                                    let name = writer.name().map(ToString::to_string);
                                    let usage = writer.usage();
                                    let msgs = time_travel::rebuild_history_from_loaded(
                                        &state.system_prompt,
                                        &applied.loaded,
                                    );
                                    let seeds = history_seeds(&msgs);
                                    state.history = msgs;
                                    state.context.invalidate_anchor();
                                    let meter = context_meter(&state, &specs);
                                    let file_note = if applied.restored_files {
                                        " + restored workspace files"
                                    } else {
                                        ""
                                    };
                                    let mut notices = vec![format!(
                                        "undone step {} → {}{file_note} (use /redo to re-apply)",
                                        applied.from_step, applied.to_step
                                    )];
                                    if !applied.external_tools.is_empty() {
                                        notices.push(format!(
                                            "⚠ could not undo external effects of: {}",
                                            applied.external_tools.join("; ")
                                        ));
                                    }
                                    let _ = driver_tx
                                        .send(DriverEvent::SessionLoaded {
                                            short_id: short,
                                            name,
                                            history: seeds,
                                            context: meter,
                                            prompt_tokens: usage.prompt_tokens,
                                            completion_tokens: usage.completion_tokens,
                                            model_calls: usage.model_calls,
                                            notices,
                                        })
                                        .await;
                                }
                                Err(err) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::Error(format!("/undo failed: {err:#}")))
                                        .await;
                                }
                            }
                        }
                        Err(err) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!("/undo: {err:#}")))
                                .await;
                        }
                    }
                }
                UiCommand::RedoTurn(raw) => {
                    let args = match time_travel::parse_redo_args(&raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                            continue;
                        }
                    };
                    let Some(writer) = state.session.as_mut() else {
                        let _ = driver_tx
                            .send(DriverEvent::Error("no active session to redo".into()))
                            .await;
                        continue;
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &app_config);
                    let path = writer.path().to_path_buf();
                    match capy_replay::plan_redo(&path, Some(&mgr)).await {
                        Ok(plan) => {
                            if plan.needs_confirmation() && !args.force {
                                let body = plan.warning_message().unwrap_or_else(|| {
                                    format!("Restore step {} → {}?", plan.from_step, plan.to_step)
                                });
                                let (tx, rx) = tokio::sync::oneshot::channel();
                                let _ = driver_tx
                                    .send(DriverEvent::ConfirmNeeded {
                                        title: format!(
                                            "Confirm /redo (step {} → {})",
                                            plan.from_step, plan.to_step
                                        ),
                                        body,
                                        respond: tx,
                                    })
                                    .await;
                                if !rx.await.unwrap_or(false) {
                                    let _ = driver_tx
                                        .send(DriverEvent::Notice("redo cancelled".into()))
                                        .await;
                                    continue;
                                }
                            }
                            match capy_replay::apply_redo(writer, &plan, Some(&mgr)).await {
                                Ok(applied) => {
                                    let short = writer.short_id().to_string();
                                    let name = writer.name().map(ToString::to_string);
                                    let usage = writer.usage();
                                    let msgs = time_travel::rebuild_history_from_loaded(
                                        &state.system_prompt,
                                        &applied.loaded,
                                    );
                                    let seeds = history_seeds(&msgs);
                                    state.history = msgs;
                                    state.context.invalidate_anchor();
                                    let meter = context_meter(&state, &specs);
                                    let file_note = if applied.restored_files {
                                        " + restored workspace files"
                                    } else {
                                        ""
                                    };
                                    let _ = driver_tx
                                        .send(DriverEvent::SessionLoaded {
                                            short_id: short,
                                            name,
                                            history: seeds,
                                            context: meter,
                                            prompt_tokens: usage.prompt_tokens,
                                            completion_tokens: usage.completion_tokens,
                                            model_calls: usage.model_calls,
                                            notices: vec![format!(
                                                "redone step {} → {}{file_note}",
                                                applied.from_step, applied.to_step
                                            )],
                                        })
                                        .await;
                                }
                                Err(err) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::Error(format!("/redo failed: {err:#}")))
                                        .await;
                                }
                            }
                        }
                        Err(err) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!("/redo: {err:#}")))
                                .await;
                        }
                    }
                }
                UiCommand::ForkSession(raw) => {
                    let args = match time_travel::parse_fork_args(&raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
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
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                            continue;
                        }
                    };
                    // Validate and construct any `--model` override *before* mutating files or creating a fork.
                    let prepared_model = match args.model.as_deref() {
                        Some(spec) => match time_travel::prepare_fork_model(&app_config, spec) {
                            Ok(pm) => Some(pm),
                            Err(msg) => {
                                let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                                continue;
                            }
                        },
                        None => None,
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &app_config);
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
                            if plan.needs_confirmation() && !args.force {
                                let body = plan.warning_message().unwrap_or_else(|| {
                                    format!("Restore files to step {} on /fork?", plan.at_step)
                                });
                                let (tx, rx) = tokio::sync::oneshot::channel();
                                let _ = driver_tx
                                    .send(DriverEvent::ConfirmNeeded {
                                        title: format!("Confirm /fork @ step {}", plan.at_step),
                                        body,
                                        respond: tx,
                                    })
                                    .await;
                                if !rx.await.unwrap_or(false) {
                                    let _ = driver_tx
                                        .send(DriverEvent::Notice("fork cancelled".into()))
                                        .await;
                                    continue;
                                }
                            }
                            match capy_replay::apply_fork(&data_dir, cwd, &plan, Some(&mgr)).await {
                                Ok(applied) => {
                                    let new_short = applied.writer.short_id().to_string();
                                    let src_short =
                                        session::short_id_str(&plan.source_session_id).to_string();
                                    let usage = applied.writer.usage();
                                    let msgs = time_travel::rebuild_history_from_loaded(
                                        &state.system_prompt,
                                        &applied.loaded,
                                    );
                                    let seeds = history_seeds(&msgs);
                                    state.history = msgs;
                                    state.context.invalidate_anchor();
                                    state.session = Some(
                                        applied.writer.with_quiet(true).with_record_full_requests(
                                            app_config.checkpoints.record_full_requests,
                                        ),
                                    );
                                    let mut model_switch_event = None;
                                    if let Some(pm) = prepared_model {
                                        price = pm.price;
                                        state.context = crate::build_context_manager(
                                            &pm.config,
                                            &loaded_prompts,
                                        );
                                        let endpoint_display =
                                            pm.provider.endpoint_display().to_string();
                                        provider = Some(pm.provider);
                                        app_config = pm.config;
                                        model_switch_event = Some(DriverEvent::ModelSwitched {
                                            model: pm.model_name.clone(),
                                            endpoint: endpoint_display,
                                            price,
                                            context: context_meter(&state, &specs),
                                            notice: format!("forked with model {}", pm.model_name),
                                        });
                                    }
                                    let meter = context_meter(&state, &specs);
                                    let file_note = if applied.restored_files {
                                        " + restored workspace files"
                                    } else {
                                        " (transcript only)"
                                    };
                                    let _ = driver_tx
                                        .send(DriverEvent::SessionLoaded {
                                            short_id: new_short.clone(),
                                            name: None,
                                            history: seeds,
                                            context: meter,
                                            prompt_tokens: usage.prompt_tokens,
                                            completion_tokens: usage.completion_tokens,
                                            model_calls: usage.model_calls,
                                            notices: vec![format!(
                                                "forked {src_short}@s{} → session {new_short}{file_note}",
                                                plan.at_step
                                            )],
                                        })
                                        .await;
                                    // Emit ModelSwitched *after* SessionLoaded so SessionLoaded doesn't clear its notice.
                                    if let Some(ev) = model_switch_event {
                                        let _ = driver_tx.send(ev).await;
                                    }
                                }
                                Err(err) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::Error(format!("/fork failed: {err:#}")))
                                        .await;
                                }
                            }
                        }
                        Err(err) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!("/fork: {err:#}")))
                                .await;
                        }
                    }
                }
                UiCommand::ReplaySession(raw) => {
                    let args = match time_travel::parse_replay_args(&raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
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
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                            continue;
                        }
                    };
                    let tx = driver_tx.clone();
                    bg_tasks.spawn(async move {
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
                                let msg = report.format_summary();
                                if report.matched {
                                    let _ = tx.send(DriverEvent::Notice(msg)).await;
                                } else {
                                    let _ = tx.send(DriverEvent::Error(msg)).await;
                                }
                            }
                            Err(err) => {
                                let _ = tx
                                    .send(DriverEvent::Error(format!("/replay failed: {err:#}")))
                                    .await;
                            }
                        }
                    });
                }
                UiCommand::Checkpoints(raw) => {
                    let args = match time_travel::parse_checkpoints_args(
                        &raw,
                        app_config.checkpoints.ttl_days,
                    ) {
                        Ok(a) => a,
                        Err(msg) => {
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                            continue;
                        }
                    };
                    let mgr = time_travel::checkpoint_manager_for(cwd, &app_config);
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
                                    let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                                }
                                Err(err) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::Error(format!("/checkpoints: {err:#}")))
                                        .await;
                                }
                            }
                        }
                        time_travel::CheckpointsCmdArgs::Gc { older_than } => {
                            match mgr.prune_older_than(older_than).await {
                                Ok(pruned) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::Notice(
                                            time_travel::format_prune_summary(&pruned),
                                        ))
                                        .await;
                                }
                                Err(err) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::Error(format!(
                                            "/checkpoints gc failed: {err:#}"
                                        )))
                                        .await;
                                }
                            }
                        }
                    }
                }
                UiCommand::RenameSession { session_id, name } => {
                    if let Some(target_id) = session_id {
                        let rename_res = if let Some(active) = state.session.as_mut()
                            && active.id() == target_id
                        {
                            active.rename(&name)
                        } else {
                            session::rename_session(cwd, &target_id, &name)
                        };
                        match rename_res {
                            Ok(cleaned) => {
                                let _ = driver_tx
                                    .send(DriverEvent::SessionRenamedInList {
                                        id: target_id,
                                        name: cleaned.clone(),
                                    })
                                    .await;
                                let msg = if cleaned.is_empty() {
                                    "cleared session name".into()
                                } else {
                                    format!("renamed session to \"{cleaned}\"")
                                };
                                let _ = driver_tx.send(DriverEvent::Notice(msg)).await;
                            }
                            Err(err) => {
                                let _ = driver_tx
                                    .send(DriverEvent::Error(format!(
                                        "failed to rename session: {err:#}"
                                    )))
                                    .await;
                            }
                        }
                    } else {
                        if state.session.is_none()
                            && let Some(active_provider) = provider.as_deref()
                            && let Ok(new_session) =
                                SessionWriter::create(cwd, active_provider.model())
                        {
                            let short = new_session.short_id().to_string();
                            state.session =
                                Some(new_session.with_quiet(true).with_record_full_requests(
                                    app_config.checkpoints.record_full_requests,
                                ));
                            let _ = driver_tx.send(DriverEvent::SessionId(short)).await;
                        }
                        if let Some(active) = state.session.as_mut() {
                            match active.rename(&name) {
                                Ok(cleaned) => {
                                    let opt = (!cleaned.is_empty()).then(|| cleaned.clone());
                                    let _ = driver_tx.send(DriverEvent::SessionName(opt)).await;
                                    let _ = driver_tx
                                        .send(DriverEvent::Notice(format!(
                                            "session renamed to \"{cleaned}\""
                                        )))
                                        .await;
                                }
                                Err(err) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::Error(format!(
                                            "failed to rename session: {err:#}"
                                        )))
                                        .await;
                                }
                            }
                        } else {
                            let _ = driver_tx
                                .send(DriverEvent::Error("no active session to rename yet".into()))
                                .await;
                        }
                    }
                }
                UiCommand::CompactNow => {
                    let Some(active_provider) = provider.as_deref() else {
                        let _ = driver_tx
                            .send(DriverEvent::Error(
                                "no provider configured — run /setup first".into(),
                            ))
                            .await;
                        let _ = driver_tx
                            .send(DriverEvent::TurnFinished {
                                cancelled: true,
                                summary: None,
                            })
                            .await;
                        continue;
                    };
                    let cancel_notify = Arc::new(Notify::new());
                    let compact_fut = async {
                        tokio::select! {
                            res = diagnostics::compact_now(
                                active_provider,
                                &mut state.context,
                                &mut state.history,
                                state.session.as_mut(),
                                &specs,
                                Some(&agent_tx),
                            ) => Some(res),
                            () = cancel_notify.notified() => None,
                        }
                    };
                    let res = run_cancellable_with_cmds(
                        compact_fut,
                        &mut cmd_rx,
                        &cancel_notify,
                        &mut quit_requested,
                    )
                    .await;
                    match res {
                        Some(Ok(msg)) => {
                            let _ = driver_tx
                                .send(DriverEvent::ContextUpdated(context_meter(&state, &specs)))
                                .await;
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: false,
                                    summary: Some(msg),
                                })
                                .await;
                        }
                        Some(Err(err)) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!("compact failed: {err:#}")))
                                .await;
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: None,
                                })
                                .await;
                        }
                        None => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: Some("[compaction cancelled]".into()),
                                })
                                .await;
                        }
                    }
                    if quit_requested {
                        break;
                    }
                }
                UiCommand::ShowConfig => {
                    let active_model = provider
                        .as_deref()
                        .map(|p| p.model())
                        .unwrap_or("(unconfigured)");
                    let active_ep = provider
                        .as_deref()
                        .map(|p| p.endpoint_display())
                        .unwrap_or("-");
                    let report = diagnostics::format_config_report(
                        cwd,
                        explicit_config_path.as_deref(),
                        &app_config,
                        active_model,
                        active_ep,
                    );
                    let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                }
                UiCommand::RunDoctor => {
                    let tool_names = registry.names();
                    let mcp_summary = diagnostics::mcp_server_summaries(&app_config, &tool_names);
                    let tx = driver_tx.clone();
                    let cwd_owned = cwd.to_path_buf();
                    let explicit_cfg = explicit_config_path.clone();
                    let cfg_clone = app_config.clone();
                    let sb_clone = sandbox_backend.clone();
                    bg_tasks.spawn(async move {
                        let report = diagnostics::run_doctor_report(
                            &cwd_owned,
                            explicit_cfg.as_deref(),
                            &cfg_clone,
                            &sb_clone,
                            &mcp_summary,
                        )
                        .await;
                        let _ = tx.send(DriverEvent::Notice(report)).await;
                    });
                }
                UiCommand::ShowMcp => {
                    let tool_names = registry.names();
                    let report = diagnostics::format_mcp_report(&app_config, &tool_names);
                    let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                }
                UiCommand::ShowWasm => {
                    #[cfg(feature = "wasm")]
                    {
                        sync_wasm_tui(
                            &mut wasm_manager,
                            &mut registry,
                            &mut specs,
                            &agent_tx,
                            &driver_tx,
                        )
                        .await;
                        let report = wasm_manager
                            .as_ref()
                            .map(capy_wasm::WasmManager::format_status_report)
                            .unwrap_or_else(|| "WASM tool runtime unavailable".into());
                        let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                    }
                    #[cfg(not(feature = "wasm"))]
                    {
                        let _ = driver_tx
                            .send(DriverEvent::Notice(
                                "WASM tools disabled (rebuild with `--features wasm`)".into(),
                            ))
                            .await;
                    }
                }
                UiCommand::ShowSandbox => {
                    let report = diagnostics::format_sandbox_report(&app_config, &sandbox_backend);
                    let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                }
                UiCommand::CodeIntelCommand(args) => {
                    let report = repl::format_codeintel_command(
                        #[cfg(feature = "codeintel")]
                        codeintel.as_ref(),
                        #[cfg(feature = "codeintel")]
                        &app_config.codeintel,
                        &args,
                    )
                    .await;
                    let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                }
                UiCommand::ShowPermissions => {
                    let report = diagnostics::format_permissions_report(&state.policy);
                    let _ = driver_tx.send(DriverEvent::Notice(report)).await;
                }
                UiCommand::TerminalFocused => {
                    if let Some(ref bridge) = ide_bridge {
                        bridge.touch_active();
                    }
                }
                UiCommand::IdeCommand(args_raw) => {
                    match crate::ide::handle_ide_slash_command(
                        &args_raw,
                        cwd,
                        ide_socket_path.as_deref(),
                        ide_bridge_error.as_deref(),
                        ide_live_enabled,
                    ) {
                        Ok(outcome) => {
                            if outcome.claim_target
                                && let Some(ref bridge) = ide_bridge
                            {
                                bridge.touch_active();
                            }
                            if let Some(live) = outcome.set_live {
                                ide_live_enabled = live;
                                let _ = driver_tx
                                    .send(DriverEvent::IdeLiveTrackingChanged(live))
                                    .await;
                            }
                            let _ = driver_tx.send(DriverEvent::Notice(outcome.message)).await;
                        }
                        Err(err) => {
                            let _ = driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
                        }
                    }
                }
                UiCommand::OpenFeaturesBoard => {
                    let features_path = cwd.join(capy_harness::features::FEATURES_REL_PATH);
                    if !features_path.is_file() {
                        let _ = driver_tx
                            .send(DriverEvent::Error(
                                "no .capy/features.json found — run /plan <goal> first".into(),
                            ))
                            .await;
                        continue;
                    }
                    match capy_harness::features::load_features(&features_path) {
                        Ok(list) => {
                            let items: Vec<FeatureBoardItem> = list
                                .features
                                .into_iter()
                                .map(|f| FeatureBoardItem {
                                    id: f.id.as_str().to_string(),
                                    priority: u8::try_from(f.priority).unwrap_or(u8::MAX),
                                    description: f.description.clone(),
                                    passes: f.passes(),
                                    category: f.category.clone(),
                                })
                                .collect();
                            let _ = driver_tx
                                .send(DriverEvent::FeaturesBoardOpened {
                                    project: list.project,
                                    items,
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!(
                                    "failed to load .capy/features.json: {err:#}"
                                )))
                                .await;
                        }
                    }
                }
                UiCommand::PlanProject { goal, force } => {
                    if provider.is_none() {
                        let _ = driver_tx
                            .send(DriverEvent::Error(
                                "no provider configured yet — run /setup first".into(),
                            ))
                            .await;
                        let _ = driver_tx
                            .send(DriverEvent::TurnFinished {
                                cancelled: true,
                                summary: None,
                            })
                            .await;
                        continue;
                    }
                    let init_args = project::InitArgs {
                        description: goal,
                        force,
                        provider: Some(app_config.provider.into()),
                        endpoint: Some(app_config.resolved_endpoint().to_string()),
                        model: app_config.resolved_model().map(ToString::to_string),
                        max_turns: Some(app_config.max_turns),
                        timeout: Some(app_config.timeout_secs),
                        show_reasoning: Some(app_config.show_reasoning),
                        config: explicit_config_path.clone(),
                        allow_writes,
                        temperature: cli_temperature,
                        no_planner: !app_config.v2.use_planner,
                        no_sandbox: !app_config.sandbox.enabled,
                        codeintel: None,
                        auto_approve: false,
                        ..project::InitArgs::default()
                    };
                    let cancel_notify = Arc::new(Notify::new());
                    let bridge = project::TuiProjectBridge {
                        agent_tx: agent_tx.clone(),
                        driver_tx: driver_tx.clone(),
                        cancel: Arc::clone(&cancel_notify),
                    };
                    let plan_res = run_cancellable_with_cmds(
                        project::run_init_with_bridge(init_args, cwd, Some(bridge)),
                        &mut cmd_rx,
                        &cancel_notify,
                        &mut quit_requested,
                    )
                    .await;
                    match plan_res {
                        Ok(project::InitOutcome::Approved { .. }) => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: false,
                                    summary: None,
                                })
                                .await;
                        }
                        Ok(project::InitOutcome::Aborted) => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: Some("plan aborted; no .capy/ files written".into()),
                                })
                                .await;
                        }
                        Ok(project::InitOutcome::Cancelled) => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: Some("[cancelled]".into()),
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: None,
                                })
                                .await;
                        }
                    }
                    if quit_requested {
                        break;
                    }
                }
                UiCommand::WorkFeature { args_raw } => {
                    if !cwd
                        .join(capy_harness::features::FEATURES_REL_PATH)
                        .is_file()
                    {
                        let _ = driver_tx
                            .send(DriverEvent::Error(
                                "no .capy/features.json found — run /plan <goal> first".into(),
                            ))
                            .await;
                        let _ = driver_tx
                            .send(DriverEvent::TurnFinished {
                                cancelled: true,
                                summary: None,
                            })
                            .await;
                        continue;
                    }
                    let feat_args = match crate::parse_feature_slash_args(&args_raw) {
                        Ok(a) => a,
                        Err(msg) => {
                            let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: None,
                                })
                                .await;
                            continue;
                        }
                    };
                    let mut feature_cfg = app_config.clone();
                    crate::apply_feature_slash_overrides(&mut feature_cfg, &feat_args);
                    let ((gen_provider, gen_role), eval_pair) =
                        match project::build_feature_roles(&feature_cfg) {
                            Ok(v) => v,
                            Err(err) => {
                                let _ =
                                    driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
                                let _ = driver_tx
                                    .send(DriverEvent::TurnFinished {
                                        cancelled: true,
                                        summary: None,
                                    })
                                    .await;
                                continue;
                            }
                        };
                    let cancel_notify = Arc::new(Notify::new());
                    let bridge = project::TuiProjectBridge {
                        agent_tx: agent_tx.clone(),
                        driver_tx: driver_tx.clone(),
                        cancel: Arc::clone(&cancel_notify),
                    };
                    let feat_res = run_cancellable_with_cmds(
                        project::run_project_session_with_bridge(
                            cwd,
                            &feature_cfg,
                            &loaded_prompts,
                            (&*gen_provider, &gen_role),
                            eval_pair.as_ref().map(|(p, r)| (p.as_ref(), r)),
                            project::ProjectSessionOptions {
                                requested_feature: feat_args.feature_id,
                                trust_override: false,
                                auto_commit: feat_args.auto_commit,
                                allow_writes,
                                print: false,
                                output_format: crate::headless::OutputFormat::Text,
                                temperature: cli_temperature,
                                no_sandbox: !feature_cfg.sandbox.enabled,
                            },
                            bridge,
                        ),
                        &mut cmd_rx,
                        &cancel_notify,
                        &mut quit_requested,
                    )
                    .await;
                    match feat_res {
                        Ok(code) if code == exit::EXIT_CANCELLED => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: Some("[cancelled]".into()),
                                })
                                .await;
                        }
                        Ok(_) => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: false,
                                    summary: None,
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: None,
                                })
                                .await;
                        }
                    }
                    if quit_requested {
                        break;
                    }
                }
                UiCommand::StartAutonomousRun { args_raw } => {
                    let mut run_args =
                        match run::parse_run_slash_args(&args_raw, explicit_config_path.clone()) {
                            Ok(a) => a,
                            Err(msg) => {
                                let _ = driver_tx.send(DriverEvent::Error(msg)).await;
                                let _ = driver_tx
                                    .send(DriverEvent::TurnFinished {
                                        cancelled: true,
                                        summary: None,
                                    })
                                    .await;
                                continue;
                            }
                        };
                    run::apply_session_defaults_to_run_args(
                        &mut run_args,
                        &app_config,
                        allow_writes,
                        cli_temperature,
                        Some(app_config.show_reasoning),
                    );

                    let stop_signal = capy_harness::runner::RunStopSignal::new();
                    let cancel_plan = Arc::new(Notify::new());
                    let run_slots = run::RunResourceSlots::default();
                    let run_res = {
                        let mut fut = std::pin::pin!(run::run_long_in_tui(
                            run_args,
                            cwd,
                            agent_tx.clone(),
                            driver_tx.clone(),
                            Arc::clone(&stop_signal),
                            Arc::clone(&cancel_plan),
                            run_slots.clone(),
                        ));
                        loop {
                            tokio::select! {
                                res = &mut fut => break res,
                                maybe_cmd = cmd_rx.recv() => {
                                    match maybe_cmd {
                                        Some(UiCommand::CancelTurn) => {
                                            stop_signal.trigger();
                                            cancel_plan.notify_one();
                                        }
                                        Some(UiCommand::ForceStop) => {
                                            stop_signal.trigger();
                                            cancel_plan.notify_one();
                                            break Err(anyhow::anyhow!("run force-stopped by user"));
                                        }
                                        Some(UiCommand::Quit) | None => {
                                            quit_requested = true;
                                            stop_signal.trigger();
                                            cancel_plan.notify_one();
                                            break Ok(exit::EXIT_CANCELLED);
                                        }
                                        Some(_) => {}
                                    }
                                }
                            }
                        }
                    };
                    run_slots.shutdown_all().await;
                    #[cfg(feature = "sandbox")]
                    if let Some(handoff_result) = run_slots.save_pending_isolated_workspace().await
                    {
                        match handoff_result {
                            Ok(Some(manifest)) => {
                                let msg = format!(
                                    "isolated workspace saved ({}): run `capy apply {}` (or `capy apply --diff {}`) to review/apply",
                                    capy_core::text::sanitize_terminal_text(&manifest.summary),
                                    capy_core::text::sanitize_terminal_text(&manifest.id),
                                    capy_core::text::sanitize_terminal_text(&manifest.id),
                                );
                                if quit_requested {
                                    eprintln!("{msg}");
                                } else {
                                    let _ = driver_tx.send(DriverEvent::Notice(msg)).await;
                                }
                            }
                            Ok(None) => {}
                            Err(err_msg) => {
                                if quit_requested {
                                    eprintln!("warning: {err_msg}");
                                } else {
                                    let _ = driver_tx.send(DriverEvent::Error(err_msg)).await;
                                }
                            }
                        }
                    }
                    match run_res {
                        Ok(code) if code == exit::EXIT_CANCELLED => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: None,
                                })
                                .await;
                        }
                        Ok(_) => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: false,
                                    summary: None,
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = driver_tx.send(DriverEvent::RunExitedToRepl).await;
                            let _ = driver_tx.send(DriverEvent::Error(format!("{err:#}"))).await;
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: None,
                                })
                                .await;
                        }
                    }
                    if quit_requested {
                        break;
                    }
                }
                UiCommand::RunParallel { args_raw } => {
                    handle_tui_parallel(
                        TuiParallelCtx {
                            cwd,
                            app_config: &app_config,
                            loaded_prompts: &loaded_prompts,
                            has_provider: provider.is_some(),
                            price,
                            allow_writes,
                            cli_no_sandbox,
                            cli_temperature,
                            specs: &specs,
                            driver_tx: &driver_tx,
                            cmd_rx: &mut cmd_rx,
                            state: &mut state,
                            last_parallel: &mut last_parallel,
                            quit_requested: &mut quit_requested,
                        },
                        &args_raw,
                    )
                    .await;
                    if quit_requested {
                        break;
                    }
                }
                UiCommand::SaveSetup {
                    config: updated_cfg,
                    credentials: updated_creds,
                } => {
                    match setup::save_setup(
                        explicit_config_path.as_deref(),
                        cwd,
                        &updated_cfg,
                        &updated_creds,
                    ) {
                        Ok((cfg_path, creds_path, _validated)) => {
                            // Reload merged config (user + project), rebuild provider/sandbox/tools live.
                            let reload_res = (|| -> anyhow::Result<_> {
                                let loaded = config::load(cwd, explicit_config_path.as_deref())?;
                                let mut effective = loaded.config;
                                effective.provider = updated_cfg.provider;
                                if let Some(m) = updated_cfg
                                    .providers
                                    .get(updated_cfg.provider)
                                    .model
                                    .as_deref()
                                {
                                    effective.providers.get_mut(updated_cfg.provider).model =
                                        Some(m.to_string());
                                }
                                if cli_no_sandbox {
                                    effective.sandbox.enabled = false;
                                }
                                effective.validate()?;
                                let new_provider = crate::build_provider(&effective, false)?;
                                let new_sandbox = crate::init_sandbox_runtime(
                                    cwd,
                                    &effective,
                                    None,
                                    cli_no_sandbox,
                                    false,
                                    crate::SandboxVerbosity::Silent,
                                )?;
                                let new_guard = capy_tools::PathGuard::with_extra_denies(
                                    cwd,
                                    &effective.permissions.deny_paths,
                                )?;
                                Ok((effective, new_provider, new_sandbox, new_guard))
                            })();

                            match reload_res {
                                Ok((effective, new_provider, new_sandbox, new_guard)) => {
                                    // Keep per-folder prefs in sync if `/setup` changed provider/model.
                                    if explicit_config_path.is_none()
                                        && (effective.provider != app_config.provider
                                            || effective.resolved_model()
                                                != app_config.resolved_model())
                                        && project_prefs::load_for_project(cwd)
                                            .ok()
                                            .flatten()
                                            .is_some()
                                    {
                                        let _ = project_prefs::save_for_project(
                                            cwd,
                                            &ProjectPrefs {
                                                provider: Some(effective.provider),
                                                model: effective
                                                    .resolved_model()
                                                    .map(ToString::to_string),
                                                updated_at: None,
                                            },
                                        );
                                    }

                                    let catalog = ModelCatalog::load_best();
                                    let new_price = effective.price_for_with_catalog(
                                        effective.provider,
                                        new_provider.model(),
                                        &catalog,
                                    );
                                    let new_model = new_provider.model().to_string();
                                    let new_endpoint = new_provider.endpoint_display().to_string();
                                    let new_context =
                                        crate::build_context_manager(&effective, &loaded_prompts);
                                    let sandbox_warnings: Vec<String> = new_sandbox
                                        .status()
                                        .warnings()
                                        .into_iter()
                                        .map(|w| format!("warning: {w}"))
                                        .collect();
                                    sandbox_backend = new_sandbox
                                        .status()
                                        .startup_line()
                                        .unwrap_or_else(|| "disabled".into());
                                    let mcp_changed =
                                        effective.mcp_servers != app_config.mcp_servers;
                                    let agents_changed =
                                        effective.load_agents_md != app_config.load_agents_md;

                                    #[cfg(feature = "codeintel")]
                                    {
                                        let ci_needs_rebuild = effective.permissions.deny_paths
                                            != app_config.permissions.deny_paths
                                            || effective.codeintel != app_config.codeintel;
                                        if ci_needs_rebuild {
                                            if let Some(old_ci) = codeintel.take() {
                                                old_ci.shutdown().await;
                                            }
                                            crate::remove_codeintel_tools(&mut registry);
                                            if effective.codeintel.enabled
                                                && let Ok(Some(new_ci)) =
                                                    capy_codeintel::CodeIntel::start_if_eligible(
                                                        cwd,
                                                        new_guard.clone(),
                                                        effective.codeintel.clone(),
                                                        true,
                                                    )
                                                    .await
                                            {
                                                new_ci.register_tools(
                                                    &mut registry,
                                                    &loaded_prompts,
                                                    effective.timeout_secs,
                                                );
                                                codeintel = Some(new_ci);
                                            }
                                        }
                                    }

                                    #[cfg(feature = "codeintel")]
                                    let post_edit =
                                        codeintel.as_ref().map(|ci| ci.post_edit_hook());
                                    #[cfg(not(feature = "codeintel"))]
                                    let post_edit = None;
                                    crate::register_builtin_tools(
                                        &mut registry,
                                        crate::BuiltinToolsConfig {
                                            guard: &new_guard,
                                            prompts: &loaded_prompts,
                                            timeout_secs: effective.timeout_secs,
                                            sandbox: new_sandbox,
                                            extra_env: &[],
                                            post_edit,
                                            bg_jobs: Some(bg_jobs.clone()),
                                        },
                                        |t| t,
                                    );
                                    if let Some(ref bridge) = ide_bridge {
                                        bridge.update_path_guard(new_guard);
                                    }
                                    specs = registry.specs();

                                    provider = Some(new_provider);
                                    price = new_price;
                                    agent_config.max_turns = effective.max_turns;
                                    state.policy.set_rules(effective.permissions.clone());
                                    state.context = new_context;
                                    app_config = effective;

                                    let meter = context_meter(&state, &specs);
                                    let mut notices = vec![format!(
                                        "saved {} · active: {} @ {}",
                                        cfg_path.display(),
                                        new_model,
                                        new_endpoint
                                    )];
                                    if let Some(cp) = creds_path {
                                        notices.push(format!(
                                            "saved credentials to {} (mode 0600)",
                                            cp.display()
                                        ));
                                    }
                                    notices.extend(sandbox_warnings);
                                    if mcp_changed || agents_changed {
                                        notices.push(
                                            "note: MCP server / AGENTS.md changes take effect on next restart"
                                                .into(),
                                        );
                                    }
                                    let _ = driver_tx
                                        .send(DriverEvent::SetupSaved {
                                            model: new_model,
                                            endpoint: new_endpoint,
                                            price: new_price,
                                            context: Some(meter),
                                            show_reasoning: app_config.show_reasoning,
                                            theme: app_config.theme,
                                            theme_colors: app_config.theme_colors.clone(),
                                            notices,
                                        })
                                        .await;
                                }
                                Err(err) => {
                                    let _ = driver_tx
                                        .send(DriverEvent::SetupSaveFailed(format!(
                                            "saved config, but provider init failed: {err:#}"
                                        )))
                                        .await;
                                }
                            }
                        }
                        Err(err) => {
                            let _ = driver_tx
                                .send(DriverEvent::SetupSaveFailed(format!("{err:#}")))
                                .await;
                        }
                    }
                }
                UiCommand::Clear => {
                    state.history = vec![Message::System(state.system_prompt.clone())];
                    state.policy.clear_session_approvals();
                    last_parallel = None;
                    state.context.invalidate_anchor();
                    state.session = None;
                    let _ = driver_tx.send(DriverEvent::Cleared).await;
                    let _ = driver_tx
                        .send(DriverEvent::ContextUpdated(context_meter(&state, &specs)))
                        .await;
                }
                UiCommand::RequestUsage => {
                    let usage = state
                        .session
                        .as_ref()
                        .map(SessionWriter::usage)
                        .unwrap_or_default();
                    let status = state.context.status(&state.history, &specs);
                    let report = diagnostics::format_usage_summary(&usage, price, &status);
                    let _ = driver_tx.send(DriverEvent::UsageReport(report)).await;
                }
                cmd @ (UiCommand::SubmitPrompt(_) | UiCommand::SubmitPromptWithContext { .. }) => {
                    if let Some(ref bridge) = ide_bridge {
                        bridge.touch_active();
                    }
                    let (prompt, attachments) = match cmd {
                        UiCommand::SubmitPrompt(p) => (p, Vec::new()),
                        UiCommand::SubmitPromptWithContext {
                            prompt,
                            attachments,
                        } => (prompt, attachments),
                        _ => unreachable!(),
                    };
                    let Some(active_provider) = provider.as_deref() else {
                        if !attachments.is_empty() {
                            let _ = driver_tx
                                .send(DriverEvent::RestorePinnedContext(attachments))
                                .await;
                        }
                        let _ = driver_tx
                            .send(DriverEvent::Error(
                                "no provider configured yet — run /setup first".into(),
                            ))
                            .await;
                        let _ = driver_tx
                            .send(DriverEvent::TurnFinished {
                                cancelled: true,
                                summary: None,
                            })
                            .await;
                        continue;
                    };
                    let task =
                        crate::ide::format_prompt_with_tui_attachments(&prompt, &attachments);

                    #[cfg(feature = "wasm")]
                    sync_wasm_tui(
                        &mut wasm_manager,
                        &mut registry,
                        &mut specs,
                        &agent_tx,
                        &driver_tx,
                    )
                    .await;

                    if state.session.is_none() {
                        match SessionWriter::create(cwd, active_provider.model()) {
                            Ok(new_session) => {
                                let short = new_session.short_id().to_string();
                                state.session =
                                    Some(new_session.with_quiet(true).with_record_full_requests(
                                        app_config.checkpoints.record_full_requests,
                                    ));
                                let _ = driver_tx.send(DriverEvent::SessionId(short.clone())).await;
                                let _ = driver_tx
                                    .send(DriverEvent::Notice(format!("session {short}")))
                                    .await;
                            }
                            Err(err) => {
                                let _ = driver_tx
                                    .send(DriverEvent::Notice(format!(
                                        "warning: couldn't start session file: {err}"
                                    )))
                                    .await;
                            }
                        }
                    }

                    state.history.push(Message::User(task.clone()));
                    if let Some(session) = state.session.as_mut() {
                        session.append_or_warn(&SessionEvent::UserMessage {
                            text: task,
                            ts: session::utc_now_rfc3339(),
                        });
                    }

                    let mut cp_hook = capy_replay::AgentCheckpointHook::new(
                        time_travel::checkpoint_manager_for(cwd, &app_config),
                    );
                    let outcome = {
                        let cancel_notify = Arc::new(Notify::new());
                        let rt = agent::Runtime {
                            provider: active_provider,
                            config: &agent_config,
                            registry: &registry,
                        };
                        let turn_state = agent::TurnState {
                            policy: &mut state.policy,
                            history: &mut state.history,
                            session: state.session.as_mut(),
                            context: &mut state.context,
                        };
                        let hooks = agent::TurnHooks {
                            checkpoint_hook: Some(&mut cp_hook),
                            ..agent::TurnHooks::default()
                        };
                        run_cancellable_with_cmds(
                            agent::run_cancellable_with_hooks(
                                rt,
                                turn_state,
                                agent_tx.clone(),
                                cancel_notify.notified(),
                                hooks,
                            ),
                            &mut cmd_rx,
                            &cancel_notify,
                            &mut quit_requested,
                        )
                        .await
                    };
                    for w in cp_hook.take_warnings() {
                        let _ = driver_tx.send(DriverEvent::Notice(w)).await;
                    }

                    let _ = driver_tx
                        .send(DriverEvent::ContextUpdated(context_meter(&state, &specs)))
                        .await;

                    match outcome {
                        TurnOutcome::Completed(Ok(())) => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: false,
                                    summary: None,
                                })
                                .await;
                        }
                        TurnOutcome::Cancelled => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: Some("[cancelled]".into()),
                                })
                                .await;
                        }
                        TurnOutcome::ResetForced { reason } => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: Some(format!("[reset forced: {reason}]")),
                                })
                                .await;
                        }
                        TurnOutcome::EarlyWrapUp { attempts } => {
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: Some(format!(
                                        "[early wrap-up after {attempts} attempt(s)]"
                                    )),
                                })
                                .await;
                        }
                        TurnOutcome::Completed(Err(err)) => {
                            let _ = driver_tx
                                .send(DriverEvent::Error(format!(
                                    "{:#}",
                                    anyhow::Error::from(err)
                                )))
                                .await;
                            let _ = driver_tx
                                .send(DriverEvent::TurnFinished {
                                    cancelled: true,
                                    summary: None,
                                })
                                .await;
                        }
                    }

                    if quit_requested {
                        break;
                    }
                }
            }
        }
        bg_tasks.abort_all();
        #[cfg(feature = "codeintel")]
        if let Some(ci) = codeintel.take() {
            ci.shutdown().await;
        }
        drop(agent_tx);
        drop(driver_tx);
        (state, price)
    });

    let tui_res = run_tui(tui_config, channels).await;
    let driver_out = driver_handle.await;
    let _final_state = tui_res?;

    if let Ok((state, final_price)) = driver_out
        && let Some(session) = state.session.as_ref()
        && session.usage().model_calls > 0
    {
        eprintln!(
            "{DIM}{}{RESET}",
            session.usage().format_with_price(final_price)
        );
    }
    Ok(())
}

struct TuiParallelCtx<'a> {
    cwd: &'a Path,
    app_config: &'a AppConfig,
    loaded_prompts: &'a Prompts,
    has_provider: bool,
    price: Option<ModelPrice>,
    allow_writes: bool,
    cli_no_sandbox: bool,
    cli_temperature: Option<f32>,
    specs: &'a [ToolSpec],
    driver_tx: &'a mpsc::Sender<DriverEvent>,
    cmd_rx: &'a mut mpsc::Receiver<UiCommand>,
    state: &'a mut repl::ReplState,
    last_parallel: &'a mut Option<crate::parallel::LastParallelRun>,
    quit_requested: &'a mut bool,
}

async fn handle_tui_parallel(ctx: TuiParallelCtx<'_>, args_raw: &str) {
    let parsed = match crate::parallel::parse_parallel_slash_args(args_raw) {
        Ok(p) => p,
        Err(msg) => {
            let _ = ctx.driver_tx.send(DriverEvent::Error(msg)).await;
            let _ = ctx
                .driver_tx
                .send(DriverEvent::TurnFinished {
                    cancelled: true,
                    summary: None,
                })
                .await;
            return;
        }
    };

    if let Some(id) = parsed.diff_attempt {
        match ctx
            .last_parallel
            .as_ref()
            .and_then(|p| p.outcome.attempts.iter().find(|a| a.attempt_id == id))
        {
            Some(a) => {
                let preview = if a.diff.display_diff.is_empty() {
                    format!("attempt #{id}: (empty diff)")
                } else {
                    format!(
                        "attempt #{id} (+{}/-{}):\n{}",
                        a.diff_added_lines,
                        a.diff_removed_lines,
                        capy_core::text::sanitize_terminal_text(&a.diff.display_diff)
                    )
                };
                let _ = ctx.driver_tx.send(DriverEvent::Notice(preview)).await;
            }
            None => {
                let _ = ctx
                    .driver_tx
                    .send(DriverEvent::Error(format!(
                        "attempt #{id} not found in last /parallel run"
                    )))
                    .await;
            }
        }
        let _ = ctx
            .driver_tx
            .send(DriverEvent::TurnFinished {
                cancelled: false,
                summary: None,
            })
            .await;
        return;
    }

    if let Some(id) = parsed.apply_attempt {
        let candidate = ctx.last_parallel.as_ref().and_then(|p| {
            p.outcome
                .attempts
                .iter()
                .find(|a| a.attempt_id == id)
                .cloned()
        });
        match (ctx.last_parallel.as_ref(), candidate) {
            (Some(prev), Some(cand)) => {
                if cand.diff.patch.is_empty() {
                    let _ = ctx
                        .driver_tx
                        .send(DriverEvent::Notice(format!(
                            "attempt #{id} has an empty diff; nothing to apply"
                        )))
                        .await;
                } else {
                    let row = prev.outcome.telemetry.format_go_nogo_row(
                        &crate::parallel::today_yyyy_mm_dd(),
                        ctx.app_config.resolved_model().unwrap_or("unknown"),
                        crate::provider_kind_name(ctx.app_config.provider),
                        prev.outcome.attempts.len(),
                        "tui /parallel",
                    );
                    let body =
                        crate::parallel::format_diff_preview_body(&prev.outcome, &cand, &row);
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    let _ = ctx
                        .driver_tx
                        .send(DriverEvent::ConfirmNeeded {
                            title: format!("Apply parallel attempt #{}?", cand.attempt_id),
                            body,
                            respond: tx,
                        })
                        .await;
                    if rx.await.unwrap_or(false) {
                        let cp_sid = ctx.state.session.as_ref().map(|s| s.id());
                        match crate::parallel::apply_patch_with_safety_checkpoint(
                            ctx.cwd,
                            ctx.app_config,
                            cp_sid,
                            &cand.diff.patch,
                        )
                        .await
                        {
                            Ok(()) => {
                                crate::parallel::append_parallel_summary_to_session(
                                    &mut ctx.state.history,
                                    ctx.state.session.as_mut(),
                                    &prev.task,
                                    &prev.outcome,
                                    &cand,
                                );
                                let _ = ctx
                                    .driver_tx
                                    .send(DriverEvent::ContextUpdated(context_meter(
                                        ctx.state, ctx.specs,
                                    )))
                                    .await;
                                let _ = ctx
                                    .driver_tx
                                    .send(DriverEvent::Notice(format!(
                                        "applied attempt #{} (+{}/-{}) to workspace",
                                        cand.attempt_id,
                                        cand.diff_added_lines,
                                        cand.diff_removed_lines
                                    )))
                                    .await;
                            }
                            Err(err) => {
                                let _ = ctx
                                    .driver_tx
                                    .send(DriverEvent::Error(format!(
                                        "failed applying attempt #{}: {err}",
                                        cand.attempt_id
                                    )))
                                    .await;
                            }
                        }
                    }
                }
            }
            _ => {
                let _ = ctx
                    .driver_tx
                    .send(DriverEvent::Error(format!(
                        "attempt #{id} not found in last /parallel run"
                    )))
                    .await;
            }
        }
        let _ = ctx
            .driver_tx
            .send(DriverEvent::TurnFinished {
                cancelled: false,
                summary: None,
            })
            .await;
        return;
    }

    if !ctx.has_provider {
        let _ = ctx
            .driver_tx
            .send(DriverEvent::Error(
                "no provider configured — run /setup first".into(),
            ))
            .await;
        let _ = ctx
            .driver_tx
            .send(DriverEvent::TurnFinished {
                cancelled: true,
                summary: None,
            })
            .await;
        return;
    }

    let built_prov = match crate::build_provider(ctx.app_config, false) {
        Ok(p) => Arc::<dyn Provider>::from(p),
        Err(err) => {
            let _ = ctx
                .driver_tx
                .send(DriverEvent::Error(format!("{err:#}")))
                .await;
            let _ = ctx
                .driver_tx
                .send(DriverEvent::TurnFinished {
                    cancelled: true,
                    summary: None,
                })
                .await;
            return;
        }
    };

    if ctx.state.session.is_none()
        && let Ok(new_session) = SessionWriter::create(ctx.cwd, built_prov.model())
    {
        let short = new_session.short_id().to_string();
        ctx.state.session = Some(
            new_session
                .with_quiet(true)
                .with_record_full_requests(ctx.app_config.checkpoints.record_full_requests),
        );
        let _ = ctx.driver_tx.send(DriverEvent::SessionId(short)).await;
    }

    let parent_session_id = ctx.state.session.as_ref().map(|s| s.id().to_string());
    let prepared =
        match crate::parallel::prepare_parallel_run(crate::parallel::PrepareParallelParams {
            cwd: ctx.cwd,
            app_config: ctx.app_config,
            loaded_prompts: ctx.loaded_prompts,
            provider: Arc::clone(&built_prov),
            price: ctx.price,
            task: parsed.task.clone(),
            attempts: parsed.attempts,
            concurrency: parsed.concurrency,
            model_concurrency: parsed.model_concurrency,
            explicit_check: parsed.check.as_deref(),
            trust_override: false,
            diversity: parsed.diversity,
            wait_all: parsed.wait_all,
            model_judge: parsed.model_judge,
            judge_model: parsed.judge_model.as_deref(),
            shared_target: parsed.shared_target,
            allow_writes: ctx.allow_writes,
            dangerously_allow_all: false,
            no_sandbox: ctx.cli_no_sandbox,
            fail_closed_sandbox: false,
            quiet_warnings: true,
            interactive_manual_fallback: true,
            temperature: ctx.cli_temperature,
            parent_session_id,
            seed_history: ctx.state.history.clone(),
        }) {
            Ok(p) => p,
            Err(err) => {
                let _ = ctx
                    .driver_tx
                    .send(DriverEvent::Error(format!("{err:#}")))
                    .await;
                let _ = ctx
                    .driver_tx
                    .send(DriverEvent::TurnFinished {
                        cancelled: true,
                        summary: None,
                    })
                    .await;
                return;
            }
        };

    let cancel_tok = tokio_util::sync::CancellationToken::new();
    let (prog_tx, mut prog_rx) =
        tokio::sync::mpsc::channel::<capy_harness::parallel::ParallelProgressEvent>(128);
    let prog_driver_tx = ctx.driver_tx.clone();
    let prog_task = tokio::spawn(async move {
        let mut states = std::collections::BTreeMap::new();
        while let Some(ev) = prog_rx.recv().await {
            states.insert(ev.attempt_id, ev.stage);
            let line = crate::parallel::format_progress_line(&states);
            let _ = prog_driver_tx
                .send(DriverEvent::Notice(format!("[{line}]")))
                .await;
        }
    });

    let parallel_res = {
        let mut fut = std::pin::pin!(capy_harness::parallel::run_parallel_attempts(
            prepared.cfg,
            prepared.factory,
            prepared.judge_provider,
            Some(prepared.chain_id),
            cancel_tok.clone(),
            Some(prog_tx),
        ));
        let mut cmd_open = true;
        loop {
            tokio::select! {
                res = &mut fut => break res,
                maybe_cmd = ctx.cmd_rx.recv(), if cmd_open => match maybe_cmd {
                    Some(UiCommand::CancelTurn | UiCommand::ForceStop) => {
                        cancel_tok.cancel();
                    }
                    Some(UiCommand::Quit) => {
                        cancel_tok.cancel();
                        *ctx.quit_requested = true;
                    }
                    None => {
                        cmd_open = false;
                        cancel_tok.cancel();
                        *ctx.quit_requested = true;
                    }
                    Some(_) => {}
                }
            }
        }
    };
    let _ = prog_task.await;

    match parallel_res {
        Ok(outcome) => {
            let go_nogo_row = outcome.telemetry.format_go_nogo_row(
                &crate::parallel::today_yyyy_mm_dd(),
                built_prov.model(),
                crate::provider_kind_name(ctx.app_config.provider),
                parsed.attempts,
                &format!("tui /parallel, diversity={}", parsed.diversity.as_str()),
            );
            let summary_block = format!(
                "{}\n\n3a telemetry row:\n{go_nogo_row}",
                outcome.comparison_table()
            );
            let _ = ctx.driver_tx.send(DriverEvent::Notice(summary_block)).await;

            // Store before interactive confirmation/apply so failed applies stay inspectable.
            let cancelled = outcome.cancelled_by_user;
            *ctx.last_parallel = Some(crate::parallel::LastParallelRun {
                task: parsed.task.clone(),
                outcome,
            });
            let stored = ctx.last_parallel.as_ref().expect("just stored");
            let candidate = crate::parallel::select_default_candidate(&stored.outcome).cloned();

            if !cancelled
                && let Some(cand) = candidate
                && !cand.diff.patch.is_empty()
            {
                let body =
                    crate::parallel::format_diff_preview_body(&stored.outcome, &cand, &go_nogo_row);
                let title = if stored.outcome.winner().is_some() {
                    format!("Apply winning attempt #{}?", cand.attempt_id)
                } else {
                    format!(
                        "Apply attempt #{} (use /parallel --apply-attempt <id> for others)?",
                        cand.attempt_id
                    )
                };
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctx
                    .driver_tx
                    .send(DriverEvent::ConfirmNeeded {
                        title,
                        body,
                        respond: tx,
                    })
                    .await;
                if rx.await.unwrap_or(false) {
                    let cp_sid = ctx.state.session.as_ref().map(|s| s.id());
                    match crate::parallel::apply_patch_with_safety_checkpoint(
                        ctx.cwd,
                        ctx.app_config,
                        cp_sid,
                        &cand.diff.patch,
                    )
                    .await
                    {
                        Ok(()) => {
                            crate::parallel::append_parallel_summary_to_session(
                                &mut ctx.state.history,
                                ctx.state.session.as_mut(),
                                &stored.task,
                                &stored.outcome,
                                &cand,
                            );
                            let _ = ctx
                                .driver_tx
                                .send(DriverEvent::ContextUpdated(context_meter(
                                    ctx.state, ctx.specs,
                                )))
                                .await;
                            let _ = ctx
                                .driver_tx
                                .send(DriverEvent::Notice(format!(
                                    "applied attempt #{} (+{}/-{}) to workspace",
                                    cand.attempt_id, cand.diff_added_lines, cand.diff_removed_lines
                                )))
                                .await;
                        }
                        Err(err) => {
                            let _ = ctx
                                .driver_tx
                                .send(DriverEvent::Error(format!("failed applying patch: {err}")))
                                .await;
                        }
                    }
                } else {
                    let _ = ctx
                        .driver_tx
                        .send(DriverEvent::Notice(
                            "declined patch; workspace untouched (use `/parallel --diff <id>` or `/parallel --apply-attempt <id>` to inspect/apply any attempt)".into(),
                        ))
                        .await;
                }
            }
            let _ = ctx
                .driver_tx
                .send(DriverEvent::TurnFinished {
                    cancelled,
                    summary: cancelled.then(|| "[cancelled]".into()),
                })
                .await;
        }
        Err(err) => {
            let _ = ctx
                .driver_tx
                .send(DriverEvent::Error(format!("{err:#}")))
                .await;
            let _ = ctx
                .driver_tx
                .send(DriverEvent::TurnFinished {
                    cancelled: true,
                    summary: None,
                })
                .await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn run_cancellable_with_cmds_stops_polling_after_cmd_channel_closes() {
        let (cmd_tx, mut cmd_rx) = mpsc::channel(4);
        let cancel = Notify::new();
        let mut quit = false;
        drop(cmd_tx);

        // Future finishes shortly after `cmd_tx` is dropped; `cmd_rx.recv()` must NOT busy-spin.
        let out = run_cancellable_with_cmds(
            async {
                tokio::time::sleep(Duration::from_millis(20)).await;
                42
            },
            &mut cmd_rx,
            &cancel,
            &mut quit,
        )
        .await;
        assert_eq!(out, 42);
        assert!(quit);
    }
}
