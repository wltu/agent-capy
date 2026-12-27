use crate::cli::{DIM, RESET};
use crate::repl;
use capy_core::agent::{self, TurnOutcome};
use capy_core::config::{self, ModelPrice};
use capy_core::message::Message;
use capy_core::session::{self, SessionEvent, SessionWriter};
use capy_tui::{
    ContextMeter, DriverEvent, HistorySeed, TuiChannels, TuiConfig, UiCommand, UiMode,
    init_file_logging, run_tui, should_use_ascii,
};
use std::path::Path;
use std::sync::Arc;
use tokio::sync::{Notify, mpsc};

pub struct ReplTuiOptions {
    pub show_reasoning: bool,
    pub price: Option<ModelPrice>,
    pub ascii: bool,
    pub mouse: bool,
    pub initial_notices: Vec<String>,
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
    rt: agent::Runtime<'_>,
    cwd: &Path,
    mut state: repl::ReplState,
    opts: ReplTuiOptions,
) -> anyhow::Result<()> {
    init_tui_logging();

    let specs = rt.registry.specs();
    let initial_status = state.context.status(&state.history, &specs);
    let initial_context = Some(ContextMeter {
        estimated_tokens: initial_status.estimated_tokens,
        threshold_tokens: initial_status.threshold_tokens,
        context_window: initial_status.context_window,
    });

    let tui_config = TuiConfig {
        mode: UiMode::Repl,
        model: rt.provider.model().to_string(),
        endpoint: rt.provider.endpoint_display().to_string(),
        cwd_label: cwd_label(cwd),
        session_short_id: state.session.as_ref().map(|s| s.short_id().to_string()),
        show_reasoning: opts.show_reasoning,
        price: opts.price,
        ascii_only: should_use_ascii(opts.ascii),
        mouse_capture: opts.mouse,
        initial_notices: opts.initial_notices,
        initial_history: history_seeds(&state.history),
        initial_context,
    };

    let (agent_tx, agent_rx) = mpsc::channel(128);
    let (driver_tx, driver_rx) = mpsc::channel(64);
    let (cmd_tx, mut cmd_rx) = mpsc::channel(32);

    let channels = TuiChannels {
        agent_rx,
        run_rx: None,
        driver_rx,
        cmd_tx,
    };

    let price = opts.price;
    let driver = async {
        let mut quit_requested = false;
        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                UiCommand::Quit | UiCommand::ForceStop => break,
                UiCommand::CancelTurn => {}
                UiCommand::Clear => {
                    state.history = vec![Message::System(state.system_prompt.clone())];
                    state.context.invalidate_anchor();
                    state.session = None;
                    let status = state.context.status(&state.history, &specs);
                    let _ = driver_tx.send(DriverEvent::Cleared).await;
                    let _ = driver_tx
                        .send(DriverEvent::ContextUpdated(ContextMeter {
                            estimated_tokens: status.estimated_tokens,
                            threshold_tokens: status.threshold_tokens,
                            context_window: status.context_window,
                        }))
                        .await;
                }
                UiCommand::RequestUsage => {
                    let usage = state
                        .session
                        .as_ref()
                        .map(SessionWriter::usage)
                        .unwrap_or_default();
                    let status = state.context.status(&state.history, &specs);
                    let report = if usage.model_calls == 0 {
                        format!(
                            "no model calls yet · context: ~{} / {} tokens ({}%)",
                            status.estimated_tokens,
                            status.context_window,
                            status.pct_of_window()
                        )
                    } else {
                        format!(
                            "{} · context: ~{} / {} tokens ({}%)",
                            usage.format_with_price(price),
                            status.estimated_tokens,
                            status.context_window,
                            status.pct_of_window()
                        )
                    };
                    let _ = driver_tx.send(DriverEvent::UsageReport(report)).await;
                }
                UiCommand::SubmitPrompt(task) => {
                    if state.session.is_none() {
                        match SessionWriter::create(cwd, rt.provider.model()) {
                            Ok(new_session) => {
                                let short = new_session.short_id().to_string();
                                state.session = Some(new_session.with_quiet(true));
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

                    let outcome = {
                        let cancel_notify = Arc::new(Notify::new());
                        let turn_state = agent::TurnState {
                            policy: &mut state.policy,
                            history: &mut state.history,
                            session: state.session.as_mut(),
                            context: &mut state.context,
                        };

                        let mut turn_fut = std::pin::pin!(agent::run_cancellable(
                            rt,
                            turn_state,
                            agent_tx.clone(),
                            cancel_notify.notified(),
                        ));

                        let mut cmd_open = true;
                        loop {
                            tokio::select! {
                                res = &mut turn_fut => break res,
                                maybe_cmd = cmd_rx.recv(), if cmd_open => {
                                    match maybe_cmd {
                                        Some(UiCommand::CancelTurn) => {
                                            cancel_notify.notify_one();
                                        }
                                        Some(UiCommand::Quit | UiCommand::ForceStop) | None => {
                                            cmd_open = false;
                                            quit_requested = true;
                                            cancel_notify.notify_one();
                                        }
                                        Some(_) => {}
                                    }
                                }
                            }
                        }
                    };

                    let status = state.context.status(&state.history, &specs);
                    let _ = driver_tx
                        .send(DriverEvent::ContextUpdated(ContextMeter {
                            estimated_tokens: status.estimated_tokens,
                            threshold_tokens: status.threshold_tokens,
                            context_window: status.context_window,
                        }))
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
        drop(agent_tx);
        drop(driver_tx);
    };

    let (tui_res, ()) = tokio::join!(run_tui(tui_config, channels), driver);
    let _final_state = tui_res?;

    if let Some(session) = state.session.as_ref()
        && session.usage().model_calls > 0
    {
        eprintln!("{DIM}{}{RESET}", session.usage().format_with_price(price));
    }

    Ok(())
}
