use crate::protocol::{DriverEvent, TuiConfig, UiCommand};
use crate::state::AppState;
use crate::terminal::TerminalGuard;
use crate::ui;
use capy_core::agent::{AgentEvent, ApprovalDecision};
use capy_harness::runner::RunEvent;
use crossterm::event::{
    Event, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEvent, MouseEventKind,
};
use futures_util::StreamExt;
use std::time::Duration;
use tokio::sync::mpsc;

const TICK_INTERVAL: Duration = Duration::from_millis(33);

/// Channels connecting `capy-tui` to the agent/run driver in `src/`.
pub struct TuiChannels {
    pub agent_rx: mpsc::Receiver<AgentEvent>,
    pub run_rx: Option<mpsc::Receiver<RunEvent>>,
    pub driver_rx: mpsc::Receiver<DriverEvent>,
    pub cmd_tx: mpsc::Sender<UiCommand>,
}

/// Runs the interactive `ratatui` event loop until the user quits or the
/// driver closes. Restores cooked terminal mode on normal exit or panic.
pub async fn run_tui(config: TuiConfig, mut channels: TuiChannels) -> anyhow::Result<AppState> {
    let mouse_capture = config.mouse_capture;
    let mut guard = TerminalGuard::enter(mouse_capture)?;
    let mut state = AppState::new(config);

    // Optional Gate 12 forced-panic hook to verify cooked-mode restoration.
    if std::env::var_os("CAPY_TUI_TEST_PANIC").is_some_and(|v| v == "1") {
        panic!("CAPY_TUI_TEST_PANIC=1 triggered deliberate panic for terminal restore check");
    }

    guard
        .terminal_mut()
        .draw(|frame| ui::render(frame, &mut state))?;
    state.dirty = false;

    let mut term_events = EventStream::new();
    let mut tick = tokio::time::interval(TICK_INTERVAL);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut agent_open = true;
    let mut driver_open = true;

    while !state.should_quit {
        let mut draw_now = false;

        tokio::select! {
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) => {
                        if let Some(cmd) = handle_key_event(&mut state, key) {
                            let _ = channels.cmd_tx.send(cmd).await;
                        }
                        draw_now = true;
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        handle_mouse_event(&mut state, mouse);
                        draw_now = true;
                    }
                    Some(Ok(Event::Resize(_, _))) => {
                        state.clamp_scrolls_on_resize();
                        draw_now = true;
                    }
                    Some(Ok(_)) => {}
                    Some(Err(err)) => {
                        tracing::warn!("terminal event stream error: {err}");
                        break;
                    }
                    None => break,
                }
            }
            maybe_agent = channels.agent_rx.recv(), if agent_open => {
                match maybe_agent {
                    Some(ev) => state.apply_agent_event(ev),
                    None => agent_open = false,
                }
            }
            maybe_run = recv_optional(&mut channels.run_rx), if channels.run_rx.is_some() => {
                match maybe_run {
                    Some(ev) => state.apply_run_event(ev),
                    None => channels.run_rx = None,
                }
            }
            maybe_driver = channels.driver_rx.recv(), if driver_open => {
                match maybe_driver {
                    Some(ev) => state.apply_driver_event(ev),
                    None => {
                        driver_open = false;
                        if !state.is_run_mode() {
                            state.should_quit = true;
                        } else if !state.is_run_finished() {
                            state.mark_run_terminated_unexpectedly();
                        }
                    }
                }
            }
            _ = tick.tick() => {
                state.on_tick();
                if state.dirty {
                    draw_now = true;
                }
            }
        }

        if draw_now && !state.should_quit {
            guard
                .terminal_mut()
                .draw(|frame| ui::render(frame, &mut state))?;
            state.dirty = false;
        }
    }

    drop(guard);
    Ok(state)
}

async fn recv_optional<T>(rx: &mut Option<mpsc::Receiver<T>>) -> Option<T> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

/// Pure key-event handler returning an optional `UiCommand` to dispatch to the
/// driver. Exposed for deterministic unit testing without a TTY.
pub fn handle_key_event(state: &mut AppState, key: KeyEvent) -> Option<UiCommand> {
    if key.kind != KeyEventKind::Press {
        return None;
    }

    // 1. Approval modal captures all keys while open.
    if state.pending_approval.is_some() {
        return handle_modal_key(state, key);
    }

    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);

    // 2. Global scrolling & pane toggles (work in both REPL and Run mode).
    match key.code {
        KeyCode::PageUp => {
            let step = state.conv_viewport_height.saturating_sub(2).max(1);
            state.scroll_conversation_up(step);
            return None;
        }
        KeyCode::PageDown => {
            let step = state.conv_viewport_height.saturating_sub(2).max(1);
            state.scroll_conversation_down(step);
            return None;
        }
        KeyCode::Up if shift => {
            state.scroll_conversation_up(1);
            return None;
        }
        KeyCode::Down if shift => {
            state.scroll_conversation_down(1);
            return None;
        }
        KeyCode::Char('u' | 'U') if ctrl => {
            let step = (state.conv_viewport_height / 2).max(1);
            state.scroll_conversation_up(step);
            return None;
        }
        KeyCode::Char('r' | 'R') if alt => {
            state.show_reasoning = !state.show_reasoning;
            state.push_notice(if state.show_reasoning {
                "reasoning visible"
            } else {
                "reasoning hidden"
            });
            return None;
        }
        KeyCode::Char('t' | 'T') if alt => {
            state.show_activity = !state.show_activity;
            state.dirty = true;
            return None;
        }
        KeyCode::F(2) => {
            state.show_activity = !state.show_activity;
            state.dirty = true;
            return None;
        }
        _ => {}
    }

    // 3. `capy run` dashboard controls.
    if state.is_run_mode() {
        if state.is_run_finished() {
            match key.code {
                KeyCode::Char('q' | 'Q') | KeyCode::Enter | KeyCode::Esc => {
                    state.should_quit = true;
                    return Some(UiCommand::Quit);
                }
                KeyCode::Char('c' | 'C' | 'd' | 'D') if ctrl => {
                    state.should_quit = true;
                    return Some(UiCommand::Quit);
                }
                _ => return None,
            }
        }
        if ctrl && matches!(key.code, KeyCode::Char('c' | 'C')) {
            state.ctrl_c_in_run = state.ctrl_c_in_run.saturating_add(1);
            state.dirty = true;
            if state.ctrl_c_in_run == 1 {
                state.push_notice(
                    "received Ctrl-C; saving WIP state cleanly (press Ctrl-C again to force exit)",
                );
                return Some(UiCommand::CancelTurn);
            }
            state.should_quit = true;
            return Some(UiCommand::ForceStop);
        }
        if matches!(key.code, KeyCode::Up) {
            state.scroll_conversation_up(1);
        } else if matches!(key.code, KeyCode::Down) {
            state.scroll_conversation_down(1);
        } else if ctrl && matches!(key.code, KeyCode::Char('d' | 'D')) {
            let step = (state.conv_viewport_height / 2).max(1);
            state.scroll_conversation_down(step);
        }
        return None;
    }

    // 4. REPL controls & input box editing.
    if ctrl {
        return match key.code {
            KeyCode::Char('c' | 'C') => {
                if state.turn_active {
                    state.push_notice("cancelling turn...");
                    Some(UiCommand::CancelTurn)
                } else if !state.input.is_empty() {
                    state.input.clear();
                    state.dirty = true;
                    None
                } else {
                    None
                }
            }
            KeyCode::Char('d' | 'D') => {
                if state.input.is_empty() && !state.turn_active {
                    state.should_quit = true;
                    Some(UiCommand::Quit)
                } else {
                    let step = (state.conv_viewport_height / 2).max(1);
                    state.scroll_conversation_down(step);
                    None
                }
            }
            KeyCode::Char('j' | 'J') => {
                if !state.turn_active {
                    state.input.insert_newline();
                    state.dirty = true;
                }
                None
            }
            KeyCode::Char('a' | 'A') => {
                state.input.move_home();
                state.dirty = true;
                None
            }
            KeyCode::Char('e' | 'E') => {
                state.input.move_end();
                state.dirty = true;
                None
            }
            _ => None,
        };
    }

    // While a turn is running in REPL mode, ignore normal typing into the box.
    if state.turn_active {
        return None;
    }

    match key.code {
        KeyCode::Enter if alt || shift => {
            state.input.insert_newline();
            state.dirty = true;
            None
        }
        KeyCode::Enter => {
            let submitted = state.input.take_submission();
            state.dirty = true;
            let trimmed = submitted.trim();
            match trimmed {
                "" => None,
                "/exit" | "/quit" => {
                    state.should_quit = true;
                    Some(UiCommand::Quit)
                }
                "/clear" => Some(UiCommand::Clear),
                "/usage" => Some(UiCommand::RequestUsage),
                "/reasoning" => {
                    state.show_reasoning = !state.show_reasoning;
                    state.push_notice(if state.show_reasoning {
                        "reasoning visible"
                    } else {
                        "reasoning hidden"
                    });
                    None
                }
                other => {
                    state.push_user_message(other.to_string());
                    Some(UiCommand::SubmitPrompt(other.to_string()))
                }
            }
        }
        KeyCode::Backspace => {
            state.input.backspace();
            state.dirty = true;
            None
        }
        KeyCode::Delete => {
            state.input.delete();
            state.dirty = true;
            None
        }
        KeyCode::Left => {
            state.input.move_left();
            state.dirty = true;
            None
        }
        KeyCode::Right => {
            state.input.move_right();
            state.dirty = true;
            None
        }
        KeyCode::Home => {
            state.input.move_home();
            state.dirty = true;
            None
        }
        KeyCode::End => {
            state.input.move_end();
            state.dirty = true;
            None
        }
        KeyCode::Up => {
            if state.input.is_on_first_line() && state.input.history_up() {
                state.dirty = true;
            }
            None
        }
        KeyCode::Down => {
            if state.input.is_on_last_line() && state.input.history_down() {
                state.dirty = true;
            }
            None
        }
        KeyCode::Char(c) if !alt => {
            state.input.insert_char(c);
            state.dirty = true;
            None
        }
        _ => None,
    }
}

fn handle_modal_key(state: &mut AppState, key: KeyEvent) -> Option<UiCommand> {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    if ctrl {
        return match key.code {
            KeyCode::Char('c' | 'C') => {
                state.resolve_approval(ApprovalDecision::Cancel);
                Some(UiCommand::CancelTurn)
            }
            KeyCode::Char('d' | 'D') => {
                state.resolve_approval(ApprovalDecision::Decline);
                None
            }
            _ => None,
        };
    }

    let allow_session = state
        .pending_approval
        .as_ref()
        .is_some_and(|p| p.allow_session);
    let page = state
        .pending_approval
        .as_ref()
        .map_or(5, |p| p.viewport_height.saturating_sub(2).max(1));

    match key.code {
        KeyCode::Char('y' | 'Y') => {
            state.resolve_approval(ApprovalDecision::Approve);
        }
        KeyCode::Char('a' | 'A') if allow_session => {
            state.resolve_approval(ApprovalDecision::ApproveSession);
        }
        KeyCode::Char('n' | 'N') | KeyCode::Esc => {
            state.resolve_approval(ApprovalDecision::Decline);
        }
        KeyCode::Char('j' | 'J') | KeyCode::Down => {
            state.scroll_modal_down(1);
        }
        KeyCode::Char('k' | 'K') | KeyCode::Up => {
            state.scroll_modal_up(1);
        }
        KeyCode::PageDown => {
            state.scroll_modal_down(page);
        }
        KeyCode::PageUp => {
            state.scroll_modal_up(page);
        }
        // Enter is intentionally ignored inside the modal to prevent accidental declines.
        _ => {}
    }
    None
}

fn handle_mouse_event(state: &mut AppState, mouse: MouseEvent) {
    match mouse.kind {
        MouseEventKind::ScrollUp => {
            if state.pending_approval.is_some() {
                state.scroll_modal_up(3);
            } else {
                state.scroll_conversation_up(3);
            }
        }
        MouseEventKind::ScrollDown => {
            if state.pending_approval.is_some() {
                state.scroll_modal_down(3);
            } else {
                state.scroll_conversation_down(3);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ContextMeter, UiMode};
    use tokio::sync::oneshot;

    fn sample_state() -> AppState {
        AppState::new(TuiConfig {
            mode: UiMode::Repl,
            model: "qwen3:8b".into(),
            endpoint: "http://localhost:11434".into(),
            cwd_label: "agent-capy".into(),
            session_short_id: None,
            show_reasoning: true,
            price: None,
            ascii_only: false,
            mouse_capture: false,
            initial_notices: vec![],
            initial_history: vec![],
            initial_context: Some(ContextMeter {
                estimated_tokens: 1_000,
                threshold_tokens: 24_000,
                context_window: 32_000,
            }),
        })
    }

    #[test]
    fn slash_commands_and_prompts_dispatch_expected_ui_commands() {
        let mut state = sample_state();
        for ch in "/usage".chars() {
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            );
        }
        assert_eq!(
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)
            ),
            Some(UiCommand::RequestUsage)
        );

        for ch in "/clear".chars() {
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            );
        }
        assert_eq!(
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)
            ),
            Some(UiCommand::Clear)
        );

        for ch in "hello".chars() {
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            );
        }
        assert_eq!(
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)
            ),
            Some(UiCommand::SubmitPrompt("hello".into()))
        );
        assert!(state.turn_active);

        // Ctrl-C during active turn cancels it.
        assert_eq!(
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
            ),
            Some(UiCommand::CancelTurn)
        );
    }

    #[test]
    fn modal_ignores_enter_scrolls_and_resolves_y_n_a_ctrl_c() {
        let mut state = sample_state();
        let (tx, mut rx) = oneshot::channel();
        state.apply_agent_event(AgentEvent::ApprovalNeeded {
            tool: "edit_file".into(),
            preview: (0..40)
                .map(|i| format!("+line {i}"))
                .collect::<Vec<_>>()
                .join("\n"),
            allow_session: true,
            respond: tx,
        });
        state.pending_approval.as_mut().unwrap().max_scroll = 25;

        // Enter does NOT decline.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        );
        assert!(state.pending_approval.is_some());
        assert!(rx.try_recv().is_err());

        // j/k scroll the diff.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE),
        );
        assert_eq!(state.pending_approval.as_ref().unwrap().scroll, 1);
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE),
        );
        assert_eq!(state.pending_approval.as_ref().unwrap().scroll, 0);

        // 'a' approves for session.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE),
        );
        assert!(state.pending_approval.is_none());
        assert_eq!(
            rx.blocking_recv().unwrap(),
            ApprovalDecision::ApproveSession
        );
    }
}
