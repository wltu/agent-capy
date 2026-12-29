use crate::protocol::{DriverEvent, TuiConfig, UiCommand};
use crate::state::AppState;
use crate::terminal::TerminalGuard;
use crate::ui;
use capy_core::agent::{AgentEvent, ApprovalDecision};
use capy_harness::runner::RunEvent;
use crossterm::event::{
    Event, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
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
    guard.set_title(&format!("capy ({})", state.cwd_label));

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
    let mut last_focus_ping = std::time::Instant::now();

    while !state.should_quit {
        let mut draw_now = false;

        tokio::select! {
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) => {
                        if last_focus_ping.elapsed() >= Duration::from_secs(10) {
                            last_focus_ping = std::time::Instant::now();
                            let _ = channels.cmd_tx.try_send(UiCommand::TerminalFocused);
                        }
                        if let Some(cmd) = handle_key_event(&mut state, key) {
                            let _ = channels.cmd_tx.send(cmd).await;
                        }
                        draw_now = true;
                    }
                    Some(Ok(Event::FocusGained)) => {
                        last_focus_ping = std::time::Instant::now();
                        let _ = channels.cmd_tx.try_send(UiCommand::TerminalFocused);
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        if handle_mouse_event(&mut state, mouse) {
                            draw_now = true;
                        }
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
    handle_key_event_with_copy(state, key, crate::clipboard::copy_to_clipboard)
}

fn handle_key_event_with_copy<F>(
    state: &mut AppState,
    key: KeyEvent,
    copy_fn: F,
) -> Option<UiCommand>
where
    F: FnOnce(&str) -> Result<(), String>,
{
    if key.kind != KeyEventKind::Press {
        return None;
    }

    if state.selection.take().is_some() {
        state.dirty = true;
    }

    // 0. Setup wizard / `/setup` overlay captures all keys while open.
    if let Some(setup) = state.setup.as_mut() {
        let (cmd, should_close) = setup.handle_key(key);
        if should_close {
            if setup.first_run {
                state.should_quit = true;
            }
            state.setup = None;
        }
        state.dirty = true;
        return cmd;
    }

    // 0b. Theme picker modal captures all keys while open (with live preview).
    if let Some(mut picker) = state.theme_picker.take() {
        let all = capy_core::config::ThemeName::ALL;
        match key.code {
            KeyCode::Esc => {
                state.theme = picker.original;
                state.dirty = true;
                return None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                picker.selected = if picker.selected == 0 {
                    all.len() - 1
                } else {
                    picker.selected - 1
                };
                state.theme = all[picker.selected];
                state.theme_picker = Some(picker);
                state.dirty = true;
                return None;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                picker.selected = (picker.selected + 1) % all.len();
                state.theme = all[picker.selected];
                state.theme_picker = Some(picker);
                state.dirty = true;
                return None;
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                let chosen = all[picker.selected];
                state.theme = chosen;
                state.dirty = true;
                return Some(UiCommand::SetTheme(chosen));
            }
            _ => {
                state.theme_picker = Some(picker);
                return None;
            }
        }
    }

    // 0c. Live `/model` switcher modal captures all keys while open.
    if state.model_switcher.is_some() {
        return handle_model_switcher_key(state, key);
    }

    // 0d. Interactive `/sessions` browser modal captures all keys while open.
    if state.sessions_modal.is_some() {
        return handle_sessions_modal_key(state, key);
    }

    // 0e. `/plan` approval/revision modal captures all keys while open.
    if state.pending_plan_review.is_some() {
        return handle_plan_review_key(state, key);
    }

    // 0f. Generic confirmation modal (trust / commit) captures all keys while open.
    if state.pending_confirm.is_some() {
        return handle_confirm_modal_key(state, key);
    }

    // 0g. `/features` board modal captures all keys while open.
    if state.features_modal.is_some() {
        return handle_features_modal_key(state, key);
    }

    // 1. Approval modal captures all keys while open.
    if state.pending_approval.is_some() {
        return handle_modal_key(state, key);
    }

    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);
    let super_key = key
        .modifiers
        .intersects(KeyModifiers::SUPER | KeyModifiers::META);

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
        KeyCode::Char('u' | 'U')
            if ctrl && (state.is_run_mode() || state.turn_active || state.input.is_empty()) =>
        {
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
        KeyCode::Char('y' | 'Y') if alt => {
            copy_target_into_clipboard(state, crate::clipboard::CopyTarget::Assistant(1), copy_fn);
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
                    if state.return_to_repl_on_finish {
                        state.exit_run_to_repl(Some("returned to chat session"));
                        return None;
                    }
                    state.should_quit = true;
                    return Some(UiCommand::Quit);
                }
                KeyCode::Char('c' | 'C' | 'd' | 'D') if ctrl => {
                    if state.return_to_repl_on_finish {
                        state.exit_run_to_repl(None);
                        return None;
                    }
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
    let is_ctrl_c = ctrl && matches!(key.code, KeyCode::Char('c' | 'C'));
    if !is_ctrl_c && state.ctrl_c_exit_until.take().is_some() {
        state.dirty = true;
    }

    if ctrl {
        return match key.code {
            KeyCode::Char('c' | 'C') => {
                if state.ctrl_c_exit_until.take().is_some() {
                    state.should_quit = true;
                    return Some(UiCommand::Quit);
                }
                // Arm a ~3s double-Ctrl-C window so pressing Ctrl-C twice exits cleanly.
                state.ctrl_c_exit_until = Some(state.tick.wrapping_add(90));
                if state.turn_active {
                    state.set_status_toast("cancelling turn... press Ctrl-C again to exit");
                    state.push_notice("cancelling turn...");
                    Some(UiCommand::CancelTurn)
                } else if !state.input.is_empty() {
                    state.input.clear();
                    state.set_status_toast("press Ctrl-C again (or Ctrl-D) to exit");
                    None
                } else {
                    state.set_status_toast("press Ctrl-C again (or Ctrl-D) to exit");
                    None
                }
            }
            KeyCode::Char('d' | 'D') => {
                state.should_quit = true;
                Some(UiCommand::Quit)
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
            KeyCode::Char('w' | 'W') | KeyCode::Char('u' | 'U') | KeyCode::Backspace => {
                if !state.turn_active {
                    state.input.delete_word_backward();
                    state.slash_dismissed = false;
                    state.slash_selected = 0;
                    state.dirty = true;
                }
                None
            }
            KeyCode::Char('e' | 'E') => {
                state.input.move_end();
                state.dirty = true;
                None
            }
            KeyCode::Char('x' | 'X') => {
                if !state.turn_active {
                    if let Some(removed) = state.pop_pinned_context() {
                        state.push_notice(format!("removed {}", removed.chip_label()));
                    } else if state.visible_live_selection().is_some() {
                        state.push_notice(
                            "live editor highlight is active — unselect in editor or run /ide live off",
                        );
                    }
                }
                None
            }
            _ => None,
        };
    }

    // While a turn is running in REPL mode, ignore normal typing into the box.
    if state.turn_active {
        return None;
    }

    // Searchable `/` command popup navigation (active only when `/` is the first character).
    if let Some(matches) = state.active_slash_matches() {
        match key.code {
            KeyCode::Esc => {
                state.slash_dismissed = true;
                state.dirty = true;
                return None;
            }
            KeyCode::Up if !matches.is_empty() => {
                if state.slash_selected == 0 {
                    state.slash_selected = matches.len() - 1;
                } else {
                    state.slash_selected -= 1;
                }
                state.dirty = true;
                return None;
            }
            KeyCode::Down if !matches.is_empty() => {
                state.slash_selected = (state.slash_selected + 1) % matches.len();
                state.dirty = true;
                return None;
            }
            KeyCode::Tab if !matches.is_empty() => {
                let idx = state.slash_selected.min(matches.len() - 1);
                let chosen = matches[idx];
                let completed = if chosen.needs_args {
                    format!("{} ", chosen.name)
                } else {
                    chosen.name.to_string()
                };
                state.input.text = completed;
                state.input.cursor = state.input.text.len();
                state.slash_selected = 0;
                state.dirty = true;
                return None;
            }
            KeyCode::Enter if !alt && !shift && !matches.is_empty() => {
                let idx = state.slash_selected.min(matches.len() - 1);
                let chosen = matches[idx];
                if chosen.needs_args {
                    state.input.text = format!("{} ", chosen.name);
                    state.input.cursor = state.input.text.len();
                    state.slash_selected = 0;
                    state.dirty = true;
                    return None;
                }
                let _ = state.input.take_submission();
                state.slash_selected = 0;
                state.slash_dismissed = false;
                state.dirty = true;
                return dispatch_slash_command(state, chosen.name, copy_fn).flatten();
            }
            _ => {}
        }
    }

    match key.code {
        KeyCode::Enter if alt || shift => {
            state.input.insert_newline();
            state.slash_dismissed = false;
            state.slash_selected = 0;
            state.dirty = true;
            None
        }
        KeyCode::Enter => {
            let submitted = state.input.take_submission();
            state.slash_selected = 0;
            state.slash_dismissed = false;
            state.dirty = true;
            let trimmed = submitted.trim();
            if trimmed.is_empty() {
                return None;
            }
            if let Some(handled) = dispatch_slash_command(state, trimmed, copy_fn) {
                return handled;
            }
            let attachments = state.take_effective_attachments();
            if attachments.is_empty() {
                state.push_user_message(trimmed.to_string());
                Some(UiCommand::SubmitPrompt(trimmed.to_string()))
            } else {
                let chip_line = attachments
                    .iter()
                    .map(|a| format!("[{}]", a.chip_label()))
                    .collect::<Vec<_>>()
                    .join(" ");
                state.push_user_message(format!("{chip_line}\n{trimmed}"));
                Some(UiCommand::SubmitPromptWithContext {
                    prompt: trimmed.to_string(),
                    attachments,
                })
            }
        }
        KeyCode::Backspace if alt || super_key => {
            if state.input.is_empty() && !state.pinned_context.is_empty() {
                if let Some(removed) = state.pop_pinned_context() {
                    state.push_notice(format!("removed {}", removed.chip_label()));
                }
                return None;
            }
            state.input.delete_word_backward();
            state.slash_dismissed = false;
            state.slash_selected = 0;
            state.dirty = true;
            None
        }
        KeyCode::Backspace => {
            state.input.backspace();
            state.slash_dismissed = false;
            state.slash_selected = 0;
            state.dirty = true;
            None
        }
        KeyCode::Delete => {
            state.input.delete();
            state.slash_dismissed = false;
            state.slash_selected = 0;
            state.dirty = true;
            None
        }
        KeyCode::Left if alt => {
            state.input.move_word_left();
            state.dirty = true;
            None
        }
        KeyCode::Right if alt => {
            state.input.move_word_right();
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
        KeyCode::Char('b' | 'B') if alt => {
            state.input.move_word_left();
            state.dirty = true;
            None
        }
        KeyCode::Char('f' | 'F') if alt => {
            state.input.move_word_right();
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
                state.slash_dismissed = false;
                state.slash_selected = 0;
                state.dirty = true;
            }
            None
        }
        KeyCode::Down => {
            if state.input.is_on_last_line() && state.input.history_down() {
                state.slash_dismissed = false;
                state.slash_selected = 0;
                state.dirty = true;
            }
            None
        }
        KeyCode::Char(c) if !alt => {
            state.input.insert_char(c);
            state.slash_dismissed = false;
            state.slash_selected = 0;
            state.dirty = true;
            None
        }
        _ => None,
    }
}

/// Dispatches a slash command. Returns `Some(maybe_ui_cmd)` if the input was handled
/// as a slash command, or `None` if it should be submitted as a normal user prompt.
fn dispatch_slash_command<F>(
    state: &mut AppState,
    input: &str,
    copy_fn: F,
) -> Option<Option<UiCommand>>
where
    F: FnOnce(&str) -> Result<(), String>,
{
    let mut parts = input.split_whitespace();
    let cmd = parts.next()?;
    let rest = input[cmd.len()..].trim();
    match cmd {
        "/exit" | "/quit" => {
            state.should_quit = true;
            Some(Some(UiCommand::Quit))
        }
        "/new" | "/clear" => Some(Some(UiCommand::Clear)),
        "/usage" => Some(Some(UiCommand::RequestUsage)),
        "/setup" => Some(Some(UiCommand::OpenSetup)),
        "/compact" => {
            state.turn_active = true;
            state.last_turn_done = false;
            state.push_notice("compacting conversation...");
            Some(Some(UiCommand::CompactNow))
        }
        "/config" => Some(Some(UiCommand::ShowConfig)),
        "/doctor" => Some(Some(UiCommand::RunDoctor)),
        "/mcp" => Some(Some(UiCommand::ShowMcp)),
        "/wasm" => Some(Some(UiCommand::ShowWasm)),
        "/sandbox" => Some(Some(UiCommand::ShowSandbox)),
        "/codeintel" => Some(Some(UiCommand::CodeIntelCommand(rest.to_string()))),
        "/permissions" => Some(Some(UiCommand::ShowPermissions)),
        "/ide" => Some(Some(UiCommand::IdeCommand(rest.to_string()))),
        "/clear-context" => {
            let removed = state.clear_pinned_context();
            if removed == 0 {
                state.push_notice("no pinned context chips to clear");
            } else {
                let word = if removed == 1 { "chip" } else { "chips" };
                state.push_notice(format!("cleared {removed} pinned context {word}"));
            }
            Some(None)
        }
        "/plan" => {
            if rest.is_empty() {
                state.push_error("usage: /plan [--force] <project goal description>");
                return Some(None);
            }
            let mut force = false;
            let mut goal_parts = Vec::new();
            for tok in rest.split_whitespace() {
                if (tok == "--force" || tok == "-f") && !force {
                    force = true;
                } else {
                    goal_parts.push(tok);
                }
            }
            let goal = goal_parts.join(" ");
            if goal.trim().is_empty() {
                state.push_error("usage: /plan [--force] <project goal description>");
                return Some(None);
            }
            state.turn_active = true;
            state.last_turn_done = false;
            state.push_notice(format!("planning: {goal}"));
            Some(Some(UiCommand::PlanProject { goal, force }))
        }
        "/features" => Some(Some(UiCommand::OpenFeaturesBoard)),
        "/feature" => {
            state.turn_active = true;
            state.last_turn_done = false;
            let label = if rest.is_empty() {
                "next failing feature"
            } else {
                rest
            };
            state.push_notice(format!("working on {label}..."));
            Some(Some(UiCommand::WorkFeature {
                args_raw: rest.to_string(),
            }))
        }
        "/run" => {
            state.turn_active = true;
            state.last_turn_done = false;
            let label = if rest.is_empty() {
                "existing plan"
            } else {
                rest
            };
            state.push_notice(format!("starting autonomous run ({label})..."));
            Some(Some(UiCommand::StartAutonomousRun {
                args_raw: rest.to_string(),
            }))
        }
        "/parallel" => {
            if rest.is_empty() {
                state.push_error(
                    "usage: /parallel [--attempts N] [--check \"cmd\"] [--wait-all] [--model-judge] <task>",
                );
                return Some(None);
            }
            state.turn_active = true;
            state.last_turn_done = false;
            state.push_notice(format!("running parallel attempts: {rest}"));
            Some(Some(UiCommand::RunParallel {
                args_raw: rest.to_string(),
            }))
        }
        "/continue" => Some(Some(UiCommand::ContinueLatestSession)),
        "/undo" => Some(Some(UiCommand::UndoTurn(rest.to_string()))),
        "/redo" => Some(Some(UiCommand::RedoTurn(rest.to_string()))),
        "/fork" => {
            if rest.is_empty() {
                state.push_error(
                    "usage: /fork [session] --at <step> [--no-restore-files] [--model <m>] (or /fork <step>)",
                );
                return Some(None);
            }
            Some(Some(UiCommand::ForkSession(rest.to_string())))
        }
        "/replay" => Some(Some(UiCommand::ReplaySession(rest.to_string()))),
        "/checkpoints" => Some(Some(UiCommand::Checkpoints(rest.to_string()))),
        "/model" => {
            if rest.is_empty() {
                return Some(Some(UiCommand::OpenModelPicker));
            }
            let mut global = false;
            let mut spec_parts = Vec::new();
            for tok in rest.split_whitespace() {
                if tok == "--global" || tok == "-g" {
                    global = true;
                } else {
                    spec_parts.push(tok);
                }
            }
            let raw = spec_parts.join(" ");
            if raw.is_empty() {
                return Some(Some(UiCommand::OpenModelPicker));
            }
            let (provider, model) = parse_model_spec(&raw);
            Some(Some(UiCommand::SwitchModel {
                provider,
                model,
                global,
            }))
        }
        "/sessions" => {
            let mut args = rest.split_whitespace();
            if args.next() == Some("chain") {
                if let Some(cid) = args.next() {
                    return Some(Some(UiCommand::ShowSessionChain(cid.to_string())));
                }
                state.push_error("usage: /sessions chain <chain-id-or-prefix>");
                return Some(None);
            }
            Some(Some(UiCommand::OpenSessionsPicker))
        }
        "/resume" => {
            if rest.is_empty() {
                return Some(Some(UiCommand::OpenSessionsPicker));
            }
            Some(Some(UiCommand::ResumeSession(rest.to_string())))
        }
        "/rename" | "/name" => {
            if rest.is_empty() {
                state.push_error("usage: /rename <new session name>");
                return Some(None);
            }
            Some(Some(UiCommand::RenameSession {
                session_id: None,
                name: rest.to_string(),
            }))
        }
        "/theme" => {
            if rest.is_empty() {
                let selected = capy_core::config::ThemeName::ALL
                    .iter()
                    .position(|&t| t == state.theme)
                    .unwrap_or(0);
                state.selection = None;
                state.theme_picker = Some(crate::state::ThemePickerState {
                    original: state.theme,
                    selected,
                });
                state.dirty = true;
                Some(None)
            } else if let Some(theme) = capy_core::config::ThemeName::parse_loose(rest) {
                state.theme = theme;
                state.dirty = true;
                Some(Some(UiCommand::SetTheme(theme)))
            } else {
                let available: Vec<&str> = capy_core::config::ThemeName::ALL
                    .iter()
                    .map(|t| t.as_str())
                    .collect();
                state.push_error(format!(
                    "unknown theme `{rest}` (available: {})",
                    available.join(", ")
                ));
                Some(None)
            }
        }
        "/help" => {
            let filter = (!rest.is_empty()).then_some(rest);
            state.push_notice(crate::commands::format_help_text(filter));
            Some(None)
        }
        "/copy" => {
            match crate::clipboard::CopyTarget::parse(rest) {
                Ok(target) => copy_target_into_clipboard(state, target, copy_fn),
                Err(err) => state.push_error(err),
            }
            Some(None)
        }
        "/reasoning" => {
            state.show_reasoning = !state.show_reasoning;
            state.push_notice(if state.show_reasoning {
                "reasoning visible"
            } else {
                "reasoning hidden"
            });
            Some(None)
        }
        _ => None,
    }
}

fn copy_target_into_clipboard<F>(
    state: &mut AppState,
    target: crate::clipboard::CopyTarget,
    copy_fn: F,
) where
    F: FnOnce(&str) -> Result<(), String>,
{
    match crate::clipboard::extract_copy_payload(&state.messages, target) {
        Ok((label, payload)) => match copy_fn(&payload) {
            Ok(()) => {
                let line_count = payload.lines().count().max(1);
                let char_count = payload.chars().count();
                state.push_notice(format!(
                    "copied {label} ({line_count} lines, {char_count} chars) to clipboard"
                ));
            }
            Err(err) => state.push_error(err),
        },
        Err(err) => state.push_error(err),
    }
}

/// Parses `<provider>:<model>` when the prefix is a known provider (`ollama`, `anthropic`,
/// `openai`, `gemini`), otherwise treats the whole string as a model name (keeping Ollama tags
/// like `qwen3:8b` intact!).
pub fn parse_model_spec(raw: &str) -> (Option<capy_core::config::ProviderKind>, String) {
    use capy_core::config::ProviderKind;
    if let Some((prefix, rest)) = raw.split_once(':') {
        let parsed = match prefix.trim().to_ascii_lowercase().as_str() {
            "ollama" => Some(ProviderKind::Ollama),
            "anthropic" | "claude" => Some(ProviderKind::Anthropic),
            "openai" => Some(ProviderKind::OpenAi),
            "gemini" | "google" => Some(ProviderKind::Gemini),
            "capy-infer" | "capy_infer" => Some(ProviderKind::CapyInfer),
            _ => None,
        };
        if let Some(kind) = parsed
            && !rest.trim().is_empty()
        {
            return (Some(kind), rest.trim().to_string());
        }
    }
    (None, raw.trim().to_string())
}

/// Shared single-line editing handler for modals, filters, and field editors.
/// Returns `true` if `buf` was modified.
pub(crate) fn handle_line_edit_key(
    buf: &mut String,
    key: KeyEvent,
    clear_whole_on_ctrl_u: bool,
) -> bool {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let word_mod = key.modifiers.intersects(
        KeyModifiers::ALT | KeyModifiers::SUPER | KeyModifiers::META | KeyModifiers::CONTROL,
    );
    match key.code {
        KeyCode::Char('u' | 'U') if ctrl && clear_whole_on_ctrl_u => {
            buf.clear();
            true
        }
        KeyCode::Backspace if word_mod => {
            let target = crate::state::prev_word_boundary(buf, buf.len());
            buf.truncate(target);
            true
        }
        KeyCode::Char('w' | 'W' | 'u' | 'U') if ctrl => {
            let target = crate::state::prev_word_boundary(buf, buf.len());
            buf.truncate(target);
            true
        }
        KeyCode::Backspace => {
            buf.pop();
            true
        }
        KeyCode::Char(c) if !ctrl => {
            buf.push(c);
            true
        }
        _ => false,
    }
}

fn handle_model_switcher_key(state: &mut AppState, key: KeyEvent) -> Option<UiCommand> {
    let mut modal = state.model_switcher.take()?;
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);

    // Custom model free-text entry sub-mode.
    if let Some((provider, mut text)) = modal.custom_input.take() {
        match key.code {
            KeyCode::Esc => {
                state.model_switcher = Some(modal);
                state.dirty = true;
                return None;
            }
            KeyCode::Enter => {
                let model = text.trim().to_string();
                if model.is_empty() {
                    modal.custom_input = Some((provider, text));
                    state.model_switcher = Some(modal);
                    state.dirty = true;
                    return None;
                }
                state.dirty = true;
                return Some(UiCommand::SwitchModel {
                    provider: Some(provider),
                    model,
                    global: false,
                });
            }
            _ => {
                if handle_line_edit_key(&mut text, key, false) {
                    state.dirty = true;
                }
                modal.custom_input = Some((provider, text));
                state.model_switcher = Some(modal);
                return None;
            }
        }
    }

    let entries = modal.filtered_entries(state.ascii_only);
    let count = entries.len();
    if count > 0 {
        modal.selected = modal.selected.min(count - 1);
    }

    match key.code {
        KeyCode::Esc => {
            state.dirty = true;
            None
        }
        KeyCode::Left | KeyCode::BackTab => {
            modal.cycle_provider_filter(true);
            state.model_switcher = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Right | KeyCode::Tab => {
            modal.cycle_provider_filter(false);
            state.model_switcher = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Up => {
            modal.selected = modal.selected.saturating_sub(1);
            state.model_switcher = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Down => {
            if count > 0 {
                modal.selected = (modal.selected + 1).min(count - 1);
            }
            state.model_switcher = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Char('g' | 'G') if ctrl => {
            if let Some(choice) = entries.get(modal.selected)
                && !choice.is_custom
            {
                state.dirty = true;
                return Some(UiCommand::SwitchModel {
                    provider: Some(choice.provider),
                    model: choice.id.clone(),
                    global: true,
                });
            }
            state.model_switcher = Some(modal);
            None
        }
        KeyCode::Enter => {
            if let Some(choice) = entries.get(modal.selected) {
                if choice.is_custom {
                    modal.custom_input = Some((choice.provider, String::new()));
                    state.model_switcher = Some(modal);
                    state.dirty = true;
                    return None;
                }
                state.dirty = true;
                return Some(UiCommand::SwitchModel {
                    provider: Some(choice.provider),
                    model: choice.id.clone(),
                    global: false,
                });
            }
            state.model_switcher = Some(modal);
            None
        }
        _ => {
            if handle_line_edit_key(&mut modal.filter, key, false) {
                modal.selected = 0;
                state.dirty = true;
            }
            state.model_switcher = Some(modal);
            None
        }
    }
}

fn handle_sessions_modal_key(state: &mut AppState, key: KeyEvent) -> Option<UiCommand> {
    let mut modal = state.sessions_modal.take()?;
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);

    // Inline session rename sub-mode.
    if let Some((session_id, mut draft)) = modal.renaming.take() {
        match key.code {
            KeyCode::Esc => {
                state.sessions_modal = Some(modal);
                state.dirty = true;
                return None;
            }
            KeyCode::Enter => {
                let name = draft.trim().to_string();
                state.sessions_modal = Some(modal);
                state.dirty = true;
                return Some(UiCommand::RenameSession {
                    session_id: Some(session_id),
                    name,
                });
            }
            _ => {
                if handle_line_edit_key(&mut draft, key, false) {
                    state.dirty = true;
                }
                modal.renaming = Some((session_id, draft));
                state.sessions_modal = Some(modal);
                return None;
            }
        }
    }

    let filtered_meta: Vec<(String, Option<String>)> = modal
        .filtered()
        .into_iter()
        .map(|s| (s.id.clone(), s.name.clone()))
        .collect();
    let count = filtered_meta.len();
    if count > 0 {
        modal.selected = modal.selected.min(count - 1);
    }

    match key.code {
        KeyCode::Esc => {
            state.dirty = true;
            None
        }
        KeyCode::Up => {
            modal.selected = modal.selected.saturating_sub(1);
            state.sessions_modal = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Down => {
            if count > 0 {
                modal.selected = (modal.selected + 1).min(count - 1);
            }
            state.sessions_modal = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Char('r' | 'R') if ctrl => {
            if let Some((id, current_name)) = filtered_meta.get(modal.selected) {
                modal.renaming = Some((id.clone(), current_name.clone().unwrap_or_default()));
            }
            state.sessions_modal = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Enter => {
            if let Some((id, _)) = filtered_meta.get(modal.selected) {
                state.dirty = true;
                return Some(UiCommand::ResumeSession(id.clone()));
            }
            state.sessions_modal = Some(modal);
            None
        }
        _ => {
            if handle_line_edit_key(&mut modal.filter, key, false) {
                modal.selected = 0;
                state.dirty = true;
            }
            state.sessions_modal = Some(modal);
            None
        }
    }
}

fn handle_plan_review_key(state: &mut AppState, key: KeyEvent) -> Option<UiCommand> {
    let mut review = state.pending_plan_review.take()?;
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);

    if let Some(mut feedback) = review.revising.take() {
        match key.code {
            KeyCode::Esc => {
                state.pending_plan_review = Some(review);
                state.dirty = true;
                return None;
            }
            KeyCode::Enter => {
                let fb = feedback.trim().to_string();
                if fb.is_empty() {
                    review.revising = Some(feedback);
                    state.pending_plan_review = Some(review);
                    state.dirty = true;
                    return None;
                }
                let _ = review
                    .respond
                    .send(crate::protocol::PlanReviewDecision::Revise(fb));
                state.push_notice("revising plan with feedback...");
                state.dirty = true;
                return None;
            }
            _ => {
                if handle_line_edit_key(&mut feedback, key, false) {
                    state.dirty = true;
                }
                review.revising = Some(feedback);
                state.pending_plan_review = Some(review);
                return None;
            }
        }
    }

    match key.code {
        KeyCode::Char('y' | 'Y') => {
            let _ = review
                .respond
                .send(crate::protocol::PlanReviewDecision::Approve);
            state.push_notice("plan approved — writing .capy/ files...");
            state.dirty = true;
            None
        }
        KeyCode::Char('r' | 'R') => {
            review.revising = Some(String::new());
            state.pending_plan_review = Some(review);
            state.dirty = true;
            None
        }
        KeyCode::Char('n' | 'N') | KeyCode::Esc => {
            let _ = review
                .respond
                .send(crate::protocol::PlanReviewDecision::Abort);
            state.push_notice("plan aborted; no .capy/ files written");
            state.dirty = true;
            None
        }
        KeyCode::Char('c' | 'C') if ctrl => {
            let _ = review
                .respond
                .send(crate::protocol::PlanReviewDecision::Abort);
            state.dirty = true;
            Some(UiCommand::CancelTurn)
        }
        KeyCode::Down | KeyCode::Char('j' | 'J') => {
            review.scroll = review.scroll.saturating_add(1).min(review.max_scroll);
            state.pending_plan_review = Some(review);
            state.dirty = true;
            None
        }
        KeyCode::Up | KeyCode::Char('k' | 'K') => {
            review.scroll = review.scroll.saturating_sub(1);
            state.pending_plan_review = Some(review);
            state.dirty = true;
            None
        }
        KeyCode::PageDown => {
            review.scroll = review.scroll.saturating_add(10).min(review.max_scroll);
            state.pending_plan_review = Some(review);
            state.dirty = true;
            None
        }
        KeyCode::PageUp => {
            review.scroll = review.scroll.saturating_sub(10);
            state.pending_plan_review = Some(review);
            state.dirty = true;
            None
        }
        _ => {
            state.pending_plan_review = Some(review);
            None
        }
    }
}

fn handle_confirm_modal_key(state: &mut AppState, key: KeyEvent) -> Option<UiCommand> {
    let mut confirm = state.pending_confirm.take()?;
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    match key.code {
        KeyCode::Char('y' | 'Y') => {
            let _ = confirm.respond.send(true);
            state.dirty = true;
            None
        }
        KeyCode::Char('n' | 'N') | KeyCode::Esc => {
            let _ = confirm.respond.send(false);
            state.dirty = true;
            None
        }
        KeyCode::Char('c' | 'C') if ctrl => {
            let _ = confirm.respond.send(false);
            state.dirty = true;
            Some(UiCommand::CancelTurn)
        }
        KeyCode::Down | KeyCode::Char('j' | 'J') => {
            confirm.scroll = confirm.scroll.saturating_add(1).min(confirm.max_scroll);
            state.pending_confirm = Some(confirm);
            state.dirty = true;
            None
        }
        KeyCode::Up | KeyCode::Char('k' | 'K') => {
            confirm.scroll = confirm.scroll.saturating_sub(1);
            state.pending_confirm = Some(confirm);
            state.dirty = true;
            None
        }
        _ => {
            state.pending_confirm = Some(confirm);
            None
        }
    }
}

fn handle_features_modal_key(state: &mut AppState, key: KeyEvent) -> Option<UiCommand> {
    let mut modal = state.features_modal.take()?;
    let count = modal.items.len();
    if count > 0 {
        modal.selected = modal.selected.min(count - 1);
    }
    match key.code {
        KeyCode::Esc | KeyCode::Char('q' | 'Q') => {
            state.dirty = true;
            None
        }
        KeyCode::Up | KeyCode::Char('k' | 'K') => {
            modal.selected = modal.selected.saturating_sub(1);
            state.features_modal = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Down | KeyCode::Char('j' | 'J') => {
            if count > 0 {
                modal.selected = (modal.selected + 1).min(count - 1);
            }
            state.features_modal = Some(modal);
            state.dirty = true;
            None
        }
        KeyCode::Char('r' | 'R') => {
            state.turn_active = true;
            state.last_turn_done = false;
            state.push_notice("starting autonomous run (existing plan)...");
            state.dirty = true;
            Some(UiCommand::StartAutonomousRun {
                args_raw: String::new(),
            })
        }
        KeyCode::Enter => {
            if let Some(item) = modal.items.get(modal.selected) {
                if item.passes {
                    state.push_notice(format!("feature {} is already passing", item.id));
                    state.features_modal = Some(modal);
                    state.dirty = true;
                    return None;
                }
                let id = item.id.clone();
                state.turn_active = true;
                state.last_turn_done = false;
                state.push_notice(format!("working on {id}..."));
                state.dirty = true;
                return Some(UiCommand::WorkFeature { args_raw: id });
            }
            state.features_modal = Some(modal);
            None
        }
        _ => {
            state.features_modal = Some(modal);
            None
        }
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

/// Pure mouse-event handler returning `true` when the UI needs a redraw.
/// Exposed for deterministic unit testing without a TTY.
pub fn handle_mouse_event(state: &mut AppState, mouse: MouseEvent) -> bool {
    handle_mouse_event_with_copy(state, mouse, crate::clipboard::copy_to_clipboard)
}

fn handle_mouse_event_with_copy<F>(state: &mut AppState, mouse: MouseEvent, copy_fn: F) -> bool
where
    F: FnOnce(&str) -> Result<(), String>,
{
    match mouse.kind {
        MouseEventKind::ScrollUp => {
            if state.pending_approval.is_some() {
                state.scroll_modal_up(3);
                true
            } else if let Some(review) = state.pending_plan_review.as_mut() {
                review.scroll = review.scroll.saturating_sub(3);
                state.dirty = true;
                true
            } else if let Some(confirm) = state.pending_confirm.as_mut() {
                confirm.scroll = confirm.scroll.saturating_sub(3);
                state.dirty = true;
                true
            } else if let Some(modal) = state.sessions_modal.as_mut() {
                modal.selected = modal.selected.saturating_sub(1);
                state.dirty = true;
                true
            } else if let Some(modal) = state.features_modal.as_mut() {
                modal.selected = modal.selected.saturating_sub(1);
                state.dirty = true;
                true
            } else if let Some(modal) = state.model_switcher.as_mut() {
                modal.selected = modal.selected.saturating_sub(1);
                state.dirty = true;
                true
            } else if !state.has_modal_open() {
                state.scroll_conversation_up(3);
                true
            } else {
                false
            }
        }
        MouseEventKind::ScrollDown => {
            if state.pending_approval.is_some() {
                state.scroll_modal_down(3);
                true
            } else if let Some(review) = state.pending_plan_review.as_mut() {
                review.scroll = review.scroll.saturating_add(3).min(review.max_scroll);
                state.dirty = true;
                true
            } else if let Some(confirm) = state.pending_confirm.as_mut() {
                confirm.scroll = confirm.scroll.saturating_add(3).min(confirm.max_scroll);
                state.dirty = true;
                true
            } else if let Some(modal) = state.sessions_modal.as_mut() {
                let len = modal.filtered().len();
                if len > 0 {
                    modal.selected = (modal.selected + 1).min(len - 1);
                    state.dirty = true;
                    true
                } else {
                    false
                }
            } else if let Some(modal) = state.features_modal.as_mut() {
                if !modal.items.is_empty() {
                    modal.selected = (modal.selected + 1).min(modal.items.len() - 1);
                    state.dirty = true;
                    true
                } else {
                    false
                }
            } else if let Some(modal) = state.model_switcher.as_mut() {
                let len = modal.filtered_entries(state.ascii_only).len();
                if len > 0 {
                    modal.selected = (modal.selected + 1).min(len - 1);
                    state.dirty = true;
                    true
                } else {
                    false
                }
            } else if !state.has_modal_open() {
                state.scroll_conversation_down(3);
                true
            } else {
                false
            }
        }
        MouseEventKind::Down(MouseButton::Left) => {
            if state.has_modal_open() {
                return false;
            }
            let area = state.conv_inner_area;
            if area.width > 0
                && area.height > 0
                && mouse.column >= area.x
                && mouse.column < area.x.saturating_add(area.width)
                && mouse.row >= area.y
                && mouse.row < area.y.saturating_add(area.height)
            {
                let rel = (mouse.column - area.x, mouse.row - area.y);
                state.selection = Some(crate::state::TextSelection {
                    anchor: rel,
                    focus: rel,
                    dragging: true,
                });
                state.dirty = true;
                true
            } else if state.selection.take().is_some() {
                state.dirty = true;
                true
            } else {
                false
            }
        }
        MouseEventKind::Drag(MouseButton::Left) => {
            if state.has_modal_open() {
                return false;
            }
            let area = state.conv_inner_area;
            if area.width == 0 || area.height == 0 {
                return false;
            }
            let Some(sel) = state.selection.as_mut() else {
                return false;
            };
            if !sel.dragging {
                return false;
            }
            let clamped_x = mouse
                .column
                .clamp(area.x, area.x.saturating_add(area.width - 1));
            let clamped_y = mouse
                .row
                .clamp(area.y, area.y.saturating_add(area.height - 1));
            let rel = (clamped_x - area.x, clamped_y - area.y);
            if sel.focus != rel {
                sel.focus = rel;
                state.dirty = true;
                true
            } else {
                false
            }
        }
        MouseEventKind::Up(MouseButton::Left) => {
            if state.has_modal_open() {
                if state.selection.take().is_some() {
                    state.dirty = true;
                }
                return false;
            }
            let Some(mut sel) = state.selection else {
                return false;
            };
            if !sel.dragging {
                return false;
            }
            sel.dragging = false;
            if sel.is_non_empty() {
                state.selection = Some(sel);
                if let Some(text) = state.extract_selected_text() {
                    match copy_fn(&text) {
                        Ok(()) => {
                            let line_count = text.lines().count().max(1);
                            let char_count = text.chars().count();
                            let icon = if state.ascii_only { "+" } else { "✓" };
                            state.set_status_toast(format!(
                                "{icon} copied {line_count} line(s) ({char_count} chars)"
                            ));
                        }
                        Err(err) => state.set_status_toast(err),
                    }
                }
            } else {
                state.selection = None;
            }
            state.dirty = true;
            true
        }
        _ => false,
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
            session_name: None,
            show_reasoning: true,
            price: None,
            ascii_only: false,
            mouse_capture: false,
            theme: capy_core::config::ThemeName::Capy,
            theme_colors: capy_core::config::ThemeColorsConfig::default(),
            initial_notices: vec![],
            initial_history: vec![],
            initial_context: Some(ContextMeter {
                estimated_tokens: 1_000,
                threshold_tokens: 24_000,
                context_window: 32_000,
            }),
            initial_setup: None,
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

    #[test]
    fn slash_popup_triggers_only_at_first_char_and_supports_search_tab_and_enter() {
        let mut state = sample_state();
        let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

        // Slash NOT at first char does not trigger popup.
        for ch in "check src/main.rs".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert!(state.active_slash_matches().is_none());
        state.input.clear();

        // Leading space before `/` also does NOT trigger popup.
        handle_key_event(&mut state, press(KeyCode::Char(' ')));
        handle_key_event(&mut state, press(KeyCode::Char('/')));
        assert!(state.active_slash_matches().is_none());
        state.input.clear();

        // `/` as the very first character shows all commands.
        handle_key_event(&mut state, press(KeyCode::Char('/')));
        let all = state.active_slash_matches().expect("popup should open");
        assert_eq!(all.len(), crate::commands::SLASH_COMMANDS.len());

        // Down selects second command (`/plan`), Tab autocompletes it with trailing space.
        handle_key_event(&mut state, press(KeyCode::Down));
        handle_key_event(&mut state, press(KeyCode::Tab));
        assert_eq!(state.input.text, "/plan ");

        // Esc hides popup until next edit.
        handle_key_event(&mut state, press(KeyCode::Esc));
        assert!(state.active_slash_matches().is_none());

        // Clear and type `/se` + Enter -> runs `/setup` immediately.
        state.input.clear();
        for ch in "/se".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        let matches = state.active_slash_matches().unwrap();
        assert_eq!(matches[0].name, "/setup");
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::OpenSetup)
        );
        assert!(state.input.is_empty());
    }

    #[test]
    fn word_delete_works_for_cmd_delete_option_delete_ctrl_w_and_ctrl_u() {
        let mut state = sample_state();
        for ch in "one two three four".chars() {
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            );
        }

        // Cmd+Delete (SUPER + Backspace) deletes previous word "four".
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Backspace, KeyModifiers::SUPER),
        );
        assert_eq!(state.input.text, "one two three ");

        // Option+Delete (ALT + Backspace) deletes trailing space + "three".
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Backspace, KeyModifiers::ALT),
        );
        assert_eq!(state.input.text, "one two ");

        // Ctrl+U (sent by Terminal.app / iTerm2 for Cmd+Delete) deletes "two".
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
        );
        assert_eq!(state.input.text, "one ");

        // Ctrl+W deletes "one".
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL),
        );
        assert_eq!(state.input.text, "");
    }

    #[test]
    fn theme_command_previews_live_cancels_on_esc_and_saves_on_enter() {
        use capy_core::config::ThemeName;

        let mut state = sample_state();
        let press = |code| KeyEvent::new(code, KeyModifiers::NONE);
        assert_eq!(state.theme, ThemeName::Capy);

        // Open `/theme` picker.
        for ch in "/theme".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert!(handle_key_event(&mut state, press(KeyCode::Enter)).is_none());
        assert!(state.theme_picker.is_some());

        // Down live-previews TokyoNight.
        handle_key_event(&mut state, press(KeyCode::Down));
        assert_eq!(state.theme, ThemeName::TokyoNight);

        // Esc cancels and reverts to Capy.
        handle_key_event(&mut state, press(KeyCode::Esc));
        assert!(state.theme_picker.is_none());
        assert_eq!(state.theme, ThemeName::Capy);

        // Direct `/theme gruvbox` switches and emits SetTheme.
        for ch in "/theme gruvbox".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::SetTheme(ThemeName::Gruvbox))
        );
        assert_eq!(state.theme, ThemeName::Gruvbox);
    }

    #[test]
    fn stage2_model_sessions_rename_and_diagnostics_commands_dispatch() {
        use capy_core::config::ProviderKind;

        let mut state = sample_state();
        let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

        // `/model anthropic:claude-sonnet-4-6` switches folder-scoped.
        for ch in "/model anthropic:claude-sonnet-4-6".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::SwitchModel {
                provider: Some(ProviderKind::Anthropic),
                model: "claude-sonnet-4-6".into(),
                global: false,
            })
        );

        // `/model qwen3:8b --global` preserves Ollama tag colon and sets global.
        for ch in "/model qwen3:8b --global".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::SwitchModel {
                provider: None,
                model: "qwen3:8b".into(),
                global: true,
            })
        );

        // `/rename auth refactor` emits RenameSession for active session.
        for ch in "/rename auth refactor".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::RenameSession {
                session_id: None,
                name: "auth refactor".into(),
            })
        );

        // `/compact`, `/config`, `/doctor`, `/mcp`, `/sandbox`, `/permissions` dispatch cleanly.
        for (input, expected) in [
            ("/compact", UiCommand::CompactNow),
            ("/config", UiCommand::ShowConfig),
            ("/doctor", UiCommand::RunDoctor),
            ("/mcp", UiCommand::ShowMcp),
            ("/sandbox", UiCommand::ShowSandbox),
            ("/permissions", UiCommand::ShowPermissions),
            ("/continue", UiCommand::ContinueLatestSession),
            ("/new", UiCommand::Clear),
        ] {
            for ch in input.chars() {
                handle_key_event(&mut state, press(KeyCode::Char(ch)));
            }
            assert_eq!(
                handle_key_event(&mut state, press(KeyCode::Enter)),
                Some(expected),
                "command {input}"
            );
            if input == "/compact" {
                assert!(state.turn_active, "/compact must mark turn_active");
                state.turn_active = false;
            }
        }
    }

    #[test]
    fn stage3_plan_features_run_modals_and_return_to_repl_work() {
        use crate::protocol::{FeatureBoardItem, PlanReviewDecision};
        use capy_harness::runner::{RunBudgets, RunEvent, StopReason};
        use std::time::Duration;

        let mut state = sample_state();
        let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

        // `/plan Build a CLI` dispatches PlanProject.
        for ch in "/plan Build a CLI".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::PlanProject {
                goal: "Build a CLI".into(),
                force: false,
            })
        );

        // Plan review modal: `r` enters revise mode, feedback + Enter sends Revise(fb).
        let (tx, mut rx) = oneshot::channel();
        state.apply_driver_event(DriverEvent::PlanReviewNeeded {
            summary: "F001: hello".into(),
            respond: tx,
        });
        assert!(state.pending_plan_review.is_some());
        handle_key_event(&mut state, press(KeyCode::Char('r')));
        for ch in "add tests".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        handle_key_event(&mut state, press(KeyCode::Enter));
        assert!(state.pending_plan_review.is_none());
        assert_eq!(
            rx.try_recv().unwrap(),
            PlanReviewDecision::Revise("add tests".into())
        );

        // Confirm modal: `y` approves.
        let (ctx, mut crx) = oneshot::channel();
        state.apply_driver_event(DriverEvent::ConfirmNeeded {
            title: "Trust?".into(),
            body: "cargo test".into(),
            respond: ctx,
        });
        handle_key_event(&mut state, press(KeyCode::Char('y')));
        assert!(crx.try_recv().unwrap());

        // Features board modal: Enter on failing feature dispatches WorkFeature.
        state.turn_active = false;
        state.apply_driver_event(DriverEvent::FeaturesBoardOpened {
            project: "demo".into(),
            items: vec![
                FeatureBoardItem {
                    id: "F001".into(),
                    category: "cli".into(),
                    description: "done".into(),
                    priority: 1,
                    passes: true,
                },
                FeatureBoardItem {
                    id: "F002".into(),
                    category: "cli".into(),
                    description: "todo".into(),
                    priority: 2,
                    passes: false,
                },
            ],
        });
        handle_key_event(&mut state, press(KeyCode::Down));
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::WorkFeature {
                args_raw: "F002".into(),
            })
        );

        // Features board modal: `r` starts `/run`.
        state.turn_active = false;
        state.apply_driver_event(DriverEvent::FeaturesBoardOpened {
            project: "demo".into(),
            items: vec![FeatureBoardItem {
                id: "F002".into(),
                category: "cli".into(),
                description: "todo".into(),
                priority: 2,
                passes: false,
            }],
        });
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Char('r'))),
            Some(UiCommand::StartAutonomousRun {
                args_raw: String::new(),
            })
        );

        // Seamless `/run` -> Run dashboard -> RunFinished -> Enter returns to Repl (does NOT quit).
        let budgets = RunBudgets {
            max_duration: Duration::from_secs(3600),
            max_tokens: None,
            max_cost_usd: None,
            max_feature_duration: Duration::from_secs(900),
            max_feature_tokens: None,
            max_feature_attempts: 3,
            max_consecutive_skips: 3,
            use_evaluator: true,
            use_sprint_contracts: true,
        };
        state.apply_driver_event(DriverEvent::RunEntered {
            goal: "demo".into(),
            budgets,
        });
        assert!(state.is_run_mode());
        assert!(state.return_to_repl_on_finish);
        state.apply_driver_event(DriverEvent::RunEventPush(RunEvent::RunFinished {
            stop_reason: StopReason::AllFeaturesPassed,
            report_path: None,
        }));
        assert!(state.is_run_finished());
        let cmd = handle_key_event(&mut state, press(KeyCode::Enter));
        assert!(cmd.is_none());
        assert!(!state.should_quit);
        assert!(!state.is_run_mode());
    }

    #[test]
    fn model_switcher_sessions_modal_and_stale_modal_cleanup_work() {
        use crate::protocol::{ModelSwitchSnapshot, SessionListItem};
        use capy_core::catalog::ModelCatalog;
        use capy_core::config::ProviderKind;

        let mut state = sample_state();
        let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

        // Model switcher: cycle provider, filter, Ctrl+G global switch.
        state.apply_driver_event(DriverEvent::ModelPickerOpened(Box::new(
            ModelSwitchSnapshot {
                active_provider: ProviderKind::OpenAi,
                active_model: "gpt-4o".into(),
                catalog: ModelCatalog::bundled(),
                configured_models: [None, None, Some("gpt-4o".into()), None, None],
            },
        )));
        handle_key_event(&mut state, press(KeyCode::Char('g')));
        handle_key_event(&mut state, press(KeyCode::Char('p')));
        handle_key_event(&mut state, press(KeyCode::Char('t')));
        let cmd = handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('g'), KeyModifiers::CONTROL),
        );
        assert!(matches!(
            cmd,
            Some(UiCommand::SwitchModel {
                provider: Some(ProviderKind::OpenAi),
                global: true,
                ..
            })
        ));

        // Sessions modal: Ctrl+R rename, then Enter resume.
        state.apply_driver_event(DriverEvent::SessionsPickerOpened(vec![SessionListItem {
            id: "019abc123456".into(),
            short_id: "019abc".into(),
            name: Some("Old".into()),
            first_prompt: Some("hello".into()),
            model: Some("gpt-4o".into()),
            turns: 2,
            chain_badge: None,
        }]));
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL),
        );
        for ch in "New Name".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::RenameSession {
                session_id: Some("019abc123456".into()),
                name: "New Name".into(),
            })
        );
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::ResumeSession("019abc123456".into()))
        );

        // TurnFinished clears stale plan review & confirm modals.
        let (ptx, mut prx) = oneshot::channel();
        state.apply_driver_event(DriverEvent::PlanReviewNeeded {
            summary: "plan".into(),
            respond: ptx,
        });
        let (ctx, mut crx) = oneshot::channel();
        state.apply_driver_event(DriverEvent::ConfirmNeeded {
            title: "confirm".into(),
            body: "body".into(),
            respond: ctx,
        });
        state.apply_driver_event(DriverEvent::TurnFinished {
            cancelled: true,
            summary: None,
        });
        assert!(state.pending_plan_review.is_none());
        assert!(state.pending_confirm.is_none());
        assert_eq!(
            prx.try_recv().unwrap(),
            crate::protocol::PlanReviewDecision::Abort
        );
        assert!(!crx.try_recv().unwrap());
    }

    #[test]
    fn ide_context_chips_stack_deduplicate_remove_and_submit() {
        let mut state = sample_state();
        let press = |code| KeyEvent::new(code, KeyModifiers::NONE);
        let sel1 = crate::protocol::ContextAttachment {
            path: "/repo/src/main.rs".into(),
            display_path: "src/main.rs".into(),
            start_line: Some(10),
            end_line: Some(20),
            text: "fn main() {}".into(),
            truncated: false,
        };
        let sel2 = crate::protocol::ContextAttachment {
            path: "/repo/src/lib.rs".into(),
            display_path: "src/lib.rs".into(),
            start_line: Some(5),
            end_line: Some(5),
            text: "pub mod ide;".into(),
            truncated: false,
        };

        // 1. Live selection appears when live tracking is enabled.
        state.apply_driver_event(DriverEvent::LiveSelectionChanged(Some(sel1.clone())));
        assert!(state.has_context_chips());
        assert_eq!(
            state.visible_live_selection().unwrap().chip_label(),
            "@src/main.rs:L10-L20"
        );

        // 2. Pinning the exact same range deduplicates the live chip.
        state.apply_driver_event(DriverEvent::SelectionPinned(sel1.clone()));
        assert_eq!(state.pinned_context.len(), 1);
        assert!(state.visible_live_selection().is_none());

        // 3. Pinning a second file stacks both chips; Ctrl+X pops the last one.
        state.apply_driver_event(DriverEvent::SelectionPinned(sel2.clone()));
        assert_eq!(state.pinned_context.len(), 2);
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('x'), KeyModifiers::CONTROL),
        );
        assert_eq!(state.pinned_context.len(), 1);
        assert_eq!(state.pinned_context[0].display_path, "src/main.rs");

        // 4. Changing live selection to sel2 while sel1 is pinned submits BOTH on Enter.
        state.apply_driver_event(DriverEvent::LiveSelectionChanged(Some(sel2.clone())));
        for ch in "explain these".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        let cmd = handle_key_event(&mut state, press(KeyCode::Enter));
        assert_eq!(
            cmd,
            Some(UiCommand::SubmitPromptWithContext {
                prompt: "explain these".into(),
                attachments: vec![sel1.clone(), sel2.clone()],
            })
        );
        assert!(state.pinned_context.is_empty());

        // 5. `/ide live off` dispatches IdeCommand and DriverEvent hides live chip.
        state.apply_driver_event(DriverEvent::TurnFinished {
            cancelled: false,
            summary: None,
        });
        for ch in "/ide live off".chars() {
            handle_key_event(&mut state, press(KeyCode::Char(ch)));
        }
        assert_eq!(
            handle_key_event(&mut state, press(KeyCode::Enter)),
            Some(UiCommand::IdeCommand("live off".into()))
        );
        state.apply_driver_event(DriverEvent::IdeLiveTrackingChanged(false));
        assert!(!state.has_context_chips());
    }

    #[test]
    fn mouse_wheel_scrolls_chat_history_not_prompt_history_and_drag_copies_only_conversation() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut state = sample_state();
        let press = |code| KeyEvent::new(code, KeyModifiers::NONE);
        state.input.history.push("older prompt".into());
        for ch in "current draft".chars() {
            state.input.insert_char(ch);
        }
        for i in 1..=25 {
            state.push_user_message(format!("question {i}"));
            state.apply_agent_event(AgentEvent::TextDelta(format!(
                "Answer line {i} with **bold** text."
            )));
            state.apply_driver_event(DriverEvent::TurnFinished {
                cancelled: false,
                summary: None,
            });
        }
        state.apply_agent_event(AgentEvent::ToolCallStarted {
            id: "t1".into(),
            name: "read_file".into(),
        });

        let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
        terminal
            .draw(|frame| ui::render(frame, &mut state))
            .unwrap();
        let initial_scroll = state.conv_scroll;
        assert!(initial_scroll > 0);

        // Mouse motion must not request redundant redraws.
        let moved = MouseEvent {
            kind: MouseEventKind::Moved,
            column: 10,
            row: 5,
            modifiers: KeyModifiers::NONE,
        };
        assert!(!handle_mouse_event_with_copy(&mut state, moved, |_| Ok(())));

        // ScrollUp scrolls chat history up and leaves prompt draft/history untouched.
        let scroll_up = MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 10,
            row: 5,
            modifiers: KeyModifiers::NONE,
        };
        assert!(handle_mouse_event_with_copy(&mut state, scroll_up, |_| Ok(
            ()
        )));
        assert!(state.conv_scroll < initial_scroll);
        assert!(!state.conv_follow);
        assert_eq!(state.input.text, "current draft");

        // ScrollDown scrolls chat history back down.
        let after_up = state.conv_scroll;
        let scroll_down = MouseEvent {
            kind: MouseEventKind::ScrollDown,
            column: 10,
            row: 5,
            modifiers: KeyModifiers::NONE,
        };
        assert!(handle_mouse_event_with_copy(
            &mut state,
            scroll_down,
            |_| Ok(())
        ));
        assert!(state.conv_scroll > after_up);
        assert_eq!(state.input.text, "current draft");

        // Re-render at scrolled position and drag from conversation down past the Tools strip.
        terminal
            .draw(|frame| ui::render(frame, &mut state))
            .unwrap();
        let conv = state.conv_inner_area;
        let mut copied: Option<String> = None;

        handle_mouse_event_with_copy(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: conv.x,
                row: conv.y,
                modifiers: KeyModifiers::NONE,
            },
            |_| Ok(()),
        );
        // Drag past bottom of conversation into Tools / status bar: must clamp to conv_inner_area.
        handle_mouse_event_with_copy(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::Drag(MouseButton::Left),
                column: conv.x + conv.width - 1,
                row: 23,
                modifiers: KeyModifiers::NONE,
            },
            |_| Ok(()),
        );
        handle_mouse_event_with_copy(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::Up(MouseButton::Left),
                column: conv.x + conv.width - 1,
                row: 23,
                modifiers: KeyModifiers::NONE,
            },
            |text| {
                copied = Some(text.to_string());
                Ok(())
            },
        );

        let text = copied.expect("drag release must copy selected conversation text");
        assert!(text.contains("Answer line"), "copied:\n{text}");
        assert!(
            !text.contains("read_file") && !text.contains("Tools ("),
            "dragged copy must never capture Tools strip:\n{text}"
        );
        assert!(
            !text.contains("capy> "),
            "assistant replies must not include capy> prefix:\n{text}"
        );
        assert!(state.status_toast.is_some());

        // Next keypress clears selection highlight cleanly.
        handle_key_event(&mut state, press(KeyCode::Char('a')));
        assert!(state.selection.is_none());
    }

    #[test]
    fn ctrl_d_and_double_ctrl_c_exit_cleanly_in_repl() {
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        let ctrl_d = KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL);

        // 1. Ctrl-D exits immediately even when prompt has text.
        let mut state = sample_state();
        state.input.insert_char('x');
        assert_eq!(handle_key_event(&mut state, ctrl_d), Some(UiCommand::Quit));
        assert!(state.should_quit);

        // 2. First Ctrl-C when idle arms exit + shows toast; second Ctrl-C exits.
        let mut state = sample_state();
        assert_eq!(handle_key_event(&mut state, ctrl_c), None);
        assert!(!state.should_quit);
        assert!(state.ctrl_c_exit_armed());
        assert!(state.status_toast.is_some());

        assert_eq!(handle_key_event(&mut state, ctrl_c), Some(UiCommand::Quit));
        assert!(state.should_quit);

        // 3. First Ctrl-C with draft text clears draft + arms exit; typing disarms exit.
        let mut state = sample_state();
        state.input.insert_char('a');
        assert_eq!(handle_key_event(&mut state, ctrl_c), None);
        assert!(state.input.is_empty());
        assert!(state.ctrl_c_exit_armed());

        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE),
        );
        assert!(!state.ctrl_c_exit_armed());
        assert!(!state.should_quit);

        // 4. Armed Ctrl-C expires after the ~3s tick window.
        let mut state = sample_state();
        assert_eq!(handle_key_event(&mut state, ctrl_c), None);
        assert!(state.ctrl_c_exit_armed());
        for _ in 0..95 {
            state.on_tick();
        }
        assert!(!state.ctrl_c_exit_armed());
        assert_eq!(handle_key_event(&mut state, ctrl_c), None);
        assert!(!state.should_quit);

        // 5. During an active turn: 1st Ctrl-C cancels, 2nd Ctrl-C exits.
        let mut state = sample_state();
        state.turn_active = true;
        assert_eq!(
            handle_key_event(&mut state, ctrl_c),
            Some(UiCommand::CancelTurn)
        );
        assert!(!state.should_quit);
        assert_eq!(handle_key_event(&mut state, ctrl_c), Some(UiCommand::Quit));
        assert!(state.should_quit);
    }

    #[test]
    fn copy_slash_command_and_alt_y_dispatch_payloads_without_touching_os_clipboard() {
        let mut state = sample_state();
        state
            .messages
            .push(crate::state::ConversationItem::User("how?".into()));
        state
            .messages
            .push(crate::state::ConversationItem::Assistant {
                text: "Use this:\n```rust\nlet x = 42;\n```".into(),
                reasoning: String::new(),
                complete: true,
            });

        // Alt+Y copies the latest assistant reply.
        let mut captured = None;
        let cmd = handle_key_event_with_copy(
            &mut state,
            KeyEvent::new(KeyCode::Char('y'), KeyModifiers::ALT),
            |text| {
                captured = Some(text.to_string());
                Ok(())
            },
        );
        assert_eq!(cmd, None);
        assert_eq!(
            captured.as_deref(),
            Some("Use this:\n```rust\nlet x = 42;\n```")
        );

        // `/copy code` copies just the fenced code block body.
        state.input.text = "/copy code".into();
        state.input.cursor = state.input.text.len();
        captured = None;
        handle_key_event_with_copy(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            |text| {
                captured = Some(text.to_string());
                Ok(())
            },
        );
        assert_eq!(captured.as_deref(), Some("let x = 42;"));

        // `/copy all` copies the full transcript.
        state.input.text = "/copy all".into();
        state.input.cursor = state.input.text.len();
        captured = None;
        handle_key_event_with_copy(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            |text| {
                captured = Some(text.to_string());
                Ok(())
            },
        );
        let transcript = captured.expect("transcript copied");
        assert!(transcript.contains("you:\nhow?") && transcript.contains("capy:\nUse this:"));

        // Invalid `/copy` argument pushes an error without invoking the clipboard.
        state.input.text = "/copy bogus".into();
        state.input.cursor = state.input.text.len();
        let mut called = false;
        handle_key_event_with_copy(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            |_| {
                called = true;
                Ok(())
            },
        );
        assert!(!called);
        assert!(matches!(
            state.messages.last(),
            Some(crate::state::ConversationItem::Error(msg)) if msg.contains("usage: /copy")
        ));
    }

    #[test]
    fn modal_opening_mid_drag_cancels_selection_and_non_scrollable_modal_ignores_wheel() {
        let mut state = sample_state();
        state.conv_inner_area = ratatui::layout::Rect::new(0, 0, 20, 4);
        state.conv_visible_cells = vec![vec![Some("h".into()), Some("i".into()), Some("!".into())]];

        // Begin a drag inside the conversation pane.
        handle_mouse_event_with_copy(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: 0,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            |_| Ok(()),
        );
        handle_mouse_event_with_copy(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::Drag(MouseButton::Left),
                column: 2,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            |_| Ok(()),
        );
        assert!(state.selection.is_some());

        // An approval modal pops up mid-drag -> clears selection immediately.
        let (tx, _rx) = oneshot::channel();
        state.apply_agent_event(capy_core::agent::AgentEvent::ApprovalNeeded {
            tool: "run".into(),
            preview: "ls".into(),
            allow_session: true,
            respond: tx,
        });
        assert!(state.selection.is_none());

        // Mouse release while modal is open must NOT copy or set a toast.
        let mut copied = false;
        let redraw = handle_mouse_event_with_copy(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::Up(MouseButton::Left),
                column: 2,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            |_| {
                copied = true;
                Ok(())
            },
        );
        assert!(!redraw);
        assert!(!copied);
        assert!(state.status_toast.is_none());

        // Non-scrollable theme picker modal returns false on mouse wheel (no noisy redraws).
        state.pending_approval = None;
        state.theme_picker = Some(crate::state::ThemePickerState {
            original: state.theme,
            selected: 0,
        });
        state.dirty = false;
        let wheel = handle_mouse_event_with_copy(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::ScrollUp,
                column: 1,
                row: 1,
                modifiers: KeyModifiers::NONE,
            },
            |_| Ok(()),
        );
        assert!(!wheel);
        assert!(!state.dirty);
    }

    #[test]
    fn time_travel_slash_commands_dispatch_expected_ui_commands() {
        let cases: &[(&str, UiCommand)] = &[
            ("/undo 2 --steps", UiCommand::UndoTurn("2 --steps".into())),
            ("/redo --force", UiCommand::RedoTurn("--force".into())),
            (
                "/fork 3 --model qwen3:8b",
                UiCommand::ForkSession("3 --model qwen3:8b".into()),
            ),
            (
                "/replay --strict",
                UiCommand::ReplaySession("--strict".into()),
            ),
            ("/checkpoints gc", UiCommand::Checkpoints("gc".into())),
        ];
        for (line, expected) in cases {
            let mut state = sample_state();
            state.input.text = (*line).to_string();
            state.input.cursor = state.input.text.len();
            let got = handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            );
            assert_eq!(got.as_ref(), Some(expected), "failed for {line}");
        }
    }
}
