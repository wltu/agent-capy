use crate::cli::{self, DIM, RED, RESET};
use capy_core::agent::{self, ApprovalDecision, TurnOutcome};
use capy_core::config::ModelPrice;
use capy_core::context::ContextManager;
use capy_core::message::Message;
use capy_core::policy;
use capy_core::session::{self, SessionEvent, SessionWriter};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use reedline::{Prompt, PromptEditMode, PromptHistorySearch, Reedline, Signal};
use std::borrow::Cow;
use std::io::{self, Write};
use std::path::Path;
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
    Task(&'a str),
}

fn classify_input(line: &str) -> ReplInput<'_> {
    let trimmed = line.trim();
    match trimmed {
        "" => ReplInput::Empty,
        "/exit" | "/quit" => ReplInput::Exit,
        "/clear" => ReplInput::Clear,
        "/usage" => ReplInput::Usage,
        other => ReplInput::Task(other),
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

pub async fn run(
    rt: agent::Runtime<'_>,
    cwd: &Path,
    mut state: ReplState,
    show_reasoning: bool,
    price: Option<ModelPrice>,
) -> anyhow::Result<()> {
    let prompt = CapyPrompt::from_cwd(cwd);
    let specs = rt.registry.specs();

    match &state.session {
        Some(session) => eprintln!(
            "{DIM}→ {} @ {} ({}) · session {} · Ctrl-C cancels a turn · Ctrl-D exits{RESET}",
            rt.provider.model(),
            rt.provider.endpoint_display(),
            cwd.display(),
            session.short_id()
        ),
        None => eprintln!(
            "{DIM}→ {} @ {} ({}) · Ctrl-C cancels a turn · Ctrl-D exits{RESET}",
            rt.provider.model(),
            rt.provider.endpoint_display(),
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
                    state.context.invalidate_anchor();
                    state.session = None;
                    eprintln!("{DIM}history cleared{RESET}");
                }
                ReplInput::Usage => {
                    let usage = state
                        .session
                        .as_ref()
                        .map(SessionWriter::usage)
                        .unwrap_or_default();
                    let status = state.context.status(&state.history, &specs);
                    if usage.model_calls == 0 {
                        eprintln!(
                            "{DIM}no model calls yet · context: ~{} / {} tokens ({}%){RESET}",
                            status.estimated_tokens,
                            status.context_window,
                            status.pct_of_window()
                        );
                    } else {
                        eprintln!(
                            "{DIM}{} · context: ~{} / {} tokens ({}%){RESET}",
                            usage.format_with_price(price),
                            status.estimated_tokens,
                            status.context_window,
                            status.pct_of_window()
                        );
                    }
                }
                ReplInput::Task(task) => {
                    if state.session.is_none() {
                        match SessionWriter::create(cwd, rt.provider.model()) {
                            Ok(new_session) => {
                                eprintln!("{DIM}→ session {}{RESET}", new_session.short_id());
                                state.session = Some(new_session);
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
                    let turn_state = agent::TurnState {
                        policy: &mut state.policy,
                        history: &mut state.history,
                        session: state.session.as_mut(),
                        context: &mut state.context,
                    };
                    let (outcome, render_res) = tokio::join!(
                        agent::run_cancellable(rt, turn_state, tx, tokio::signal::ctrl_c()),
                        cli::render_events(rx, show_reasoning, price, prompt_approval),
                    );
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
    if let Some(session) = state.session.as_ref()
        && session.usage().model_calls > 0
    {
        eprintln!("{DIM}{}{RESET}", session.usage().format_with_price(price));
    }
    Ok(())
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
        assert_eq!(classify_input("/usage"), ReplInput::Usage);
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
