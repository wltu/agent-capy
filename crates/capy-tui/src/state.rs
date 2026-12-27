use crate::mascot::MascotState;
use crate::protocol::{ContextMeter, DriverEvent, HistorySeed, TuiConfig, UiMode};
use capy_core::agent::{AgentEvent, ApprovalDecision};
use capy_core::config::{ModelPrice, RoleKind, format_usd};
use capy_core::text::sanitize_terminal_text;
use capy_harness::runner::{RunBudgets, RunEvent, RunStage, StopReason};
use std::path::PathBuf;
use tokio::sync::oneshot;

const MAX_CONVERSATION_ITEMS: usize = 400;
const MAX_TOOL_HISTORY: usize = 64;
const MAX_RECENT_VERDICTS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConversationItem {
    User(String),
    Assistant {
        text: String,
        reasoning: String,
        complete: bool,
    },
    Notice(String),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Ok,
    Err,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolActivity {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub status: ToolStatus,
    pub preview: Option<String>,
    pub started_tick: u64,
    pub finished_tick: Option<u64>,
}

impl ToolActivity {
    pub fn elapsed_display(&self, current_tick: u64) -> String {
        let end = self.finished_tick.unwrap_or(current_tick);
        let ticks = end.saturating_sub(self.started_tick);
        let tenths = (ticks.saturating_mul(33)) / 100;
        let secs = tenths / 10;
        let rem_tenths = tenths % 10;
        if secs >= 60 {
            format!("{}m{:02}s", secs / 60, secs % 60)
        } else {
            format!("{secs}.{rem_tenths}s")
        }
    }
}

pub struct PendingApproval {
    pub tool: String,
    pub preview: String,
    pub allow_session: bool,
    pub respond: oneshot::Sender<ApprovalDecision>,
    pub scroll: u16,
    pub max_scroll: u16,
    pub viewport_height: u16,
}

impl std::fmt::Debug for PendingApproval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingApproval")
            .field("tool", &self.tool)
            .field("allow_session", &self.allow_session)
            .field("scroll", &self.scroll)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerdictSummary {
    pub feature_id: String,
    pub sprint: u32,
    pub passed: bool,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct RunDashboardState {
    pub run_id: String,
    pub goal: String,
    pub stage: RunStage,
    pub passing_features: usize,
    pub total_features: usize,
    pub skipped_features: usize,
    pub active_feature: Option<String>,
    pub active_feature_desc: Option<String>,
    pub active_attempt: u32,
    pub active_role: Option<RoleKind>,
    pub active_model: Option<String>,
    pub sprint: u32,
    pub resets: u32,
    pub elapsed_secs: u64,
    pub max_secs: u64,
    pub tokens_used: u64,
    pub max_tokens: Option<u64>,
    pub cost_usd: Option<f64>,
    pub max_cost_usd: Option<f64>,
    pub flaky_warnings: u32,
    pub recent_verdicts: Vec<VerdictSummary>,
    pub finished: Option<(StopReason, Option<PathBuf>)>,
}

impl RunDashboardState {
    pub fn new(goal: String, budgets: &RunBudgets) -> Self {
        Self {
            run_id: String::new(),
            goal,
            stage: RunStage::Planning,
            passing_features: 0,
            total_features: 0,
            skipped_features: 0,
            active_feature: None,
            active_feature_desc: None,
            active_attempt: 0,
            active_role: None,
            active_model: None,
            sprint: 0,
            resets: 0,
            elapsed_secs: 0,
            max_secs: budgets.max_duration.as_secs(),
            tokens_used: 0,
            max_tokens: budgets.max_tokens,
            cost_usd: None,
            max_cost_usd: budgets.max_cost_usd,
            flaky_warnings: 0,
            recent_verdicts: Vec::new(),
            finished: None,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.finished.is_some()
    }

    pub fn apply_run_event(&mut self, event: RunEvent, ascii_only: bool) -> Option<String> {
        let arrow = if ascii_only { "->" } else { "→" };
        let check = if ascii_only { "[ok]" } else { "✓" };
        let dash = if ascii_only { "-" } else { "—" };
        let skip = if ascii_only { "[skip]" } else { "↷" };
        let warn = if ascii_only { "[!]" } else { "⚠" };
        let stop = if ascii_only { "[done]" } else { "■" };
        match event {
            RunEvent::RunStarted {
                run_id,
                goal,
                total_features,
            } => {
                self.run_id = run_id.clone();
                if !goal.is_empty() {
                    self.goal = goal.clone();
                }
                self.total_features = total_features;
                Some(format!(
                    "run {run_id} started ({total_features} feature(s))"
                ))
            }
            RunEvent::StageChanged { stage } => {
                self.stage = stage;
                if stage == RunStage::Contracting {
                    self.sprint = self.sprint.saturating_add(1);
                }
                Some(format!("stage {arrow} {}", stage.as_str()))
            }
            RunEvent::FeaturePicked {
                id,
                description,
                attempt,
            } => {
                let id_str = id.to_string();
                self.active_feature = Some(id_str.clone());
                self.active_feature_desc = Some(description.clone());
                self.active_attempt = attempt;
                Some(format!(
                    "feature {id_str} (attempt {attempt}): {description}"
                ))
            }
            RunEvent::RoleStarted {
                role,
                model,
                session_id,
            } => {
                self.active_role = Some(role);
                self.active_model = Some(model.clone());
                Some(format!(
                    "role [{}] {model} (session {session_id})",
                    role.as_str()
                ))
            }
            RunEvent::ResetTriggered { count, reason } => {
                self.resets = count;
                Some(format!("context reset #{count} ({reason})"))
            }
            RunEvent::EvaluatorVerdict {
                feature_id,
                sprint,
                passed,
                summary,
            } => {
                self.sprint = self.sprint.max(sprint);
                let fid = feature_id.to_string();
                self.recent_verdicts.push(VerdictSummary {
                    feature_id: fid.clone(),
                    sprint,
                    passed,
                    summary: summary.clone(),
                });
                if self.recent_verdicts.len() > MAX_RECENT_VERDICTS {
                    let drop_n = self.recent_verdicts.len() - MAX_RECENT_VERDICTS;
                    self.recent_verdicts.drain(..drop_n);
                }
                let badge = if passed { "PASS" } else { "FAIL" };
                Some(format!(
                    "evaluator sprint #{sprint} {fid}: {badge} {dash} {summary}"
                ))
            }
            RunEvent::FeaturePassed {
                id,
                passing_count,
                total_count,
            } => {
                self.passing_features = passing_count;
                self.total_features = total_count;
                Some(format!(
                    "{check} {id} passed ({passing_count}/{total_count})"
                ))
            }
            RunEvent::FeatureSkipped { id, reason } => {
                self.skipped_features = self.skipped_features.saturating_add(1);
                Some(format!("{skip} {id} skipped: {reason}"))
            }
            RunEvent::FlakyCheckDetected { feature_id, detail } => {
                self.flaky_warnings = self.flaky_warnings.saturating_add(1);
                Some(format!("{warn} flaky check on {feature_id}: {detail}"))
            }
            RunEvent::BudgetUpdated {
                elapsed_secs,
                max_secs,
                tokens_used,
                max_tokens,
                cost_usd,
            } => {
                self.elapsed_secs = elapsed_secs;
                self.max_secs = max_secs;
                self.tokens_used = tokens_used;
                self.max_tokens = max_tokens;
                self.cost_usd = cost_usd;
                None
            }
            RunEvent::RunFinished {
                stop_reason,
                report_path,
            } => {
                self.stage = RunStage::Finished;
                let summary = stop_reason.display_summary();
                let rep = report_path
                    .as_ref()
                    .map(|p| format!(" (report: {})", p.display()))
                    .unwrap_or_default();
                self.finished = Some((stop_reason, report_path));
                Some(format!("{stop} run finished: {summary}{rep}"))
            }
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct InputState {
    pub text: String,
    /// Byte offset into `text` on a valid UTF-8 char boundary.
    pub cursor: usize,
    pub history: Vec<String>,
    pub history_idx: Option<usize>,
    draft: String,
}

impl InputState {
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn insert_char(&mut self, ch: char) {
        self.history_idx = None;
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
    }

    pub fn insert_newline(&mut self) {
        self.insert_char('\n');
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.history_idx = None;
        let prev = self.prev_char_boundary(self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        self.history_idx = None;
        let next = self.next_char_boundary(self.cursor);
        self.text.drain(self.cursor..next);
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = self.prev_char_boundary(self.cursor);
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.text.len() {
            self.cursor = self.next_char_boundary(self.cursor);
        }
    }

    pub fn move_home(&mut self) {
        let before = &self.text[..self.cursor];
        self.cursor = before.rfind('\n').map_or(0, |idx| idx + 1);
    }

    pub fn move_end(&mut self) {
        let after = &self.text[self.cursor..];
        self.cursor += after.find('\n').unwrap_or(after.len());
    }

    pub fn is_on_first_line(&self) -> bool {
        !self.text[..self.cursor].contains('\n')
    }

    pub fn is_on_last_line(&self) -> bool {
        !self.text[self.cursor..].contains('\n')
    }

    pub fn history_up(&mut self) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.text.len();
        true
    }

    pub fn history_down(&mut self) -> bool {
        let Some(curr) = self.history_idx else {
            return false;
        };
        if curr + 1 < self.history.len() {
            let next_idx = curr + 1;
            self.history_idx = Some(next_idx);
            self.text = self.history[next_idx].clone();
        } else {
            self.history_idx = None;
            self.text = std::mem::take(&mut self.draft);
        }
        self.cursor = self.text.len();
        true
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
        self.draft.clear();
    }

    pub fn take_submission(&mut self) -> String {
        let submitted = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.history_idx = None;
        self.draft.clear();
        let trimmed = submitted.trim();
        if !trimmed.is_empty() && self.history.last().map(String::as_str) != Some(trimmed) {
            self.history.push(trimmed.to_string());
        }
        submitted
    }

    /// Returns `(row, display_col)` of the cursor within `text`.
    pub fn cursor_row_col(&self) -> (usize, usize) {
        let before = &self.text[..self.cursor];
        let row = before.bytes().filter(|&b| b == b'\n').count();
        let line_start = before.rfind('\n').map_or(0, |i| i + 1);
        let col = unicode_width::UnicodeWidthStr::width(&before[line_start..]);
        (row, col)
    }

    fn prev_char_boundary(&self, idx: usize) -> usize {
        self.text[..idx]
            .char_indices()
            .next_back()
            .map_or(0, |(i, _)| i)
    }

    fn next_char_boundary(&self, idx: usize) -> usize {
        self.text[idx..]
            .chars()
            .next()
            .map_or(self.text.len(), |c| idx + c.len_utf8())
    }
}

pub struct AppState {
    pub mode: UiMode,
    pub model: String,
    pub endpoint: String,
    pub cwd_label: String,
    pub session_short_id: Option<String>,
    pub price: Option<ModelPrice>,
    pub show_reasoning: bool,
    pub show_activity: bool,
    pub ascii_only: bool,

    pub messages: Vec<ConversationItem>,
    pub conv_scroll: u16,
    pub conv_follow: bool,
    pub conv_max_scroll: u16,
    pub conv_viewport_height: u16,

    pub input: InputState,
    pub turn_active: bool,
    pub last_turn_done: bool,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub model_calls: u32,
    pub context: Option<ContextMeter>,

    pub pending_approval: Option<PendingApproval>,
    pub tools: Vec<ToolActivity>,
    pub run_dashboard: Option<RunDashboardState>,

    pub tick: u64,
    pub dirty: bool,
    pub ctrl_c_in_run: u8,
    pub should_quit: bool,
}

impl AppState {
    pub fn new(config: TuiConfig) -> Self {
        let run_dashboard = match &config.mode {
            UiMode::Run { goal, budgets } => Some(RunDashboardState::new(goal.clone(), budgets)),
            UiMode::Repl => None,
        };
        let is_run = run_dashboard.is_some();

        let mut messages = Vec::new();
        for notice in config.initial_notices {
            messages.push(ConversationItem::Notice(sanitize_terminal_text(&notice)));
        }
        for seed in config.initial_history {
            match seed {
                HistorySeed::User(text) => {
                    messages.push(ConversationItem::User(sanitize_terminal_text(&text)));
                }
                HistorySeed::Assistant(text) => {
                    messages.push(ConversationItem::Assistant {
                        text: sanitize_terminal_text(&text),
                        reasoning: String::new(),
                        complete: true,
                    });
                }
            }
        }

        Self {
            mode: config.mode,
            model: config.model,
            endpoint: config.endpoint,
            cwd_label: config.cwd_label,
            session_short_id: config.session_short_id,
            price: config.price,
            show_reasoning: config.show_reasoning,
            show_activity: true,
            ascii_only: config.ascii_only,
            messages,
            conv_scroll: 0,
            conv_follow: true,
            conv_max_scroll: 0,
            conv_viewport_height: 10,
            input: InputState::default(),
            turn_active: is_run,
            last_turn_done: false,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            model_calls: 0,
            context: config.initial_context,
            pending_approval: None,
            tools: Vec::new(),
            run_dashboard,
            tick: 0,
            dirty: true,
            ctrl_c_in_run: 0,
            should_quit: false,
        }
    }

    pub fn is_run_mode(&self) -> bool {
        self.run_dashboard.is_some()
    }

    pub fn is_run_finished(&self) -> bool {
        self.run_dashboard
            .as_ref()
            .is_some_and(RunDashboardState::is_finished)
    }

    pub fn active_tool_count(&self) -> usize {
        self.tools
            .iter()
            .filter(|t| t.status == ToolStatus::Running)
            .count()
    }

    pub fn mascot_state(&self) -> MascotState {
        if self.pending_approval.is_some() {
            return MascotState::WaitingApproval;
        }
        let running = self.active_tool_count();
        if running > 0 {
            return MascotState::RunningTools {
                active_count: running,
            };
        }
        if self.is_run_mode() {
            if self.is_run_finished() {
                return MascotState::Done;
            }
            return MascotState::Thinking;
        }
        if self.turn_active {
            MascotState::Thinking
        } else if self.last_turn_done {
            MascotState::Done
        } else {
            MascotState::Idle
        }
    }

    pub fn on_tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        // Spinner advances every 3 ticks (~100ms) while active; idle mascot ripples every 12 ticks (~400ms).
        let active = self.turn_active || self.active_tool_count() > 0;
        let frame_changed = if active {
            self.tick.is_multiple_of(3)
        } else {
            self.tick.is_multiple_of(12)
        };
        if frame_changed {
            self.dirty = true;
        }
    }

    pub fn push_user_message(&mut self, text: String) {
        self.messages
            .push(ConversationItem::User(sanitize_terminal_text(&text)));
        self.trim_messages();
        self.turn_active = true;
        self.last_turn_done = false;
        self.conv_follow = true;
        self.dirty = true;
    }

    pub fn push_notice(&mut self, text: impl Into<String>) {
        self.messages
            .push(ConversationItem::Notice(sanitize_terminal_text(
                &text.into(),
            )));
        self.trim_messages();
        self.dirty = true;
    }

    pub fn push_error(&mut self, text: impl Into<String>) {
        self.messages
            .push(ConversationItem::Error(sanitize_terminal_text(
                &text.into(),
            )));
        self.trim_messages();
        self.dirty = true;
    }

    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TextDelta(chunk) => {
                if !chunk.is_empty() {
                    let safe = sanitize_terminal_text(&chunk);
                    let entry = self.ensure_active_assistant();
                    if let ConversationItem::Assistant { text, .. } = entry {
                        text.push_str(&safe);
                    }
                    self.dirty = true;
                }
            }
            AgentEvent::ReasoningDelta(chunk) => {
                if !chunk.is_empty() {
                    let safe = sanitize_terminal_text(&chunk);
                    let entry = self.ensure_active_assistant();
                    if let ConversationItem::Assistant { reasoning, .. } = entry {
                        reasoning.push_str(&safe);
                    }
                    self.dirty = true;
                }
            }
            AgentEvent::Usage {
                prompt_tokens,
                completion_tokens,
            } => {
                self.model_calls = self.model_calls.saturating_add(1);
                self.total_prompt_tokens = self
                    .total_prompt_tokens
                    .saturating_add(u64::from(prompt_tokens));
                self.total_completion_tokens = self
                    .total_completion_tokens
                    .saturating_add(u64::from(completion_tokens));
                self.dirty = true;
            }
            AgentEvent::ToolCallStarted { id, name } => {
                self.close_active_assistant();
                if let Some(existing) = self.tools.iter_mut().find(|t| t.id == id) {
                    existing.name = sanitize_terminal_text(&name);
                    existing.status = ToolStatus::Running;
                } else {
                    self.tools.push(ToolActivity {
                        id,
                        name: sanitize_terminal_text(&name),
                        arguments: String::new(),
                        status: ToolStatus::Running,
                        preview: None,
                        started_tick: self.tick,
                        finished_tick: None,
                    });
                    if self.tools.len() > MAX_TOOL_HISTORY {
                        let drop_n = self.tools.len() - MAX_TOOL_HISTORY;
                        self.tools.drain(..drop_n);
                    }
                }
                self.dirty = true;
            }
            AgentEvent::ToolCallArguments { id, arguments } => {
                let safe = sanitize_terminal_text(&arguments);
                if let Some(existing) = self.tools.iter_mut().find(|t| t.id == id) {
                    existing.arguments = compact_single_line(&safe, 80);
                }
                self.dirty = true;
            }
            AgentEvent::ApprovalNeeded {
                tool,
                preview,
                allow_session,
                respond,
            } => {
                if respond.is_closed() {
                    return;
                }
                self.pending_approval = Some(PendingApproval {
                    tool: sanitize_terminal_text(&tool),
                    preview: sanitize_terminal_text(&preview),
                    allow_session,
                    respond,
                    scroll: 0,
                    max_scroll: 0,
                    viewport_height: 10,
                });
                self.dirty = true;
            }
            AgentEvent::ToolResult {
                id,
                name,
                content,
                is_error,
                ..
            } => {
                let preview = compact_single_line(&sanitize_terminal_text(&content), 96);
                if let Some(existing) = self.tools.iter_mut().find(|t| t.id == id) {
                    existing.status = if is_error {
                        ToolStatus::Err
                    } else {
                        ToolStatus::Ok
                    };
                    existing.preview = Some(preview);
                    existing.finished_tick = Some(self.tick);
                } else {
                    self.tools.push(ToolActivity {
                        id,
                        name: sanitize_terminal_text(&name),
                        arguments: String::new(),
                        status: if is_error {
                            ToolStatus::Err
                        } else {
                            ToolStatus::Ok
                        },
                        preview: Some(preview),
                        started_tick: self.tick,
                        finished_tick: Some(self.tick),
                    });
                }
                self.dirty = true;
            }
            AgentEvent::ContextStatus {
                estimated_tokens,
                threshold_tokens,
                context_window,
            } => {
                self.context = Some(ContextMeter {
                    estimated_tokens,
                    threshold_tokens,
                    context_window,
                });
                self.dirty = true;
            }
            AgentEvent::ContextWarning {
                estimated_tokens,
                threshold_tokens,
                context_window,
            } => {
                self.context = Some(ContextMeter {
                    estimated_tokens,
                    threshold_tokens,
                    context_window,
                });
                self.push_notice(format!(
                    "⚠ context: ~{estimated_tokens} / {context_window} tokens (threshold {threshold_tokens})"
                ));
            }
            AgentEvent::Compacted { stage, summary } => {
                self.push_notice(format!("compacted (stage {stage}): {summary}"));
            }
            AgentEvent::ResetRequested {
                reason,
                turns_remaining,
            } => {
                self.push_notice(format!(
                    "reset requested ({reason}; {turns_remaining} grace turn(s) left)"
                ));
            }
            AgentEvent::EarlyWrapUp {
                feature_id,
                attempt,
                check_passed,
                summary,
            } => {
                let state = if check_passed {
                    "check passed (mark_passing not called)"
                } else {
                    "check still failing"
                };
                self.push_notice(format!(
                    "⚠ early wrap-up on {feature_id} (attempt {attempt}, {state}): {summary}"
                ));
            }
            AgentEvent::TurnDone => {
                self.close_active_assistant();
                self.dirty = true;
            }
        }
    }

    pub fn apply_run_event(&mut self, event: RunEvent) {
        let finished = matches!(event, RunEvent::RunFinished { .. });
        let ascii_only = self.ascii_only;
        let notice = self
            .run_dashboard
            .as_mut()
            .and_then(|dash| dash.apply_run_event(event, ascii_only));
        if let Some(msg) = notice {
            self.push_notice(msg);
        }
        if finished {
            self.turn_active = false;
            self.last_turn_done = true;
            // Cancel any stale pending approval if the run ended.
            if let Some(pending) = self.pending_approval.take() {
                let _ = pending.respond.send(ApprovalDecision::Cancel);
            }
        }
        self.dirty = true;
    }

    /// Marks an active `capy run` dashboard as finished after the driver channel
    /// closes without emitting `RunEvent::RunFinished` (e.g. startup/resume error),
    /// so `q` / `Enter` / `Esc` exit cleanly instead of freezing the UI.
    pub fn mark_run_terminated_unexpectedly(&mut self) {
        if let Some(dash) = self.run_dashboard.as_mut()
            && dash.finished.is_none()
        {
            dash.stage = RunStage::Finished;
            dash.finished = Some((
                StopReason::Error {
                    message: "run stopped before completion".into(),
                },
                None,
            ));
        }
        self.turn_active = false;
        self.last_turn_done = false;
        if let Some(pending) = self.pending_approval.take() {
            let _ = pending.respond.send(ApprovalDecision::Cancel);
        }
        self.dirty = true;
    }

    pub fn apply_driver_event(&mut self, event: DriverEvent) {
        match event {
            DriverEvent::Notice(msg) => self.push_notice(msg),
            DriverEvent::Error(msg) => self.push_error(msg),
            DriverEvent::UsageReport(msg) => self.push_notice(msg),
            DriverEvent::SessionId(sid) => {
                self.session_short_id = Some(sid);
                self.dirty = true;
            }
            DriverEvent::ContextUpdated(meter) => {
                self.context = Some(meter);
                self.dirty = true;
            }
            DriverEvent::TurnFinished { cancelled, summary } => {
                self.close_active_assistant();
                self.turn_active = false;
                self.last_turn_done = !cancelled;
                if let Some(pending) = self.pending_approval.take() {
                    let _ = pending.respond.send(ApprovalDecision::Cancel);
                }
                if let Some(text) = summary {
                    self.push_notice(text);
                }
                self.dirty = true;
            }
            DriverEvent::Cleared => {
                self.messages.clear();
                self.tools.clear();
                self.session_short_id = None;
                self.total_prompt_tokens = 0;
                self.total_completion_tokens = 0;
                self.model_calls = 0;
                self.last_turn_done = false;
                self.conv_scroll = 0;
                self.conv_follow = true;
                self.push_notice("history cleared");
            }
        }
    }

    pub fn resolve_approval(&mut self, decision: ApprovalDecision) -> bool {
        let Some(pending) = self.pending_approval.take() else {
            return false;
        };
        let label = match decision {
            ApprovalDecision::Approve => "approved",
            ApprovalDecision::ApproveSession => "approved for session",
            ApprovalDecision::Decline => "declined",
            ApprovalDecision::Cancel => "cancelled",
        };
        let tool = pending.tool;
        let _ = pending.respond.send(decision);
        self.push_notice(format!("approval [{tool}]: {label}"));
        self.dirty = true;
        true
    }

    pub fn scroll_conversation_up(&mut self, lines: u16) {
        self.conv_follow = false;
        self.conv_scroll = self.conv_scroll.saturating_sub(lines);
        self.dirty = true;
    }

    pub fn scroll_conversation_down(&mut self, lines: u16) {
        self.conv_scroll = self
            .conv_scroll
            .saturating_add(lines)
            .min(self.conv_max_scroll);
        if self.conv_scroll >= self.conv_max_scroll {
            self.conv_follow = true;
        }
        self.dirty = true;
    }

    pub fn scroll_modal_up(&mut self, lines: u16) {
        if let Some(pending) = self.pending_approval.as_mut() {
            pending.scroll = pending.scroll.saturating_sub(lines);
            self.dirty = true;
        }
    }

    pub fn scroll_modal_down(&mut self, lines: u16) {
        if let Some(pending) = self.pending_approval.as_mut() {
            pending.scroll = pending.scroll.saturating_add(lines).min(pending.max_scroll);
            self.dirty = true;
        }
    }

    pub fn clamp_scrolls_on_resize(&mut self) {
        self.conv_scroll = self.conv_scroll.min(self.conv_max_scroll);
        if let Some(pending) = self.pending_approval.as_mut() {
            pending.scroll = pending.scroll.min(pending.max_scroll);
        }
        self.dirty = true;
    }

    pub fn formatted_usage_inline(&self) -> String {
        if self.model_calls == 0 {
            return String::new();
        }
        let cost = self
            .price
            .map(|p| {
                format!(
                    " ({})",
                    format_usd(p.cost_usd(self.total_prompt_tokens, self.total_completion_tokens))
                )
            })
            .unwrap_or_default();
        format!(
            "{}in/{}out{cost}",
            self.total_prompt_tokens, self.total_completion_tokens
        )
    }

    fn ensure_active_assistant(&mut self) -> &mut ConversationItem {
        let needs_new = !matches!(
            self.messages.last(),
            Some(ConversationItem::Assistant {
                complete: false,
                ..
            })
        );
        if needs_new {
            self.messages.push(ConversationItem::Assistant {
                text: String::new(),
                reasoning: String::new(),
                complete: false,
            });
            self.trim_messages();
        }
        self.messages
            .last_mut()
            .expect("assistant item just pushed")
    }

    fn trim_messages(&mut self) {
        if self.messages.len() > MAX_CONVERSATION_ITEMS {
            let drop_n = self.messages.len() - MAX_CONVERSATION_ITEMS;
            self.messages.drain(..drop_n);
        }
    }

    fn close_active_assistant(&mut self) {
        if let Some(ConversationItem::Assistant { complete, .. }) = self.messages.last_mut() {
            *complete = true;
        }
    }
}

fn compact_single_line(text: &str, max_chars: usize) -> String {
    let first = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("")
        .trim();
    if first.chars().count() <= max_chars {
        first.to_string()
    } else {
        let prefix: String = first.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{prefix}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn test_config() -> TuiConfig {
        TuiConfig {
            mode: UiMode::Repl,
            model: "qwen3:8b".into(),
            endpoint: "http://localhost:11434".into(),
            cwd_label: "agent-capy".into(),
            session_short_id: Some("019abc".into()),
            show_reasoning: true,
            price: None,
            ascii_only: false,
            mouse_capture: false,
            initial_notices: vec!["→ config: .capy/config.toml".into()],
            initial_history: vec![],
            initial_context: Some(ContextMeter {
                estimated_tokens: 4_000,
                threshold_tokens: 24_000,
                context_window: 32_000,
            }),
        }
    }

    #[test]
    fn input_state_supports_multiline_and_history_recall() {
        let mut input = InputState::default();
        for ch in "first prompt".chars() {
            input.insert_char(ch);
        }
        assert_eq!(input.take_submission(), "first prompt");

        for ch in "line1".chars() {
            input.insert_char(ch);
        }
        input.insert_newline();
        for ch in "line2".chars() {
            input.insert_char(ch);
        }
        assert_eq!(input.cursor_row_col(), (1, 5));
        assert!(!input.is_on_first_line());
        assert!(input.is_on_last_line());
        assert_eq!(input.take_submission(), "line1\nline2");

        // Typing a draft, going up into history, and coming back restores the draft.
        input.insert_char('d');
        assert!(input.history_up());
        assert_eq!(input.text, "line1\nline2");
        assert!(input.history_up());
        assert_eq!(input.text, "first prompt");
        assert!(input.history_down());
        assert_eq!(input.text, "line1\nline2");
        assert!(input.history_down());
        assert_eq!(input.text, "d");
    }

    #[test]
    fn mascot_state_tracks_idle_thinking_tools_approval_and_done() {
        let mut state = AppState::new(test_config());
        assert_eq!(state.mascot_state(), MascotState::Idle);

        state.push_user_message("fix bug".into());
        assert_eq!(state.mascot_state(), MascotState::Thinking);

        state.apply_agent_event(AgentEvent::ToolCallStarted {
            id: "c1".into(),
            name: "read_file".into(),
        });
        state.apply_agent_event(AgentEvent::ToolCallStarted {
            id: "c2".into(),
            name: "grep".into(),
        });
        assert_eq!(
            state.mascot_state(),
            MascotState::RunningTools { active_count: 2 }
        );

        let (tx, rx) = oneshot::channel();
        state.apply_agent_event(AgentEvent::ApprovalNeeded {
            tool: "edit_file".into(),
            preview: "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b".into(),
            allow_session: true,
            respond: tx,
        });
        assert_eq!(state.mascot_state(), MascotState::WaitingApproval);
        assert!(state.resolve_approval(ApprovalDecision::Approve));
        assert_eq!(rx.blocking_recv().unwrap(), ApprovalDecision::Approve);

        state.apply_agent_event(AgentEvent::ToolResult {
            id: "c1".into(),
            name: "read_file".into(),
            content: "ok".into(),
            is_error: false,
            malformed_kind: None,
        });
        state.apply_agent_event(AgentEvent::ToolResult {
            id: "c2".into(),
            name: "grep".into(),
            content: "ok".into(),
            is_error: false,
            malformed_kind: None,
        });
        state.apply_driver_event(DriverEvent::TurnFinished {
            cancelled: false,
            summary: None,
        });
        assert_eq!(state.mascot_state(), MascotState::Done);
    }

    #[test]
    fn run_dashboard_updates_purely_from_run_events() {
        let mut cfg = test_config();
        cfg.mode = UiMode::Run {
            goal: "Build a CLI".into(),
            budgets: RunBudgets {
                max_duration: Duration::from_secs(3600),
                max_tokens: Some(100_000),
                max_cost_usd: Some(2.50),
                max_feature_duration: Duration::from_secs(900),
                max_feature_tokens: None,
                max_feature_attempts: 3,
                max_consecutive_skips: 3,
                use_evaluator: true,
                use_sprint_contracts: true,
            },
        };
        let mut state = AppState::new(cfg);
        state.apply_run_event(RunEvent::RunStarted {
            run_id: "run-123".into(),
            goal: "Build a CLI".into(),
            total_features: 5,
        });
        state.apply_run_event(RunEvent::FeaturePicked {
            id: capy_harness::features::FeatureId::new("F001").unwrap(),
            description: "Add parse subcommand".into(),
            attempt: 1,
        });
        state.apply_run_event(RunEvent::StageChanged {
            stage: RunStage::Building,
        });
        state.apply_run_event(RunEvent::RoleStarted {
            role: RoleKind::Generator,
            model: "qwen3:8b".into(),
            session_id: "sess-1".into(),
        });
        state.apply_run_event(RunEvent::FeaturePassed {
            id: capy_harness::features::FeatureId::new("F001").unwrap(),
            passing_count: 1,
            total_count: 5,
        });
        state.apply_run_event(RunEvent::BudgetUpdated {
            elapsed_secs: 120,
            max_secs: 3600,
            tokens_used: 12_500,
            max_tokens: Some(100_000),
            cost_usd: Some(0.18),
        });

        let dash = state.run_dashboard.as_ref().unwrap();
        assert_eq!(dash.passing_features, 1);
        assert_eq!(dash.total_features, 5);
        assert_eq!(dash.stage, RunStage::Building);
        assert_eq!(dash.active_role, Some(RoleKind::Generator));
        assert_eq!(dash.tokens_used, 12_500);
        assert_eq!(dash.max_cost_usd, Some(2.50));
    }

    #[test]
    fn messages_are_capped_and_on_tick_throttles_redraws() {
        let mut state = AppState::new(test_config());
        for i in 0..(MAX_CONVERSATION_ITEMS + 50) {
            state.push_notice(format!("notice #{i}"));
        }
        assert_eq!(state.messages.len(), MAX_CONVERSATION_ITEMS);
        assert!(matches!(
            state.messages.last(),
            Some(ConversationItem::Notice(s)) if s.contains(&format!("#{}", MAX_CONVERSATION_ITEMS + 49))
        ));

        state.turn_active = true;
        state.tick = 0;
        state.dirty = false;
        state.on_tick(); // tick 1
        assert!(!state.dirty);
        state.on_tick(); // tick 2
        assert!(!state.dirty);
        state.on_tick(); // tick 3 -> spinner advances
        assert!(state.dirty);
    }

    #[test]
    fn unexpected_run_termination_unlocks_clean_exit() {
        let mut cfg = test_config();
        cfg.mode = UiMode::Run {
            goal: "Build CLI".into(),
            budgets: RunBudgets {
                max_duration: Duration::from_secs(600),
                max_tokens: None,
                max_cost_usd: None,
                max_feature_duration: Duration::from_secs(300),
                max_feature_tokens: None,
                max_feature_attempts: 3,
                max_consecutive_skips: 3,
                use_evaluator: false,
                use_sprint_contracts: false,
            },
        };
        let mut state = AppState::new(cfg);
        assert!(!state.is_run_finished());
        state.mark_run_terminated_unexpectedly();
        assert!(state.is_run_finished());
        assert!(!state.turn_active);
    }
}
