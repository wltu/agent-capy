use crate::mascot::MascotState;
use crate::protocol::{
    ContextAttachment, ContextMeter, DriverEvent, FeatureBoardItem, HistorySeed,
    ModelSwitchSnapshot, PlanReviewDecision, SessionListItem, TuiConfig, UiMode,
};
use crate::setup::{SetupDiscoveredModel, SetupState};
use capy_core::agent::{AgentEvent, ApprovalDecision};
use capy_core::config::{
    ModelPrice, ProviderKind, RoleKind, ThemeColorsConfig, ThemeName, format_usd,
};
use capy_core::text::sanitize_terminal_text;
use capy_harness::runner::{RunBudgets, RunEvent, RunStage, StopReason};
use std::path::PathBuf;
use tokio::sync::oneshot;

const MAX_CONVERSATION_ITEMS: usize = 400;
const MAX_TOOL_HISTORY: usize = 64;
const MAX_RECENT_VERDICTS: usize = 8;
const MAX_INPUT_HISTORY: usize = 200;

/// Sanitizes untrusted text for single-line TUI widget display: escapes terminal control
/// sequences/bidi overrides and collapses newlines/tabs into single spaces.
pub(crate) fn sanitize_single_line(raw: &str) -> String {
    sanitize_terminal_text(raw)
        .replace(['\r', '\n', '\t'], " ")
        .trim()
        .to_string()
}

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
            goal: sanitize_single_line(&goal),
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
                let safe_id = sanitize_single_line(&run_id);
                let safe_goal = sanitize_single_line(&goal);
                self.run_id = safe_id.clone();
                if !safe_goal.is_empty() {
                    self.goal = safe_goal;
                }
                self.total_features = total_features;
                Some(format!(
                    "run {safe_id} started ({total_features} feature(s))"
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
                let id_str = sanitize_single_line(id.as_ref());
                let safe_desc = sanitize_single_line(&description);
                self.active_feature = Some(id_str.clone());
                self.active_feature_desc = Some(safe_desc.clone());
                self.active_attempt = attempt;
                Some(format!("feature {id_str} (attempt {attempt}): {safe_desc}"))
            }
            RunEvent::RoleStarted {
                role,
                model,
                session_id,
            } => {
                let safe_model = sanitize_single_line(&model);
                let safe_sid = sanitize_single_line(&session_id);
                self.active_role = Some(role);
                self.active_model = Some(safe_model.clone());
                Some(format!(
                    "role [{}] {safe_model} (session {safe_sid})",
                    role.as_str()
                ))
            }
            RunEvent::ResetTriggered { count, reason } => {
                self.resets = count;
                Some(format!(
                    "context reset #{count} ({})",
                    sanitize_single_line(&reason)
                ))
            }
            RunEvent::EvaluatorVerdict {
                feature_id,
                sprint,
                passed,
                summary,
            } => {
                self.sprint = self.sprint.max(sprint);
                let fid = sanitize_single_line(feature_id.as_ref());
                let safe_summary = sanitize_single_line(&summary);
                self.recent_verdicts.push(VerdictSummary {
                    feature_id: fid.clone(),
                    sprint,
                    passed,
                    summary: safe_summary.clone(),
                });
                if self.recent_verdicts.len() > MAX_RECENT_VERDICTS {
                    let drop_n = self.recent_verdicts.len() - MAX_RECENT_VERDICTS;
                    self.recent_verdicts.drain(..drop_n);
                }
                let badge = if passed { "PASS" } else { "FAIL" };
                Some(format!(
                    "evaluator sprint #{sprint} {fid}: {badge} {dash} {safe_summary}"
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

    /// Deletes the previous word before the cursor (used for Cmd+Delete, Option+Delete,
    /// Ctrl+W, and Ctrl+U when editing). Stops cleanly at newline boundaries.
    pub fn delete_word_backward(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.history_idx = None;
        let target = prev_word_boundary(&self.text, self.cursor);
        self.text.drain(target..self.cursor);
        self.cursor = target;
    }

    pub fn move_word_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = prev_word_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_word_right(&mut self) {
        if self.cursor < self.text.len() {
            self.cursor = next_word_boundary(&self.text, self.cursor);
        }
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
            if self.history.len() > MAX_INPUT_HISTORY {
                let drop_n = self.history.len() - MAX_INPUT_HISTORY;
                self.history.drain(..drop_n);
            }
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

/// Computes the byte index of the previous word boundary before `cursor`.
pub fn prev_word_boundary(text: &str, cursor: usize) -> usize {
    if cursor == 0 {
        return 0;
    }
    let before = &text[..cursor];
    let mut chars = before.char_indices().rev().peekable();
    // If right after a newline, delete just that newline.
    if let Some(&(idx, '\n')) = chars.peek() {
        return idx;
    }
    // Skip trailing horizontal whitespace (spaces/tabs) on the current line.
    let mut pos = cursor;
    while let Some(&(idx, ch)) = chars.peek() {
        if ch == '\n' {
            return pos;
        }
        if ch.is_whitespace() {
            pos = idx;
            chars.next();
        } else {
            break;
        }
    }
    // Delete either a run of word chars (`alphanumeric`/`_`) or a run of punctuation.
    let Some(&(_, first_ch)) = chars.peek() else {
        return pos;
    };
    let is_word = is_word_char(first_ch);
    while let Some(&(idx, ch)) = chars.peek() {
        if ch == '\n' || ch.is_whitespace() || is_word_char(ch) != is_word {
            break;
        }
        pos = idx;
        chars.next();
    }
    pos
}

/// Computes the byte index of the next word boundary after `cursor`.
pub fn next_word_boundary(text: &str, cursor: usize) -> usize {
    if cursor >= text.len() {
        return text.len();
    }
    let after = &text[cursor..];
    let mut chars = after.char_indices().peekable();
    if let Some(&(_, '\n')) = chars.peek() {
        return cursor + 1;
    }
    let mut rel = 0;
    while let Some(&(idx, ch)) = chars.peek() {
        if ch == '\n' {
            return cursor + rel;
        }
        if ch.is_whitespace() {
            rel = idx + ch.len_utf8();
            chars.next();
        } else {
            break;
        }
    }
    let Some(&(_, first_ch)) = chars.peek() else {
        return cursor + rel;
    };
    let is_word = is_word_char(first_ch);
    while let Some(&(idx, ch)) = chars.peek() {
        if ch == '\n' || ch.is_whitespace() || is_word_char(ch) != is_word {
            break;
        }
        rel = idx + ch.len_utf8();
        chars.next();
    }
    cursor + rel
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePickerState {
    pub original: ThemeName,
    pub selected: usize,
}

#[derive(Debug, Clone)]
pub struct ModelSwitchEntry {
    pub provider: ProviderKind,
    pub id: String,
    pub label: String,
    pub is_custom: bool,
}

/// Interactive `/model` modal with provider filter, live-discovered + catalog models,
/// type-to-filter search, custom model entry, and folder vs global save.
#[derive(Debug, Clone)]
pub struct ModelSwitchModalState {
    pub snapshot: ModelSwitchSnapshot,
    pub discovered: [Vec<SetupDiscoveredModel>; 5],
    pub provider_filter: Option<ProviderKind>,
    pub filter: String,
    pub selected: usize,
    pub custom_input: Option<(ProviderKind, String)>,
}

impl ModelSwitchModalState {
    pub fn from_snapshot(snapshot: ModelSwitchSnapshot) -> Self {
        let active_provider = snapshot.active_provider;
        Self {
            snapshot,
            discovered: Default::default(),
            provider_filter: Some(active_provider),
            filter: String::new(),
            selected: 0,
            custom_input: None,
        }
    }

    pub fn provider_idx(kind: ProviderKind) -> usize {
        match kind {
            ProviderKind::Ollama => 0,
            ProviderKind::Anthropic => 1,
            ProviderKind::OpenAi => 2,
            ProviderKind::Gemini => 3,
            ProviderKind::CapyInfer => 4,
        }
    }

    pub fn cycle_provider_filter(&mut self, reverse: bool) {
        let seq = [
            Some(ProviderKind::Ollama),
            Some(ProviderKind::Anthropic),
            Some(ProviderKind::OpenAi),
            Some(ProviderKind::Gemini),
            Some(ProviderKind::CapyInfer),
            None,
        ];
        let idx = seq
            .iter()
            .position(|&p| p == self.provider_filter)
            .unwrap_or(0);
        let next = if reverse {
            (idx + seq.len() - 1) % seq.len()
        } else {
            (idx + 1) % seq.len()
        };
        self.provider_filter = seq[next];
        self.selected = 0;
    }

    pub fn filtered_entries(&self, ascii_only: bool) -> Vec<ModelSwitchEntry> {
        let providers: &[ProviderKind] = match self.provider_filter {
            Some(ref p) => std::slice::from_ref(p),
            None => &ProviderKind::ALL,
        };
        let q = self.filter.trim().to_ascii_lowercase();
        let mut seen = std::collections::HashSet::new();
        let mut entries = Vec::new();
        let matches_filter = |kind: ProviderKind, id: &str, is_live: bool| -> bool {
            if q.is_empty() {
                return true;
            }
            id.to_ascii_lowercase().contains(&q)
                || kind.as_str().contains(&q)
                || (is_live && "live".contains(&q))
        };

        for &kind in providers {
            let idx = Self::provider_idx(kind);
            if let Some(cfg_model) = self.snapshot.configured_models[idx].as_deref()
                && seen.insert((kind.as_str(), cfg_model.to_string()))
                && matches_filter(kind, cfg_model, false)
            {
                let cat = self.snapshot.catalog.find(kind, cfg_model);
                entries.push(ModelSwitchEntry {
                    provider: kind,
                    id: cfg_model.to_string(),
                    label: format_switch_entry(
                        kind,
                        cfg_model,
                        cat.and_then(|c| c.context_window),
                        cat.and_then(|c| c.price),
                        kind == self.snapshot.active_provider
                            && cfg_model == self.snapshot.active_model,
                        false,
                        ascii_only,
                    ),
                    is_custom: false,
                });
            }
            for live in &self.discovered[idx] {
                if seen.insert((kind.as_str(), live.id.clone()))
                    && matches_filter(kind, &live.id, true)
                {
                    entries.push(ModelSwitchEntry {
                        provider: kind,
                        id: live.id.clone(),
                        label: format_switch_entry(
                            kind,
                            &live.id,
                            live.context_window,
                            live.price,
                            kind == self.snapshot.active_provider
                                && live.id == self.snapshot.active_model,
                            true,
                            ascii_only,
                        ),
                        is_custom: false,
                    });
                }
            }
            for cat in self.snapshot.catalog.models_for(kind) {
                if seen.insert((kind.as_str(), cat.id.clone()))
                    && matches_filter(kind, &cat.id, false)
                {
                    entries.push(ModelSwitchEntry {
                        provider: kind,
                        id: cat.id.clone(),
                        label: format_switch_entry(
                            kind,
                            &cat.id,
                            cat.context_window,
                            cat.price,
                            kind == self.snapshot.active_provider
                                && cat.id == self.snapshot.active_model,
                            false,
                            ascii_only,
                        ),
                        is_custom: false,
                    });
                }
            }
        }

        let custom_provider = self
            .provider_filter
            .unwrap_or(self.snapshot.active_provider);
        entries.push(ModelSwitchEntry {
            provider: custom_provider,
            id: String::new(),
            label: format!(
                "Custom {} model ID... (type manually)",
                custom_provider.as_str()
            ),
            is_custom: true,
        });
        entries
    }
}

pub(crate) fn format_model_meta(
    ctx: Option<u32>,
    price: Option<ModelPrice>,
    is_active: bool,
    is_live: bool,
    ascii_only: bool,
) -> String {
    let mut tags = Vec::new();
    if is_active {
        tags.push("active".to_string());
    }
    if is_live {
        tags.push("live".to_string());
    }
    if let Some(c) = ctx {
        if c >= 1_000_000 {
            tags.push(format!("{}M", c / 1_000_000));
        } else {
            tags.push(format!("{}k", c / 1_000));
        }
    }
    if let Some(p) = price {
        tags.push(format!(
            "${:.2}/${:.2}",
            p.input_per_million, p.output_per_million
        ));
    }
    if tags.is_empty() {
        String::new()
    } else {
        let sep = if ascii_only { " | " } else { " · " };
        format!("  [{}]", tags.join(sep))
    }
}

fn format_switch_entry(
    provider: ProviderKind,
    id: &str,
    ctx: Option<u32>,
    price: Option<ModelPrice>,
    is_active: bool,
    is_live: bool,
    ascii_only: bool,
) -> String {
    let meta = format_model_meta(ctx, price, is_active, is_live, ascii_only);
    format!("{:<10} {id}{meta}", provider.as_str())
}

/// Interactive `/sessions` browser modal with search, `Enter` to resume, and `Ctrl+R` to rename.
#[derive(Debug, Clone)]
pub struct SessionsModalState {
    pub items: Vec<SessionListItem>,
    pub filter: String,
    pub selected: usize,
    pub renaming: Option<(String, String)>,
}

impl SessionsModalState {
    pub fn new(items: Vec<SessionListItem>) -> Self {
        Self {
            items,
            filter: String::new(),
            selected: 0,
            renaming: None,
        }
    }

    pub fn filtered(&self) -> Vec<&SessionListItem> {
        let q = self.filter.trim().to_ascii_lowercase();
        if q.is_empty() {
            return self.items.iter().collect();
        }
        self.items
            .iter()
            .filter(|s| {
                s.id.to_ascii_lowercase().contains(&q)
                    || s.name
                        .as_deref()
                        .is_some_and(|n| n.to_ascii_lowercase().contains(&q))
                    || s.first_prompt
                        .as_deref()
                        .is_some_and(|p| p.to_ascii_lowercase().contains(&q))
                    || s.model
                        .as_deref()
                        .is_some_and(|m| m.to_ascii_lowercase().contains(&q))
            })
            .collect()
    }
}

pub struct PendingPlanReview {
    pub summary: String,
    pub respond: oneshot::Sender<PlanReviewDecision>,
    pub scroll: u16,
    pub max_scroll: u16,
    pub revising: Option<String>,
}

pub struct PendingConfirm {
    pub title: String,
    pub body: String,
    pub respond: oneshot::Sender<bool>,
    pub scroll: u16,
    pub max_scroll: u16,
}

#[derive(Debug, Clone)]
pub struct FeaturesModalState {
    pub project: String,
    pub items: Vec<FeatureBoardItem>,
    pub selected: usize,
}

/// Mouse drag selection inside the visible `Conversation` viewport, stored in
/// coordinates relative to `AppState::conv_inner_area`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSelection {
    pub anchor: (u16, u16),
    pub focus: (u16, u16),
    pub dragging: bool,
}

impl TextSelection {
    /// Returns `(start, end)` ordered in reading order `(row, col)`.
    pub fn ordered(self) -> ((u16, u16), (u16, u16)) {
        if (self.anchor.1, self.anchor.0) <= (self.focus.1, self.focus.0) {
            (self.anchor, self.focus)
        } else {
            (self.focus, self.anchor)
        }
    }

    pub fn is_non_empty(self) -> bool {
        self.anchor != self.focus
    }
}

/// Per-frame Markdown render cache for completed assistant messages.
/// Automatically invalidates whenever the resolved palette, ASCII mode, or
/// conversation inner width changes.
#[derive(Default)]
pub(crate) struct MarkdownCache {
    context: Option<(crate::theme::ThemePalette, bool, u16)>,
    entries: std::collections::HashMap<String, Vec<ratatui::text::Line<'static>>>,
}

impl MarkdownCache {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn get_or_render(
        &mut self,
        text: &str,
        pal: &crate::theme::ThemePalette,
        ascii_only: bool,
        max_width: u16,
    ) -> &[ratatui::text::Line<'static>] {
        const MAX_ENTRIES: usize = 256;
        let ctx = (*pal, ascii_only, max_width);
        if self.context != Some(ctx) {
            self.entries.clear();
            self.context = Some(ctx);
        }
        if !self.entries.contains_key(text) {
            if self.entries.len() >= MAX_ENTRIES {
                self.entries.clear();
            }
            let rendered = crate::markdown::render_markdown(text, pal, ascii_only, max_width);
            self.entries.insert(text.to_string(), rendered);
        }
        self.entries.get(text).map(Vec::as_slice).unwrap_or(&[])
    }
}

pub struct AppState {
    pub mode: UiMode,
    pub model: String,
    pub endpoint: String,
    pub cwd_label: String,
    pub session_short_id: Option<String>,
    pub session_name: Option<String>,
    pub price: Option<ModelPrice>,
    pub show_reasoning: bool,
    pub show_activity: bool,
    pub ascii_only: bool,
    pub theme: ThemeName,
    pub theme_colors: ThemeColorsConfig,

    pub messages: Vec<ConversationItem>,
    pub conv_scroll: u16,
    pub conv_follow: bool,
    pub conv_max_scroll: u16,
    pub conv_viewport_height: u16,
    pub conv_inner_area: ratatui::layout::Rect,
    pub conv_visible_cells: Vec<Vec<Option<String>>>,
    pub selection: Option<TextSelection>,
    pub status_toast: Option<(String, u64)>,
    pub(crate) md_cache: MarkdownCache,

    pub input: InputState,
    pub pinned_context: Vec<ContextAttachment>,
    pub live_selection: Option<ContextAttachment>,
    pub ide_live_enabled: bool,
    pub slash_selected: usize,
    pub slash_dismissed: bool,
    pub turn_active: bool,
    pub last_turn_done: bool,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_cost_usd: Option<f64>,
    pub model_calls: u32,
    /// Exact decode speed (tokens/sec) from the latest completed model call.
    pub last_decode_tok_s: Option<f64>,
    /// Start timestamp and streamed character count for live tok/s estimation while a turn runs.
    stream_first_delta_at: Option<std::time::Instant>,
    stream_chars: usize,
    pub context: Option<ContextMeter>,

    pub pending_approval: Option<PendingApproval>,
    pub pending_plan_review: Option<PendingPlanReview>,
    pub pending_confirm: Option<PendingConfirm>,
    pub features_modal: Option<FeaturesModalState>,
    pub setup: Option<SetupState>,
    pub theme_picker: Option<ThemePickerState>,
    pub model_switcher: Option<ModelSwitchModalState>,
    pub sessions_modal: Option<SessionsModalState>,
    pub tools: Vec<ToolActivity>,
    pub run_dashboard: Option<RunDashboardState>,
    /// True when `UiMode::Run` was entered via in-session `/run` so finishing returns to chat.
    pub return_to_repl_on_finish: bool,

    pub tick: u64,
    pub dirty: bool,
    pub ctrl_c_in_run: u8,
    pub ctrl_c_exit_until: Option<u64>,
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
            model: sanitize_single_line(&config.model),
            endpoint: sanitize_single_line(&config.endpoint),
            cwd_label: sanitize_single_line(&config.cwd_label),
            session_short_id: config.session_short_id.map(|s| sanitize_single_line(&s)),
            session_name: config.session_name.map(|s| sanitize_single_line(&s)),
            price: config.price,
            show_reasoning: config.show_reasoning,
            show_activity: true,
            ascii_only: config.ascii_only,
            theme: config.theme,
            theme_colors: config.theme_colors,
            messages,
            conv_scroll: 0,
            conv_follow: true,
            conv_max_scroll: 0,
            conv_viewport_height: 10,
            conv_inner_area: ratatui::layout::Rect::default(),
            conv_visible_cells: Vec::new(),
            selection: None,
            status_toast: None,
            md_cache: MarkdownCache::default(),
            input: InputState::default(),
            pinned_context: Vec::new(),
            live_selection: None,
            ide_live_enabled: true,
            slash_selected: 0,
            slash_dismissed: false,
            turn_active: is_run,
            last_turn_done: false,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_cost_usd: None,
            model_calls: 0,
            last_decode_tok_s: None,
            stream_first_delta_at: None,
            stream_chars: 0,
            context: config.initial_context,
            pending_approval: None,
            pending_plan_review: None,
            pending_confirm: None,
            features_modal: None,
            setup: config
                .initial_setup
                .map(|snap| SetupState::from_snapshot(*snap)),
            theme_picker: None,
            model_switcher: None,
            sessions_modal: None,
            tools: Vec::new(),
            run_dashboard,
            return_to_repl_on_finish: false,
            tick: 0,
            dirty: true,
            ctrl_c_in_run: 0,
            ctrl_c_exit_until: None,
            should_quit: false,
        }
    }

    pub fn is_run_mode(&self) -> bool {
        self.run_dashboard.is_some()
    }

    pub fn has_context_chips(&self) -> bool {
        !self.pinned_context.is_empty() || (self.ide_live_enabled && self.live_selection.is_some())
    }

    /// Returns the live selection chip if live tracking is enabled and it isn't
    /// already duplicated by a pinned chip with the exact same file + line range.
    pub fn visible_live_selection(&self) -> Option<&ContextAttachment> {
        if !self.ide_live_enabled {
            return None;
        }
        let live = self.live_selection.as_ref()?;
        if self
            .pinned_context
            .iter()
            .any(|p| p.dedup_key() == live.dedup_key())
        {
            return None;
        }
        Some(live)
    }

    pub fn pin_context(&mut self, mut att: ContextAttachment) {
        const MAX_PINNED_CHIPS: usize = 10;
        att.display_path = sanitize_single_line(&att.display_path);
        if let Some(existing) = self
            .pinned_context
            .iter_mut()
            .find(|p| p.dedup_key() == att.dedup_key())
        {
            *existing = att;
        } else {
            if self.pinned_context.len() >= MAX_PINNED_CHIPS {
                self.pinned_context.remove(0);
            }
            self.pinned_context.push(att);
        }
        self.dirty = true;
    }

    pub fn pop_pinned_context(&mut self) -> Option<ContextAttachment> {
        let removed = self.pinned_context.pop();
        if removed.is_some() {
            self.dirty = true;
        }
        removed
    }

    pub fn clear_pinned_context(&mut self) -> usize {
        let n = self.pinned_context.len();
        if n > 0 {
            self.pinned_context.clear();
            self.dirty = true;
        }
        n
    }

    /// Consumes all pinned chips and merges the current live highlight (if enabled
    /// and not already pinned) for prompt submission.
    pub fn take_effective_attachments(&mut self) -> Vec<ContextAttachment> {
        let mut out = std::mem::take(&mut self.pinned_context);
        if self.ide_live_enabled
            && let Some(live) = self.live_selection.as_ref()
            && !out.iter().any(|p| p.dedup_key() == live.dedup_key())
        {
            out.push(live.clone());
        }
        if !out.is_empty() {
            self.dirty = true;
        }
        out
    }

    pub fn has_modal_open(&self) -> bool {
        self.pending_approval.is_some()
            || self.pending_plan_review.is_some()
            || self.pending_confirm.is_some()
            || self.features_modal.is_some()
            || self.setup.is_some()
            || self.theme_picker.is_some()
            || self.model_switcher.is_some()
            || self.sessions_modal.is_some()
    }

    /// Cancels and clears any pending interactive approval/plan-review/confirm modals.
    pub fn cancel_pending_modals(&mut self) {
        if let Some(pending) = self.pending_approval.take() {
            let _ = pending.respond.send(ApprovalDecision::Cancel);
        }
        if let Some(review) = self.pending_plan_review.take() {
            let _ = review.respond.send(PlanReviewDecision::Abort);
        }
        if let Some(confirm) = self.pending_confirm.take() {
            let _ = confirm.respond.send(false);
        }
    }

    /// Exits an in-session `/run` dashboard cleanly back to REPL chat mode.
    pub fn exit_run_to_repl(&mut self, notice: Option<&str>) {
        self.cancel_pending_modals();
        self.mode = UiMode::Repl;
        self.run_dashboard = None;
        self.return_to_repl_on_finish = false;
        self.turn_active = false;
        self.ctrl_c_in_run = 0;
        if let Some(msg) = notice {
            self.push_notice(msg);
        }
        self.dirty = true;
    }

    /// Returns active searchable slash-command matches when the user's input starts
    /// with `/` as the first character in idle REPL mode.
    pub fn active_slash_matches(&self) -> Option<Vec<&'static crate::commands::SlashCommandSpec>> {
        if self.is_run_mode() || self.turn_active || self.has_modal_open() || self.slash_dismissed {
            return None;
        }
        crate::commands::filter_slash_commands(&self.input.text)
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
        if self.pending_approval.is_some()
            || self.pending_plan_review.is_some()
            || self.pending_confirm.is_some()
        {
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
        if let Some((_, expires_tick)) = self.status_toast
            && self.tick >= expires_tick
        {
            self.status_toast = None;
            self.dirty = true;
        }
        if let Some(until) = self.ctrl_c_exit_until
            && self.tick >= until
        {
            self.ctrl_c_exit_until = None;
            self.dirty = true;
        }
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

    pub fn ctrl_c_exit_armed(&self) -> bool {
        self.ctrl_c_exit_until.is_some()
    }

    pub fn set_status_toast(&mut self, msg: impl Into<String>) {
        let safe = sanitize_single_line(&msg.into());
        // ~3 seconds at 33ms tick interval.
        self.status_toast = Some((safe, self.tick.wrapping_add(90)));
        self.dirty = true;
    }

    /// Extracts clean selected text from the last rendered Conversation viewport
    /// cells, trimming trailing whitespace on every row and skipping wide-char
    /// continuation cells.
    pub fn extract_selected_text(&self) -> Option<String> {
        let sel = self.selection?;
        if !sel.is_non_empty() || self.conv_visible_cells.is_empty() {
            return None;
        }
        let ((c0, r0), (c1, r1)) = sel.ordered();
        let max_row = self.conv_visible_cells.len().saturating_sub(1);
        let r0 = usize::from(r0).min(max_row);
        let r1 = usize::from(r1).min(max_row);

        let mut lines: Vec<String> = Vec::with_capacity(r1 - r0 + 1);
        for (offset, row) in self.conv_visible_cells[r0..=r1].iter().enumerate() {
            let row_idx = r0 + offset;
            if row.is_empty() {
                lines.push(String::new());
                continue;
            }
            let mut start_col = if row_idx == r0 {
                usize::from(c0).min(row.len().saturating_sub(1))
            } else {
                0
            };
            // If drag started on the right half (continuation cell) of a 2-column
            // wide glyph, step back one cell so the glyph is included instead of dropped.
            if row[start_col].is_none() && start_col > 0 {
                start_col -= 1;
            }
            let end_col = if row_idx == r1 {
                usize::from(c1).min(row.len().saturating_sub(1))
            } else {
                row.len().saturating_sub(1)
            };
            let mut s = String::new();
            if start_col <= end_col {
                for sym in row[start_col..=end_col].iter().flatten() {
                    s.push_str(sym);
                }
            }
            lines.push(s.trim_end().to_string());
        }

        // Trim leading/trailing completely empty lines if any, while keeping internal blank lines.
        while lines.last().is_some_and(String::is_empty) {
            lines.pop();
        }
        let joined = lines.join("\n");
        (!joined.trim().is_empty()).then_some(joined)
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
                    if self.stream_first_delta_at.is_none() {
                        self.stream_first_delta_at = Some(std::time::Instant::now());
                    }
                    self.stream_chars = self.stream_chars.saturating_add(chunk.chars().count());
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
                    if self.stream_first_delta_at.is_none() {
                        self.stream_first_delta_at = Some(std::time::Instant::now());
                    }
                    self.stream_chars = self.stream_chars.saturating_add(chunk.chars().count());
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
                cost_usd,
                decode_ms,
                ..
            } => {
                self.model_calls = self.model_calls.saturating_add(1);
                self.total_prompt_tokens = self
                    .total_prompt_tokens
                    .saturating_add(u64::from(prompt_tokens));
                self.total_completion_tokens = self
                    .total_completion_tokens
                    .saturating_add(u64::from(completion_tokens));
                let turn_cost = cost_usd.or_else(|| {
                    self.price
                        .map(|p| p.cost_usd(u64::from(prompt_tokens), u64::from(completion_tokens)))
                });
                if let Some(delta) = turn_cost {
                    self.total_cost_usd = Some(self.total_cost_usd.unwrap_or(0.0) + delta);
                }
                if let Some(rate) = decode_ms
                    .and_then(|ms| capy_core::provider::decode_tok_s(completion_tokens, ms))
                {
                    self.last_decode_tok_s = Some(rate);
                }
                self.stream_first_delta_at = None;
                self.stream_chars = 0;
                self.dirty = true;
            }
            AgentEvent::ToolCallStarted { id, name } => {
                self.close_active_assistant();
                if let Some(existing) = self.tools.iter_mut().find(|t| t.id == id) {
                    existing.name = sanitize_terminal_text(&name);
                    existing.status = ToolStatus::Running;
                } else {
                    self.push_tool_activity(ToolActivity {
                        id,
                        name: sanitize_terminal_text(&name),
                        arguments: String::new(),
                        status: ToolStatus::Running,
                        preview: None,
                        started_tick: self.tick,
                        finished_tick: None,
                    });
                }
                self.dirty = true;
            }
            AgentEvent::ToolCallArguments { id, arguments } => {
                let safe = sanitize_terminal_text(&arguments);
                let ascii_only = self.ascii_only;
                if let Some(existing) = self.tools.iter_mut().find(|t| t.id == id) {
                    existing.arguments = compact_single_line(&safe, 80, ascii_only);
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
                self.selection = None;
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
                let display = capy_core::media::display_text(&content);
                let preview =
                    compact_single_line(&sanitize_terminal_text(&display), 96, self.ascii_only);
                if let Some(existing) = self.tools.iter_mut().find(|t| t.id == id) {
                    existing.status = if is_error {
                        ToolStatus::Err
                    } else {
                        ToolStatus::Ok
                    };
                    existing.preview = Some(preview);
                    existing.finished_tick = Some(self.tick);
                } else {
                    self.push_tool_activity(ToolActivity {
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
                let warn = if self.ascii_only { "[!]" } else { "⚠" };
                self.push_notice(format!(
                    "{warn} context: ~{estimated_tokens} / {context_window} tokens (threshold {threshold_tokens})"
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
                let warn = if self.ascii_only { "[!]" } else { "⚠" };
                self.push_notice(format!(
                    "{warn} early wrap-up on {feature_id} (attempt {attempt}, {state}): {summary}"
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
            self.cancel_pending_modals();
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
        self.cancel_pending_modals();
        self.dirty = true;
    }

    pub fn apply_driver_event(&mut self, event: DriverEvent) {
        match event {
            DriverEvent::Notice(msg) => self.push_notice(msg),
            DriverEvent::Error(msg) => self.push_error(msg),
            DriverEvent::UsageReport(msg) => self.push_notice(msg),
            DriverEvent::SessionId(sid) => {
                self.session_short_id = Some(sanitize_single_line(&sid));
                self.dirty = true;
            }
            DriverEvent::SessionName(name) => {
                self.session_name = name.map(|n| sanitize_single_line(&n));
                self.dirty = true;
            }
            DriverEvent::SessionLoaded {
                short_id,
                name,
                history,
                context,
                prompt_tokens,
                completion_tokens,
                model_calls,
                notices,
            } => {
                self.sessions_modal = None;
                self.messages.clear();
                self.md_cache.clear();
                self.tools.clear();
                self.session_short_id = Some(sanitize_single_line(&short_id));
                self.session_name = name.map(|n| sanitize_single_line(&n));
                self.context = Some(context);
                self.total_prompt_tokens = prompt_tokens;
                self.total_completion_tokens = completion_tokens;
                self.total_cost_usd = (prompt_tokens > 0 || completion_tokens > 0)
                    .then(|| {
                        self.price
                            .map(|p| p.cost_usd(prompt_tokens, completion_tokens))
                    })
                    .flatten();
                self.model_calls = model_calls;
                self.last_decode_tok_s = None;
                self.stream_first_delta_at = None;
                self.stream_chars = 0;
                self.conv_scroll = 0;
                self.conv_follow = true;
                for notice in notices {
                    self.push_notice(notice);
                }
                for seed in history {
                    match seed {
                        HistorySeed::User(text) => {
                            self.messages
                                .push(ConversationItem::User(sanitize_terminal_text(&text)));
                        }
                        HistorySeed::Assistant(text) => {
                            self.messages.push(ConversationItem::Assistant {
                                text: sanitize_terminal_text(&text),
                                reasoning: String::new(),
                                complete: true,
                            });
                        }
                    }
                }
                self.trim_messages();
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
                self.stream_first_delta_at = None;
                self.stream_chars = 0;
                self.cancel_pending_modals();
                if let Some(text) = summary {
                    self.push_notice(text);
                }
                self.dirty = true;
            }
            DriverEvent::Cleared => {
                self.messages.clear();
                self.md_cache.clear();
                self.tools.clear();
                self.pinned_context.clear();
                self.session_short_id = None;
                self.session_name = None;
                self.total_prompt_tokens = 0;
                self.total_completion_tokens = 0;
                self.total_cost_usd = None;
                self.model_calls = 0;
                self.last_decode_tok_s = None;
                self.stream_first_delta_at = None;
                self.stream_chars = 0;
                self.last_turn_done = false;
                self.conv_scroll = 0;
                self.conv_follow = true;
                self.push_notice("started a fresh session");
            }
            DriverEvent::SetupOpened(snap) => {
                self.selection = None;
                self.setup = Some(SetupState::from_snapshot(*snap));
                self.dirty = true;
            }
            DriverEvent::ModelsDiscovered { provider, result } => {
                let sanitized = result
                    .map(|models| {
                        models
                            .into_iter()
                            .map(|mut m| {
                                m.id = sanitize_single_line(&m.id);
                                m
                            })
                            .collect::<Vec<_>>()
                    })
                    .map_err(|e| sanitize_single_line(&e));
                if let Some(setup) = self.setup.as_mut() {
                    setup.apply_discovered_models(provider, sanitized.clone());
                    self.dirty = true;
                }
                if let Some(switcher) = self.model_switcher.as_mut()
                    && let Ok(models) = sanitized
                {
                    let idx = ModelSwitchModalState::provider_idx(provider);
                    switcher.discovered[idx] = models;
                    self.dirty = true;
                }
            }
            DriverEvent::ProviderTested { provider, status } => {
                if let Some(setup) = self.setup.as_mut() {
                    setup.apply_provider_test(provider, sanitize_single_line(&status));
                    self.dirty = true;
                }
            }
            DriverEvent::CatalogRefreshed { catalog, message } => {
                if let Some(setup) = self.setup.as_mut() {
                    setup.apply_catalog_refresh(catalog, sanitize_single_line(&message));
                    self.dirty = true;
                }
            }
            DriverEvent::SetupSaved {
                model,
                endpoint,
                price,
                context,
                show_reasoning,
                theme,
                theme_colors,
                notices,
            } => {
                self.setup = None;
                self.model = sanitize_single_line(&model);
                self.endpoint = sanitize_single_line(&endpoint);
                self.price = price;
                self.show_reasoning = show_reasoning;
                self.theme = theme;
                self.theme_colors = theme_colors;
                if let Some(ctx) = context {
                    self.context = Some(ctx);
                }
                for notice in notices {
                    self.push_notice(notice);
                }
                self.dirty = true;
            }
            DriverEvent::SetupSaveFailed(err) => {
                if let Some(setup) = self.setup.as_mut() {
                    setup.apply_save_failed(sanitize_single_line(&err));
                    self.dirty = true;
                }
            }
            DriverEvent::ThemeSaved(theme) => {
                self.theme = theme;
                self.push_notice(format!(
                    "theme set to {} (saved to config.toml)",
                    theme.display_name()
                ));
                self.dirty = true;
            }
            DriverEvent::ModelPickerOpened(mut snap) => {
                snap.active_model = sanitize_single_line(&snap.active_model);
                for slot in &mut snap.configured_models {
                    if let Some(m) = slot.as_mut() {
                        *m = sanitize_single_line(m);
                    }
                }
                self.selection = None;
                self.model_switcher = Some(ModelSwitchModalState::from_snapshot(*snap));
                self.dirty = true;
            }
            DriverEvent::ModelSwitched {
                model,
                endpoint,
                price,
                context,
                notice,
            } => {
                self.model_switcher = None;
                self.model = sanitize_single_line(&model);
                self.endpoint = sanitize_single_line(&endpoint);
                self.price = price;
                self.context = Some(context);
                self.push_notice(notice);
                self.dirty = true;
            }
            DriverEvent::SessionsPickerOpened(items) => {
                let safe_items = items
                    .into_iter()
                    .map(|mut s| {
                        s.short_id = sanitize_single_line(&s.short_id);
                        s.name = s.name.map(|n| sanitize_single_line(&n));
                        s.first_prompt = s.first_prompt.map(|p| sanitize_single_line(&p));
                        s.model = s.model.map(|m| sanitize_single_line(&m));
                        s.chain_badge = s.chain_badge.map(|c| sanitize_single_line(&c));
                        s
                    })
                    .collect();
                self.selection = None;
                self.sessions_modal = Some(SessionsModalState::new(safe_items));
                self.dirty = true;
            }
            DriverEvent::SessionRenamedInList { id, name } => {
                let safe_name = sanitize_single_line(&name);
                if let Some(modal) = self.sessions_modal.as_mut()
                    && let Some(item) = modal.items.iter_mut().find(|s| s.id == id)
                {
                    item.name = (!safe_name.is_empty()).then(|| safe_name.clone());
                }
                if self
                    .session_short_id
                    .as_deref()
                    .is_some_and(|s| id.starts_with(s))
                {
                    self.session_name = (!safe_name.is_empty()).then_some(safe_name);
                }
                self.dirty = true;
            }
            DriverEvent::PlanReviewNeeded { summary, respond } => {
                self.selection = None;
                self.pending_plan_review = Some(PendingPlanReview {
                    summary: sanitize_terminal_text(&summary),
                    respond,
                    scroll: 0,
                    max_scroll: 0,
                    revising: None,
                });
                self.dirty = true;
            }
            DriverEvent::ConfirmNeeded {
                title,
                body,
                respond,
            } => {
                self.selection = None;
                self.pending_confirm = Some(PendingConfirm {
                    title: sanitize_single_line(&title),
                    body: sanitize_terminal_text(&body),
                    respond,
                    scroll: 0,
                    max_scroll: 0,
                });
                self.dirty = true;
            }
            DriverEvent::FeaturesBoardOpened { project, items } => {
                let safe_items = items
                    .into_iter()
                    .map(|mut f| {
                        f.id = sanitize_single_line(&f.id);
                        f.category = sanitize_single_line(&f.category);
                        f.description = sanitize_single_line(&f.description);
                        f
                    })
                    .collect();
                self.selection = None;
                self.features_modal = Some(FeaturesModalState {
                    project: sanitize_single_line(&project),
                    items: safe_items,
                    selected: 0,
                });
                self.dirty = true;
            }
            DriverEvent::RunEntered { goal, budgets } => {
                let safe_goal = sanitize_single_line(&goal);
                self.mode = UiMode::Run {
                    goal: safe_goal.clone(),
                    budgets: budgets.clone(),
                };
                self.run_dashboard = Some(RunDashboardState::new(safe_goal, &budgets));
                self.return_to_repl_on_finish = true;
                self.turn_active = true;
                self.ctrl_c_in_run = 0;
                self.dirty = true;
            }
            DriverEvent::RunEventPush(ev) => {
                self.apply_run_event(ev);
            }
            DriverEvent::RunExitedToRepl => {
                self.exit_run_to_repl(None);
            }
            DriverEvent::LiveSelectionChanged(maybe_sel) => {
                self.live_selection = maybe_sel.map(|mut att| {
                    att.display_path = sanitize_single_line(&att.display_path);
                    att
                });
                self.dirty = true;
            }
            DriverEvent::SelectionPinned(att) => {
                let label = sanitize_single_line(&att.chip_label());
                let trunc = if att.truncated { " (truncated)" } else { "" };
                self.pin_context(att);
                self.push_notice(format!("attached {label}{trunc}"));
            }
            DriverEvent::RestorePinnedContext(attachments) => {
                let live_key = self
                    .ide_live_enabled
                    .then(|| self.live_selection.as_ref().map(|l| l.dedup_key()))
                    .flatten()
                    .map(|(p, s, e)| (p.to_string(), s, e));
                for att in attachments {
                    let is_live = live_key.as_ref().is_some_and(|(lp, ls, le)| {
                        lp == &att.path && *ls == att.start_line && *le == att.end_line
                    });
                    if !is_live {
                        self.pin_context(att);
                    }
                }
            }
            DriverEvent::IdeLiveTrackingChanged(enabled) => {
                self.ide_live_enabled = enabled;
                self.dirty = true;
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
        self.selection = None;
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
        self.selection = None;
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
        self.selection = None;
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
            .total_cost_usd
            .or_else(|| {
                self.price
                    .map(|p| p.cost_usd(self.total_prompt_tokens, self.total_completion_tokens))
            })
            .map(|usd| format!(" ({})", format_usd(usd)))
            .unwrap_or_default();
        format!(
            "{}in/{}out{cost}",
            self.total_prompt_tokens, self.total_completion_tokens
        )
    }

    /// Returns `(badge_text, is_live_estimate)` for the status bar throughput indicator:
    /// - Live estimate (`~42.1 tok/s`, `true`) while deltas are actively streaming (>=250ms, >=16 chars)
    /// - Exact latest call throughput (`48.2 tok/s`, `false`) once `AgentEvent::Usage` reports `decode_ms`
    pub fn formatted_speed_inline(&self) -> Option<(String, bool)> {
        if self.turn_active
            && self.stream_chars >= 16
            && let Some(started) = self.stream_first_delta_at
        {
            let elapsed_s = started.elapsed().as_secs_f64();
            if elapsed_s >= 0.25 {
                let est = (self.stream_chars as f64 / 4.0) / elapsed_s;
                if est.is_finite() && est > 0.0 {
                    return Some((format!("~{est:.1} tok/s"), true));
                }
            }
        }
        self.last_decode_tok_s
            .filter(|r| r.is_finite() && *r > 0.0)
            .map(|r| (format!("{r:.1} tok/s"), false))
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

    fn push_tool_activity(&mut self, item: ToolActivity) {
        self.tools.push(item);
        if self.tools.len() > MAX_TOOL_HISTORY {
            let drop_n = self.tools.len() - MAX_TOOL_HISTORY;
            self.tools.drain(..drop_n);
        }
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

fn compact_single_line(text: &str, max_chars: usize, ascii_only: bool) -> String {
    let first = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("")
        .trim();
    if first.chars().count() <= max_chars {
        first.to_string()
    } else if ascii_only {
        let prefix: String = first.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{prefix}...")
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
            session_name: None,
            show_reasoning: true,
            price: None,
            ascii_only: false,
            mouse_capture: false,
            theme: ThemeName::Capy,
            theme_colors: ThemeColorsConfig::default(),
            initial_notices: vec!["→ config: .capy/config.toml".into()],
            initial_history: vec![],
            initial_context: Some(ContextMeter {
                estimated_tokens: 4_000,
                threshold_tokens: 24_000,
                context_window: 32_000,
            }),
            initial_setup: None,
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

    #[test]
    fn word_boundaries_handle_multibyte_utf8_punctuation_and_newlines() {
        let s = "hello 世界---foo\nbar";
        let end = s.len();
        let b1 = prev_word_boundary(s, end);
        assert_eq!(&s[b1..], "bar");
        let b2 = prev_word_boundary(s, b1);
        assert_eq!(&s[b2..b1], "\n");
        let b3 = prev_word_boundary(s, b2);
        assert_eq!(&s[b3..b2], "foo");
        let b4 = prev_word_boundary(s, b3);
        assert_eq!(&s[b4..b3], "---");
        let b5 = prev_word_boundary(s, b4);
        assert_eq!(&s[b5..b4], "世界");

        let f1 = next_word_boundary(s, 0);
        assert_eq!(&s[..f1], "hello");
        let f2 = next_word_boundary(s, f1);
        assert_eq!(&s[f1..f2], " 世界");
        let f3 = next_word_boundary(s, f2);
        assert_eq!(&s[f2..f3], "---");
    }

    #[test]
    fn orphan_tool_results_and_input_history_are_capped_and_modals_sanitized() {
        let mut state = AppState::new(test_config());
        for i in 0..(MAX_TOOL_HISTORY + 15) {
            state.apply_agent_event(AgentEvent::ToolResult {
                id: format!("orphan-{i}"),
                name: "run".into(),
                content: "ok".into(),
                is_error: false,
                malformed_kind: None,
            });
        }
        assert_eq!(state.tools.len(), MAX_TOOL_HISTORY);

        for i in 0..(MAX_INPUT_HISTORY + 20) {
            state.input.text = format!("prompt {i}");
            state.input.take_submission();
        }
        assert_eq!(state.input.history.len(), MAX_INPUT_HISTORY);

        state.apply_driver_event(DriverEvent::FeaturesBoardOpened {
            project: "evil\x1b]52;c;abc\x07\nproj".into(),
            items: vec![FeatureBoardItem {
                id: "F001".into(),
                category: "core\x1b[31m".into(),
                description: "desc\nline2".into(),
                priority: 1,
                passes: false,
            }],
        });
        let fm = state.features_modal.as_ref().unwrap();
        assert!(!fm.project.contains('\x1b') && !fm.project.contains('\n'));
        assert!(!fm.items[0].category.contains('\x1b'));
        assert!(!fm.items[0].description.contains('\n'));
    }

    #[test]
    fn extract_selected_text_includes_wide_char_when_drag_starts_on_right_half() {
        let mut state = AppState::new(test_config());
        // Row: "a" (col 0), "世" (col 1, continuation at col 2), "界" (col 3, continuation at col 4), "b" (col 5)
        state.conv_visible_cells = vec![vec![
            Some("a".into()),
            Some("世".into()),
            None,
            Some("界".into()),
            None,
            Some("b".into()),
        ]];
        // Drag starts at col 2 (right half of "世") to col 5 ("b").
        state.selection = Some(TextSelection {
            anchor: (2, 0),
            focus: (5, 0),
            dragging: false,
        });
        assert_eq!(state.extract_selected_text().as_deref(), Some("世界b"));
    }

    #[test]
    fn formatted_speed_inline_shows_live_estimate_then_exact_usage_rate() {
        let mut state = AppState::new(test_config());
        assert_eq!(state.formatted_speed_inline(), None);

        // Simulate active streaming with >=250ms elapsed and >=16 chars
        state.turn_active = true;
        state.stream_first_delta_at =
            Some(std::time::Instant::now() - std::time::Duration::from_millis(500));
        state.stream_chars = 80; // ~20 tokens over 0.5s => ~40 tok/s
        let (live_badge, is_live) = state.formatted_speed_inline().expect("live speed badge");
        assert!(is_live);
        assert!(
            live_badge.starts_with('~') && live_badge.ends_with(" tok/s"),
            "{live_badge}"
        );

        // Exact Usage event replaces live estimate with exact server/client decode tok/s
        state.apply_agent_event(AgentEvent::Usage {
            prompt_tokens: 120,
            completion_tokens: 101,
            cached_tokens: None,
            cost_usd: None,
            decode_ms: Some(2000),
        });
        state.turn_active = false;
        assert_eq!(
            state.formatted_speed_inline(),
            Some(("50.0 tok/s".to_string(), false))
        );

        // Clearing the session resets the speed indicator
        state.apply_driver_event(DriverEvent::Cleared);
        assert_eq!(state.formatted_speed_inline(), None);
    }

    #[test]
    fn total_cost_usd_accumulates_provider_cost_fallback_and_resumed_session() {
        let mut cfg = test_config();
        cfg.price = Some(capy_core::config::ModelPrice {
            input_per_million: 1.0,
            output_per_million: 2.0,
        });
        let mut state = AppState::new(cfg);

        // Turn 1: provider-reported exact cost ($0.01) overrides static price.
        state.apply_agent_event(AgentEvent::Usage {
            prompt_tokens: 100_000,
            completion_tokens: 0,
            cached_tokens: Some(90_000),
            cost_usd: Some(0.01),
            decode_ms: None,
        });
        // Turn 2: provider omits cost_usd -> falls back to static price ($0.10) instead of dropping it.
        state.apply_agent_event(AgentEvent::Usage {
            prompt_tokens: 100_000,
            completion_tokens: 0,
            cached_tokens: None,
            cost_usd: None,
            decode_ms: None,
        });
        assert!((state.total_cost_usd.unwrap() - 0.11).abs() < 1e-12);
        assert_eq!(state.formatted_usage_inline(), "200000in/0out ($0.1100)");

        // Resumed session seeds prior token cost from static price so a subsequent provider-reported
        // turn adds to the session total rather than replacing it.
        state.apply_driver_event(DriverEvent::SessionLoaded {
            short_id: "sess1".into(),
            name: None,
            history: vec![],
            context: ContextMeter {
                estimated_tokens: 100,
                threshold_tokens: 1000,
                context_window: 2000,
            },
            prompt_tokens: 500_000,
            completion_tokens: 0,
            model_calls: 2,
            notices: vec![],
        });
        assert!((state.total_cost_usd.unwrap() - 0.50).abs() < 1e-12);
        state.apply_agent_event(AgentEvent::Usage {
            prompt_tokens: 10_000,
            completion_tokens: 0,
            cached_tokens: Some(8_000),
            cost_usd: Some(0.02),
            decode_ms: None,
        });
        assert!((state.total_cost_usd.unwrap() - 0.52).abs() < 1e-12);
    }
}
