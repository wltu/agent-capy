use crate::config::{
    DEFAULT_COMPACT_THRESHOLD_PCT, DEFAULT_CONTEXT_WINDOW, DEFAULT_RESERVE_OUTPUT_TOKENS,
};
use crate::message::Message;
use crate::prompts;
use crate::tool::ToolSpec;
use std::collections::HashMap;
use std::ops::Range;

const MESSAGE_OVERHEAD_TOKENS: u32 = 8;
const TOOL_CALL_OVERHEAD_TOKENS: u32 = 12;
const TOOL_SPEC_OVERHEAD_TOKENS: u32 = 24;
pub const DEFAULT_STAGE1_KEEP_GROUPS: usize = 2;
pub const DEFAULT_RESET_THRESHOLD_PCT: u8 = 60;
/// Cap the output-token reserve subtracted from `usable_input()` for compaction
/// triggers. A 65k `max_completion_tokens` ceiling on reasoning models is a
/// worst-case cap, not typical turn output; subtracting all 65k before taking
/// 80% would trigger compaction at ~157k on a 262k window instead of ~200k+.
const MAX_COMPACTION_RESERVE_TOKENS: u32 = 16_384;
/// Post-compaction target ceiling as a percentage of `threshold_tokens`.
/// Once compaction fires (invalidating the KV prompt cache), keep escalating
/// through Phase 1a -> Phase 1b -> Stage 2 until estimated tokens drop below
/// this target (leaving 15% headroom) rather than stopping 2k below threshold
/// and cache-busting every 1–2 turns.
const COMPACTION_HYSTERESIS_PCT: u64 = 85;
const MIN_ELIDE_BYTES: usize = 400;
const ELIDED_PREFIX: &str = "[output of ";
const MIN_ELIDE_ASSISTANT_TEXT_BYTES: usize = 8_000;
const ASSISTANT_TEXT_ELIDE_PREVIEW_BYTES: usize = 512;
const ASSISTANT_TEXT_ELIDED_MARKER: &str = "\n... [earlier assistant text elided: ";
const MAX_ARG_LABEL_CHARS: usize = 60;
const STAGE2_TAIL_BUDGET_PCT: u64 = 35;
const MIN_SUMMARY_INPUT_BYTES: usize = 2_000;
const SUMMARY_HEADER: &str = "[Summary of earlier conversation]";
const CONTINUE_BRIDGE: &str = "Continue the task using the summary above.";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContextStrategy {
    #[default]
    Compact,
    Reset,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResetReason {
    ContextThreshold {
        estimated_tokens: u32,
        threshold_tokens: u32,
        context_window: u32,
    },
    MaxTurns {
        turn: u32,
        max_turns: u32,
    },
}

impl std::fmt::Display for ResetReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ContextThreshold {
                estimated_tokens,
                threshold_tokens,
                context_window,
            } => write!(
                f,
                "context reached ~{estimated_tokens} / {context_window} tokens (reset threshold {threshold_tokens})"
            ),
            Self::MaxTurns { turn, max_turns } => {
                write!(f, "reached turn {turn} (reset_max_turns {max_turns})")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ContextBudget {
    pub context_window: u32,
    pub reserve_output_tokens: u32,
    pub compact_threshold_pct: u8,
}

impl Default for ContextBudget {
    fn default() -> Self {
        Self {
            context_window: DEFAULT_CONTEXT_WINDOW,
            reserve_output_tokens: DEFAULT_RESERVE_OUTPUT_TOKENS,
            compact_threshold_pct: DEFAULT_COMPACT_THRESHOLD_PCT,
        }
    }
}

impl ContextBudget {
    pub fn usable_input(&self) -> u32 {
        let reserve = self
            .reserve_output_tokens
            .min(MAX_COMPACTION_RESERVE_TOKENS);
        self.context_window.saturating_sub(reserve)
    }

    pub fn threshold_tokens(&self) -> u32 {
        ((u64::from(self.usable_input()) * u64::from(self.compact_threshold_pct)) / 100) as u32
    }

    pub fn compaction_target_tokens(&self) -> u32 {
        let threshold = self.threshold_tokens();
        if threshold == 0 {
            0
        } else {
            ((u64::from(threshold) * COMPACTION_HYSTERESIS_PCT) / 100).max(1) as u32
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextStatus {
    pub estimated_tokens: u32,
    pub threshold_tokens: u32,
    pub context_window: u32,
    pub over_threshold: bool,
}

impl ContextStatus {
    pub fn pct_of_window(&self) -> u32 {
        if self.context_window == 0 {
            return 0;
        }
        ((u64::from(self.estimated_tokens) * 100) / u64::from(self.context_window)) as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TokenAnchor {
    msg_count: usize,
    prompt_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct ContextManager {
    budget: ContextBudget,
    strategy: ContextStrategy,
    reset_threshold_pct: u8,
    reset_max_turns: Option<u32>,
    anchor: Option<TokenAnchor>,
    /// Observed difference between the provider's true `prompt_tokens` and our
    /// raw char-based estimate on the first turn (chat template + tool-schema framing).
    calibrated_overhead: Option<u32>,
    /// Last observed estimated tool-schema token footprint (used as part of the Stage-1 floor).
    last_tools_tokens: u32,
    compact_prompt: String,
}

impl Default for ContextManager {
    fn default() -> Self {
        Self::new(ContextBudget::default())
    }
}

impl ContextManager {
    pub fn new(budget: ContextBudget) -> Self {
        Self {
            budget,
            strategy: ContextStrategy::Compact,
            reset_threshold_pct: DEFAULT_RESET_THRESHOLD_PCT,
            reset_max_turns: None,
            anchor: None,
            calibrated_overhead: None,
            last_tools_tokens: 0,
            compact_prompt: prompts::default_compact_prompt().to_string(),
        }
    }

    pub fn budget(&self) -> ContextBudget {
        self.budget
    }

    pub fn with_compact_prompt(mut self, prompt: String) -> Self {
        self.compact_prompt = prompt;
        self
    }

    pub fn with_strategy(mut self, strategy: ContextStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn with_reset_threshold_pct(mut self, pct: u8) -> Self {
        self.reset_threshold_pct = pct;
        self
    }

    pub fn with_reset_max_turns(mut self, max_turns: Option<u32>) -> Self {
        self.reset_max_turns = max_turns;
        self
    }

    pub fn strategy(&self) -> ContextStrategy {
        self.strategy
    }

    pub fn reset_threshold_tokens(&self) -> u32 {
        ((u64::from(self.budget.usable_input()) * u64::from(self.reset_threshold_pct)) / 100) as u32
    }

    /// Evaluates reset triggers when `ContextStrategy::Reset` is active.
    /// Always returns `None` when `ContextStrategy::Compact` is selected.
    pub fn check_reset(
        &self,
        history: &[Message],
        tools: &[ToolSpec],
        turn: u32,
    ) -> Option<ResetReason> {
        if self.strategy != ContextStrategy::Reset {
            return None;
        }
        let estimated_tokens = self.estimate_tokens(history, tools);
        let threshold_tokens = self.reset_threshold_tokens();
        // Always allow turn 1 to execute so a fresh session gets at least one real
        // turn (and a provider-anchored token measurement) before resetting.
        if turn > 1 && threshold_tokens > 0 && estimated_tokens >= threshold_tokens {
            return Some(ResetReason::ContextThreshold {
                estimated_tokens,
                threshold_tokens,
                context_window: self.budget.context_window,
            });
        }
        if let Some(max_turns) = self.reset_max_turns
            && turn > max_turns
        {
            return Some(ResetReason::MaxTurns { turn, max_turns });
        }
        None
    }

    pub fn compact_prompt(&self) -> &str {
        &self.compact_prompt
    }

    pub fn stage2_target_tail_tokens(&self) -> u32 {
        ((u64::from(self.budget.usable_input()) * STAGE2_TAIL_BUDGET_PCT) / 100) as u32
    }

    pub fn stage2_max_summary_input_bytes(&self) -> usize {
        let budget_tokens = self.budget.usable_input().saturating_sub(512) as usize;
        budget_tokens.saturating_mul(4).max(MIN_SUMMARY_INPUT_BYTES)
    }

    pub fn record_usage(&mut self, sent_msg_count: usize, prompt_tokens: u32) {
        self.anchor = Some(TokenAnchor {
            msg_count: sent_msg_count,
            prompt_tokens,
        });
    }

    /// Anchors future estimates on the provider's reported `prompt_tokens` and
    /// calibrates fixed template/tool-schema overhead on turn 1 (`sent_history.len() <= 2`).
    pub fn record_usage_for(
        &mut self,
        sent_history: &[Message],
        tools: &[ToolSpec],
        prompt_tokens: u32,
    ) {
        let tools_tokens = estimate_tools_tokens(tools);
        self.last_tools_tokens = tools_tokens;
        if self.calibrated_overhead.is_none() && sent_history.len() <= 2 {
            let raw = estimate_messages_tokens(sent_history).saturating_add(tools_tokens);
            self.calibrated_overhead = Some(prompt_tokens.saturating_sub(raw));
        }
        self.record_usage(sent_history.len(), prompt_tokens);
    }

    pub fn invalidate_anchor(&mut self) {
        self.anchor = None;
    }

    pub fn estimate_tokens(&self, history: &[Message], tools: &[ToolSpec]) -> u32 {
        if let Some(anchor) = self.anchor
            && history.len() >= anchor.msg_count
        {
            return anchor
                .prompt_tokens
                .saturating_add(estimate_messages_tokens(&history[anchor.msg_count..]));
        }
        estimate_messages_tokens(history)
            .saturating_add(estimate_tools_tokens(tools))
            .saturating_add(self.calibrated_overhead.unwrap_or(0))
    }

    pub fn status(&self, history: &[Message], tools: &[ToolSpec]) -> ContextStatus {
        let estimated_tokens = self.estimate_tokens(history, tools);
        let threshold_tokens = self.budget.threshold_tokens();
        let over_threshold = threshold_tokens > 0 && estimated_tokens >= threshold_tokens;
        ContextStatus {
            estimated_tokens,
            threshold_tokens,
            context_window: self.budget.context_window,
            over_threshold,
        }
    }

    pub fn needs_more_compaction(&self, history: &[Message], tools: &[ToolSpec]) -> bool {
        let target = self.budget.compaction_target_tokens();
        target > 0 && self.estimate_tokens(history, tools) >= target
    }

    pub fn compact_stage1(&mut self, history: &mut [Message]) -> ElideReport {
        self.compact_stage1_keeping(history, DEFAULT_STAGE1_KEEP_GROUPS)
    }

    fn pre_elision_anchored_tokens(&self, history: &[Message]) -> Option<u32> {
        self.anchor.and_then(|anchor| {
            (history.len() >= anchor.msg_count).then(|| {
                anchor
                    .prompt_tokens
                    .saturating_add(estimate_messages_tokens(&history[anchor.msg_count..]))
            })
        })
    }

    fn update_anchor_after_elision(
        &mut self,
        pre_tokens: Option<u32>,
        history: &[Message],
        bytes_freed: usize,
    ) {
        if let Some(pre) = pre_tokens {
            let freed_tokens = u32::try_from(bytes_freed / 4).unwrap_or(u32::MAX);
            let floor = estimate_messages_tokens(history)
                .saturating_add(self.last_tools_tokens)
                .saturating_add(self.calibrated_overhead.unwrap_or(0));
            let adjusted = pre.saturating_sub(freed_tokens).max(floor);
            self.anchor = Some(TokenAnchor {
                msg_count: history.len(),
                prompt_tokens: adjusted,
            });
        } else {
            self.invalidate_anchor();
        }
    }

    pub fn compact_stage1_reasoning(
        &mut self,
        history: &mut [Message],
        keep_recent_groups: usize,
    ) -> ElideReport {
        let pre_tokens = self.pre_elision_anchored_tokens(history);
        let report = elide_old_reasoning_and_prose(history, keep_recent_groups);
        if report.elided_count > 0 {
            self.update_anchor_after_elision(pre_tokens, history, report.bytes_freed);
        }
        report
    }

    pub fn compact_stage1_keeping(
        &mut self,
        history: &mut [Message],
        keep_recent_groups: usize,
    ) -> ElideReport {
        let pre_tokens = self.pre_elision_anchored_tokens(history);
        let report = elide_old_tool_outputs(history, keep_recent_groups);
        if report.elided_count > 0 {
            self.update_anchor_after_elision(pre_tokens, history, report.bytes_freed);
        }
        report
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ElideReport {
    pub elided_count: usize,
    pub bytes_freed: usize,
}

fn elide_assistant_message(
    text: &mut Option<String>,
    reasoning: &mut Option<String>,
    report: &mut ElideReport,
) {
    if let Some(r) = reasoning.take() {
        report.elided_count += 1;
        report.bytes_freed += r.len();
    }
    if let Some(t) = text
        && t.len() >= MIN_ELIDE_ASSISTANT_TEXT_BYTES
        && !t.starts_with(SUMMARY_HEADER)
        && !t.contains(ASSISTANT_TEXT_ELIDED_MARKER)
    {
        let lines = t.lines().count();
        let bytes = t.len();
        let cut = t.floor_char_boundary(ASSISTANT_TEXT_ELIDE_PREVIEW_BYTES);
        let stub = format!(
            "{}{ASSISTANT_TEXT_ELIDED_MARKER}{lines} lines, {bytes} bytes]",
            &t[..cut]
        );
        if stub.len() < bytes {
            let freed = bytes - stub.len();
            *t = stub;
            report.elided_count += 1;
            report.bytes_freed += freed;
        }
    }
}

/// Stage 1a compaction: strips old `Assistant.reasoning` and elides oversized
/// `Assistant.text` dumps outside the most recent `keep_recent_groups` assistant
/// steps while keeping every `ToolResult` verbatim.
pub fn elide_old_reasoning_and_prose(
    history: &mut [Message],
    keep_recent_groups: usize,
) -> ElideReport {
    let protected_start = protected_assistant_start(history, keep_recent_groups);
    if protected_start == 0 {
        return ElideReport::default();
    }
    let mut report = ElideReport::default();
    for msg in &mut history[..protected_start] {
        if let Message::Assistant {
            text, reasoning, ..
        } = msg
        {
            elide_assistant_message(text, reasoning, &mut report);
        }
    }
    report
}

/// Stage 1 compaction: replaces bulky `Message::ToolResult` payloads outside the
/// most recent `keep_recent_groups` assistant steps with informative one-line stubs.
pub fn elide_old_tool_outputs(history: &mut [Message], keep_recent_groups: usize) -> ElideReport {
    let protected_start = protected_assistant_start(history, keep_recent_groups);
    if protected_start == 0 {
        return ElideReport::default();
    }

    // Pass 1: collect owned call_id -> display label before mutating the slice.
    let mut call_labels: HashMap<String, String> = HashMap::new();
    for msg in &history[..protected_start] {
        if let Message::Assistant { tool_calls, .. } = msg {
            for call in tool_calls {
                call_labels.insert(
                    call.id.clone(),
                    tool_call_label(&call.name, &call.arguments),
                );
            }
        }
    }

    // Pass 2: elide bulky old ToolResult contents, strip old assistant reasoning,
    // and elide oversized old assistant prose dumps so they cannot wedge compaction.
    let mut report = ElideReport::default();
    for msg in &mut history[..protected_start] {
        match msg {
            Message::Assistant {
                text, reasoning, ..
            } => {
                elide_assistant_message(text, reasoning, &mut report);
            }
            Message::ToolResult {
                call_id, content, ..
            } => {
                if let Some(img) = crate::media::parse_image_tool_result(content) {
                    let label = call_labels
                        .get(call_id.as_str())
                        .map(String::as_str)
                        .unwrap_or("tool");
                    let stub = format!("{ELIDED_PREFIX}{label} elided: {}]", img.compact_label());
                    let equiv_bytes = (img.estimated_tokens() as usize).saturating_mul(4);
                    let freed = equiv_bytes.saturating_sub(stub.len());
                    *content = stub;
                    report.elided_count += 1;
                    report.bytes_freed += freed;
                    continue;
                }
                if content.len() < MIN_ELIDE_BYTES || content.starts_with(ELIDED_PREFIX) {
                    continue;
                }
                let lines = content.lines().count();
                let bytes = content.len();
                let label = call_labels
                    .get(call_id.as_str())
                    .map(String::as_str)
                    .unwrap_or("tool");
                let stub = format!("{ELIDED_PREFIX}{label} elided: {lines} lines, {bytes} bytes]");
                let freed = bytes.saturating_sub(stub.len());
                *content = stub;
                report.elided_count += 1;
                report.bytes_freed += freed;
            }
            _ => {}
        }
    }
    report
}

fn protected_assistant_start(history: &[Message], keep_recent_groups: usize) -> usize {
    if keep_recent_groups == 0 {
        return history.len();
    }
    let mut seen = 0usize;
    for (idx, msg) in history.iter().enumerate().rev() {
        if matches!(msg, Message::Assistant { .. }) {
            seen += 1;
            if seen == keep_recent_groups {
                return idx;
            }
        }
    }
    0
}

fn tool_call_label(name: &str, arguments: &str) -> String {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments) else {
        return name.to_string();
    };
    let detail = if let Some(path) = val.get("path").and_then(|v| v.as_str()) {
        Some(path.to_string())
    } else if let Some(cmd) = val.get("command").and_then(|v| v.as_str()) {
        Some(cmd.to_string())
    } else if let Some(program) = val.get("program").and_then(|v| v.as_str()) {
        let mut parts = vec![program.to_string()];
        if let Some(args) = val.get("args").and_then(|v| v.as_array()) {
            for arg in args.iter().filter_map(|a| a.as_str()) {
                parts.push(arg.to_string());
            }
        }
        Some(parts.join(" "))
    } else {
        val.get("pattern")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
    };

    match detail {
        Some(raw) if !raw.trim().is_empty() => {
            let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            let mut chars = compact.chars();
            let short: String = chars.by_ref().take(MAX_ARG_LABEL_CHARS).collect();
            let shown = if chars.next().is_some() {
                format!("{short}…")
            } else {
                short
            };
            format!("{name} ({shown})")
        }
        _ => name.to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionPlan {
    pub middle_range: Range<usize>,
    pub kept_tail_start: usize,
}

fn is_summary_or_bridge(msg: &Message) -> bool {
    match msg {
        Message::Assistant {
            text: Some(text),
            tool_calls,
            ..
        } => tool_calls.is_empty() && text.starts_with(SUMMARY_HEADER),
        Message::User(text) => text == CONTINUE_BRIDGE,
        _ => false,
    }
}

/// Plans a Stage 2 compaction split strictly at safe `turn_boundaries`, keeping
/// `System` (if present), the original `User` task, and a recent verbatim tail
/// within `target_tail_tokens` (at least the latest turn/step boundary).
/// Returns `None` if there is no new middle content worth summarizing.
pub fn plan_stage2(history: &[Message], target_tail_tokens: u32) -> Option<CompactionPlan> {
    let conv_start = usize::from(matches!(history.first(), Some(Message::System(_))));
    let middle_start = if matches!(history.get(conv_start), Some(Message::User(_))) {
        conv_start + 1
    } else {
        conv_start
    };
    if middle_start >= history.len() {
        return None;
    }

    let bounds = turn_boundaries(history);
    let all_candidates: Vec<usize> = bounds
        .into_iter()
        .filter(|&b| b > middle_start && b < history.len())
        .collect();
    if all_candidates.is_empty() {
        return None;
    }

    // Pick the earliest cut point in `candidates` whose kept tail fits inside
    // `target_tail_tokens` while leaving at least one non-summary message in the middle.
    let pick_from = |candidates: &[usize]| -> Option<usize> {
        let &last = candidates.last()?;
        if !history[middle_start..last]
            .iter()
            .any(|m| !is_summary_or_bridge(m))
        {
            return None;
        }
        let mut chosen = last;
        for &b in candidates.iter().rev().skip(1) {
            if estimate_messages_tokens(&history[b..]) <= target_tail_tokens
                && history[middle_start..b]
                    .iter()
                    .any(|m| !is_summary_or_bridge(m))
            {
                chosen = b;
            } else {
                break;
            }
        }
        Some(chosen)
    };

    // Prefer real user-turn boundaries (excluding synthetic bridge messages) so
    // multi-turn history alternates cleanly; fall back to assistant step boundaries
    // when no real user boundary can shrink the history or the latest user turn
    // itself holds a long tool loop exceeding `target_tail_tokens`.
    let user_candidates: Vec<usize> = all_candidates
        .iter()
        .copied()
        .filter(|&b| matches!(history[b], Message::User(_)) && !is_summary_or_bridge(&history[b]))
        .collect();
    let chosen = match pick_from(&user_candidates) {
        Some(b)
            if estimate_messages_tokens(&history[b..]) <= target_tail_tokens
                || all_candidates.last() == Some(&b) =>
        {
            b
        }
        _ => pick_from(&all_candidates)?,
    };

    let middle = middle_start..chosen;
    Some(CompactionPlan {
        middle_range: middle,
        kept_tail_start: chosen,
    })
}

/// Renders a slice of conversation messages into compact plain text for the
/// Stage 2 summarizer, capped at `max_bytes` on a UTF-8 char boundary.
pub fn format_for_summary(messages: &[Message], max_bytes: usize) -> String {
    let mut out = String::new();
    for msg in messages {
        match msg {
            Message::System(text) => {
                out.push_str("SYSTEM:\n");
                out.push_str(text);
                out.push_str("\n\n");
            }
            Message::User(text) => {
                out.push_str("USER:\n");
                out.push_str(text);
                out.push_str("\n\n");
            }
            Message::Assistant {
                text, tool_calls, ..
            } => {
                out.push_str("ASSISTANT:\n");
                if let Some(t) = text
                    && !t.trim().is_empty()
                {
                    out.push_str(t);
                    out.push('\n');
                }
                for call in tool_calls {
                    out.push_str(&format!(
                        "  [tool_call {}] {} {}\n",
                        call.id, call.name, call.arguments
                    ));
                }
                out.push('\n');
            }
            Message::ToolResult {
                call_id, content, ..
            } => {
                let display = crate::media::display_text(content);
                out.push_str(&format!("TOOL RESULT [{call_id}]:\n{display}\n\n"));
            }
        }
    }
    if out.len() <= max_bytes {
        return out;
    }
    let marker = "\n...[earlier details truncated for summarization]\n";
    let cut = out.floor_char_boundary(max_bytes.saturating_sub(marker.len()));
    format!("{}{marker}", &out[..cut])
}

/// Applies Stage 2 compaction in place to `history` using `plan` and `summary`.
/// Returns `kept_tail` (the number of verbatim trailing messages kept), suitable
/// for persisting in `SessionEvent::Compaction` and replaying identically.
pub fn apply_stage2(history: &mut Vec<Message>, plan: &CompactionPlan, summary: &str) -> usize {
    let kept_tail = history.len().saturating_sub(plan.kept_tail_start);
    apply_compaction_to_messages(history, kept_tail, summary);
    kept_tail
}

/// Shared compaction transform used by both live `apply_stage2` (where index 0 is
/// `Message::System`) and `session::load_session` replay (where `System` is prepended
/// after replay). Preserves `System` (if present), the original `User` task, the
/// summary block (with role-alternation bridge if the kept tail begins with `Assistant`),
/// and the last `kept_tail` messages verbatim.
pub fn apply_compaction_to_messages(messages: &mut Vec<Message>, kept_tail: usize, summary: &str) {
    let conv_start = usize::from(matches!(messages.first(), Some(Message::System(_))));
    let max_tail = messages.len().saturating_sub(conv_start);
    let kept_tail = kept_tail.min(max_tail);
    let tail_start = messages.len() - kept_tail;

    let replace_start =
        if conv_start < tail_start && matches!(messages.get(conv_start), Some(Message::User(_))) {
            conv_start + 1
        } else {
            conv_start
        };

    let summary_text = format!("{SUMMARY_HEADER}\n{}", summary.trim());
    let mut replacement = vec![Message::Assistant {
        text: Some(summary_text),
        reasoning: None,
        tool_calls: Vec::new(),
    }];
    if matches!(messages.get(tail_start), Some(Message::Assistant { .. })) {
        replacement.push(Message::User(CONTINUE_BRIDGE.into()));
    }

    messages.splice(replace_start..tail_start, replacement);
}

pub fn estimate_str_tokens(s: &str) -> u32 {
    s.len().div_ceil(4).min(u32::MAX as usize) as u32
}

pub fn estimate_message_tokens(msg: &Message) -> u32 {
    match msg {
        Message::System(text) | Message::User(text) => {
            estimate_str_tokens(text).max(1) + MESSAGE_OVERHEAD_TOKENS
        }
        Message::Assistant {
            text,
            reasoning,
            tool_calls,
        } => {
            let text_tokens = text.as_deref().map_or(0, estimate_str_tokens);
            let reasoning_tokens = reasoning.as_deref().map_or(0, estimate_str_tokens);
            let calls_tokens: u32 = tool_calls
                .iter()
                .map(|c| {
                    estimate_str_tokens(&c.id)
                        .saturating_add(estimate_str_tokens(&c.name))
                        .saturating_add(estimate_str_tokens(&c.arguments))
                        .saturating_add(TOOL_CALL_OVERHEAD_TOKENS)
                })
                .fold(0u32, u32::saturating_add);
            text_tokens
                .saturating_add(reasoning_tokens)
                .saturating_add(calls_tokens)
                .max(1)
                .saturating_add(MESSAGE_OVERHEAD_TOKENS)
        }
        Message::ToolResult {
            call_id, content, ..
        } => {
            let content_tokens = if let Some(img) = crate::media::parse_image_tool_result(content) {
                estimate_str_tokens(&img.summary).saturating_add(img.estimated_tokens())
            } else {
                estimate_str_tokens(content).max(1)
            };
            estimate_str_tokens(call_id)
                .saturating_add(content_tokens)
                .saturating_add(MESSAGE_OVERHEAD_TOKENS)
        }
    }
}

pub fn estimate_messages_tokens(messages: &[Message]) -> u32 {
    messages
        .iter()
        .map(estimate_message_tokens)
        .fold(0u32, u32::saturating_add)
}

pub fn estimate_tools_tokens(tools: &[ToolSpec]) -> u32 {
    tools
        .iter()
        .map(|spec| {
            let params = spec.parameters.to_string();
            estimate_str_tokens(&spec.name)
                .saturating_add(estimate_str_tokens(&spec.description))
                .saturating_add(estimate_str_tokens(&params))
                .saturating_add(TOOL_SPEC_OVERHEAD_TOKENS)
        })
        .fold(0u32, u32::saturating_add)
}

/// Returns every safe slice start index in `messages` where cutting never
/// separates an `Assistant { tool_calls }` message from its `ToolResult`s.
/// Index 0 (`Message::System`) is never included as a turn boundary.
pub fn turn_boundaries(messages: &[Message]) -> Vec<usize> {
    let start = usize::from(matches!(messages.first(), Some(Message::System(_))));
    let mut out = Vec::new();
    for i in start..messages.len() {
        match &messages[i] {
            Message::User(_) => out.push(i),
            Message::Assistant { .. } => {
                if i == start || !matches!(messages[i - 1], Message::User(_)) {
                    out.push(i);
                }
            }
            Message::ToolResult { .. } | Message::System(_) => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::ToolCall;
    use serde_json::json;

    fn tc(id: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "read_file".into(),
            arguments: r#"{"path":"a"}"#.into(),
            opaque_metadata: None,
        }
    }

    #[test]
    fn anchored_estimator_uses_ground_truth_plus_delta_and_resets_on_invalidate() {
        let mut ctx = ContextManager::new(ContextBudget {
            context_window: 8192,
            reserve_output_tokens: 2048,
            compact_threshold_pct: 80,
        });
        let tools = vec![ToolSpec {
            name: "read_file".into(),
            description: "Read a file from disk.".into(),
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        }];

        let mut history = vec![
            Message::System("sys".into()),
            Message::User("task".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("ok".into()),
                tool_calls: vec![],
            },
        ];

        let unanchored = ctx.estimate_tokens(&history, &tools);
        assert!(unanchored > estimate_messages_tokens(&history));

        // Anchor on the first 3 messages having exact server prompt_tokens = 2000.
        ctx.record_usage(3, 2000);
        assert_eq!(ctx.estimate_tokens(&history, &tools), 2000);

        // Append a 400-byte ToolResult (~100 tokens + call_id + 8 overhead).
        history.push(Message::ToolResult {
            call_id: "c1".into(),
            content: "x".repeat(400),
            is_error: false,
        });
        let after = ctx.estimate_tokens(&history, &tools);
        assert_eq!(after, 2000 + estimate_message_tokens(&history[3]));
        assert!((2105..=2115).contains(&after), "{after}");

        // Invalidating the anchor reverts to full estimation.
        ctx.invalidate_anchor();
        assert_eq!(
            ctx.estimate_tokens(&history, &tools),
            estimate_messages_tokens(&history) + estimate_tools_tokens(&tools)
        );
    }

    #[test]
    fn multibyte_utf8_estimation_scales_monotonically_without_panicking() {
        let small = Message::User("héllo 🌍".into());
        let big = Message::User("héllo 🌍".repeat(100));
        assert!(estimate_message_tokens(&big) > estimate_message_tokens(&small));
    }

    #[test]
    fn turn_boundaries_never_split_assistant_tool_calls_from_results() {
        // Simple single turn.
        let simple = vec![
            Message::System("sys".into()),
            Message::User("hi".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("hello".into()),
                tool_calls: vec![],
            },
        ];
        assert_eq!(turn_boundaries(&simple), vec![1]);

        // Two user turns with a multi-call tool exchange in turn 1.
        let two_turns = vec![
            Message::System("sys".into()),
            Message::User("first".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1"), tc("c2")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "r1".into(),
                is_error: false,
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "r2".into(),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: Some("done 1".into()),
                tool_calls: vec![],
            },
            Message::User("second".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("done 2".into()),
                tool_calls: vec![],
            },
        ];
        let bounds = turn_boundaries(&two_turns);
        assert_eq!(bounds, vec![1, 5, 6]);
        for &b in &bounds {
            assert!(!matches!(two_turns[b], Message::ToolResult { .. }), "{b}");
            assert!(
                !matches!(&two_turns[b - 1], Message::Assistant { tool_calls, .. } if !tool_calls.is_empty()),
                "{b}"
            );
        }

        // Multi-step tool chain within one user prompt.
        let multi_step = vec![
            Message::System("sys".into()),
            Message::User("big task".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "r1".into(),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c2")],
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "r2".into(),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: Some("final".into()),
                tool_calls: vec![],
            },
        ];
        assert_eq!(turn_boundaries(&multi_step), vec![1, 4, 6]);
    }

    #[test]
    fn stage1_elides_old_bulky_outputs_protects_recent_and_is_idempotent() {
        let bulky_read = (0..100)
            .map(|i| format!("{i}\tline of rust code here"))
            .collect::<Vec<_>>()
            .join("\n");
        let bulky_run = format!("{}\n", "test result line ".repeat(40));
        let recent_bulky = "recent output ".repeat(60);

        let mut history = vec![
            Message::System("sys".into()),
            Message::User("fix bug".into()),
            // Old step 1: bulky read_file + short edit_file confirmation.
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"src/agent.rs"}"#.into(),
                        opaque_metadata: None,
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "edit_file".into(),
                        arguments: r#"{"path":"src/agent.rs"}"#.into(),
                        opaque_metadata: None,
                    },
                ],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: bulky_read.clone(),
                is_error: false,
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "edited src/agent.rs (replaced line 25)".into(),
                is_error: false,
            },
            // Old step 2: bulky run output + malformed JSON args.
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![
                    ToolCall {
                        id: "c3".into(),
                        name: "run".into(),
                        arguments: r#"{"program":"cargo","args":["test"]}"#.into(),
                        opaque_metadata: None,
                    },
                    ToolCall {
                        id: "c4".into(),
                        name: "grep".into(),
                        arguments: "{not json".into(),
                        opaque_metadata: None,
                    },
                ],
            },
            Message::ToolResult {
                call_id: "c3".into(),
                content: bulky_run.clone(),
                is_error: false,
            },
            Message::ToolResult {
                call_id: "c4".into(),
                content: "m".repeat(500),
                is_error: false,
            },
            // Protected recent step 1.
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c5")],
            },
            Message::ToolResult {
                call_id: "c5".into(),
                content: recent_bulky.clone(),
                is_error: false,
            },
            // Protected recent step 2.
            Message::Assistant {
                reasoning: None,
                text: Some("all done".into()),
                tool_calls: vec![],
            },
        ];

        let report = elide_old_tool_outputs(&mut history, 2);
        assert_eq!(report.elided_count, 3);
        assert!(report.bytes_freed > 2000, "{report:?}");

        // c1 elided with tool name, path, lines, and bytes.
        match &history[3] {
            Message::ToolResult {
                call_id, content, ..
            } => {
                assert_eq!(call_id, "c1");
                assert!(
                    content.starts_with("[output of read_file (src/agent.rs) elided: 100 lines,"),
                    "{content}"
                );
                assert!(
                    content.contains(&format!("{} bytes]", bulky_read.len())),
                    "{content}"
                );
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }

        // c2 was short -> untouched verbatim.
        assert_eq!(
            history[4],
            Message::ToolResult {
                call_id: "c2".into(),
                content: "edited src/agent.rs (replaced line 25)".into(),
                is_error: false,
            }
        );

        // c3 elided with run program + args.
        match &history[6] {
            Message::ToolResult {
                call_id, content, ..
            } => {
                assert_eq!(call_id, "c3");
                assert!(
                    content.starts_with("[output of run (cargo test) elided:"),
                    "{content}"
                );
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }

        // c4 malformed JSON args did not panic and fell back to tool name.
        match &history[7] {
            Message::ToolResult {
                call_id, content, ..
            } => {
                assert_eq!(call_id, "c4");
                assert!(
                    content.starts_with("[output of grep elided: 1 lines, 500 bytes]"),
                    "{content}"
                );
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }

        // c5 is inside the protected recent 2 assistant steps -> 100% verbatim.
        assert_eq!(
            history[9],
            Message::ToolResult {
                call_id: "c5".into(),
                content: recent_bulky,
                is_error: false,
            }
        );

        // Strictly idempotent on second call.
        let second = elide_old_tool_outputs(&mut history, 2);
        assert_eq!(second, ElideReport::default());
    }

    fn assert_no_orphaned_tool_calls(messages: &[Message]) {
        let mut expected_ids: Vec<String> = Vec::new();
        for msg in messages {
            match msg {
                Message::Assistant { tool_calls, .. } => {
                    assert!(
                        expected_ids.is_empty(),
                        "unclosed tool calls before next assistant: {expected_ids:?}"
                    );
                    expected_ids = tool_calls.iter().map(|c| c.id.clone()).collect();
                }
                Message::ToolResult { call_id, .. } => {
                    assert!(
                        !expected_ids.is_empty(),
                        "stray ToolResult({call_id}) without preceding Assistant tool_calls"
                    );
                    let pos = expected_ids
                        .iter()
                        .position(|id| id == call_id)
                        .unwrap_or_else(|| {
                            panic!("ToolResult({call_id}) not in expected {expected_ids:?}")
                        });
                    expected_ids.remove(pos);
                }
                Message::User(_) | Message::System(_) => {
                    assert!(
                        expected_ids.is_empty(),
                        "unclosed tool calls before User/System: {expected_ids:?}"
                    );
                }
            }
        }
        assert!(
            expected_ids.is_empty(),
            "unclosed tool calls at end of history: {expected_ids:?}"
        );
    }

    #[test]
    fn stage2_plan_and_apply_preserve_task_tool_pairs_and_role_alternation() {
        // Case 1: multi-turn history where kept tail starts with User.
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("fix parse_duration".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "file contents".into(),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: Some("fixed line 25".into()),
                tool_calls: vec![],
            },
            Message::User("add a test".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("added test".into()),
                tool_calls: vec![],
            },
        ];

        let plan = plan_stage2(&history, 40).expect("should plan compaction");
        assert_eq!(plan.middle_range, 2..5);
        assert_eq!(plan.kept_tail_start, 5);

        let kept_tail = apply_stage2(&mut history, &plan, "Edited src/parse.rs line 25.");
        assert_eq!(kept_tail, 2);
        assert_no_orphaned_tool_calls(&history);
        assert_eq!(history[0], Message::System("sys".into()));
        assert_eq!(history[1], Message::User("fix parse_duration".into()));
        assert!(matches!(
            &history[2],
            Message::Assistant { text: Some(t), tool_calls, .. }
                if tool_calls.is_empty() && t.contains("Edited src/parse.rs line 25.")
        ));
        assert_eq!(history[3], Message::User("add a test".into()));
        assert_eq!(
            history[4],
            Message::Assistant {
                reasoning: None,
                text: Some("added test".into()),
                tool_calls: vec![],
            }
        );

        // No further compactable middle turns -> plan_stage2 returns None (no infinite loop).
        assert_eq!(plan_stage2(&history, 40), None);
    }

    #[test]
    fn stage2_mid_turn_tool_loop_inserts_user_bridge_for_role_alternation() {
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("big single-turn task".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "output 1".into(),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c2")],
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "output 2".into(),
                is_error: false,
            },
        ];

        let plan = plan_stage2(&history, 50).expect("should compact step 1 inside turn 1");
        assert_eq!(plan.middle_range, 2..4);
        assert_eq!(plan.kept_tail_start, 4);

        let kept_tail = apply_stage2(&mut history, &plan, "Read file a.");
        assert_eq!(kept_tail, 2);
        assert_no_orphaned_tool_calls(&history);
        assert_eq!(history[0], Message::System("sys".into()));
        assert_eq!(history[1], Message::User("big single-turn task".into()));
        assert!(matches!(history[2], Message::Assistant { .. }));
        assert_eq!(history[3], Message::User(CONTINUE_BRIDGE.into()));
        assert!(matches!(history[4], Message::Assistant { .. }));
        assert!(matches!(history[5], Message::ToolResult { .. }));

        // Trying to compact again with no new steps returns None.
        assert_eq!(plan_stage2(&history, 50), None);

        // Appending more tool steps in the same turn must still allow a SECOND Stage 2
        // compaction (the synthetic CONTINUE_BRIDGE must not mask later step boundaries).
        history.push(Message::Assistant {
            reasoning: None,
            text: None,
            tool_calls: vec![tc("c3")],
        });
        history.push(Message::ToolResult {
            call_id: "c3".into(),
            content: "output 3 ".repeat(30),
            is_error: false,
        });
        history.push(Message::Assistant {
            reasoning: None,
            text: None,
            tool_calls: vec![tc("c4")],
        });
        history.push(Message::ToolResult {
            call_id: "c4".into(),
            content: "output 4 ".repeat(30),
            is_error: false,
        });

        let plan2 = plan_stage2(&history, 50).expect("should compact a second time in tool loop");
        assert_eq!(plan2.middle_range, 2..8);
        assert_eq!(plan2.kept_tail_start, 8);
        let kept_tail2 = apply_stage2(&mut history, &plan2, "Read files a, b, c.");
        assert_eq!(kept_tail2, 2);
        assert_no_orphaned_tool_calls(&history);
        assert_eq!(history[1], Message::User("big single-turn task".into()));
        assert_eq!(history[3], Message::User(CONTINUE_BRIDGE.into()));
        assert_eq!(plan_stage2(&history, 50), None);
    }

    #[test]
    fn stage2_multi_turn_falls_back_to_step_boundaries_inside_long_latest_tool_loop() {
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("turn 1".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("done 1".into()),
                tool_calls: vec![],
            },
            Message::User("big refactor".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "step 1 ".repeat(40),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c2")],
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "step 2 ".repeat(40),
                is_error: false,
            },
        ];

        // Tail from User("big refactor") exceeds target_tail_tokens (50), so Stage 2
        // falls back to step boundary 6 instead of getting stuck at user boundary 3.
        let plan = plan_stage2(&history, 50).expect("should compact into latest tool loop");
        assert_eq!(plan.middle_range, 2..6);
        assert_eq!(plan.kept_tail_start, 6);
        apply_stage2(&mut history, &plan, "Finished turn 1 and step 1.");
        assert_no_orphaned_tool_calls(&history);
        assert_eq!(history[1], Message::User("turn 1".into()));
        assert_eq!(history[3], Message::User(CONTINUE_BRIDGE.into()));
    }

    #[test]
    fn record_usage_for_calibrates_unanchored_overhead_after_invalidation() {
        let mut ctx = ContextManager::default();
        let history = vec![Message::System("sys".into()), Message::User("hi".into())];
        let tools = vec![ToolSpec {
            name: "read_file".into(),
            description: "Read a file.".into(),
            parameters: json!({"type": "object"}),
        }];
        let raw_before = ctx.estimate_tokens(&history, &tools);
        ctx.record_usage_for(&history, &tools, raw_before + 800);
        ctx.invalidate_anchor();
        assert_eq!(ctx.estimate_tokens(&history, &tools), raw_before + 800);
    }

    #[test]
    fn stage2_returns_none_on_minimal_history_and_caps_summary_input() {
        let minimal = vec![Message::System("sys".into()), Message::User("hi".into())];
        assert_eq!(plan_stage2(&minimal, 500), None);

        let huge = vec![Message::User("é".repeat(5000))];
        let formatted = format_for_summary(&huge, 1000);
        assert!(formatted.len() <= 1000);
        assert!(formatted.contains("truncated for summarization"));
    }

    #[test]
    fn reset_trigger_respects_strategy_token_threshold_and_max_turns() {
        let history = vec![
            Message::System("sys".into()),
            Message::User("work on feature".into()),
        ];
        let tools = Vec::new();
        let budget = ContextBudget {
            context_window: 4000,
            reserve_output_tokens: 1000,
            compact_threshold_pct: 80,
        };

        // Compact never triggers reset.
        let mut compact = ContextManager::new(budget)
            .with_strategy(ContextStrategy::Compact)
            .with_reset_threshold_pct(50)
            .with_reset_max_turns(Some(2));
        compact.record_usage(2, 2500);
        assert_eq!(compact.check_reset(&history, &tools, 5), None);

        // Reset triggers at 60% of 3000 usable = 1800 tokens.
        let mut reset = ContextManager::new(budget)
            .with_strategy(ContextStrategy::Reset)
            .with_reset_threshold_pct(60)
            .with_reset_max_turns(Some(4));
        assert_eq!(reset.reset_threshold_tokens(), 1800);
        reset.record_usage(2, 1200);
        assert_eq!(reset.check_reset(&history, &tools, 4), None);
        assert!(matches!(
            reset.check_reset(&history, &tools, 5),
            Some(ResetReason::MaxTurns {
                turn: 5,
                max_turns: 4
            })
        ));

        // reset_max_turns = 1 must still let turn 1 execute before triggering on turn 2.
        let one_turn = ContextManager::new(budget)
            .with_strategy(ContextStrategy::Reset)
            .with_reset_max_turns(Some(1));
        assert_eq!(one_turn.check_reset(&history, &tools, 1), None);
        assert!(matches!(
            one_turn.check_reset(&history, &tools, 2),
            Some(ResetReason::MaxTurns {
                turn: 2,
                max_turns: 1
            })
        ));

        reset.record_usage(2, 1850);
        assert!(matches!(
            reset.check_reset(&history, &tools, 2),
            Some(ResetReason::ContextThreshold {
                estimated_tokens: 1850,
                threshold_tokens: 1800,
                context_window: 4000
            })
        ));
    }

    #[test]
    fn reasoning_counts_toward_tokens_and_stage1_strips_only_older_reasoning() {
        let old_reasoning = "r".repeat(400);
        let recent_reasoning = "k".repeat(200);
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("task".into()),
            Message::Assistant {
                text: None,
                reasoning: Some(old_reasoning.clone()),
                tool_calls: Vec::new(),
            },
            Message::Assistant {
                text: None,
                reasoning: Some(recent_reasoning.clone()),
                tool_calls: Vec::new(),
            },
        ];

        let with_old = estimate_message_tokens(&history[2]);
        let without_old = estimate_message_tokens(&Message::Assistant {
            text: None,
            reasoning: None,
            tool_calls: Vec::new(),
        });
        assert!(with_old >= without_old + 95, "{with_old} vs {without_old}");

        let report = elide_old_tool_outputs(&mut history, 1);
        assert_eq!(report.elided_count, 1);
        assert_eq!(report.bytes_freed, old_reasoning.len());
        assert!(matches!(
            &history[2],
            Message::Assistant {
                reasoning: None,
                ..
            }
        ));
        assert!(matches!(
            &history[3],
            Message::Assistant {
                reasoning: Some(r),
                ..
            } if r == &recent_reasoning
        ));
    }

    #[test]
    fn stage1_elides_oversized_old_assistant_text_while_preserving_recent_and_small() {
        let huge_summary = format!("{SUMMARY_HEADER}\n{}", "important decision\n".repeat(600));
        let huge_old = format!("Intro summary.\n{}", "prose line\n".repeat(1_500));
        let small_old = "Concise earlier note.".to_string();
        let huge_recent = format!("Recent analysis.\n{}", "detail\n".repeat(1_500));
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("task".into()),
            Message::Assistant {
                text: Some(huge_summary.clone()),
                reasoning: None,
                tool_calls: Vec::new(),
            },
            Message::Assistant {
                text: Some(huge_old.clone()),
                reasoning: None,
                tool_calls: Vec::new(),
            },
            Message::Assistant {
                text: Some(small_old.clone()),
                reasoning: None,
                tool_calls: Vec::new(),
            },
            Message::Assistant {
                text: Some(huge_recent.clone()),
                reasoning: None,
                tool_calls: Vec::new(),
            },
        ];

        let report = elide_old_tool_outputs(&mut history, 1);
        assert_eq!(report.elided_count, 1);
        assert!(report.bytes_freed > 10_000, "{report:?}");

        // Stage 2 compaction summaries must never be elided by Stage 1.
        assert!(matches!(
            &history[2],
            Message::Assistant { text: Some(t), .. } if t == &huge_summary
        ));
        match &history[3] {
            Message::Assistant { text: Some(t), .. } => {
                assert!(t.starts_with("Intro summary.\n"), "{t}");
                assert!(t.contains(ASSISTANT_TEXT_ELIDED_MARKER), "{t}");
                assert!(
                    t.len() < 1_000,
                    "expected short stub, got {} bytes",
                    t.len()
                );
            }
            other => panic!("expected elided assistant text, got {other:?}"),
        }
        assert!(matches!(
            &history[4],
            Message::Assistant { text: Some(t), .. } if t == &small_old
        ));
        assert!(matches!(
            &history[5],
            Message::Assistant { text: Some(t), .. } if t == &huge_recent
        ));

        // Second pass is idempotent.
        let second = elide_old_tool_outputs(&mut history, 1);
        assert_eq!(second, ElideReport::default());
    }

    #[test]
    fn large_reserve_output_does_not_drag_down_compaction_threshold() {
        // 262k window with 65k max_completion_tokens caps compaction reserve at 16k.
        let big = ContextBudget {
            context_window: 262_144,
            reserve_output_tokens: 65_536,
            compact_threshold_pct: 90,
        };
        assert_eq!(big.usable_input(), 245_760);
        assert_eq!(big.threshold_tokens(), 221_184);

        // Smaller reserves (<= 16k) remain untouched.
        let small = ContextBudget {
            context_window: 65_536,
            reserve_output_tokens: 16_384,
            compact_threshold_pct: 80,
        };
        assert_eq!(small.usable_input(), 49_152);
    }

    #[test]
    fn stage1_reasoning_only_preserves_all_tool_results() {
        let big_tool = "line\n".repeat(400);
        let old_reasoning = "r".repeat(2_000);
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("task".into()),
            Message::Assistant {
                text: None,
                reasoning: Some(old_reasoning.clone()),
                tool_calls: Vec::new(),
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: big_tool.clone(),
                is_error: false,
            },
            Message::Assistant {
                text: Some("recent".into()),
                reasoning: Some("keep".into()),
                tool_calls: Vec::new(),
            },
        ];

        let report = elide_old_reasoning_and_prose(&mut history, 1);
        assert_eq!(report.elided_count, 1);
        assert_eq!(report.bytes_freed, old_reasoning.len());
        assert!(matches!(
            &history[2],
            Message::Assistant {
                reasoning: None,
                ..
            }
        ));
        // Tool result must remain completely intact.
        assert!(matches!(
            &history[3],
            Message::ToolResult { content, .. } if content == &big_tool
        ));
    }

    #[test]
    fn stage1_preserves_anchor_and_hysteresis_prevents_tiny_trim_thrashing() {
        // Reproduce the layout-config-recreation bug: provider reports 223,869 tokens
        // (denser than bytes/4), while Phase 1a only frees 175 tokens (700 bytes).
        // Previously invalidate_anchor() fell back to bytes/4 (~10k) and lied that
        // context was safely under threshold, causing 36 consecutive cache-busting trims.
        let budget = ContextBudget {
            context_window: 262_144,
            reserve_output_tokens: 65_536,
            compact_threshold_pct: 90,
        };
        assert_eq!(budget.threshold_tokens(), 221_184);
        assert_eq!(budget.compaction_target_tokens(), 188_006);

        let mut ctx = ContextManager::new(budget);
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("task".into()),
            Message::Assistant {
                text: None,
                reasoning: Some("r".repeat(700)),
                tool_calls: Vec::new(),
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "x".repeat(200_000), // ~50k tokens of old tool output
                is_error: false,
            },
            Message::Assistant {
                text: Some("recent".into()),
                reasoning: Some("keep".into()),
                tool_calls: Vec::new(),
            },
        ];
        ctx.record_usage(history.len(), 223_869);

        // Phase 1a frees only 175 tokens: anchor stays at ~223,694 (NOT raw bytes/4),
        // so both over_threshold and needs_more_compaction remain true!
        let r1 = ctx.compact_stage1_reasoning(&mut history, 1);
        assert_eq!(r1.elided_count, 1);
        assert_eq!(r1.bytes_freed, 700);
        assert_eq!(ctx.estimate_tokens(&history, &[]), 223_694);
        assert!(ctx.status(&history, &[]).over_threshold);
        assert!(ctx.needs_more_compaction(&history, &[]));

        // Phase 1b elides the 200 KB old tool output (~50k tokens): drops to ~173,700,
        // safely below the 188,006 hysteresis target (47k headroom before next compaction).
        let r2 = ctx.compact_stage1_keeping(&mut history, 1);
        assert_eq!(r2.elided_count, 1);
        assert!(ctx.estimate_tokens(&history, &[]) < budget.compaction_target_tokens());
        assert!(!ctx.needs_more_compaction(&history, &[]));
    }

    #[test]
    fn compaction_target_and_elision_floor_handle_edge_cases() {
        let zero_budget = ContextBudget {
            context_window: 100,
            reserve_output_tokens: 100,
            compact_threshold_pct: 90,
        };
        assert_eq!(zero_budget.threshold_tokens(), 0);
        assert_eq!(zero_budget.compaction_target_tokens(), 0);

        let tiny_budget = ContextBudget {
            context_window: 2,
            reserve_output_tokens: 0,
            compact_threshold_pct: 50,
        };
        assert_eq!(tiny_budget.threshold_tokens(), 1);
        assert_eq!(tiny_budget.compaction_target_tokens(), 1);

        // When eliding a sparse/whitespace output causes `pre - bytes_freed/4` to hit
        // the floor, `calibrated_overhead` must still be preserved in the anchor.
        let mut ctx = ContextManager::new(ContextBudget::default());
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("go".into()),
            Message::Assistant {
                text: None,
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "bash".into(),
                    arguments: "{}".into(),
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: " ".repeat(40_000), // 10k raw bytes/4, but provider might tokenize densely/sparsely
                is_error: false,
            },
            Message::Assistant {
                text: Some("recent".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            },
        ];
        // Turn 1 calibrates fixed overhead = 2_000 tokens.
        let seed_raw = estimate_messages_tokens(&history[..2]);
        ctx.record_usage_for(&history[..2], &[], seed_raw + 2_000);
        // Simulate provider compressing the 40 KB of spaces into only 1_000 extra tokens.
        ctx.record_usage(history.len(), seed_raw + 2_000 + 1_000);

        let r = ctx.compact_stage1_keeping(&mut history, 1);
        assert_eq!(r.elided_count, 1);
        let expected_floor = estimate_messages_tokens(&history) + 2_000;
        assert_eq!(ctx.estimate_tokens(&history, &[]), expected_floor);

        // Stage-1 floor also preserves cached tool-schema tokens, and resumed sessions
        // (> 2 messages) must not permanently store tokenizer-density gaps as fixed overhead.
        let big_tool = ToolSpec {
            name: "big_tool".into(),
            description: "d".repeat(4_000),
            parameters: serde_json::json!({ "type": "object" }),
        };
        let tool_toks = estimate_tools_tokens(std::slice::from_ref(&big_tool));
        let mut resumed = ContextManager::new(ContextBudget::default());
        let resumed_history = vec![
            Message::System("sys".into()),
            Message::User("t1".into()),
            Message::Assistant {
                text: Some("a1".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            },
            Message::User("t2".into()),
        ];
        resumed.record_usage_for(&resumed_history, std::slice::from_ref(&big_tool), 50_000);
        assert_eq!(resumed.calibrated_overhead, None);
        assert_eq!(resumed.last_tools_tokens, tool_toks);
    }

    #[test]
    fn image_tool_result_uses_vision_token_budget_and_elides_cleanly() {
        let mut png = vec![0u8; 200_000];
        png[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png[8..12].copy_from_slice(&13u32.to_be_bytes());
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&1024u32.to_be_bytes());
        png[20..24].copy_from_slice(&768u32.to_be_bytes());
        let encoded = crate::media::encode_image_tool_result("cad/view.png", "image/png", &png);
        // Raw base64 would look like ~67k text tokens if counted with bytes/4.
        assert!(encoded.len() > 250_000);

        let img_msg = Message::ToolResult {
            call_id: "c1".into(),
            content: encoded.clone(),
            is_error: false,
        };
        let est = estimate_message_tokens(&img_msg);
        assert!(
            est < 2_500,
            "image token estimate should reflect vision patches, not base64 bytes: {est}"
        );

        let mut history = vec![
            Message::User("inspect".into()),
            Message::Assistant {
                text: None,
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"cad/view.png"}"#.into(),
                    opaque_metadata: None,
                }],
            },
            img_msg,
            Message::Assistant {
                text: Some("recent".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            },
        ];

        // Stage-2 summary transcript must strip raw base64.
        let transcript = format_for_summary(&history, 16_000);
        assert!(transcript.contains("cad/view.png"));
        assert!(!transcript.contains("CAPY_IMAGE_V1"));

        // Stage-1 elision strips the image payload and reports realistic token-equivalent bytes.
        let report = elide_old_tool_outputs(&mut history, 1);
        assert_eq!(report.elided_count, 1);
        assert!(
            report.bytes_freed < 10_000,
            "bytes_freed should match vision token estimate, not base64 size: {}",
            report.bytes_freed
        );
        match &history[2] {
            Message::ToolResult { content, .. } => {
                assert!(content.starts_with(ELIDED_PREFIX), "{content}");
                assert!(content.contains("image/png, 1024x768"), "{content}");
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }
    }
}
