use crate::config::{
    DEFAULT_COMPACT_THRESHOLD_PCT, DEFAULT_CONTEXT_WINDOW, DEFAULT_RESERVE_OUTPUT_TOKENS,
};
use crate::message::Message;
use crate::tools::ToolSpec;
use std::collections::HashMap;

const MESSAGE_OVERHEAD_TOKENS: u32 = 8;
const TOOL_CALL_OVERHEAD_TOKENS: u32 = 12;
const TOOL_SPEC_OVERHEAD_TOKENS: u32 = 24;
pub const DEFAULT_STAGE1_KEEP_GROUPS: usize = 2;
const MIN_ELIDE_BYTES: usize = 400;
const ELIDED_PREFIX: &str = "[output of ";
const MAX_ARG_LABEL_CHARS: usize = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
        self.context_window
            .saturating_sub(self.reserve_output_tokens)
    }

    pub fn threshold_tokens(&self) -> u32 {
        ((u64::from(self.usable_input()) * u64::from(self.compact_threshold_pct)) / 100) as u32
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

#[derive(Debug, Default, Clone)]
pub struct ContextManager {
    budget: ContextBudget,
    anchor: Option<TokenAnchor>,
}

impl ContextManager {
    pub fn new(budget: ContextBudget) -> Self {
        Self {
            budget,
            anchor: None,
        }
    }

    pub fn record_usage(&mut self, sent_msg_count: usize, prompt_tokens: u32) {
        self.anchor = Some(TokenAnchor {
            msg_count: sent_msg_count,
            prompt_tokens,
        });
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
        estimate_messages_tokens(history).saturating_add(estimate_tools_tokens(tools))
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

    pub fn compact_stage1(&mut self, history: &mut [Message]) -> ElideReport {
        let report = elide_old_tool_outputs(history, DEFAULT_STAGE1_KEEP_GROUPS);
        if report.elided_count > 0 {
            self.invalidate_anchor();
        }
        report
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ElideReport {
    pub elided_count: usize,
    pub bytes_freed: usize,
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

    // Pass 2: elide bulky old ToolResult contents in place.
    let mut report = ElideReport::default();
    for msg in &mut history[..protected_start] {
        if let Message::ToolResult { call_id, content } = msg {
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

fn estimate_str_tokens(s: &str) -> u32 {
    s.len().div_ceil(4).min(u32::MAX as usize) as u32
}

pub fn estimate_message_tokens(msg: &Message) -> u32 {
    match msg {
        Message::System(text) | Message::User(text) => {
            estimate_str_tokens(text).max(1) + MESSAGE_OVERHEAD_TOKENS
        }
        Message::Assistant { text, tool_calls } => {
            let text_tokens = text.as_deref().map_or(0, estimate_str_tokens);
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
                .saturating_add(calls_tokens)
                .max(1)
                .saturating_add(MESSAGE_OVERHEAD_TOKENS)
        }
        Message::ToolResult { call_id, content } => estimate_str_tokens(call_id)
            .saturating_add(estimate_str_tokens(content).max(1))
            .saturating_add(MESSAGE_OVERHEAD_TOKENS),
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
#[cfg_attr(not(test), allow(dead_code))]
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
                text: None,
                tool_calls: vec![tc("c1"), tc("c2")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "r1".into(),
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "r2".into(),
            },
            Message::Assistant {
                text: Some("done 1".into()),
                tool_calls: vec![],
            },
            Message::User("second".into()),
            Message::Assistant {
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
                text: None,
                tool_calls: vec![tc("c1")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "r1".into(),
            },
            Message::Assistant {
                text: None,
                tool_calls: vec![tc("c2")],
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "r2".into(),
            },
            Message::Assistant {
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
                text: None,
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"src/agent.rs"}"#.into(),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "edit_file".into(),
                        arguments: r#"{"path":"src/agent.rs"}"#.into(),
                    },
                ],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: bulky_read.clone(),
            },
            Message::ToolResult {
                call_id: "c2".into(),
                content: "edited src/agent.rs (replaced line 25)".into(),
            },
            // Old step 2: bulky run output + malformed JSON args.
            Message::Assistant {
                text: None,
                tool_calls: vec![
                    ToolCall {
                        id: "c3".into(),
                        name: "run".into(),
                        arguments: r#"{"program":"cargo","args":["test"]}"#.into(),
                    },
                    ToolCall {
                        id: "c4".into(),
                        name: "grep".into(),
                        arguments: "{not json".into(),
                    },
                ],
            },
            Message::ToolResult {
                call_id: "c3".into(),
                content: bulky_run.clone(),
            },
            Message::ToolResult {
                call_id: "c4".into(),
                content: "m".repeat(500),
            },
            // Protected recent step 1.
            Message::Assistant {
                text: None,
                tool_calls: vec![tc("c5")],
            },
            Message::ToolResult {
                call_id: "c5".into(),
                content: recent_bulky.clone(),
            },
            // Protected recent step 2.
            Message::Assistant {
                text: Some("all done".into()),
                tool_calls: vec![],
            },
        ];

        let report = elide_old_tool_outputs(&mut history, 2);
        assert_eq!(report.elided_count, 3);
        assert!(report.bytes_freed > 2000, "{report:?}");

        // c1 elided with tool name, path, lines, and bytes.
        match &history[3] {
            Message::ToolResult { call_id, content } => {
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
            }
        );

        // c3 elided with run program + args.
        match &history[6] {
            Message::ToolResult { call_id, content } => {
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
            Message::ToolResult { call_id, content } => {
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
            }
        );

        // Strictly idempotent on second call.
        let second = elide_old_tool_outputs(&mut history, 2);
        assert_eq!(second, ElideReport::default());
    }
}
