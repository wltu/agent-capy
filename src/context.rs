use crate::config::{
    DEFAULT_COMPACT_THRESHOLD_PCT, DEFAULT_CONTEXT_WINDOW, DEFAULT_RESERVE_OUTPUT_TOKENS,
};
use crate::message::Message;
use crate::tools::ToolSpec;

const MESSAGE_OVERHEAD_TOKENS: u32 = 8;
const TOOL_CALL_OVERHEAD_TOKENS: u32 = 12;
const TOOL_SPEC_OVERHEAD_TOKENS: u32 = 24;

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
}
