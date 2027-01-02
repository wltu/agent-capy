use super::{Tool, ToolError, ToolFuture, Typed, TypedTool};
use capy_core::agent::{WrapUpAction, WrapUpCheckResult, WrapUpChecker, WrapUpFuture};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

const MAX_TODO_ITEMS: usize = 50;
pub const DEFAULT_MAX_TODO_NUDGES: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,
}

impl TodoStatus {
    pub fn is_open(self) -> bool {
        matches!(self, Self::Pending | Self::InProgress)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TodoPriority {
    High,
    #[default]
    Medium,
    Low,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TodoItem {
    /// Short, concrete description of the requirement, edge case, or verification step.
    pub content: String,
    /// Current status of the item.
    pub status: TodoStatus,
    /// Relative importance of the item.
    #[serde(default)]
    pub priority: TodoPriority,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct TodoWriteArgs {
    /// Complete updated checklist for the current task (replaces the previous list).
    pub todos: Vec<TodoItem>,
}

/// Shared, thread-safe checklist state populated by `TodoWriteTool` and read by
/// `TodoWrapUpChecker` to ensure open items are completed before wrapping up.
#[derive(Debug, Clone, Default)]
pub struct TodoState {
    items: Arc<Mutex<Vec<TodoItem>>>,
}

impl TodoState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn replace(&self, items: Vec<TodoItem>) {
        if let Ok(mut guard) = self.items.lock() {
            *guard = items;
        }
    }

    pub fn open_items(&self) -> Vec<TodoItem> {
        self.items
            .lock()
            .map(|guard| {
                guard
                    .iter()
                    .filter(|item| item.status.is_open())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }
}

pub struct TodoWriteTool {
    state: TodoState,
}

impl TodoWriteTool {
    #[cfg(test)]
    pub fn boxed() -> Box<dyn Tool> {
        Self::boxed_with_description(capy_core::prompts::render_default_tool(
            "todo_write",
            super::DEFAULT_TIMEOUT.as_secs(),
        ))
    }

    pub fn boxed_with_description(description: impl Into<String>) -> Box<dyn Tool> {
        Self::boxed_with_state(description, TodoState::new())
    }

    pub fn boxed_with_state(description: impl Into<String>, state: TodoState) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "todo_write",
            description,
            TodoWriteTool { state },
        ))
    }
}

impl TypedTool for TodoWriteTool {
    type Input = TodoWriteArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let state = self.state.clone();
        Box::pin(async move {
            if input.todos.len() > MAX_TODO_ITEMS {
                return Err(ToolError::InvalidInput(format!(
                    "todo_write accepts at most {MAX_TODO_ITEMS} items (got {})",
                    input.todos.len()
                )));
            }

            let mut cleaned = Vec::with_capacity(input.todos.len());
            for (idx, mut item) in input.todos.into_iter().enumerate() {
                let trimmed = item.content.trim();
                if trimmed.is_empty() {
                    return Err(ToolError::InvalidInput(format!(
                        "todo item at index {idx} has empty `content`"
                    )));
                }
                item.content = trimmed.to_string();
                cleaned.push(item);
            }

            let pending = cleaned
                .iter()
                .filter(|t| t.status == TodoStatus::Pending)
                .count();
            let in_progress = cleaned
                .iter()
                .filter(|t| t.status == TodoStatus::InProgress)
                .count();
            let completed = cleaned
                .iter()
                .filter(|t| t.status == TodoStatus::Completed)
                .count();
            let cancelled = cleaned
                .iter()
                .filter(|t| t.status == TodoStatus::Cancelled)
                .count();
            let remaining = pending + in_progress;

            let json_out = serde_json::to_string_pretty(&cleaned).map_err(|e| {
                ToolError::InvalidInput(format!("failed to serialize todo list: {e}"))
            })?;

            state.replace(cleaned);

            Ok(format!(
                "todos updated: {remaining} remaining ({in_progress} in_progress, {pending} pending), {completed} completed, {cancelled} cancelled\n{json_out}"
            ))
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        let remaining = input.todos.iter().filter(|t| t.status.is_open()).count();
        Ok(format!(
            "todo_write ({} items, {remaining} remaining)",
            input.todos.len()
        ))
    }

    fn is_read_only(&self) -> bool {
        true
    }
}

/// `WrapUpChecker` that prevents the agent from finishing a turn while its
/// `todo_write` checklist still has `pending` or `in_progress` items.
///
/// Allows wrap-up once all items are `completed`/`cancelled` (or if no checklist
/// was created), and caps nudges at `max_nudges` so the loop cannot stall.
pub struct TodoWrapUpChecker {
    state: TodoState,
    max_nudges: u8,
    nudges_sent: u8,
}

impl TodoWrapUpChecker {
    pub fn new(state: TodoState) -> Self {
        Self {
            state,
            max_nudges: DEFAULT_MAX_TODO_NUDGES,
            nudges_sent: 0,
        }
    }

    pub fn with_max_nudges(mut self, max_nudges: u8) -> Self {
        self.max_nudges = max_nudges;
        self
    }

    fn check(&mut self, turns_remaining: u32) -> WrapUpCheckResult {
        let open = self.state.open_items();
        if open.is_empty() || turns_remaining == 0 || self.nudges_sent >= self.max_nudges {
            return WrapUpCheckResult {
                action: WrapUpAction::Allow,
                session_event: None,
                agent_event: None,
            };
        }

        self.nudges_sent = self.nudges_sent.saturating_add(1);
        let attempt = self.nudges_sent;
        let max = self.max_nudges;
        let bullets = open
            .iter()
            .map(|item| format!("- [{}] {}", item.status.as_str(), item.content))
            .collect::<Vec<_>>()
            .join("\n");

        let feedback = format!(
            "[CHECKLIST REMINDER] Your `todo_write` checklist still has {} unfinished item(s) \
             (nudge {attempt}/{max}):\n{bullets}\n\n\
             Do not wrap up yet. For each remaining item:\n\
             1. Re-read the original task requirements and verify every detail and edge case \
             against actual files, tests, and program outputs (not assumptions).\n\
             2. Fix any discrepancies you find and re-run verification.\n\
             3. Call `todo_write` to mark items `completed` (or `cancelled`) before giving your \
             final answer.",
            open.len()
        );

        WrapUpCheckResult {
            action: WrapUpAction::ContinueWithFeedback(feedback),
            session_event: None,
            agent_event: None,
        }
    }
}

impl WrapUpChecker for TodoWrapUpChecker {
    fn on_plain_reply<'a>(
        &'a mut self,
        _reply_text: &'a str,
        turns_remaining: u32,
    ) -> WrapUpFuture<'a> {
        let result = self.check(turns_remaining);
        Box::pin(async move { result })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn todo_write_updates_checklist_and_reports_counts() {
        let tool = TodoWriteTool::boxed();
        assert!(tool.is_read_only());

        let schema = tool.spec().parameters;
        let schema_str = schema.to_string();
        assert!(
            !schema_str.contains("$ref") && !schema_str.contains("$defs"),
            "todo_write schema must inline nested types for constrained-decoding grammars: {schema_str}"
        );
        let item_keys: Vec<&str> = schema["properties"]["todos"]["items"]["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            item_keys,
            vec!["content", "status", "priority"],
            "TodoItem properties must preserve struct declaration order (required before optional) for llguidance"
        );

        let out = tool
            .run(json!({
                "todos": [
                    { "content": "Implement submitLead pipeline", "status": "in_progress", "priority": "high" },
                    { "content": "Verify intra-batch promotion edge case", "status": "pending" },
                    { "content": "Read spec files", "status": "completed", "priority": "low" }
                ]
            }))
            .await
            .unwrap();
        assert!(
            out.starts_with(
                "todos updated: 2 remaining (1 in_progress, 1 pending), 1 completed, 0 cancelled\n"
            ),
            "{out}"
        );
        assert!(out.contains("\"priority\": \"medium\""), "{out}");
    }

    #[tokio::test]
    async fn todo_write_rejects_empty_content_and_oversized_lists() {
        let tool = TodoWriteTool::boxed();

        let err = tool
            .run(json!({
                "todos": [
                    { "content": "   ", "status": "pending" }
                ]
            }))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("empty `content`"), "{err}");

        let too_many: Vec<_> = (0..=MAX_TODO_ITEMS)
            .map(|i| json!({ "content": format!("item {i}"), "status": "pending" }))
            .collect();
        let err = tool.run(json!({ "todos": too_many })).await.unwrap_err();
        assert!(err.to_string().contains("at most"), "{err}");
    }

    #[tokio::test]
    async fn wrap_up_checker_nudges_until_open_items_closed_or_limit_reached() {
        let state = TodoState::new();
        let tool = TodoWriteTool::boxed_with_state("todo", state.clone());
        let mut checker = TodoWrapUpChecker::new(state.clone()).with_max_nudges(2);

        // No checklist yet -> allow wrap-up immediately.
        assert_eq!(
            checker.on_plain_reply("done", 5).await.action,
            WrapUpAction::Allow
        );

        // Create open items -> checker nudges with exact open items.
        tool.run(json!({
            "todos": [
                { "content": "Fix tracking fields", "status": "in_progress" },
                { "content": "Verify reconciliation output", "status": "pending" },
                { "content": "Read spec", "status": "completed" }
            ]
        }))
        .await
        .unwrap();

        // On the final turn (turns_remaining == 0), never push an unreachable nudge.
        assert_eq!(
            checker.on_plain_reply("final answer", 0).await.action,
            WrapUpAction::Allow
        );

        let first = checker.on_plain_reply("all set", 5).await;
        match first.action {
            WrapUpAction::ContinueWithFeedback(msg) => {
                assert!(msg.contains("2 unfinished item(s)"), "{msg}");
                assert!(msg.contains("nudge 1/2"), "{msg}");
                assert!(msg.contains("- [in_progress] Fix tracking fields"), "{msg}");
                assert!(
                    msg.contains("- [pending] Verify reconciliation output"),
                    "{msg}"
                );
                assert!(!msg.contains("Read spec"), "{msg}");
            }
            other => panic!("expected ContinueWithFeedback, got {other:?}"),
        }

        // Second nudge before hitting the cap.
        let second = checker.on_plain_reply("still done", 4).await;
        assert!(
            matches!(second.action, WrapUpAction::ContinueWithFeedback(ref m) if m.contains("nudge 2/2")),
            "{:?}",
            second.action
        );

        // Third attempt -> cap reached, allow wrap-up gracefully.
        assert_eq!(
            checker.on_plain_reply("really done", 3).await.action,
            WrapUpAction::Allow
        );

        // Completing/cancelling all items allows a fresh checker immediately.
        let mut fresh_checker = TodoWrapUpChecker::new(state);
        tool.run(json!({
            "todos": [
                { "content": "Fix tracking fields", "status": "completed" },
                { "content": "Verify reconciliation output", "status": "cancelled" }
            ]
        }))
        .await
        .unwrap();
        assert_eq!(
            fresh_checker.on_plain_reply("done", 5).await.action,
            WrapUpAction::Allow
        );
    }
}
