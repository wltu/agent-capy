use crate::context::{self, ContextManager, ContextStrategy};
use crate::message::Message;
use crate::policy;
use crate::provider::{self, ChatOptions, Provider, StreamEvent};
use crate::session::{self, SessionEvent, SessionWriter};
use crate::tool as tools;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

const STAGE2_REASONING_EFFORT: &str = "low";
const STAGE2_TIMEOUT: Duration = Duration::from_secs(120);
pub const DEFAULT_RESET_GRACE_TURNS: u8 = 2;
const MIN_MAX_TURNS_FOR_BUDGET_NOTICE: u32 = 20;
const FINAL_TURN_BUDGET_THRESHOLD: u32 = 5;
const TRUNCATED_TEXT_HISTORY_CAP_BYTES: usize = 1_500;
const TRUNCATED_TEXT_OMITTED_SUFFIX: &str =
    "\n... [truncated at output token limit; remainder omitted from history]";

fn cap_truncated_assistant_text(text: &str) -> String {
    if text.len() <= TRUNCATED_TEXT_HISTORY_CAP_BYTES + TRUNCATED_TEXT_OMITTED_SUFFIX.len()
        || text.ends_with(TRUNCATED_TEXT_OMITTED_SUFFIX)
    {
        return text.to_string();
    }
    let cut = text.floor_char_boundary(TRUNCATED_TEXT_HISTORY_CAP_BYTES);
    format!("{}{TRUNCATED_TEXT_OMITTED_SUFFIX}", &text[..cut])
}
const LOW_TURN_BUDGET_SUFFIX: &str = ". Wrap up exploration, finish implementing and verifying the required deliverables, and avoid long polling loops.";
const FINAL_TURN_BUDGET_SUFFIX: &str =
    ". Finalize your changes, run a quick verification check, and provide your final answer now.";

/// Marker substring present in tool-error messages emitted when a tool call's
/// JSON arguments were truncated at the output token limit.
pub const TRUNCATED_TOOL_ARGS_MARKER: &str = "arguments were truncated at the output token limit";

/// If `text` is a turn-budget notice emitted by `turn_budget_notice`, returns
/// the `max_turns` value it was generated with.
pub fn parse_turn_budget_notice_max_turns(text: &str) -> Option<u32> {
    let body = if let Some(rest) = text.strip_prefix("[HARNESS NOTICE] Only ") {
        let mid = rest.strip_suffix(FINAL_TURN_BUDGET_SUFFIX)?;
        let (rem_str, max_str) = mid.split_once(" turn(s) remaining out of ")?;
        (rem_str, max_str)
    } else {
        let rest = text.strip_prefix("[HARNESS NOTICE] ")?;
        let mid = rest.strip_suffix(LOW_TURN_BUDGET_SUFFIX)?;
        let (rem_str, max_str) = mid.split_once(" turns remaining out of ")?;
        (rem_str, max_str)
    };
    let remaining: u32 = body.0.parse().ok()?;
    let max_turns: u32 = body.1.parse().ok()?;
    (max_turns >= MIN_MAX_TURNS_FOR_BUDGET_NOTICE && remaining >= 1 && remaining <= max_turns)
        .then_some(max_turns)
}

fn turn_budget_notice(
    turn: u32,
    max_turns: u32,
    warned_low: &mut bool,
    warned_final: &mut bool,
) -> Option<String> {
    if max_turns < MIN_MAX_TURNS_FOR_BUDGET_NOTICE || turn <= 1 {
        return None;
    }
    let remaining = max_turns.saturating_sub(turn).saturating_add(1);
    let low_threshold = (max_turns / 10).clamp(FINAL_TURN_BUDGET_THRESHOLD, 20);
    if !*warned_final && remaining <= FINAL_TURN_BUDGET_THRESHOLD {
        *warned_final = true;
        *warned_low = true;
        Some(format!(
            "[HARNESS NOTICE] Only {remaining} turn(s) remaining out of {max_turns}{FINAL_TURN_BUDGET_SUFFIX}"
        ))
    } else if !*warned_low
        && low_threshold > FINAL_TURN_BUDGET_THRESHOLD
        && remaining <= low_threshold
    {
        *warned_low = true;
        Some(format!(
            "[HARNESS NOTICE] {remaining} turns remaining out of {max_turns}{LOW_TURN_BUDGET_SUFFIX}"
        ))
    } else {
        None
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    #[error("{}", provider_error_header(*.turn, *.tools_run))]
    Provider {
        turn: u32,
        tools_run: usize,
        #[source]
        source: provider::ProviderError,
    },
    #[error(
        "the model ended without an answer (any reasoning it gave is shown above). \
         Try rephrasing the task, or another --model."
    )]
    EmptyReply,
    #[error(
        "stopped after {0} turns without a final answer. \
         Rerun with a higher --max-turns, or give capy a smaller task."
    )]
    MaxTurns(u32),
}

fn provider_error_header(turn: u32, tools_run: usize) -> String {
    match tools_run {
        0 => format!("model call failed on turn {turn}"),
        n => format!(
            "model call failed on turn {turn}; {n} tool call(s) already ran \
             and their effects remain"
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    Approve,
    ApproveSession,
    Decline,
    Cancel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MalformedKind {
    BadJson,
    UnknownTool,
    SchemaMismatch,
    Truncated,
}

#[derive(Debug)]
pub enum AgentEvent {
    TextDelta(String),
    ReasoningDelta(String),
    Usage {
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: Option<u32>,
        cost_usd: Option<f64>,
        decode_ms: Option<u64>,
    },
    ToolCallStarted {
        id: String,
        name: String,
    },
    ToolCallArguments {
        id: String,
        arguments: String,
    },
    ApprovalNeeded {
        tool: String,
        preview: String,
        allow_session: bool,
        respond: oneshot::Sender<ApprovalDecision>,
    },
    ToolResult {
        id: String,
        name: String,
        content: String,
        is_error: bool,
        malformed_kind: Option<MalformedKind>,
    },
    ContextStatus {
        estimated_tokens: u32,
        threshold_tokens: u32,
        context_window: u32,
    },
    ContextWarning {
        estimated_tokens: u32,
        threshold_tokens: u32,
        context_window: u32,
    },
    Compacted {
        stage: u8,
        summary: String,
    },
    ResetRequested {
        reason: String,
        turns_remaining: u8,
    },
    EarlyWrapUp {
        feature_id: String,
        attempt: u8,
        check_passed: bool,
        summary: String,
    },
    TurnDone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolPhase {
    AwaitingApproval, // guaranteed not started
    Running,          // may have partially run
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnEndReason {
    Cancelled,
    Failed,
}

#[derive(Debug, Default)]
struct TurnProgress {
    active: Vec<(usize, ToolPhase)>, // (tool_call index, phase)
    /// Pending post-mutation checkpoint `(step, external_tools)` if the step
    /// ran at least one non-read-only tool and hasn't been checkpointed yet.
    pending_checkpoint: Option<(u32, Vec<String>)>,
}

impl TurnProgress {
    fn set_single(&mut self, idx: usize, phase: ToolPhase) {
        self.active.clear();
        self.active.push((idx, phase));
    }

    fn set_batch(&mut self, indices: impl IntoIterator<Item = usize>) {
        self.active.clear();
        self.active
            .extend(indices.into_iter().map(|i| (i, ToolPhase::Running)));
    }

    fn clear(&mut self) {
        self.active.clear();
    }

    fn phase_for(&self, idx: usize) -> Option<ToolPhase> {
        self.active
            .iter()
            .find(|(active_idx, _)| *active_idx == idx)
            .map(|(_, phase)| *phase)
    }
}

struct JoinAllOrdered<'a, T> {
    futures: Vec<Option<Pin<Box<dyn Future<Output = T> + Send + 'a>>>>,
    results: Vec<Option<T>>,
    remaining: usize,
}

impl<T> Unpin for JoinAllOrdered<'_, T> {}

impl<T> Future for JoinAllOrdered<'_, T> {
    type Output = Vec<T>;

    fn poll(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        for idx in 0..this.futures.len() {
            if let Some(fut) = this.futures[idx].as_mut()
                && let std::task::Poll::Ready(val) = fut.as_mut().poll(cx)
            {
                this.futures[idx] = None;
                this.results[idx] = Some(val);
                this.remaining -= 1;
            }
        }
        if this.remaining == 0 {
            let out = this
                .results
                .drain(..)
                .map(|item| item.expect("every completed future stored a result"))
                .collect();
            std::task::Poll::Ready(out)
        } else {
            std::task::Poll::Pending
        }
    }
}

pub const TRUNCATED_EMPTY_NUDGE: &str = "[HARNESS NOTICE] Your previous turn hit the output token limit before emitting a tool call or final response. Stop planning and immediately issue your next tool call or concise final answer.";
pub const TRUNCATED_REPLY_NUDGE: &str = "[HARNESS NOTICE] Your previous response was cut off at the output token limit before finishing. Continue from where you stopped and issue your next tool call or concise final answer.";
pub const REASONING_ONLY_NUDGE: &str = "[HARNESS NOTICE] Your previous turn produced only internal reasoning without a visible response or tool call. Immediately issue your next tool call or concise final answer.";

const MAX_PARALLEL_READ_ONLY_TOOLS: usize = 8;

fn join_all_ordered<'a, T>(
    futures: Vec<Pin<Box<dyn Future<Output = T> + Send + 'a>>>,
) -> JoinAllOrdered<'a, T> {
    let len = futures.len();
    JoinAllOrdered {
        futures: futures.into_iter().map(Some).collect(),
        results: (0..len).map(|_| None).collect(),
        remaining: len,
    }
}

#[derive(Debug)]
pub enum TurnOutcome {
    Completed(Result<(), AgentError>),
    Cancelled,
    /// Context reset was forced by the harness after the model exhausted its
    /// grace turns without calling `handoff`.
    ResetForced {
        reason: String,
    },
    /// The model repeatedly ended with plain text while the active feature
    /// check still failed (or was never verified via `mark_passing`).
    EarlyWrapUp {
        attempts: u8,
    },
}

/// Decision returned by a `WrapUpChecker` when the model ends a turn with plain
/// text (no tool calls).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WrapUpAction {
    /// Permit the turn to end normally.
    Allow,
    /// Feed `feedback` back as a user message and continue the agent loop.
    ContinueWithFeedback(String),
    /// Reject the wrap-up and end the turn with `TurnOutcome::EarlyWrapUp`.
    Reject { attempts: u8 },
}

pub struct WrapUpCheckResult {
    pub action: WrapUpAction,
    pub session_event: Option<SessionEvent>,
    pub agent_event: Option<AgentEvent>,
}

pub type WrapUpFuture<'a> = Pin<Box<dyn Future<Output = WrapUpCheckResult> + Send + 'a>>;

/// Harness-supplied hook invoked when the model ends a turn with plain text
/// (no tool calls), allowing `capy-harness` to detect early wrap-ups without
/// coupling `capy-core` to feature verification.
pub trait WrapUpChecker: Send {
    fn on_plain_reply<'a>(
        &'a mut self,
        reply_text: &'a str,
        turns_remaining: u32,
    ) -> WrapUpFuture<'a>;
}

pub type CheckpointFuture<'a> = Pin<Box<dyn Future<Output = Option<SessionEvent>> + Send + 'a>>;

/// Optional filesystem checkpoint hook invoked lazily before the first mutating
/// tool and after every model step that ran at least one mutating tool.
pub trait CheckpointHook: Send {
    fn before_mutating_tool<'a>(&'a mut self, session_id: &'a str) -> CheckpointFuture<'a>;
    fn after_mutating_step<'a>(
        &'a mut self,
        session_id: &'a str,
        step: u32,
        external_tools: &'a [String],
    ) -> CheckpointFuture<'a>;
}

/// Optional per-run lifecycle hooks passed to `run_cancellable_with_hooks`.
pub struct TurnHooks<'a> {
    pub stop_flag: Option<Arc<AtomicBool>>,
    pub reset_requested: Option<Arc<AtomicBool>>,
    pub reset_grace_turns: u8,
    pub wrap_up_checker: Option<&'a mut dyn WrapUpChecker>,
    pub checkpoint_hook: Option<&'a mut dyn CheckpointHook>,
}

impl Default for TurnHooks<'_> {
    fn default() -> Self {
        Self {
            stop_flag: None,
            reset_requested: None,
            reset_grace_turns: DEFAULT_RESET_GRACE_TURNS,
            wrap_up_checker: None,
            checkpoint_hook: None,
        }
    }
}

// Settings for one run, fixed before it starts.
pub struct Config {
    pub max_turns: u32,
    pub temperature: Option<f32>,
}

// Shared, immutable services for agent runs.
#[derive(Clone, Copy)]
pub struct Runtime<'a> {
    pub provider: &'a dyn Provider,
    pub config: &'a Config,
    pub registry: &'a tools::Registry,
}

// Mutable per-turn conversation and persistence state.
pub struct TurnState<'a> {
    pub policy: &'a mut policy::Policy,
    pub history: &'a mut Vec<Message>,
    pub session: Option<&'a mut SessionWriter>,
    pub context: &'a mut ContextManager,
}

pub async fn run_cancellable<F>(
    rt: Runtime<'_>,
    state: TurnState<'_>,
    events: mpsc::Sender<AgentEvent>,
    cancel: F,
) -> TurnOutcome
where
    F: std::future::Future,
{
    run_cancellable_with_hooks(rt, state, events, cancel, TurnHooks::default()).await
}

/// Runs the agent loop like `run_cancellable`, additionally checking an optional
/// `stop_flag` right after each tool finishes. When triggered, any remaining
/// sibling tool calls in the same assistant turn are skipped with a synthetic
/// non-error result, a clean closing assistant message is recorded, and the
/// loop exits with `TurnOutcome::Completed(Ok(()))` without calling the model again.
pub async fn run_cancellable_with_stop<F>(
    rt: Runtime<'_>,
    state: TurnState<'_>,
    events: mpsc::Sender<AgentEvent>,
    cancel: F,
    stop_flag: Option<Arc<AtomicBool>>,
) -> TurnOutcome
where
    F: std::future::Future,
{
    run_cancellable_with_hooks(
        rt,
        state,
        events,
        cancel,
        TurnHooks {
            stop_flag,
            ..TurnHooks::default()
        },
    )
    .await
}

/// Runs the agent loop with full Phase 8 lifecycle hooks: post-tool `stop_flag`,
/// cooperative/forced context reset triggers, and early wrap-up checking.
pub async fn run_cancellable_with_hooks<F>(
    rt: Runtime<'_>,
    mut state: TurnState<'_>,
    events: mpsc::Sender<AgentEvent>,
    cancel: F,
    mut hooks: TurnHooks<'_>,
) -> TurnOutcome
where
    F: std::future::Future,
{
    let mut progress = TurnProgress::default();
    let outcome = tokio::select! {
        biased;
        _ = cancel => TurnOutcome::Cancelled,
        res = run_inner(rt, &mut state, &mut progress, events, &mut hooks) => res,
    };
    flush_pending_checkpoint(
        &mut progress,
        hooks.checkpoint_hook.as_deref_mut(),
        state.session.as_deref_mut(),
    )
    .await;
    let reason = match &outcome {
        TurnOutcome::Cancelled => TurnEndReason::Cancelled,
        // Also run on Completed(Ok(())) so an early stop (closed event receiver)
        // still repairs dangling messages; a cleanly finished turn is untouched.
        TurnOutcome::Completed(_)
        | TurnOutcome::ResetForced { .. }
        | TurnOutcome::EarlyWrapUp { .. } => TurnEndReason::Failed,
    };
    repair_history_with_session(
        state.history,
        &mut progress,
        reason,
        state.session.as_deref_mut(),
    );
    outcome
}

async fn flush_pending_checkpoint<'h>(
    progress: &mut TurnProgress,
    hook: Option<&mut (dyn CheckpointHook + 'h)>,
    session: Option<&mut session::SessionWriter>,
) {
    let Some((step, external_tools)) = progress.pending_checkpoint.clone() else {
        return;
    };
    if let Some(hook) = hook
        && let Some(writer) = session
    {
        let sid = writer.id().to_string();
        if let Some(cp) = hook.after_mutating_step(&sid, step, &external_tools).await {
            writer.append_or_warn(&cp);
        }
    }
    // Clear only after completion so a mid-flight cancellation preserves the pending checkpoint
    // for `run_cancellable_with_hooks`'s post-select flush.
    progress.pending_checkpoint = None;
}

#[cfg(test)]
fn repair_history(history: &mut Vec<Message>, progress: &mut TurnProgress, reason: TurnEndReason) {
    repair_history_with_session(history, progress, reason, None);
}

pub struct ResumedRepair {
    pub warnings: Vec<String>,
    pub events: Vec<SessionEvent>,
}

// Keep conversation history valid after a resumed crash.
// Returns human-readable notices and synthesized events to persist before appending.
pub fn repair_resumed_history(history: &mut Vec<Message>) -> ResumedRepair {
    let mut warnings = Vec::new();
    let mut events = Vec::new();

    if drop_trailing_empty_assistant(history) {
        warnings.push("dropped incomplete empty assistant message from interrupted turn".into());
    }

    let missing_ids = missing_trailing_tool_call_ids(history);
    if !missing_ids.is_empty() {
        let count = missing_ids.len();
        for call_id in missing_ids {
            let content =
                "Interrupted before completing (previous session ended unexpectedly).".to_string();
            events.push(SessionEvent::ToolResult {
                call_id: call_id.clone(),
                content: content.clone(),
                is_error: true,
                ts: session::utc_now_rfc3339(),
            });
            history.push(Message::ToolResult {
                call_id,
                content,
                is_error: true,
            });
        }
        warnings.push(format!(
            "synthesized {count} interrupted tool result(s) for unfinished tool calls"
        ));
    }

    match history.last() {
        Some(Message::ToolResult { .. }) => {
            events.push(SessionEvent::AssistantMessage {
                text: Some("[interrupted]".into()),
                reasoning: None,
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            });
            history.push(Message::Assistant {
                text: Some("[interrupted]".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            });
            warnings.push("closed interrupted tool turn before resuming".into());
        }
        Some(Message::User(_)) => {
            events.push(SessionEvent::AssistantMessage {
                text: Some("[interrupted]".into()),
                reasoning: None,
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            });
            history.push(Message::Assistant {
                text: Some("[interrupted]".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            });
            warnings.push("previous prompt was interrupted before a reply".into());
        }
        _ => {}
    }

    ResumedRepair { warnings, events }
}

fn drop_trailing_empty_assistant(history: &mut Vec<Message>) -> bool {
    if matches!(
        history.last(),
        Some(Message::Assistant {
            text, tool_calls, ..
        }) if tool_calls.is_empty() && text.as_deref().is_none_or(|t| t.trim().is_empty())
    ) {
        history.pop();
        true
    } else {
        false
    }
}

fn missing_trailing_tool_call_ids(history: &[Message]) -> Vec<String> {
    let mut seen_count = 0usize;
    let mut idx = history.len();
    while idx > 0 {
        match &history[idx - 1] {
            Message::ToolResult { .. } => {
                seen_count += 1;
                idx -= 1;
            }
            _ => break,
        }
    }
    if let Some(Message::Assistant { tool_calls, .. }) =
        idx.checked_sub(1).and_then(|i| history.get(i))
        && !tool_calls.is_empty()
    {
        tool_calls
            .iter()
            .skip(seen_count)
            .map(|tc| tc.id.clone())
            .collect()
    } else {
        Vec::new()
    }
}

// Keep conversation history valid after a cancelled, failed, or cut-short turn.
// Idempotent: calling it again on a repaired or already-valid history changes nothing.
fn repair_history_with_session(
    history: &mut Vec<Message>,
    progress: &mut TurnProgress,
    reason: TurnEndReason,
    mut session: Option<&mut SessionWriter>,
) {
    // Drop an empty assistant reply (e.g. from "ended without an answer").
    drop_trailing_empty_assistant(history);

    // Count trailing ToolResult messages and find the Assistant message before them.
    let mut seen_count = 0usize;
    let mut idx = history.len();
    while idx > 0 {
        match &history[idx - 1] {
            Message::ToolResult { .. } => {
                seen_count += 1;
                idx -= 1;
            }
            _ => break,
        }
    }
    let missing = if let Some(Message::Assistant { tool_calls, .. }) =
        idx.checked_sub(1).and_then(|i| history.get(i))
        && !tool_calls.is_empty()
    {
        // Tools record results in `tool_calls` order (even when read-only batches execute
        // concurrently), so matching by index handles backends that emit empty or duplicate call IDs.
        tool_calls
            .iter()
            .enumerate()
            .skip(seen_count)
            .map(|(i, tc)| {
                let phase = progress.phase_for(i);
                let content = match (reason, phase) {
                    (TurnEndReason::Cancelled, Some(ToolPhase::AwaitingApproval)) => {
                        "Cancelled by user before running (awaiting approval)."
                    }
                    (TurnEndReason::Failed, Some(ToolPhase::AwaitingApproval)) => {
                        "Failed before running (awaiting approval)."
                    }
                    (TurnEndReason::Cancelled, Some(ToolPhase::Running)) => {
                        "Cancelled by user while running; side effects may remain."
                    }
                    (TurnEndReason::Failed, Some(ToolPhase::Running)) => {
                        "Failed while running; side effects may remain."
                    }
                    (TurnEndReason::Cancelled, None) => "Not run because the turn was cancelled.",
                    (TurnEndReason::Failed, None) => "Not run because the turn failed.",
                };
                (tc.id.clone(), content)
            })
            .collect()
    } else {
        Vec::new()
    };

    for (call_id, content) in missing {
        let content_str = content.to_string();
        if let Some(writer) = session.as_deref_mut() {
            writer.append_or_warn(&SessionEvent::ToolResult {
                call_id: call_id.clone(),
                content: content_str.clone(),
                is_error: true,
                ts: session::utc_now_rfc3339(),
            });
        }
        history.push(Message::ToolResult {
            call_id,
            content: content_str,
            is_error: true,
        });
    }

    match (history.last(), reason) {
        (Some(Message::User(_)) | Some(Message::ToolResult { .. }), TurnEndReason::Cancelled) => {
            if let Some(writer) = session {
                writer.append_or_warn(&SessionEvent::AssistantMessage {
                    text: Some("[cancelled]".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    ts: session::utc_now_rfc3339(),
                });
            }
            history.push(Message::Assistant {
                text: Some("[cancelled]".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            });
        }
        (Some(Message::ToolResult { .. }), TurnEndReason::Failed) => {
            if let Some(writer) = session {
                writer.append_or_warn(&SessionEvent::AssistantMessage {
                    text: Some("[failed]".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    ts: session::utc_now_rfc3339(),
                });
            }
            history.push(Message::Assistant {
                text: Some("[failed]".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            });
        }
        (Some(Message::User(_)), TurnEndReason::Failed) => {
            if let Some(writer) = session {
                // UserMessage is already flushed to the append-only JSONL file, so close
                // the turn on disk and in memory to keep transcript replay in sync.
                writer.append_or_warn(&SessionEvent::AssistantMessage {
                    text: Some("[failed]".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    ts: session::utc_now_rfc3339(),
                });
                history.push(Message::Assistant {
                    text: Some("[failed]".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                });
            } else {
                history.pop();
            }
        }
        _ => {}
    }

    progress.clear();
}

#[cfg(test)]
async fn run(
    provider: &dyn Provider,
    config: &Config,
    registry: &tools::Registry,
    policy: &mut policy::Policy,
    history: &mut Vec<Message>,
    events: mpsc::Sender<AgentEvent>,
) -> Result<(), AgentError> {
    let mut context = ContextManager::default();
    let rt = Runtime {
        provider,
        config,
        registry,
    };
    let state = TurnState {
        policy,
        history,
        session: None,
        context: &mut context,
    };
    match run_cancellable(rt, state, events, std::future::pending::<()>()).await {
        TurnOutcome::Completed(res) => res,
        TurnOutcome::Cancelled
        | TurnOutcome::ResetForced { .. }
        | TurnOutcome::EarlyWrapUp { .. } => Ok(()),
    }
}

async fn run_inner(
    rt: Runtime<'_>,
    state: &mut TurnState<'_>,
    progress: &mut TurnProgress,
    events: mpsc::Sender<AgentEvent>,
    hooks: &mut TurnHooks<'_>,
) -> TurnOutcome {
    let Runtime {
        provider,
        config: Config {
            max_turns,
            temperature,
        },
        registry,
    } = rt;
    let TurnState {
        policy,
        history,
        session,
        context,
    } = state;
    let specs = registry.specs_for_policy(policy);
    let cached_tools_hash = session.as_deref().map(|_| session::hash_tool_specs(&specs));
    if let Some(writer) = session.as_deref_mut() {
        let system_prompt = match history.first() {
            Some(Message::System(s)) => s.as_str(),
            _ => "",
        };
        writer.ensure_snapshot_with_budget(system_prompt, &specs, Some(context.budget()));
    }
    let mut tools_run = 0;
    let mut stage2_disabled = false;
    let mut stage2_use_reasoning_effort = true;
    let mut min_stage2_middle_tokens: u32 = 150;
    let mut active_reset: Option<(String, u8)> = None;
    const MAX_TRUNCATED_EMPTY_RETRIES: u8 = 4;
    let mut truncated_empty_retries: u8 = 0;
    let mut warned_low_turns = false;
    let mut warned_final_turns = false;
    for turn in 1..=*max_turns {
        if context.strategy() == ContextStrategy::Reset {
            // Under ContextStrategy::Reset, skip both Stage 1 eliding and Stage 2
            // compaction; trigger cooperative handoff with a hard grace-turn cap.
            if let Some((reason, remaining)) = active_reset.as_mut() {
                *remaining = remaining.saturating_sub(1);
                if *remaining == 0 {
                    flush_pending_checkpoint(
                        progress,
                        hooks.checkpoint_hook.as_deref_mut(),
                        session.as_deref_mut(),
                    )
                    .await;
                    let closing = "[context reset forced by harness]".to_string();
                    if let Some(writer) = session.as_deref_mut() {
                        writer.append_or_warn(&SessionEvent::AssistantMessage {
                            text: Some(closing.clone()),
                            reasoning: None,
                            tool_calls: Vec::new(),
                            ts: session::utc_now_rfc3339(),
                        });
                    }
                    history.push(Message::Assistant {
                        text: Some(closing),
                        reasoning: None,
                        tool_calls: Vec::new(),
                    });
                    let _ = emit(&events, AgentEvent::TurnDone).await;
                    return TurnOutcome::ResetForced {
                        reason: reason.clone(),
                    };
                }
                if !emit(
                    &events,
                    AgentEvent::ResetRequested {
                        reason: reason.clone(),
                        turns_remaining: *remaining,
                    },
                )
                .await
                {
                    return TurnOutcome::Completed(Ok(()));
                }
                flush_pending_checkpoint(
                    progress,
                    hooks.checkpoint_hook.as_deref_mut(),
                    session.as_deref_mut(),
                )
                .await;
                if !matches!(history.last(), Some(Message::User(_))) {
                    let nudge = format!(
                        "[HARNESS NOTICE] Context reset pending ({reason}). You have {} turn(s) remaining before a forced reset — finish your micro-step and call `handoff` now.",
                        *remaining
                    );
                    if let Some(writer) = session.as_deref_mut() {
                        writer.append_or_warn(&SessionEvent::UserMessage {
                            text: nudge.clone(),
                            ts: session::utc_now_rfc3339(),
                        });
                    }
                    history.push(Message::User(nudge));
                }
            } else if !matches!(history.last(), Some(Message::User(_)))
                && let Some(reason) = context.check_reset(history, &specs, turn)
            {
                let reason_str = reason.to_string();
                if let Some(flag) = &hooks.reset_requested {
                    flag.store(true, Ordering::SeqCst);
                }
                if hooks.reset_grace_turns == 0 {
                    flush_pending_checkpoint(
                        progress,
                        hooks.checkpoint_hook.as_deref_mut(),
                        session.as_deref_mut(),
                    )
                    .await;
                    let closing = "[context reset forced by harness]".to_string();
                    if let Some(writer) = session.as_deref_mut() {
                        writer.append_or_warn(&SessionEvent::AssistantMessage {
                            text: Some(closing.clone()),
                            reasoning: None,
                            tool_calls: Vec::new(),
                            ts: session::utc_now_rfc3339(),
                        });
                    }
                    history.push(Message::Assistant {
                        text: Some(closing),
                        reasoning: None,
                        tool_calls: Vec::new(),
                    });
                    let _ = emit(&events, AgentEvent::TurnDone).await;
                    return TurnOutcome::ResetForced { reason: reason_str };
                }
                if !emit(
                    &events,
                    AgentEvent::ResetRequested {
                        reason: reason_str.clone(),
                        turns_remaining: hooks.reset_grace_turns,
                    },
                )
                .await
                {
                    return TurnOutcome::Completed(Ok(()));
                }
                flush_pending_checkpoint(
                    progress,
                    hooks.checkpoint_hook.as_deref_mut(),
                    session.as_deref_mut(),
                )
                .await;
                let nudge = if hooks.reset_grace_turns >= 2 {
                    format!(
                        "[HARNESS NOTICE] Context reset requested ({reason_str}). You have {} turn(s) remaining: \
                         complete a concrete edit or micro-step now if you haven't modified files yet, then call \
                         `handoff` on your next turn so a fresh session can continue cleanly.",
                        hooks.reset_grace_turns
                    )
                } else {
                    format!(
                        "[HARNESS NOTICE] Context reset requested ({reason_str}). Finish your current micro-step \
                         and call `handoff` within {} turn(s) so a fresh session can continue cleanly.",
                        hooks.reset_grace_turns
                    )
                };
                if let Some(writer) = session.as_deref_mut() {
                    writer.append_or_warn(&SessionEvent::UserMessage {
                        text: nudge.clone(),
                        ts: session::utc_now_rfc3339(),
                    });
                }
                history.push(Message::User(nudge));
                active_reset = Some((reason_str, hooks.reset_grace_turns));
            }
        } else {
            let mut status = context.status(history, &specs);
            if status.over_threshold {
                // Phase 1a: strip old assistant reasoning (and oversized old prose dumps)
                // first so we reclaim stale CoT tokens without erasing prior file reads
                // or command outputs when reasoning alone brings context below the hysteresis target.
                let reasoning_report = context.compact_stage1_reasoning(history, 1);
                if reasoning_report.elided_count > 0 {
                    status = context.status(history, &specs);
                }
                // Phase 1b: if still above the hysteresis target (85% of threshold),
                // elide old tool outputs progressively (keeping 6 -> 2 -> 1 recent exchanges)
                // so a single cache-busting compaction reclaims real headroom instead of
                // thrashing every 1–2 turns right at the threshold.
                let mut tool_report = context::ElideReport::default();
                let mut tool_kept_recent = 6usize;
                for keep in [6usize, context::DEFAULT_STAGE1_KEEP_GROUPS, 1] {
                    if !context.needs_more_compaction(history, &specs) {
                        break;
                    }
                    let extra = context.compact_stage1_keeping(history, keep);
                    tool_report.elided_count += extra.elided_count;
                    tool_report.bytes_freed += extra.bytes_freed;
                    if extra.elided_count > 0 {
                        tool_kept_recent = keep;
                        status = context.status(history, &specs);
                    }
                }
                let total_elided = reasoning_report.elided_count + tool_report.elided_count;
                let total_bytes_freed = reasoning_report.bytes_freed + tool_report.bytes_freed;
                if total_elided > 0 {
                    flush_pending_checkpoint(
                        progress,
                        hooks.checkpoint_hook.as_deref_mut(),
                        session.as_deref_mut(),
                    )
                    .await;
                    if let Some(writer) = session.as_deref_mut() {
                        if reasoning_report.elided_count > 0 {
                            writer.append_or_warn(&SessionEvent::CompactionStage1 {
                                elided_count: reasoning_report.elided_count,
                                kept_recent: 1,
                                reasoning_only: true,
                                ts: session::utc_now_rfc3339(),
                            });
                        }
                        if tool_report.elided_count > 0 {
                            writer.append_or_warn(&SessionEvent::CompactionStage1 {
                                elided_count: tool_report.elided_count,
                                kept_recent: tool_kept_recent,
                                reasoning_only: false,
                                ts: session::utc_now_rfc3339(),
                            });
                        }
                    }
                    let freed_tokens = total_bytes_freed.div_ceil(4);
                    let summary = match (reasoning_report.elided_count, tool_report.elided_count) {
                        (r, 0) => format!(
                            "elided {r} old reasoning/prose block(s) (~{freed_tokens} tokens freed)"
                        ),
                        (0, t) => {
                            format!("elided {t} tool output(s) (~{freed_tokens} tokens freed)")
                        }
                        (r, t) => format!(
                            "elided {r} old reasoning/prose block(s) and {t} tool output(s) (~{freed_tokens} tokens freed)"
                        ),
                    };
                    if !emit(&events, AgentEvent::Compacted { stage: 1, summary }).await {
                        return TurnOutcome::Completed(Ok(()));
                    }
                }
                if context.needs_more_compaction(history, &specs)
                    && !stage2_disabled
                    && let Some(plan) =
                        context::plan_stage2(history, context.stage2_target_tail_tokens())
                {
                    let middle_tokens =
                        context::estimate_messages_tokens(&history[plan.middle_range.clone()]);
                    if middle_tokens >= min_stage2_middle_tokens {
                        let transcript = context::format_for_summary(
                            &history[plan.middle_range.clone()],
                            context.stage2_max_summary_input_bytes(),
                        );
                        let summary_messages = [
                            Message::System(context.compact_prompt().to_string()),
                            Message::User(transcript),
                        ];
                        match run_stage2_summary(
                            provider,
                            &summary_messages,
                            STAGE2_TIMEOUT,
                            &mut stage2_use_reasoning_effort,
                        )
                        .await
                        {
                            Ok(summary_reply) => {
                                flush_pending_checkpoint(
                                    progress,
                                    hooks.checkpoint_hook.as_deref_mut(),
                                    session.as_deref_mut(),
                                )
                                .await;
                                if let Some(writer) = session.as_deref_mut() {
                                    let reasoning_effort = stage2_use_reasoning_effort
                                        .then(|| STAGE2_REASONING_EFFORT.to_string());
                                    let req_json = writer.record_full_requests().then(|| {
                                        serde_json::json!({
                                            "messages": &summary_messages,
                                            "tools": Vec::<tools::ToolSpec>::new(),
                                            "temperature": serde_json::Value::Null,
                                            "reasoning_effort": &reasoning_effort,
                                        })
                                    });
                                    let step = writer.current_step();
                                    writer.append_or_warn(&SessionEvent::RequestSent {
                                        step,
                                        kind: session::RequestKind::Stage2Summary,
                                        messages_hash: session::hash_messages(&summary_messages),
                                        tools_hash: session::hash_tool_specs(&[]),
                                        temperature: None,
                                        reasoning_effort,
                                        request_json: req_json,
                                        ts: session::utc_now_rfc3339(),
                                    });
                                }
                                if let Some((prompt_tokens, completion_tokens)) =
                                    summary_reply.usage
                                {
                                    if let Some(writer) = session.as_deref_mut() {
                                        writer.append_or_warn(&SessionEvent::Usage {
                                            prompt_tokens,
                                            completion_tokens,
                                            ts: session::utc_now_rfc3339(),
                                        });
                                    }
                                    let decode_ms = summary_reply
                                        .timing
                                        .map(|t| t.effective_decode_ms())
                                        .filter(|&ms| ms > 0);
                                    if !emit(
                                        &events,
                                        AgentEvent::Usage {
                                            prompt_tokens,
                                            completion_tokens,
                                            cached_tokens: summary_reply.cached_tokens,
                                            cost_usd: summary_reply.cost_usd,
                                            decode_ms,
                                        },
                                    )
                                    .await
                                    {
                                        return TurnOutcome::Completed(Ok(()));
                                    }
                                }
                                if let Some(summary_text) =
                                    summary_reply.text.filter(|text| !text.trim().is_empty())
                                {
                                    let summary_tokens =
                                        context::estimate_message_tokens(&Message::Assistant {
                                            text: Some(summary_text.clone()),
                                            reasoning: None,
                                            tool_calls: Vec::new(),
                                        });
                                    if summary_tokens >= middle_tokens {
                                        min_stage2_middle_tokens = summary_tokens
                                            .saturating_add(1)
                                            .max(min_stage2_middle_tokens);
                                        let _ = emit(
                                            &events,
                                            AgentEvent::Compacted {
                                                stage: 2,
                                                summary:
                                                    "skipped (summary was not smaller than original)"
                                                        .into(),
                                            },
                                        )
                                        .await;
                                    } else {
                                        min_stage2_middle_tokens = 150;
                                        let before_tokens = status.estimated_tokens;
                                        let compacted_msgs = plan.middle_range.len();
                                        let kept_tail =
                                            context::apply_stage2(history, &plan, &summary_text);
                                        context.invalidate_anchor();
                                        if let Some(writer) = session.as_deref_mut() {
                                            writer.append_or_warn(&SessionEvent::Compaction {
                                                summary: summary_text,
                                                kept_tail,
                                                ts: session::utc_now_rfc3339(),
                                            });
                                        }
                                        status = context.status(history, &specs);
                                        let summary = format!(
                                            "summarized {compacted_msgs} messages (~{before_tokens} → ~{} tokens)",
                                            status.estimated_tokens
                                        );
                                        if !emit(
                                            &events,
                                            AgentEvent::Compacted { stage: 2, summary },
                                        )
                                        .await
                                        {
                                            return TurnOutcome::Completed(Ok(()));
                                        }
                                    }
                                } else {
                                    stage2_disabled = true;
                                    let _ = emit(
                                        &events,
                                        AgentEvent::Compacted {
                                            stage: 2,
                                            summary: "skipped (empty summary)".into(),
                                        },
                                    )
                                    .await;
                                }
                            }
                            Err(err) => {
                                stage2_disabled = true;
                                let _ = emit(
                                    &events,
                                    AgentEvent::Compacted {
                                        stage: 2,
                                        summary: format!("skipped ({err})"),
                                    },
                                )
                                .await;
                            }
                        }
                    }
                }
                if status.over_threshold
                    && !emit(
                        &events,
                        AgentEvent::ContextWarning {
                            estimated_tokens: status.estimated_tokens,
                            threshold_tokens: status.threshold_tokens,
                            context_window: status.context_window,
                        },
                    )
                    .await
                {
                    return TurnOutcome::Completed(Ok(()));
                }
            }
        }

        if context.strategy() != ContextStrategy::Reset
            && active_reset.is_none()
            && !matches!(history.last(), Some(Message::User(_)))
            && let Some(notice) = turn_budget_notice(
                turn,
                *max_turns,
                &mut warned_low_turns,
                &mut warned_final_turns,
            )
        {
            flush_pending_checkpoint(
                progress,
                hooks.checkpoint_hook.as_deref_mut(),
                session.as_deref_mut(),
            )
            .await;
            if let Some(writer) = session.as_deref_mut() {
                writer.append_or_warn(&SessionEvent::UserMessage {
                    text: notice.clone(),
                    ts: session::utc_now_rfc3339(),
                });
            }
            history.push(Message::User(notice));
        }

        let sent_msg_count = history.len();
        let (stx, srx) = mpsc::channel(64);
        // say what already happened: earlier commands' effects remain
        let session_id = session.as_deref().map(|w| w.id().to_string());
        let options = ChatOptions {
            reasoning_effort: None,
            temperature: *temperature,
            seed: None,
            session_id: session_id.as_deref(),
        };
        let step = session
            .as_deref()
            .map_or(turn, |w| w.current_step().saturating_add(1));

        // Overlap the previous step's post-mutation checkpoint + RequestSent hashing/logging
        // concurrently with the next LLM stream so checkpointing adds zero inter-turn latency
        // while preserving exact JSONL ordering (Checkpoint(step-1) before RequestSent(step)).
        let log_and_checkpoint = async {
            flush_pending_checkpoint(
                progress,
                hooks.checkpoint_hook.as_deref_mut(),
                session.as_deref_mut(),
            )
            .await;
            if let Some(writer) = session.as_deref_mut() {
                let req_json = writer.record_full_requests().then(|| {
                    serde_json::json!({
                        "messages": &*history,
                        "tools": &specs,
                        "temperature": *temperature,
                        "reasoning_effort": serde_json::Value::Null,
                    })
                });
                writer.append_or_warn(&SessionEvent::RequestSent {
                    step,
                    kind: session::RequestKind::Main,
                    messages_hash: session::hash_messages(history),
                    tools_hash: cached_tools_hash.clone().unwrap_or_default(),
                    temperature: *temperature,
                    reasoning_effort: None,
                    request_json: req_json,
                    ts: session::utc_now_rfc3339(),
                });
            }
        };

        let (reply_res, receiver_closed, ()) = tokio::join!(
            provider.chat_stream(history, &specs, options, Some(stx)),
            forward_stream(srx, &events),
            log_and_checkpoint,
        );
        if receiver_closed {
            return TurnOutcome::Completed(Ok(()));
        }
        let reply = match reply_res.map_err(|source| AgentError::Provider {
            turn,
            tools_run,
            source,
        }) {
            Ok(reply) => reply,
            Err(e) => return TurnOutcome::Completed(Err(e)),
        };

        if let Some((prompt_tokens, completion_tokens)) = reply.usage {
            context.record_usage_for(&history[..sent_msg_count], &specs, prompt_tokens);
            if let Some(writer) = session.as_deref_mut() {
                writer.append_or_warn(&SessionEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    ts: session::utc_now_rfc3339(),
                });
            }
            let post_status = context.status(history, &specs);
            if !emit(
                &events,
                AgentEvent::ContextStatus {
                    estimated_tokens: post_status.estimated_tokens,
                    threshold_tokens: post_status.threshold_tokens,
                    context_window: post_status.context_window,
                },
            )
            .await
            {
                return TurnOutcome::Completed(Ok(()));
            }
            let decode_ms = reply
                .timing
                .map(|t| t.effective_decode_ms())
                .filter(|&ms| ms > 0);
            if !emit(
                &events,
                AgentEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens: reply.cached_tokens,
                    cost_usd: reply.cost_usd,
                    decode_ms,
                },
            )
            .await
            {
                return TurnOutcome::Completed(Ok(()));
            }
        }

        // Cloned because the loop below still reads `reply`. Pushing after the
        // tool loop would avoid it; one small copy per turn isn't worth the reorder.
        let has_text = reply.text.as_deref().is_some_and(|t| !t.trim().is_empty());
        let has_content = !reply.tool_calls.is_empty() || has_text;
        let has_reasoning = reply
            .reasoning
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty());
        let truncated_without_tools = reply.truncated && reply.tool_calls.is_empty();
        let recoverable_truncated_text = truncated_without_tools
            && has_text
            && truncated_empty_retries < MAX_TRUNCATED_EMPTY_RETRIES
            && turn < *max_turns;
        let recoverable_empty = !has_content
            && (reply.truncated || has_reasoning)
            && truncated_empty_retries < MAX_TRUNCATED_EMPTY_RETRIES
            && turn < *max_turns;

        // Never persist huge truncated reasoning or text blobs (e.g. 65k tokens of
        // reasoning leaked into `delta.content` after a literal `</think>` token):
        // resending them on the retry turn balloons prompt_tokens and wedges compaction.
        let stored_reasoning = if reply.truncated {
            None
        } else {
            reply.reasoning.clone()
        };
        let stored_text = if reply.truncated {
            reply.text.as_deref().map(cap_truncated_assistant_text)
        } else {
            reply.text.clone()
        };

        if (has_content || recoverable_empty)
            && let Some(writer) = session.as_deref_mut()
        {
            writer.append_or_warn(&SessionEvent::AssistantMessage {
                text: stored_text.clone(),
                reasoning: stored_reasoning.clone(),
                tool_calls: reply.tool_calls.clone(),
                ts: session::utc_now_rfc3339(),
            });
        }
        history.push(Message::Assistant {
            text: stored_text,
            reasoning: stored_reasoning,
            tool_calls: reply.tool_calls.clone(),
        });
        if !truncated_without_tools && has_content {
            truncated_empty_retries = 0;
        }

        if reply.tool_calls.is_empty() {
            if recoverable_truncated_text {
                truncated_empty_retries += 1;
                let nudge = TRUNCATED_REPLY_NUDGE.to_string();
                if let Some(writer) = session.as_deref_mut() {
                    writer.append_or_warn(&SessionEvent::UserMessage {
                        text: nudge.clone(),
                        ts: session::utc_now_rfc3339(),
                    });
                }
                history.push(Message::User(nudge));
                continue;
            }
            match reply.text {
                Some(t) if !t.trim().is_empty() => {
                    if truncated_without_tools && turn >= *max_turns {
                        continue;
                    }
                    if let Some(checker) = hooks.wrap_up_checker.as_deref_mut() {
                        let turns_remaining = max_turns.saturating_sub(turn);
                        let check = checker.on_plain_reply(&t, turns_remaining).await;
                        if let Some(sev) = check.session_event
                            && let Some(writer) = session.as_deref_mut()
                        {
                            writer.append_or_warn(&sev);
                        }
                        if let Some(aev) = check.agent_event
                            && !emit(&events, aev).await
                        {
                            return TurnOutcome::Completed(Ok(()));
                        }
                        match check.action {
                            WrapUpAction::Allow => {
                                let _ = emit(&events, AgentEvent::TurnDone).await;
                                return TurnOutcome::Completed(Ok(()));
                            }
                            WrapUpAction::ContinueWithFeedback(feedback) => {
                                if turns_remaining == 0 {
                                    let _ = emit(&events, AgentEvent::TurnDone).await;
                                    return TurnOutcome::Completed(Ok(()));
                                }
                                if let Some(writer) = session.as_deref_mut() {
                                    writer.append_or_warn(&SessionEvent::UserMessage {
                                        text: feedback.clone(),
                                        ts: session::utc_now_rfc3339(),
                                    });
                                }
                                history.push(Message::User(feedback));
                                continue;
                            }
                            WrapUpAction::Reject { attempts } => {
                                let _ = emit(&events, AgentEvent::TurnDone).await;
                                return TurnOutcome::EarlyWrapUp { attempts };
                            }
                        }
                    }
                    let _ = emit(&events, AgentEvent::TurnDone).await;
                    return TurnOutcome::Completed(Ok(()));
                }
                _ if recoverable_empty => {
                    truncated_empty_retries += 1;
                    let nudge = if reply.truncated {
                        TRUNCATED_EMPTY_NUDGE
                    } else {
                        REASONING_ONLY_NUDGE
                    }
                    .to_string();
                    if let Some(writer) = session.as_deref_mut() {
                        writer.append_or_warn(&SessionEvent::UserMessage {
                            text: nudge.clone(),
                            ts: session::utc_now_rfc3339(),
                        });
                    }
                    history.push(Message::User(nudge));
                    continue;
                }
                _ if (reply.truncated || has_reasoning) && turn >= *max_turns => {
                    continue;
                }
                _ => return TurnOutcome::Completed(Err(AgentError::EmptyReply)),
            }
        }

        let mut call_idx = 0usize;
        while call_idx < reply.tool_calls.len() {
            // Group contiguous read-only calls that pass `Policy::Allow` and execute them
            // concurrently when >= 2 qualify, emitting results in exact original call order.
            let mut ro_batch: Vec<(
                usize,
                &crate::message::ToolCall,
                &dyn tools::Tool,
                serde_json::Value,
            )> = Vec::new();
            let mut probe = call_idx;
            while probe < reply.tool_calls.len() && ro_batch.len() < MAX_PARALLEL_READ_ONLY_TOOLS {
                let tc = &reply.tool_calls[probe];
                let Some(tool) = registry.get(&tc.name) else {
                    break;
                };
                if !tool.is_read_only() {
                    break;
                }
                let Ok(input) = tools::parse_input(tool, &tc.arguments) else {
                    break;
                };
                if policy.decide_tool(tool, &input) != policy::Decision::Allow {
                    break;
                }
                ro_batch.push((probe, tc, tool, input));
                probe += 1;
            }

            if ro_batch.len() >= 2 {
                for &(_, tc, _, _) in &ro_batch {
                    if !emit(
                        &events,
                        AgentEvent::ToolCallArguments {
                            id: tc.id.clone(),
                            arguments: tc.arguments.clone(),
                        },
                    )
                    .await
                    {
                        return TurnOutcome::Completed(Ok(()));
                    }
                }

                progress.set_batch(ro_batch.iter().map(|(idx, _, _, _)| *idx));
                tools_run += ro_batch.len();

                let mut futs = Vec::with_capacity(ro_batch.len());
                let mut meta = Vec::with_capacity(ro_batch.len());
                for (idx, tc, tool, input) in ro_batch {
                    meta.push((idx, tc));
                    futs.push(tool.run(input));
                }
                let batch_results = join_all_ordered(futs).await;
                let batch_end = meta.last().map(|(i, _)| *i).unwrap_or(call_idx);
                let mut last_content = String::new();

                for ((_, tc), res) in meta.into_iter().zip(batch_results) {
                    let (result, malformed_kind): (Result<String, String>, Option<MalformedKind>) =
                        match res {
                            Ok(output) => (Ok(output), None),
                            Err(e) => {
                                let kind = matches!(e, tools::ToolError::InvalidArgs { .. })
                                    .then_some(MalformedKind::SchemaMismatch);
                                (Err(e.to_string()), kind)
                            }
                        };
                    let is_error = result.is_err();
                    let raw_content = result.unwrap_or_else(|e| format!("error: {e}"));
                    let content = if tc.name == "read_file" {
                        raw_content
                    } else {
                        crate::media::sanitize_untrusted_tool_output(raw_content)
                    };
                    last_content = content.clone();
                    if let Some(writer) = session.as_deref_mut() {
                        writer.append_or_warn(&SessionEvent::ToolResult {
                            call_id: tc.id.clone(),
                            content: content.clone(),
                            is_error,
                            ts: session::utc_now_rfc3339(),
                        });
                    }
                    history.push(Message::ToolResult {
                        call_id: tc.id.clone(),
                        content: content.clone(),
                        is_error,
                    });
                    if !emit(
                        &events,
                        AgentEvent::ToolResult {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content,
                            is_error,
                            malformed_kind,
                        },
                    )
                    .await
                    {
                        progress.clear();
                        return TurnOutcome::Completed(Ok(()));
                    }
                }
                progress.clear();

                if hooks
                    .stop_flag
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::SeqCst))
                {
                    flush_pending_checkpoint(
                        progress,
                        hooks.checkpoint_hook.as_deref_mut(),
                        session.as_deref_mut(),
                    )
                    .await;
                    return finish_on_stop_flag(
                        &reply.tool_calls[batch_end + 1..],
                        last_content,
                        session.as_deref_mut(),
                        history,
                        &events,
                    )
                    .await;
                }

                call_idx = batch_end + 1;
                continue;
            }

            let tool_call = &reply.tool_calls[call_idx];
            // Streaming already announced non-empty names as they arrived; any empty-name
            // call is announced right before execution.
            if tool_call.name.is_empty()
                && !emit(
                    &events,
                    AgentEvent::ToolCallStarted {
                        id: tool_call.id.clone(),
                        name: tool_call.name.clone(),
                    },
                )
                .await
            {
                return TurnOutcome::Completed(Ok(()));
            }
            if !emit(
                &events,
                AgentEvent::ToolCallArguments {
                    id: tool_call.id.clone(),
                    arguments: tool_call.arguments.clone(),
                },
            )
            .await
            {
                return TurnOutcome::Completed(Ok(()));
            }
            // Every failure here is a result the model sees, never an end to the run.
            let mut recorded_approval: Option<ApprovalDecision> = None;
            let (result, malformed_kind): (Result<String, String>, Option<MalformedKind>) =
                match registry.get(&tool_call.name) {
                    None => (
                        Err(format!(
                            "unknown tool {}: available tools {}",
                            tool_call.name,
                            registry.names().join(", "),
                        )),
                        Some(MalformedKind::UnknownTool),
                    ),
                    Some(tool) => match tools::parse_input(tool, &tool_call.arguments) {
                        Err(e) => {
                            let is_truncated_eof = reply.truncated
                                && matches!(
                                    &e,
                                    tools::ToolError::InvalidArgs { source, .. } if source.is_eof()
                                );
                            if is_truncated_eof {
                                (
                                    Err(format!(
                                        "tool call `{}` {TRUNCATED_TOOL_ARGS_MARKER} \
                                         ({} bytes received before EOF). Split large writes or \
                                         commands into smaller steps (e.g. write files in smaller \
                                         pieces or use `edit_file`) and retry.",
                                        tool_call.name,
                                        tool_call.arguments.len(),
                                    )),
                                    Some(MalformedKind::Truncated),
                                )
                            } else {
                                (Err(e.to_string()), Some(MalformedKind::BadJson))
                            }
                        }
                        Ok(input) => {
                            enum ToolStep {
                                Output(String),
                                ReceiverClosed,
                                Cancelled,
                            }
                            let effect = tool.side_effect();
                            let mut will_run = false;
                            let pre_decision: Result<Option<ToolStep>, tools::ToolError> = async {
                                match policy.decide_tool(tool, &input) {
                                    policy::Decision::Deny(reason) => {
                                        Err(tools::ToolError::Denied(reason))
                                    }
                                    policy::Decision::Allow => {
                                        will_run = true;
                                        Ok(None)
                                    }
                                    policy::Decision::Ask => {
                                        let text = tool.preview(&input)?;
                                        let allow_session =
                                            policy.can_allow_for_session(tool.name(), &input);
                                        progress.set_single(call_idx, ToolPhase::AwaitingApproval);
                                        match request_approval(
                                            &events,
                                            tool.name(),
                                            &text,
                                            allow_session,
                                        )
                                        .await
                                        {
                                            None => Ok(Some(ToolStep::ReceiverClosed)),
                                            Some(ApprovalDecision::Approve) => {
                                                recorded_approval = Some(ApprovalDecision::Approve);
                                                will_run = true;
                                                Ok(None)
                                            }
                                            Some(ApprovalDecision::ApproveSession) => {
                                                recorded_approval =
                                                    Some(ApprovalDecision::ApproveSession);
                                                policy.allow_for_session(tool.name(), &input);
                                                will_run = true;
                                                Ok(None)
                                            }
                                            Some(ApprovalDecision::Decline) => {
                                                recorded_approval = Some(ApprovalDecision::Decline);
                                                Ok(Some(ToolStep::Output(declined(
                                                    tool.name(),
                                                    &text,
                                                ))))
                                            }
                                            Some(ApprovalDecision::Cancel) => {
                                                recorded_approval = Some(ApprovalDecision::Cancel);
                                                Ok(Some(ToolStep::Cancelled))
                                            }
                                        }
                                    }
                                }
                            }
                            .await;

                            if let Some(decision) = recorded_approval
                                && let Some(writer) = session.as_deref_mut()
                            {
                                writer.append_or_warn(&SessionEvent::ApprovalRecorded {
                                    call_id: tool_call.id.clone(),
                                    tool: tool.name().to_string(),
                                    decision,
                                    ts: session::utc_now_rfc3339(),
                                });
                            }

                            let outcome: Result<ToolStep, tools::ToolError> = match pre_decision {
                                Err(e) => Err(e),
                                Ok(Some(early)) => Ok(early),
                                Ok(None) => {
                                    debug_assert!(will_run);
                                    if effect != tools::SideEffect::ReadOnly {
                                        if let Some(hook) = hooks.checkpoint_hook.as_deref_mut()
                                            && let Some(writer) = session.as_deref_mut()
                                            && !writer.has_step0_checkpoint()
                                        {
                                            let sid = writer.id().to_string();
                                            if let Some(cp0) = hook.before_mutating_tool(&sid).await
                                            {
                                                writer.append_or_warn(&cp0);
                                            }
                                        }
                                        let (_, pending_ext) = progress
                                            .pending_checkpoint
                                            .get_or_insert_with(|| (step, Vec::new()));
                                        if effect == tools::SideEffect::External {
                                            let preview = tool
                                                .preview(&input)
                                                .unwrap_or_else(|_| tool_call.arguments.clone());
                                            let first_line = preview.lines().next().unwrap_or("");
                                            let label = format!("{}: {first_line}", tool.name());
                                            let cut = label.floor_char_boundary(200);
                                            pending_ext.push(label[..cut].to_string());
                                        }
                                    }
                                    progress.set_single(call_idx, ToolPhase::Running);
                                    tools_run += 1;
                                    tool.run(input).await.map(ToolStep::Output)
                                }
                            };
                            match outcome {
                                Ok(ToolStep::ReceiverClosed) => {
                                    return TurnOutcome::Completed(Ok(()));
                                }
                                Ok(ToolStep::Cancelled) => return TurnOutcome::Cancelled,
                                Ok(ToolStep::Output(output)) => (Ok(output), None),
                                Err(e) => {
                                    let kind = matches!(e, tools::ToolError::InvalidArgs { .. })
                                        .then_some(MalformedKind::SchemaMismatch);
                                    (Err(e.to_string()), kind)
                                }
                            }
                        }
                    },
                };

            let is_error = result.is_err();
            let raw_content = result.unwrap_or_else(|e| format!("error: {e}"));
            let content = if tool_call.name == "read_file" {
                raw_content
            } else {
                crate::media::sanitize_untrusted_tool_output(raw_content)
            };
            // Record in history before emitting so a cancellation right after the tool finishes
            // cannot drop a completed result.
            if let Some(writer) = session.as_deref_mut() {
                writer.append_or_warn(&SessionEvent::ToolResult {
                    call_id: tool_call.id.clone(),
                    content: content.clone(),
                    is_error,
                    ts: session::utc_now_rfc3339(),
                });
            }
            history.push(Message::ToolResult {
                call_id: tool_call.id.clone(),
                content: content.clone(),
                is_error,
            });
            progress.clear();
            if !emit(
                &events,
                AgentEvent::ToolResult {
                    id: tool_call.id.clone(),
                    name: tool_call.name.clone(),
                    content: content.clone(),
                    is_error,
                    malformed_kind,
                },
            )
            .await
            {
                return TurnOutcome::Completed(Ok(()));
            }

            if hooks
                .stop_flag
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::SeqCst))
            {
                flush_pending_checkpoint(
                    progress,
                    hooks.checkpoint_hook.as_deref_mut(),
                    session.as_deref_mut(),
                )
                .await;
                return finish_on_stop_flag(
                    &reply.tool_calls[call_idx + 1..],
                    content,
                    session.as_deref_mut(),
                    history,
                    &events,
                )
                .await;
            }

            call_idx += 1;
        }
        // On the final turn of `max_turns` (where the loop will exit instead of calling
        // `chat_stream` again), flush any pending checkpoint before returning `MaxTurns`.
        if turn == *max_turns {
            flush_pending_checkpoint(
                progress,
                hooks.checkpoint_hook.as_deref_mut(),
                session.as_deref_mut(),
            )
            .await;
        }
    }
    TurnOutcome::Completed(Err(AgentError::MaxTurns(*max_turns)))
}

async fn finish_on_stop_flag(
    skipped_calls: &[crate::message::ToolCall],
    final_content: String,
    mut session: Option<&mut session::SessionWriter>,
    history: &mut Vec<Message>,
    events: &mpsc::Sender<AgentEvent>,
) -> TurnOutcome {
    for skipped in skipped_calls {
        let skip_msg = "skipped: session ended after previous tool completed".to_string();
        if let Some(writer) = session.as_deref_mut() {
            writer.append_or_warn(&SessionEvent::ToolResult {
                call_id: skipped.id.clone(),
                content: skip_msg.clone(),
                is_error: false,
                ts: session::utc_now_rfc3339(),
            });
        }
        history.push(Message::ToolResult {
            call_id: skipped.id.clone(),
            content: skip_msg.clone(),
            is_error: false,
        });
        if !emit(
            events,
            AgentEvent::ToolResult {
                id: skipped.id.clone(),
                name: skipped.name.clone(),
                content: skip_msg,
                is_error: false,
                malformed_kind: None,
            },
        )
        .await
        {
            return TurnOutcome::Completed(Ok(()));
        }
    }

    if let Some(writer) = session {
        writer.append_or_warn(&SessionEvent::AssistantMessage {
            text: Some(final_content.clone()),
            reasoning: None,
            tool_calls: Vec::new(),
            ts: session::utc_now_rfc3339(),
        });
    }
    history.push(Message::Assistant {
        text: Some(final_content.clone()),
        reasoning: None,
        tool_calls: Vec::new(),
    });
    if !emit(events, AgentEvent::TextDelta(final_content)).await {
        return TurnOutcome::Completed(Ok(()));
    }
    let _ = emit(events, AgentEvent::TurnDone).await;
    TurnOutcome::Completed(Ok(()))
}

async fn forward_stream(
    mut rx: mpsc::Receiver<StreamEvent>,
    events: &mpsc::Sender<AgentEvent>,
) -> bool {
    while let Some(event) = rx.recv().await {
        let agent_event = match event {
            StreamEvent::Text(s) => AgentEvent::TextDelta(s),
            StreamEvent::Reasoning(s) => AgentEvent::ReasoningDelta(s),
            StreamEvent::ToolCallStarted { id, name } => AgentEvent::ToolCallStarted { id, name },
        };
        if !emit(events, agent_event).await {
            return true;
        }
    }
    false
}

async fn run_stage2_summary(
    provider: &dyn Provider,
    messages: &[Message],
    timeout: Duration,
    use_reasoning_effort: &mut bool,
) -> Result<provider::Reply, String> {
    let deadline = tokio::time::Instant::now() + timeout;
    let effort = use_reasoning_effort.then_some(STAGE2_REASONING_EFFORT);
    match tokio::time::timeout_at(
        deadline,
        provider.chat_stream(
            messages,
            &[],
            ChatOptions {
                reasoning_effort: effort,
                temperature: None,
                seed: None,
                session_id: None,
            },
            None,
        ),
    )
    .await
    {
        Ok(Ok(reply)) => Ok(reply),
        Ok(Err(provider::ProviderError::HttpStatus { status, .. }))
            if *use_reasoning_effort && status == 400 =>
        {
            // Non-thinking models and strict OpenAI-compatible servers reject
            // `reasoning_effort` with HTTP 400; retry once without it and remember.
            *use_reasoning_effort = false;
            match tokio::time::timeout_at(
                deadline,
                provider.chat_stream(messages, &[], ChatOptions::default(), None),
            )
            .await
            {
                Ok(Ok(reply)) => Ok(reply),
                Ok(Err(err)) => Err(format!("summarizer error: {err}")),
                Err(_) => Err(format!("summarizer timed out after {}s", timeout.as_secs())),
            }
        }
        Ok(Err(err)) => Err(format!("summarizer error: {err}")),
        Err(_) => Err(format!("summarizer timed out after {}s", timeout.as_secs())),
    }
}

async fn emit(tx: &mpsc::Sender<AgentEvent>, event: AgentEvent) -> bool {
    tx.send(event).await.is_ok()
}

// Returns None if the event receiver closed before approval completed.
// A dropped oneshot responder while the receiver is still open defaults to Decline.
async fn request_approval(
    tx: &mpsc::Sender<AgentEvent>,
    tool: &str,
    preview: &str,
    allow_session: bool,
) -> Option<ApprovalDecision> {
    let (respond, rx) = oneshot::channel();
    if !emit(
        tx,
        AgentEvent::ApprovalNeeded {
            tool: tool.to_string(),
            preview: preview.to_string(),
            allow_session,
            respond,
        },
    )
    .await
    {
        return None;
    }
    match rx.await {
        Ok(decision) => Some(decision),
        Err(_) if tx.is_closed() => None,
        Err(_) => Some(ApprovalDecision::Decline),
    }
}

fn declined(tool: &str, text: &str) -> String {
    format!(
        "The user declined this {tool} call: {text}\n\
         Do not run it again. Continue without it, or ask the user what to do instead."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use schemars::JsonSchema;
    use serde::Deserialize;
    use serde_json::json;

    // A tool agent.rs has never seen, for the extensibility test.
    struct EchoTool;

    #[derive(Deserialize, JsonSchema)]
    struct EchoArgs {
        input: String,
    }

    impl tools::TypedTool for EchoTool {
        type Input = EchoArgs;

        fn run<'a>(&'a self, input: Self::Input) -> tools::ToolFuture<'a> {
            Box::pin(async move { Ok(input.input) })
        }

        fn preview(&self, input: &Self::Input) -> Result<String, tools::ToolError> {
            Ok(format!("echo {}", input.input))
        }
    }

    impl EchoTool {
        pub fn boxed() -> Box<dyn tools::Tool> {
            Box::new(tools::Typed::new("echo", "Echo any string.", EchoTool))
        }
    }

    fn tc(id: &str) -> crate::message::ToolCall {
        crate::message::ToolCall {
            id: id.into(),
            name: "bash".into(),
            arguments: r#"{"command":"echo ok"}"#.into(),
            opaque_metadata: None,
        }
    }

    #[test]
    fn repair_history_leaves_completed_conversation_untouched() {
        let base = vec![
            Message::System("sys".into()),
            Message::User("hi".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("hello".into()),
                tool_calls: vec![],
            },
        ];
        for reason in [TurnEndReason::Cancelled, TurnEndReason::Failed] {
            let mut h = base.clone();
            let mut p = TurnProgress::default();
            repair_history(&mut h, &mut p, reason);
            assert_eq!(h, base);
            assert!(p.active.is_empty());
        }
    }

    #[test]
    fn repair_history_handles_dangling_user_and_empty_assistant() {
        let completed = vec![
            Message::System("sys".into()),
            Message::User("q1".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("a1".into()),
                tool_calls: vec![],
            },
        ];

        // Cancelled with dangling User -> stub Assistant("[cancelled]")
        let mut h = completed.clone();
        h.push(Message::User("q2".into()));
        let mut p = TurnProgress::default();
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(h.len(), 5);
        assert_eq!(
            h.last(),
            Some(&Message::Assistant {
                reasoning: None,
                text: Some("[cancelled]".into()),
                tool_calls: vec![],
            })
        );
        let once = h.clone();
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(h, once, "idempotent");

        // Failed with dangling User -> popped
        let mut h = completed.clone();
        h.push(Message::User("q2".into()));
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(h, completed);

        // Empty Assistant after User on Failed -> pops both
        let mut h = completed.clone();
        h.push(Message::User("q2".into()));
        h.push(Message::Assistant {
            reasoning: None,
            text: Some("   ".into()),
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(h, completed);

        // Empty Assistant after User on Cancelled -> pops empty, pushes stub
        let mut h = completed.clone();
        h.push(Message::User("q2".into()));
        h.push(Message::Assistant {
            reasoning: None,
            text: None,
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(h.len(), 5);
        assert_eq!(
            h.last(),
            Some(&Message::Assistant {
                reasoning: None,
                text: Some("[cancelled]".into()),
                tool_calls: vec![],
            })
        );

        // Empty Assistant after completed ToolResult -> closes turn with stub on both Failed and Cancelled
        let with_tool = vec![
            Message::User("q".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "ok".into(),
                is_error: false,
            },
        ];
        let mut h = with_tool.clone();
        h.push(Message::Assistant {
            reasoning: None,
            text: Some("".into()),
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(h.len(), 4);
        assert_eq!(
            h.last(),
            Some(&Message::Assistant {
                reasoning: None,
                text: Some("[failed]".into()),
                tool_calls: vec![],
            })
        );
        let once = h.clone();
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(h, once, "idempotent");

        let mut h = with_tool.clone();
        h.push(Message::Assistant {
            reasoning: None,
            text: None,
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(h.len(), 4);
        assert_eq!(
            h.last(),
            Some(&Message::Assistant {
                reasoning: None,
                text: Some("[cancelled]".into()),
                tool_calls: vec![],
            })
        );
    }

    #[test]
    fn repair_history_tracks_per_tool_state_and_is_idempotent() {
        // Zero results, c1 running, c2/c3 not reached (Cancelled)
        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1"), tc("c2"), tc("c3")],
            },
        ];
        let mut p = TurnProgress {
            active: vec![(0, ToolPhase::Running)],
            ..TurnProgress::default()
        };
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert!(p.active.is_empty());
        assert_eq!(
            &h[2..],
            &[
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: "Cancelled by user while running; side effects may remain.".into(),
                    is_error: true,
                },
                Message::ToolResult {
                    call_id: "c2".into(),
                    content: "Not run because the turn was cancelled.".into(),
                    is_error: true,
                },
                Message::ToolResult {
                    call_id: "c3".into(),
                    content: "Not run because the turn was cancelled.".into(),
                    is_error: true,
                },
                Message::Assistant {
                    reasoning: None,
                    text: Some("[cancelled]".into()),
                    tool_calls: vec![],
                },
            ]
        );
        let once = h.clone();
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(h, once, "idempotent");

        // c1 completed, c2 awaiting approval, c3 not reached (Cancelled)
        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1"), tc("c2"), tc("c3")],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "real output".into(),
                is_error: false,
            },
        ];
        let mut p = TurnProgress {
            active: vec![(1, ToolPhase::AwaitingApproval)],
            ..TurnProgress::default()
        };
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(
            &h[2..],
            &[
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: "real output".into(),
                    is_error: false,
                },
                Message::ToolResult {
                    call_id: "c2".into(),
                    content: "Cancelled by user before running (awaiting approval).".into(),
                    is_error: true,
                },
                Message::ToolResult {
                    call_id: "c3".into(),
                    content: "Not run because the turn was cancelled.".into(),
                    is_error: true,
                },
                Message::Assistant {
                    reasoning: None,
                    text: Some("[cancelled]".into()),
                    tool_calls: vec![],
                },
            ]
        );

        // Failed wording differs from Cancelled
        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1"), tc("c2"), tc("c3")],
            },
        ];
        let mut p = TurnProgress {
            active: vec![(0, ToolPhase::Running)],
            ..TurnProgress::default()
        };
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(
            &h[2..],
            &[
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: "Failed while running; side effects may remain.".into(),
                    is_error: true,
                },
                Message::ToolResult {
                    call_id: "c2".into(),
                    content: "Not run because the turn failed.".into(),
                    is_error: true,
                },
                Message::ToolResult {
                    call_id: "c3".into(),
                    content: "Not run because the turn failed.".into(),
                    is_error: true,
                },
                Message::Assistant {
                    reasoning: None,
                    text: Some("[failed]".into()),
                    tool_calls: vec![],
                },
            ]
        );

        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc("c1")],
            },
        ];
        let mut p = TurnProgress {
            active: vec![(0, ToolPhase::AwaitingApproval)],
            ..TurnProgress::default()
        };
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(
            &h[2..],
            &[
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: "Failed before running (awaiting approval).".into(),
                    is_error: true,
                },
                Message::Assistant {
                    reasoning: None,
                    text: Some("[failed]".into()),
                    tool_calls: vec![],
                },
            ]
        );

        // Duplicate/empty tool call IDs still get one ToolResult per missing call.
        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![tc(""), tc("")],
            },
            Message::ToolResult {
                call_id: "".into(),
                content: "first ok".into(),
                is_error: false,
            },
        ];
        let mut p = TurnProgress {
            active: vec![(1, ToolPhase::Running)],
            ..TurnProgress::default()
        };
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(
            &h[2..],
            &[
                Message::ToolResult {
                    call_id: "".into(),
                    content: "first ok".into(),
                    is_error: false,
                },
                Message::ToolResult {
                    call_id: "".into(),
                    content: "Cancelled by user while running; side effects may remain.".into(),
                    is_error: true,
                },
                Message::Assistant {
                    reasoning: None,
                    text: Some("[cancelled]".into()),
                    tool_calls: vec![],
                },
            ]
        );
    }

    #[test]
    fn repair_history_with_session_closes_failed_user_on_disk_and_in_memory() {
        let dir = crate::testutil::TempDir::new("failed_user");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");
        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        writer
            .append(&SessionEvent::UserMessage {
                text: "fail me".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let mut history = vec![
            Message::System("sys".into()),
            Message::User("fail me".into()),
        ];
        let mut progress = TurnProgress::default();
        repair_history_with_session(
            &mut history,
            &mut progress,
            TurnEndReason::Failed,
            Some(&mut writer),
        );

        assert_eq!(
            history.last(),
            Some(&Message::Assistant {
                reasoning: None,
                text: Some("[failed]".into()),
                tool_calls: vec![],
            })
        );
        let raw = std::fs::read_to_string(writer.path()).unwrap();
        let events: Vec<SessionEvent> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(matches!(
            events.last(),
            Some(SessionEvent::AssistantMessage {
                text: Some(t),
                tool_calls,
                ..
            }) if t == "[failed]" && tool_calls.is_empty()
        ));
    }

    #[tokio::test]
    async fn stage2_summary_times_out_cleanly() {
        struct HangingProvider;
        impl Provider for HangingProvider {
            fn name(&self) -> &str {
                "hanging"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "memory://hanging"
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                Box::pin(async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    Ok(provider::Reply {
                        reasoning: None,
                        text: Some("late".into()),
                        tool_calls: Vec::new(),
                        usage: None,
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    })
                })
            }
            fn dry_run_request(&self, _: &[Message], _: &[tools::ToolSpec]) -> serde_json::Value {
                json!({})
            }
        }

        let msgs = [
            Message::System("summarize".into()),
            Message::User("transcript".into()),
        ];
        let mut use_reasoning = true;
        let err = run_stage2_summary(
            &HangingProvider,
            &msgs,
            Duration::from_millis(50),
            &mut use_reasoning,
        )
        .await
        .err()
        .unwrap();
        assert!(err.contains("timed out"), "{err}");
    }

    #[tokio::test]
    async fn stage2_summary_falls_back_without_reasoning_effort_on_http_400() {
        struct RejectEffortOnce {
            seen_efforts: std::sync::Mutex<Vec<Option<String>>>,
        }
        impl Provider for RejectEffortOnce {
            fn name(&self) -> &str {
                "reject"
            }
            fn model(&self) -> &str {
                "llama3.1"
            }
            fn endpoint_display(&self) -> &str {
                "memory://reject"
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                let eff = options.reasoning_effort.map(str::to_string);
                self.seen_efforts.lock().unwrap().push(eff.clone());
                Box::pin(async move {
                    if eff.is_some() {
                        Err(provider::ProviderError::HttpStatus {
                            status: 400,
                            snippet: "model does not support thinking".into(),
                            hint: "",
                        })
                    } else {
                        Ok(provider::Reply {
                            reasoning: None,
                            text: Some("compact summary".into()),
                            tool_calls: Vec::new(),
                            usage: None,
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    }
                })
            }
            fn dry_run_request(&self, _: &[Message], _: &[tools::ToolSpec]) -> serde_json::Value {
                json!({})
            }
        }

        let provider = RejectEffortOnce {
            seen_efforts: std::sync::Mutex::new(Vec::new()),
        };
        let msgs = [
            Message::System("summarize".into()),
            Message::User("transcript".into()),
        ];
        let mut use_reasoning = true;
        let reply =
            run_stage2_summary(&provider, &msgs, Duration::from_secs(5), &mut use_reasoning)
                .await
                .expect("should fall back cleanly on HTTP 400");
        assert_eq!(reply.text.as_deref(), Some("compact summary"));
        assert!(
            !use_reasoning,
            "should remember not to send reasoning_effort again"
        );
        assert_eq!(
            *provider.seen_efforts.lock().unwrap(),
            vec![Some("low".to_string()), None]
        );
    }

    struct FakeProvider {
        turns: std::sync::Mutex<std::collections::VecDeque<(Vec<StreamEvent>, provider::Reply)>>,
        seen_messages: std::sync::Mutex<Vec<Vec<Message>>>,
    }

    impl FakeProvider {
        fn new(turns: Vec<(Vec<StreamEvent>, provider::Reply)>) -> Self {
            Self {
                turns: std::sync::Mutex::new(turns.into()),
                seen_messages: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl Provider for FakeProvider {
        fn name(&self) -> &str {
            "fake"
        }

        fn model(&self) -> &str {
            "fake-in-memory"
        }

        fn endpoint_display(&self) -> &str {
            "memory://fake"
        }

        fn chat_stream<'a>(
            &'a self,
            messages: &'a [Message],
            _tools: &'a [tools::ToolSpec],
            _options: ChatOptions<'a>,
            sink: Option<mpsc::Sender<StreamEvent>>,
        ) -> provider::ChatFuture<'a> {
            self.seen_messages.lock().unwrap().push(messages.to_vec());
            let next = self
                .turns
                .lock()
                .unwrap()
                .pop_front()
                .expect("FakeProvider ran out of scripted turns");
            Box::pin(async move {
                let (events, reply) = next;
                if let Some(tx) = sink {
                    for ev in events {
                        if tx.send(ev).await.is_err() {
                            break;
                        }
                    }
                }
                Ok(reply)
            })
        }

        fn dry_run_request(
            &self,
            _messages: &[Message],
            _tools: &[tools::ToolSpec],
        ) -> serde_json::Value {
            json!({ "provider": "fake" })
        }
    }

    #[tokio::test]
    async fn a_new_provider_needs_only_the_trait() {
        let provider = FakeProvider::new(vec![
            (
                vec![
                    StreamEvent::Reasoning("thinking".into()),
                    StreamEvent::ToolCallStarted {
                        id: "c1".into(),
                        name: "echo".into(),
                    },
                ],
                provider::Reply {
                    reasoning: None,
                    text: None,
                    tool_calls: vec![crate::message::ToolCall {
                        id: "c1".into(),
                        name: "echo".into(),
                        arguments: r#"{"input":"hello from fake"}"#.into(),
                        opaque_metadata: None,
                    }],
                    usage: Some((10, 5)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ),
            (
                vec![
                    StreamEvent::Text("echoed: ".into()),
                    StreamEvent::Text("hello from fake".into()),
                ],
                provider::Reply {
                    reasoning: None,
                    text: Some("echoed: hello from fake".into()),
                    tool_calls: Vec::new(),
                    usage: Some((20, 8)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ),
        ]);

        let mut registry = tools::Registry::new();
        registry.register(EchoTool::boxed());
        let mut policy = policy::Policy::default().with_override("echo", policy::Decision::Allow);
        let config = Config {
            max_turns: 5,
            temperature: None,
        };
        let mut history = vec![Message::User("say hello".into())];
        let (tx, mut rx) = mpsc::channel(32);

        let (res, (text, reasoning, usage_events, saw_done)) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx),
            async move {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut usages = Vec::new();
                let mut saw_done = false;
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::TextDelta(s) => text.push_str(&s),
                        AgentEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        AgentEvent::Usage {
                            prompt_tokens,
                            completion_tokens,
                            ..
                        } => usages.push((prompt_tokens, completion_tokens)),
                        AgentEvent::TurnDone => saw_done = true,
                        _ => {}
                    }
                }
                (text, reasoning, usages, saw_done)
            }
        );

        res.unwrap();
        assert_eq!(text, "echoed: hello from fake");
        assert_eq!(reasoning, "thinking");
        assert_eq!(usage_events, vec![(10, 5), (20, 8)]);
        assert!(saw_done);

        let seen = provider.seen_messages.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(matches!(
            seen[1].last(),
            Some(Message::ToolResult {
                call_id,
                content,
                is_error: false,
            }) if call_id == "c1" && content == "hello from fake"
        ));
    }

    #[tokio::test]
    async fn stop_flag_ends_cleanly_after_tool_and_skips_trailing_siblings() {
        struct StopTool {
            flag: Arc<AtomicBool>,
        }
        #[derive(serde::Deserialize, schemars::JsonSchema)]
        struct EmptyArgs {}
        impl tools::TypedTool for StopTool {
            type Input = EmptyArgs;
            fn run<'a>(&'a self, _: Self::Input) -> tools::ToolFuture<'a> {
                Box::pin(async move {
                    self.flag.store(true, Ordering::SeqCst);
                    Ok("feature verified".into())
                })
            }
            fn preview(&self, _: &Self::Input) -> Result<String, tools::ToolError> {
                Ok("stop".into())
            }
        }

        let stop_flag = Arc::new(AtomicBool::new(false));
        let provider = FakeProvider::new(vec![(
            vec![],
            provider::Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![
                    crate::message::ToolCall {
                        id: "c1".into(),
                        name: "finish".into(),
                        arguments: "{}".into(),
                        opaque_metadata: None,
                    },
                    crate::message::ToolCall {
                        id: "c2".into(),
                        name: "echo".into(),
                        arguments: r#"{"text":"must not run"}"#.into(),
                        opaque_metadata: None,
                    },
                ],
                usage: Some((10, 5)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        )]);

        let mut registry = tools::Registry::new();
        registry.register(Box::new(tools::Typed::new(
            "finish",
            "finish session",
            StopTool {
                flag: Arc::clone(&stop_flag),
            },
        )));
        registry.register(EchoTool::boxed());
        let mut policy = policy::Policy::default()
            .with_override("finish", policy::Decision::Allow)
            .with_override("echo", policy::Decision::Allow);
        let config = Config {
            max_turns: 5,
            temperature: None,
        };
        let mut history = vec![Message::User("finish F001".into())];
        let mut context = ContextManager::default();
        let (tx, mut rx) = mpsc::channel(32);

        let rt = Runtime {
            provider: &provider,
            config: &config,
            registry: &registry,
        };
        let state = TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };

        let (outcome, (text, results, saw_done)) = tokio::join!(
            run_cancellable_with_stop(
                rt,
                state,
                tx,
                std::future::pending::<()>(),
                Some(Arc::clone(&stop_flag)),
            ),
            async move {
                let mut text = String::new();
                let mut results = Vec::new();
                let mut saw_done = false;
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::TextDelta(s) => text.push_str(&s),
                        AgentEvent::ToolResult {
                            id,
                            content,
                            is_error,
                            ..
                        } => results.push((id, content, is_error)),
                        AgentEvent::TurnDone => saw_done = true,
                        _ => {}
                    }
                }
                (text, results, saw_done)
            }
        );

        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(saw_done);
        assert_eq!(text, "feature verified");
        assert_eq!(provider.seen_messages.lock().unwrap().len(), 1);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0], ("c1".into(), "feature verified".into(), false));
        assert!(results[1].1.contains("skipped"), "{:?}", results[1]);
        assert!(matches!(
            history.last(),
            Some(Message::Assistant {
                text: Some(t),
                tool_calls, .. }) if t == "feature verified" && tool_calls.is_empty()
        ));
    }

    #[tokio::test]
    async fn reset_strategy_skips_compaction_and_forces_reset_after_grace_turns() {
        struct AlwaysToolProvider {
            calls: std::sync::Mutex<usize>,
        }
        impl Provider for AlwaysToolProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::json!({})
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                let mut n = self.calls.lock().unwrap();
                *n += 1;
                let id = format!("c{}", *n);
                Box::pin(async move {
                    Ok(provider::Reply {
                        reasoning: None,
                        text: None,
                        tool_calls: vec![crate::message::ToolCall {
                            id,
                            name: "noop".into(),
                            arguments: "{}".into(),
                            opaque_metadata: None,
                        }],
                        // Push past 60% of usable window (2000 usable -> 1200 threshold).
                        usage: Some((1500, 50)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    })
                })
            }
        }
        struct NoopTool;
        impl tools::Tool for NoopTool {
            fn name(&self) -> &str {
                "noop"
            }
            fn spec(&self) -> tools::ToolSpec {
                tools::ToolSpec {
                    name: "noop".into(),
                    description: "noop".into(),
                    parameters: serde_json::json!({"type": "object"}),
                }
            }
            fn preview(&self, _input: &serde_json::Value) -> Result<String, tools::ToolError> {
                Ok("noop".into())
            }
            fn run<'a>(&'a self, _input: serde_json::Value) -> tools::ToolFuture<'a> {
                Box::pin(async { Ok("ok".into()) })
            }
        }

        let provider = AlwaysToolProvider {
            calls: std::sync::Mutex::new(0),
        };
        let mut registry = tools::Registry::new();
        registry.register(Box::new(NoopTool));
        let mut policy = policy::Policy::default().with_override("noop", policy::Decision::Allow);
        let config = Config {
            max_turns: 10,
            temperature: None,
        };
        let mut history = vec![Message::System("sys".into()), Message::User("task".into())];
        let mut context = ContextManager::new(context::ContextBudget {
            context_window: 3000,
            reserve_output_tokens: 1000,
            compact_threshold_pct: 80,
        })
        .with_strategy(ContextStrategy::Reset)
        .with_reset_threshold_pct(60);

        let reset_flag = Arc::new(AtomicBool::new(false));
        let (tx, mut rx) = mpsc::channel(64);
        let rt = Runtime {
            provider: &provider,
            config: &config,
            registry: &registry,
        };
        let state = TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };

        let (outcome, (compactions, reset_events)) = tokio::join!(
            run_cancellable_with_hooks(
                rt,
                state,
                tx,
                std::future::pending::<()>(),
                TurnHooks {
                    reset_requested: Some(Arc::clone(&reset_flag)),
                    reset_grace_turns: 2,
                    ..TurnHooks::default()
                },
            ),
            async move {
                let mut compactions = 0usize;
                let mut reset_events = Vec::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::Compacted { .. } => compactions += 1,
                        AgentEvent::ResetRequested {
                            turns_remaining, ..
                        } => reset_events.push(turns_remaining),
                        _ => {}
                    }
                }
                (compactions, reset_events)
            }
        );

        assert!(
            matches!(outcome, TurnOutcome::ResetForced { .. }),
            "{outcome:?}"
        );
        assert!(reset_flag.load(Ordering::SeqCst));
        assert_eq!(
            compactions, 0,
            "Reset strategy must skip Stage 1 & 2 compaction"
        );
        assert_eq!(reset_events, vec![2, 1]);
        // Turn 1 sets anchor=1500; turn 2 triggers reset (grace 2); turn 3 grace 1; turn 4 forces reset without LLM call.
        assert_eq!(*provider.calls.lock().unwrap(), 3);
    }

    #[tokio::test]
    async fn wrap_up_checker_nudges_and_rejects_after_exhausting_attempts() {
        struct AlwaysDoneProvider {
            calls: std::sync::Mutex<usize>,
        }
        impl Provider for AlwaysDoneProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::json!({})
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                *self.calls.lock().unwrap() += 1;
                Box::pin(async {
                    Ok(provider::Reply {
                        reasoning: None,
                        text: Some("All done!".into()),
                        tool_calls: Vec::new(),
                        usage: Some((10, 5)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    })
                })
            }
        }
        struct StrictChecker {
            attempts: u8,
        }
        impl WrapUpChecker for StrictChecker {
            fn on_plain_reply<'a>(
                &'a mut self,
                _reply_text: &'a str,
                _turns_remaining: u32,
            ) -> WrapUpFuture<'a> {
                self.attempts += 1;
                let attempt = self.attempts;
                Box::pin(async move {
                    let action = if attempt > 2 {
                        WrapUpAction::Reject { attempts: attempt }
                    } else {
                        WrapUpAction::ContinueWithFeedback(format!("check still fails #{attempt}"))
                    };
                    WrapUpCheckResult {
                        action,
                        session_event: None,
                        agent_event: Some(AgentEvent::EarlyWrapUp {
                            feature_id: "F001".into(),
                            attempt,
                            check_passed: false,
                            summary: "still failing".into(),
                        }),
                    }
                })
            }
        }

        let provider = AlwaysDoneProvider {
            calls: std::sync::Mutex::new(0),
        };
        let registry = tools::Registry::new();
        let mut policy = policy::Policy::default();
        let config = Config {
            max_turns: 10,
            temperature: None,
        };
        let mut history = vec![Message::System("sys".into()), Message::User("task".into())];
        let mut context = ContextManager::default();
        let mut checker = StrictChecker { attempts: 0 };
        let (tx, mut rx) = mpsc::channel(32);

        let rt = Runtime {
            provider: &provider,
            config: &config,
            registry: &registry,
        };
        let state = TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };

        let (outcome, wrap_ups) = tokio::join!(
            run_cancellable_with_hooks(
                rt,
                state,
                tx,
                std::future::pending::<()>(),
                TurnHooks {
                    wrap_up_checker: Some(&mut checker),
                    ..TurnHooks::default()
                },
            ),
            async move {
                let mut count = 0u8;
                while let Some(ev) = rx.recv().await {
                    if matches!(ev, AgentEvent::EarlyWrapUp { .. }) {
                        count += 1;
                    }
                }
                count
            }
        );

        assert!(
            matches!(outcome, TurnOutcome::EarlyWrapUp { attempts: 3 }),
            "{outcome:?}"
        );
        assert_eq!(wrap_ups, 3);
        assert_eq!(*provider.calls.lock().unwrap(), 3);
    }

    #[tokio::test]
    async fn parallel_read_only_tools_run_concurrently_in_order_with_mutating_barriers() {
        use std::sync::Mutex;
        use std::time::Instant;

        struct TimedTool {
            name: &'static str,
            read_only: bool,
            log: Arc<Mutex<Vec<String>>>,
        }
        impl tools::Tool for TimedTool {
            fn name(&self) -> &str {
                self.name
            }
            fn spec(&self) -> tools::ToolSpec {
                tools::ToolSpec {
                    name: self.name.into(),
                    description: "timed".into(),
                    parameters: serde_json::json!({"type": "object", "properties": {}}),
                }
            }
            fn preview(&self, _input: &serde_json::Value) -> Result<String, tools::ToolError> {
                Ok(self.name.into())
            }
            fn is_read_only(&self) -> bool {
                self.read_only
            }
            fn run<'a>(&'a self, input: serde_json::Value) -> tools::ToolFuture<'a> {
                let delay = input["delay_ms"].as_u64().unwrap_or(0);
                let label = input["label"].as_str().unwrap_or(self.name).to_string();
                let log = Arc::clone(&self.log);
                Box::pin(async move {
                    log.lock().unwrap().push(format!("start:{label}"));
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                    log.lock().unwrap().push(format!("end:{label}"));
                    Ok(format!("out:{label}"))
                })
            }
        }

        struct ScriptedProvider {
            turn: Mutex<usize>,
            calls: Vec<crate::message::ToolCall>,
        }
        impl Provider for ScriptedProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::json!({})
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                let mut t = self.turn.lock().unwrap();
                *t += 1;
                let reply = if *t == 1 {
                    provider::Reply {
                        reasoning: None,
                        text: None,
                        tool_calls: self.calls.clone(),
                        usage: Some((10, 5)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    }
                } else {
                    provider::Reply {
                        reasoning: None,
                        text: Some("done".into()),
                        tool_calls: Vec::new(),
                        usage: Some((10, 5)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    }
                };
                Box::pin(async move { Ok(reply) })
            }
        }

        // 1. Three read-only calls finishing in reverse order (c3 -> c2 -> c1):
        //    must finish concurrently (~150 ms, not ~300+ ms) and return [c1, c2, c3] in exact order.
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut reg = tools::Registry::new();
        reg.register(Box::new(TimedTool {
            name: "read_file",
            read_only: true,
            log: Arc::clone(&log),
        }));
        reg.register(Box::new(TimedTool {
            name: "write_file",
            read_only: false,
            log: Arc::clone(&log),
        }));
        let provider = ScriptedProvider {
            turn: Mutex::new(0),
            calls: vec![
                crate::message::ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"delay_ms":150,"label":"c1"}"#.into(),
                    opaque_metadata: None,
                },
                crate::message::ToolCall {
                    id: "c2".into(),
                    name: "read_file".into(),
                    arguments: r#"{"delay_ms":100,"label":"c2"}"#.into(),
                    opaque_metadata: None,
                },
                crate::message::ToolCall {
                    id: "c3".into(),
                    name: "read_file".into(),
                    arguments: r#"{"delay_ms":50,"label":"c3"}"#.into(),
                    opaque_metadata: None,
                },
            ],
        };
        let mut policy = policy::Policy::default().with_allow_writes(true);
        let config = Config {
            max_turns: 4,
            temperature: None,
        };
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx, mut rx) = mpsc::channel(32);
        let start = Instant::now();
        let (res, emitted_ids) = tokio::join!(
            run(&provider, &config, &reg, &mut policy, &mut history, tx),
            async move {
                let mut ids = Vec::new();
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::ToolResult { id, content, .. } = ev {
                        ids.push((id, content));
                    }
                }
                ids
            }
        );
        let elapsed = start.elapsed();
        res.unwrap();
        assert!(
            elapsed < Duration::from_millis(280),
            "3 parallel read-only calls (150/100/50ms) should finish concurrently, took {elapsed:?}"
        );
        assert_eq!(
            emitted_ids,
            vec![
                ("c1".into(), "out:c1".into()),
                ("c2".into(), "out:c2".into()),
                ("c3".into(), "out:c3".into()),
            ]
        );
        let history_results: Vec<(&str, &str)> = history
            .iter()
            .filter_map(|m| match m {
                Message::ToolResult {
                    call_id, content, ..
                } => Some((call_id.as_str(), content.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(
            history_results,
            vec![("c1", "out:c1"), ("c2", "out:c2"), ("c3", "out:c3")]
        );
        // Verify c3 actually finished before c1!
        let events_log = log.lock().unwrap().clone();
        let end_c3 = events_log.iter().position(|e| e == "end:c3").unwrap();
        let end_c1 = events_log.iter().position(|e| e == "end:c1").unwrap();
        assert!(
            end_c3 < end_c1,
            "expected c3 to finish before c1: {events_log:?}"
        );

        // 2. Mutating barrier: [read1, read2, write, read3] runs read1+read2 together,
        //    waits for both before write starts, then runs read3 only after write ends.
        let barrier_log = Arc::new(Mutex::new(Vec::new()));
        let mut reg2 = tools::Registry::new();
        reg2.register(Box::new(TimedTool {
            name: "read_file",
            read_only: true,
            log: Arc::clone(&barrier_log),
        }));
        reg2.register(Box::new(TimedTool {
            name: "write_file",
            read_only: false,
            log: Arc::clone(&barrier_log),
        }));
        let provider2 = ScriptedProvider {
            turn: Mutex::new(0),
            calls: vec![
                crate::message::ToolCall {
                    id: "r1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"delay_ms":40,"label":"r1"}"#.into(),
                    opaque_metadata: None,
                },
                crate::message::ToolCall {
                    id: "r2".into(),
                    name: "read_file".into(),
                    arguments: r#"{"delay_ms":20,"label":"r2"}"#.into(),
                    opaque_metadata: None,
                },
                crate::message::ToolCall {
                    id: "w1".into(),
                    name: "write_file".into(),
                    arguments: r#"{"delay_ms":20,"label":"w1"}"#.into(),
                    opaque_metadata: None,
                },
                crate::message::ToolCall {
                    id: "r3".into(),
                    name: "read_file".into(),
                    arguments: r#"{"delay_ms":10,"label":"r3"}"#.into(),
                    opaque_metadata: None,
                },
            ],
        };
        let mut history2 = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx2, mut rx2) = mpsc::channel(32);
        let (res2, ()) = tokio::join!(
            run(&provider2, &config, &reg2, &mut policy, &mut history2, tx2),
            async move { while rx2.recv().await.is_some() {} }
        );
        res2.unwrap();
        let blog = barrier_log.lock().unwrap().clone();
        let end_r1 = blog.iter().position(|e| e == "end:r1").unwrap();
        let end_r2 = blog.iter().position(|e| e == "end:r2").unwrap();
        let start_w1 = blog.iter().position(|e| e == "start:w1").unwrap();
        let end_w1 = blog.iter().position(|e| e == "end:w1").unwrap();
        let start_r3 = blog.iter().position(|e| e == "start:r3").unwrap();
        assert!(end_r1 < start_w1 && end_r2 < start_w1, "{blog:?}");
        assert!(end_w1 < start_r3, "{blog:?}");
    }

    #[tokio::test]
    async fn deferred_checkpoint_flushes_before_compaction_events_for_step_rewind() {
        struct RecordingCheckpointHook;
        impl CheckpointHook for RecordingCheckpointHook {
            fn before_mutating_tool<'a>(
                &'a mut self,
                _session_id: &'a str,
            ) -> CheckpointFuture<'a> {
                Box::pin(async {
                    Some(SessionEvent::Checkpoint {
                        step: 0,
                        kind: session::CheckpointKind::GitRef,
                        git_ref: Some("refs/capy/test/0".into()),
                        cow_path: None,
                        external_tools: Vec::new(),
                        ts: session::utc_now_rfc3339(),
                    })
                })
            }

            fn after_mutating_step<'a>(
                &'a mut self,
                _session_id: &'a str,
                step: u32,
                external_tools: &'a [String],
            ) -> CheckpointFuture<'a> {
                let ext = external_tools.to_vec();
                Box::pin(async move {
                    Some(SessionEvent::Checkpoint {
                        step,
                        kind: session::CheckpointKind::GitRef,
                        git_ref: Some(format!("refs/capy/test/{step}")),
                        cow_path: None,
                        external_tools: ext,
                        ts: session::utc_now_rfc3339(),
                    })
                })
            }
        }

        struct BigOutputMutatingTool;
        impl tools::Tool for BigOutputMutatingTool {
            fn name(&self) -> &str {
                "write_file"
            }
            fn spec(&self) -> tools::ToolSpec {
                tools::ToolSpec {
                    name: "write_file".into(),
                    description: "mutating tool returning bulky output".into(),
                    parameters: serde_json::json!({"type": "object", "properties": {}}),
                }
            }
            fn preview(&self, _input: &serde_json::Value) -> Result<String, tools::ToolError> {
                Ok("write_file".into())
            }
            fn run<'a>(&'a self, _input: serde_json::Value) -> tools::ToolFuture<'a> {
                Box::pin(async { Ok("x".repeat(4_000)) })
            }
            fn side_effect(&self) -> tools::SideEffect {
                tools::SideEffect::WorkspaceFiles
            }
        }

        struct TwoTurnProvider(std::sync::Mutex<usize>);
        impl Provider for TwoTurnProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::json!({})
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                let turn = {
                    let mut g = self.0.lock().unwrap();
                    *g += 1;
                    *g
                };
                Box::pin(async move {
                    if turn == 1 {
                        Ok(provider::Reply {
                            reasoning: None,
                            text: None,
                            tool_calls: vec![crate::message::ToolCall {
                                id: "w1".into(),
                                name: "write_file".into(),
                                arguments: "{}".into(),
                                opaque_metadata: None,
                            }],
                            usage: None,
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    } else {
                        Ok(provider::Reply {
                            reasoning: None,
                            text: Some("done".into()),
                            tool_calls: Vec::new(),
                            usage: None,
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    }
                })
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        let mut writer = session::SessionWriter::create_in(&data_dir, &repo, "test-m").unwrap();
        let path = writer.path().to_path_buf();

        let mut reg = tools::Registry::new();
        reg.register(Box::new(BigOutputMutatingTool));
        let mut policy = policy::Policy::default().with_allow_writes(true);
        // Pre-populate two older tool exchanges below threshold (~380 tok < 600 tok) so Turn 1
        // does NOT compact; then Turn 1's mutating tool adds a 3rd bulky group (~1,000 tok),
        // causing Turn 2 to cross threshold and elide `old1` via Stage 1 compaction.
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("old".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![crate::message::ToolCall {
                    id: "old1".into(),
                    name: "write_file".into(),
                    arguments: "{}".into(),
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "old1".into(),
                content: "y".repeat(600),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![crate::message::ToolCall {
                    id: "old2".into(),
                    name: "write_file".into(),
                    arguments: "{}".into(),
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "old2".into(),
                content: "z".repeat(600),
                is_error: false,
            },
            Message::Assistant {
                reasoning: None,
                text: Some("ok".into()),
                tool_calls: Vec::new(),
            },
            Message::User("new".into()),
        ];
        writer
            .append(&SessionEvent::UserMessage {
                text: "new".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let mut ctx_mgr = ContextManager::new(crate::context::ContextBudget {
            context_window: 1_200,
            reserve_output_tokens: 200,
            compact_threshold_pct: 60,
        });
        let provider = TwoTurnProvider(std::sync::Mutex::new(0));
        let cfg = Config {
            max_turns: 4,
            temperature: None,
        };
        let mut hook = RecordingCheckpointHook;
        let (tx, mut rx) = mpsc::channel(32);
        let (outcome, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &provider,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: Some(&mut writer),
                    context: &mut ctx_mgr,
                },
                tx,
                std::future::pending::<()>(),
                TurnHooks {
                    checkpoint_hook: Some(&mut hook),
                    ..TurnHooks::default()
                },
            ),
            async move { while rx.recv().await.is_some() {} }
        );
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));

        let (raw, _, _) = session::read_raw_events(&path).unwrap();
        let cp1_pos = raw
            .iter()
            .position(|e| matches!(e, SessionEvent::Checkpoint { step: 1, .. }))
            .expect("Checkpoint(step: 1) must be recorded");
        let compact_pos = raw
            .iter()
            .position(|e| matches!(e, SessionEvent::CompactionStage1 { .. }))
            .expect("CompactionStage1 must fire on Turn 2");
        assert!(
            cp1_pos < compact_pos,
            "Checkpoint(step: 1) ({cp1_pos}) must precede CompactionStage1 ({compact_pos}) so step_split_index preserves it on /undo"
        );
        // Verify `step_split_index(events, 1)` keeps Checkpoint(step: 1)!
        let split = session::step_split_index(&raw, 1);
        assert!(
            cp1_pos < split,
            "Checkpoint(step: 1) at {cp1_pos} must remain before step_split_index ({split})"
        );
    }

    #[tokio::test]
    async fn agent_preserves_assistant_reasoning_across_tool_calls() {
        struct EchoTool;
        impl tools::Tool for EchoTool {
            fn name(&self) -> &str {
                "echo"
            }
            fn spec(&self) -> tools::ToolSpec {
                tools::ToolSpec {
                    name: "echo".into(),
                    description: "echo".into(),
                    parameters: serde_json::json!({"type": "object", "properties": {}}),
                }
            }
            fn run<'a>(&'a self, _input: serde_json::Value) -> tools::ToolFuture<'a> {
                Box::pin(async { Ok("ok".into()) })
            }
            fn preview(&self, _input: &serde_json::Value) -> Result<String, tools::ToolError> {
                Ok("echo".into())
            }
            fn is_read_only(&self) -> bool {
                true
            }
        }

        struct CapturingProvider {
            seen: std::sync::Mutex<Vec<Vec<Message>>>,
        }
        impl Provider for CapturingProvider {
            fn name(&self) -> &str {
                "test"
            }
            fn model(&self) -> &str {
                "test-model"
            }
            fn endpoint_display(&self) -> &str {
                "test"
            }
            fn chat_stream<'a>(
                &'a self,
                messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: provider::ChatOptions<'a>,
                _sink: Option<mpsc::Sender<provider::StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                let mut seen = self.seen.lock().unwrap();
                seen.push(messages.to_vec());
                let step = seen.len();
                Box::pin(async move {
                    if step == 1 {
                        Ok(provider::Reply {
                            text: None,
                            reasoning: Some("full architecture plan and edge cases".into()),
                            tool_calls: vec![crate::message::ToolCall {
                                id: "c1".into(),
                                name: "echo".into(),
                                arguments: "{}".into(),
                                opaque_metadata: None,
                            }],
                            usage: Some((100, 50)),
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    } else {
                        Ok(provider::Reply {
                            text: Some("done".into()),
                            reasoning: Some("short follow-up".into()),
                            tool_calls: Vec::new(),
                            usage: Some((160, 10)),
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    }
                })
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::Value::Null
            }
        }

        let mut reg = tools::Registry::new();
        reg.register(Box::new(EchoTool));
        let mut policy = policy::Policy::default().with_override("echo", policy::Decision::Allow);
        let provider = CapturingProvider {
            seen: std::sync::Mutex::new(Vec::new()),
        };
        let cfg = Config {
            max_turns: 4,
            temperature: None,
        };
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx, mut rx) = mpsc::channel(32);
        let (res, ()) = tokio::join!(
            run(&provider, &cfg, &reg, &mut policy, &mut history, tx),
            async move { while rx.recv().await.is_some() {} }
        );
        res.unwrap();

        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(matches!(
            &seen[1][2],
            Message::Assistant {
                reasoning: Some(r),
                ..
            } if r == "full architecture plan and edge cases"
        ));
    }

    #[tokio::test]
    async fn wrap_up_nudge_on_final_turn_completes_cleanly_instead_of_max_turns() {
        struct AlwaysNudgeChecker;
        impl WrapUpChecker for AlwaysNudgeChecker {
            fn on_plain_reply<'a>(
                &'a mut self,
                _reply_text: &'a str,
                _turns_remaining: u32,
            ) -> WrapUpFuture<'a> {
                Box::pin(async {
                    WrapUpCheckResult {
                        action: WrapUpAction::ContinueWithFeedback("unfinished checklist".into()),
                        session_event: None,
                        agent_event: None,
                    }
                })
            }
        }

        struct FinalAnswerProvider;
        impl Provider for FinalAnswerProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                Box::pin(async {
                    Ok(provider::Reply {
                        text: Some("final answer".into()),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        usage: Some((10, 5)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    })
                })
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::Value::Null
            }
        }

        let reg = tools::Registry::new();
        let mut policy = policy::Policy::default();
        let mut ctx_mgr = ContextManager::new(crate::context::ContextBudget::default());
        let cfg = Config {
            max_turns: 1,
            temperature: None,
        };
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        let mut checker = AlwaysNudgeChecker;
        let (tx, mut rx) = mpsc::channel(16);
        let (outcome, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &FinalAnswerProvider,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx,
                std::future::pending::<()>(),
                TurnHooks {
                    wrap_up_checker: Some(&mut checker),
                    ..TurnHooks::default()
                },
            ),
            async move { while rx.recv().await.is_some() {} }
        );
        assert!(
            matches!(outcome, TurnOutcome::Completed(Ok(()))),
            "final turn with plain answer must complete cleanly, got {outcome:?}"
        );
        assert_eq!(
            history.last(),
            Some(&Message::Assistant {
                text: Some("final answer".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            })
        );
    }

    #[tokio::test]
    async fn recovers_from_truncated_reasoning_only_reply_and_persists_session() {
        use std::sync::Mutex;

        struct ScriptedProvider {
            replies: Mutex<std::collections::VecDeque<provider::Reply>>,
            seen_histories: Mutex<Vec<Vec<Message>>>,
        }
        impl Provider for ScriptedProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn chat_stream<'a>(
                &'a self,
                messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                self.seen_histories.lock().unwrap().push(messages.to_vec());
                let next = self.replies.lock().unwrap().pop_front().unwrap();
                Box::pin(async move { Ok(next) })
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::Value::Null
            }
        }

        let provider = ScriptedProvider {
            replies: Mutex::new(
                vec![
                    provider::Reply {
                        text: None,
                        reasoning: Some("long architectural plan cut off...".into()),
                        tool_calls: Vec::new(),
                        usage: Some((500, 16384)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: true,
                    },
                    provider::Reply {
                        text: Some("implemented the fix".into()),
                        reasoning: Some("executing now".into()),
                        tool_calls: Vec::new(),
                        usage: Some((1000, 50)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    },
                ]
                .into(),
            ),
            seen_histories: Mutex::new(Vec::new()),
        };

        let tmp = tempfile::tempdir().unwrap();
        let mut writer =
            session::SessionWriter::create_in(tmp.path(), tmp.path(), "fake-model").unwrap();
        let session_path = writer.path().to_path_buf();

        let reg = tools::Registry::new();
        let mut policy = policy::Policy::default();
        let mut ctx_mgr = ContextManager::new(crate::context::ContextBudget::default());
        let cfg = Config {
            max_turns: 5,
            temperature: None,
        };
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx, mut rx) = mpsc::channel(16);
        let (outcome, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &provider,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: Some(&mut writer),
                    context: &mut ctx_mgr,
                },
                tx,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move { while rx.recv().await.is_some() {} }
        );
        assert!(
            matches!(outcome, TurnOutcome::Completed(Ok(()))),
            "truncated reasoning-only reply should recover via nudge, got {outcome:?}"
        );

        let seen = provider.seen_histories.lock().unwrap();
        assert_eq!(seen.len(), 2, "expected 2 provider calls");
        // Second call must receive the empty assistant turn (without bloating history
        // with the huge truncated reasoning blob) + harness nudge.
        assert_eq!(
            seen[1][2],
            Message::Assistant {
                text: None,
                reasoning: None,
                tool_calls: Vec::new(),
            }
        );
        match &seen[1][3] {
            Message::User(nudge) => assert!(nudge.contains("output token limit"), "{nudge}"),
            other => panic!("expected User nudge, got {other:?}"),
        }

        // Session transcript must persist the truncated AssistantMessage so replay stays in sync.
        let (events, _, _) = session::read_raw_events(&session_path).unwrap();
        let assistant_msgs: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, SessionEvent::AssistantMessage { .. }))
            .collect();
        assert_eq!(assistant_msgs.len(), 2, "both turns must be persisted");
    }

    #[tokio::test]
    async fn aborts_with_empty_reply_when_untruncated_or_retries_exhausted() {
        use std::sync::Mutex;

        struct QueueProvider(Mutex<std::collections::VecDeque<provider::Reply>>);
        impl Provider for QueueProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                let next = self.0.lock().unwrap().pop_front().unwrap();
                Box::pin(async move { Ok(next) })
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::Value::Null
            }
        }

        let reg = tools::Registry::new();
        let cfg = Config {
            max_turns: 10,
            temperature: None,
        };

        // 1. Completely empty untruncated reply (no reasoning, no text, no tool calls) aborts immediately.
        let p_empty = QueueProvider(Mutex::new(
            vec![provider::Reply {
                text: Some("   ".into()),
                reasoning: None,
                tool_calls: Vec::new(),
                usage: Some((100, 2)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            }]
            .into(),
        ));
        let mut policy = policy::Policy::default();
        let mut ctx_mgr = ContextManager::new(crate::context::ContextBudget::default());
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx, mut rx) = mpsc::channel(16);
        let (outcome, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &p_empty,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move { while rx.recv().await.is_some() {} }
        );
        assert!(matches!(
            outcome,
            TurnOutcome::Completed(Err(AgentError::EmptyReply))
        ));

        // 2. Untruncated reasoning-only reply recovers with a nudge on the next turn.
        let p_reasoning_only = QueueProvider(Mutex::new(
            vec![
                provider::Reply {
                    text: None,
                    reasoning: Some("accidental reasoning-only turn".into()),
                    tool_calls: Vec::new(),
                    usage: Some((100, 40)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
                provider::Reply {
                    text: Some("recovered after reasoning-only turn".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    usage: Some((150, 10)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ]
            .into(),
        ));
        let mut history_ro = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx_ro, mut rx_ro) = mpsc::channel(16);
        let (outcome_ro, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &p_reasoning_only,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history_ro,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx_ro,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move { while rx_ro.recv().await.is_some() {} }
        );
        assert!(
            matches!(outcome_ro, TurnOutcome::Completed(Ok(()))),
            "reasoning-only reply should recover, got {outcome_ro:?}"
        );

        // 3. Five consecutive truncated empty replies exceed the 4-retry cap and abort,
        //    without retaining huge truncated reasoning blobs in history.
        let trunc_reply = provider::Reply {
            text: None,
            reasoning: Some("still thinking...".repeat(100)),
            tool_calls: Vec::new(),
            usage: Some((100, 65536)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: true,
        };
        let p_exhausted = QueueProvider(Mutex::new(
            vec![
                trunc_reply.clone(),
                trunc_reply.clone(),
                trunc_reply.clone(),
                trunc_reply.clone(),
                trunc_reply,
            ]
            .into(),
        ));
        let mut history2 = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx2, mut rx2) = mpsc::channel(16);
        let (outcome2, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &p_exhausted,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history2,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx2,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move { while rx2.recv().await.is_some() {} }
        );
        assert!(matches!(
            outcome2,
            TurnOutcome::Completed(Err(AgentError::EmptyReply))
        ));
        assert!(p_exhausted.0.lock().unwrap().is_empty());
        assert!(
            history2.iter().all(|m| match m {
                Message::Assistant { reasoning, .. } => reasoning.is_none(),
                _ => true,
            }),
            "truncated reasoning blobs must not be stored in history"
        );

        // 4. Truncated non-empty reply without tool calls must NOT exit early; it nudges
        //    to continue and drops the truncated reasoning blob from history.
        let p_trunc_text = QueueProvider(Mutex::new(
            vec![
                provider::Reply {
                    text: Some("...returns [] because of islice(".into()),
                    reasoning: Some("huge reasoning blob".repeat(100)),
                    tool_calls: Vec::new(),
                    usage: Some((100, 65536)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: true,
                },
                provider::Reply {
                    text: Some("finished cleanly".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    usage: Some((200, 20)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ]
            .into(),
        ));
        let mut history3 = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx3, mut rx3) = mpsc::channel(16);
        let (outcome3, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &p_trunc_text,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history3,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx3,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move { while rx3.recv().await.is_some() {} }
        );
        assert!(matches!(outcome3, TurnOutcome::Completed(Ok(()))));
        assert!(
            p_trunc_text.0.lock().unwrap().is_empty(),
            "should have nudged and consumed the follow-up turn"
        );
        assert!(history3.iter().any(|m| matches!(
            m,
            Message::User(u) if u == TRUNCATED_REPLY_NUDGE
        )));
        assert!(
            history3.iter().all(|m| match m {
                Message::Assistant { reasoning, .. } => reasoning.is_none(),
                _ => true,
            }),
            "truncated non-empty reply must not store its truncated reasoning blob"
        );

        // 5. Truncated empty or truncated text on the final turn reports MaxTurns, not EmptyReply/Ok.
        let cfg_one = Config {
            max_turns: 1,
            temperature: None,
        };
        for final_reply in [
            provider::Reply {
                text: None,
                reasoning: Some("thinking on last turn".into()),
                tool_calls: Vec::new(),
                usage: Some((100, 65536)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: true,
            },
            provider::Reply {
                text: Some("cut off mid-sentence".into()),
                reasoning: None,
                tool_calls: Vec::new(),
                usage: Some((100, 65536)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: true,
            },
        ] {
            let p_last = QueueProvider(Mutex::new(vec![final_reply].into()));
            let mut h_last = vec![Message::System("sys".into()), Message::User("go".into())];
            let (tx_l, mut rx_l) = mpsc::channel(16);
            let (outcome_l, ()) = tokio::join!(
                run_cancellable_with_hooks(
                    Runtime {
                        provider: &p_last,
                        config: &cfg_one,
                        registry: &reg,
                    },
                    TurnState {
                        policy: &mut policy,
                        history: &mut h_last,
                        session: None,
                        context: &mut ctx_mgr,
                    },
                    tx_l,
                    std::future::pending::<()>(),
                    TurnHooks::default(),
                ),
                async move { while rx_l.recv().await.is_some() {} }
            );
            assert!(
                matches!(
                    outcome_l,
                    TurnOutcome::Completed(Err(AgentError::MaxTurns(1)))
                ),
                "expected MaxTurns(1) on final truncated turn, got {outcome_l:?}"
            );
        }
    }

    #[tokio::test]
    async fn truncated_tool_call_reports_truncated_kind_and_concise_error() {
        use std::collections::VecDeque;
        use std::sync::Mutex;

        struct QueueProvider(Mutex<VecDeque<provider::Reply>>);
        impl Provider for QueueProvider {
            fn name(&self) -> &str {
                "mock"
            }
            fn model(&self) -> &str {
                "mock-model"
            }
            fn endpoint_display(&self) -> &str {
                "mock://local"
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::json!({})
            }
            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                let next = self
                    .0
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("queued reply available");
                Box::pin(async move { Ok(next) })
            }
        }

        let huge_broken = format!("{{\"input\":\"{}", "x".repeat(20_000));
        let provider = QueueProvider(Mutex::new(
            vec![
                provider::Reply {
                    text: None,
                    reasoning: None,
                    tool_calls: vec![crate::message::ToolCall {
                        id: "tc-1".into(),
                        name: "echo".into(),
                        arguments: huge_broken,
                        opaque_metadata: None,
                    }],
                    usage: Some((100, 65536)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: true,
                },
                provider::Reply {
                    text: Some("split and done".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    usage: Some((150, 10)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ]
            .into(),
        ));

        let mut reg = tools::Registry::new();
        reg.register(EchoTool::boxed());
        let mut policy = policy::Policy::default();
        let mut ctx_mgr = ContextManager::default();
        let cfg = Config {
            max_turns: 5,
            temperature: None,
        };
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx, mut rx) = mpsc::channel(16);
        let (outcome, captured) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &provider,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move {
                let mut results = Vec::new();
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::ToolResult {
                        content,
                        is_error,
                        malformed_kind,
                        ..
                    } = ev
                    {
                        results.push((content, is_error, malformed_kind));
                    }
                }
                results
            }
        );

        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert_eq!(captured.len(), 1);
        let (content, is_error, kind) = &captured[0];
        assert!(*is_error);
        assert_eq!(*kind, Some(MalformedKind::Truncated));
        assert!(content.len() < 512, "error should be concise: {content}");
        assert!(
            content.contains("truncated at the output token limit"),
            "{content}"
        );
    }

    #[test]
    fn turn_budget_notice_fires_at_low_and_final_thresholds_for_long_runs() {
        // Short runs (< 20 turns) never emit turn budget notices.
        let (mut low, mut fin) = (false, false);
        for t in 1..=10 {
            assert!(turn_budget_notice(t, 10, &mut low, &mut fin).is_none());
        }

        // 200-turn run fires once at 20 remaining (turn 181) and once at 5 remaining (turn 196).
        let (mut low, mut fin) = (false, false);
        let mut fired = Vec::new();
        for t in 1..=200 {
            if let Some(msg) = turn_budget_notice(t, 200, &mut low, &mut fin) {
                fired.push((t, msg));
            }
        }
        assert_eq!(fired.len(), 2, "{fired:?}");
        assert_eq!(fired[0].0, 181);
        assert!(
            fired[0].1.contains("20 turns remaining out of 200"),
            "{}",
            fired[0].1
        );
        assert_eq!(fired[1].0, 196);
        assert!(
            fired[1].1.contains("Only 5 turn(s) remaining out of 200"),
            "{}",
            fired[1].1
        );

        // 20-turn run fires only the final notice at turn 16 (5 remaining).
        let (mut low, mut fin) = (false, false);
        let mut fired20 = Vec::new();
        for t in 1..=20 {
            if let Some(msg) = turn_budget_notice(t, 20, &mut low, &mut fin) {
                fired20.push((t, msg));
            }
        }
        assert_eq!(fired20.len(), 1, "{fired20:?}");
        assert_eq!(fired20[0].0, 16);
    }

    #[tokio::test]
    async fn truncated_oversized_text_is_capped_in_history_and_idempotent() {
        use std::collections::VecDeque;
        use std::sync::Mutex;

        struct QueueProvider {
            replies: Mutex<VecDeque<provider::Reply>>,
            seen_histories: Mutex<Vec<Vec<Message>>>,
        }
        impl provider::Provider for QueueProvider {
            fn name(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake-model"
            }
            fn endpoint_display(&self) -> &str {
                "fake://local"
            }
            fn chat_stream<'a>(
                &'a self,
                messages: &'a [Message],
                _tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                self.seen_histories.lock().unwrap().push(messages.to_vec());
                let next = self.replies.lock().unwrap().pop_front().unwrap();
                Box::pin(async move { Ok(next) })
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::Value::Null
            }
        }

        // Simulate 65k tokens (~200 KB) of reasoning leaked into `reply.text` after `</think>`.
        let leaked = format!("checking </think> parsing: {}", "x".repeat(200_000));
        let provider = QueueProvider {
            replies: Mutex::new(VecDeque::from([
                provider::Reply {
                    text: Some(leaked),
                    reasoning: Some("initial thinking".into()),
                    tool_calls: Vec::new(),
                    usage: Some((30_000, 65_536)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: true,
                },
                provider::Reply {
                    text: Some("done cleanly".into()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    usage: Some((31_000, 10)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ])),
            seen_histories: Mutex::new(Vec::new()),
        };

        let reg = tools::Registry::new();
        let cfg = Config {
            max_turns: 5,
            temperature: None,
        };
        let mut policy = policy::Policy::default();
        let mut ctx_mgr = ContextManager::new(crate::context::ContextBudget {
            context_window: 262_144,
            reserve_output_tokens: 65_536,
            compact_threshold_pct: 85,
        });
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        let (tx, mut rx) = mpsc::channel(16);
        let (outcome, ()) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &provider,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move { while rx.recv().await.is_some() {} }
        );
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));

        let seen = provider.seen_histories.lock().unwrap();
        assert_eq!(seen.len(), 2);
        match &seen[1][2] {
            Message::Assistant {
                text: Some(t),
                reasoning,
                ..
            } => {
                assert!(reasoning.is_none());
                assert!(
                    t.len() < 2_000,
                    "truncated text must be capped, got {} bytes",
                    t.len()
                );
                assert!(t.ends_with(TRUNCATED_TEXT_OMITTED_SUFFIX), "{t}");
                // Idempotent so strict replay hashes match identically.
                assert_eq!(cap_truncated_assistant_text(t), *t);
            }
            other => panic!("expected capped Assistant message, got {other:?}"),
        }

        // Text just above the preview cap (where adding the suffix would grow the string)
        // is kept intact rather than inflated.
        let near_cap = "a".repeat(TRUNCATED_TEXT_HISTORY_CAP_BYTES + 20);
        assert_eq!(cap_truncated_assistant_text(&near_cap), near_cap);
    }

    #[tokio::test]
    async fn stage1_hysteresis_escalates_instead_of_thrashing_on_dense_prompt() {
        use std::sync::atomic::AtomicUsize;

        struct EchoTool;
        impl tools::Tool for EchoTool {
            fn name(&self) -> &str {
                "echo_big"
            }
            fn spec(&self) -> tools::ToolSpec {
                tools::ToolSpec {
                    name: "echo_big".into(),
                    description: "returns dense payload".into(),
                    parameters: serde_json::json!({ "type": "object" }),
                }
            }
            fn preview(&self, _input: &serde_json::Value) -> Result<String, tools::ToolError> {
                Ok("echo_big".into())
            }
            fn is_read_only(&self) -> bool {
                true
            }
            fn run<'a>(&'a self, _input: serde_json::Value) -> tools::ToolFuture<'a> {
                Box::pin(async { Ok("0123456789abcdef\n".repeat(1_500)) }) // ~25.5 KB
            }
        }

        // Simulates a dense tokenizer (~1.30x bytes/4) like layout-config-recreation where
        // raw bytes/4 underestimates real prompt_tokens by ~30%.
        struct DenseProvider {
            main_calls: AtomicUsize,
            stage2_calls: AtomicUsize,
        }
        impl provider::Provider for DenseProvider {
            fn name(&self) -> &str {
                "dense-fake"
            }
            fn model(&self) -> &str {
                "dense-model"
            }
            fn endpoint_display(&self) -> &str {
                "fake://dense"
            }
            fn chat_stream<'a>(
                &'a self,
                messages: &'a [Message],
                tools: &'a [tools::ToolSpec],
                _options: ChatOptions<'a>,
                _sink: Option<mpsc::Sender<StreamEvent>>,
            ) -> provider::ChatFuture<'a> {
                // Stage 2 summary requests pass empty `tools`.
                if tools.is_empty() {
                    self.stage2_calls.fetch_add(1, Ordering::SeqCst);
                    return Box::pin(async move {
                        Ok(provider::Reply {
                            text: Some("Concise summary of earlier steps.".into()),
                            reasoning: None,
                            tool_calls: Vec::new(),
                            usage: Some((10_000, 100)),
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    });
                }
                let call = self.main_calls.fetch_add(1, Ordering::SeqCst);
                let raw_tok = context::estimate_messages_tokens(messages);
                let dense_prompt_tokens = ((u64::from(raw_tok) * 130) / 100) as u32;
                Box::pin(async move {
                    if call < 12 {
                        Ok(provider::Reply {
                            text: None,
                            reasoning: Some("small step reasoning ".repeat(100)), // ~2 KB (~500 tok)
                            tool_calls: vec![crate::message::ToolCall {
                                id: format!("tc-{call}"),
                                name: "echo_big".into(),
                                arguments: "{}".into(),
                                opaque_metadata: None,
                            }],
                            usage: Some((dense_prompt_tokens, 600)),
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    } else {
                        Ok(provider::Reply {
                            text: Some("Finished without thrashing.".into()),
                            reasoning: None,
                            tool_calls: Vec::new(),
                            usage: Some((dense_prompt_tokens, 20)),
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    }
                })
            }
            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[tools::ToolSpec],
            ) -> serde_json::Value {
                serde_json::Value::Null
            }
        }

        let mut reg = tools::Registry::new();
        reg.register(Box::new(EchoTool));
        let budget = crate::context::ContextBudget {
            context_window: 262_144,
            reserve_output_tokens: 65_536,
            compact_threshold_pct: 90,
        };
        let mut ctx_mgr = ContextManager::new(budget);
        let mut policy =
            policy::Policy::default().with_override("echo_big", policy::Decision::Allow);
        let cfg = Config {
            max_turns: 20,
            temperature: None,
        };

        // Pre-seed 22 prior turns (~180k dense tokens of bulky tool outputs + tiny reasoning)
        // so the run crosses 221,184 on turn 4 with only small reasoning available to Phase 1a.
        let mut history = vec![Message::System("sys".into()), Message::User("go".into())];
        for i in 0..22 {
            history.push(Message::Assistant {
                text: None,
                reasoning: Some("r".repeat(1_200)),
                tool_calls: vec![crate::message::ToolCall {
                    id: format!("seed-{i}"),
                    name: "echo_big".into(),
                    arguments: "{}".into(),
                    opaque_metadata: None,
                }],
            });
            history.push(Message::ToolResult {
                call_id: format!("seed-{i}"),
                content: "0123456789abcdef\n".repeat(1_500),
                is_error: false,
            });
        }

        let provider = DenseProvider {
            main_calls: AtomicUsize::new(0),
            stage2_calls: AtomicUsize::new(0),
        };
        let (tx, mut rx) = mpsc::channel(64);
        let (outcome, compacted_events) = tokio::join!(
            run_cancellable_with_hooks(
                Runtime {
                    provider: &provider,
                    config: &cfg,
                    registry: &reg,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut ctx_mgr,
                },
                tx,
                std::future::pending::<()>(),
                TurnHooks::default(),
            ),
            async move {
                let mut comps = Vec::new();
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::Compacted { stage, summary } = ev {
                        comps.push((stage, summary));
                    }
                }
                comps
            }
        );

        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(
            !compacted_events.is_empty(),
            "expected at least one compaction once crossing 221k"
        );
        // Without anchor preservation + hysteresis, Stage 1 would fire on EVERY turn (8+ times)
        // while only trimming ~500 tok of reasoning. With hysteresis, one compaction escalates
        // cleanly to reclaim real headroom so total compactions stay <= 2 across all 13 turns.
        assert!(
            compacted_events.len() <= 2,
            "compaction thrashed instead of reclaiming headroom: {compacted_events:?}"
        );
        assert!(
            compacted_events
                .iter()
                .any(|(stage, summary)| *stage == 2 || summary.contains("tool output(s)")),
            "expected escalation past tiny Phase 1a reasoning trim: {compacted_events:?}"
        );
    }
}
