use crate::context::{self, ContextManager};
use crate::message::Message;
use crate::policy;
use crate::provider::{self, ChatOptions, Provider, StreamEvent};
use crate::session::{self, SessionEvent, SessionWriter};
use crate::tools;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

const STAGE2_REASONING_EFFORT: &str = "low";
const STAGE2_TIMEOUT: Duration = Duration::from_secs(120);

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    Approve,
    ApproveSession,
    Decline,
    Cancel,
}

#[derive(Debug)]
pub enum AgentEvent {
    TextDelta(String),
    ReasoningDelta(String),
    Usage {
        prompt_tokens: u32,
        completion_tokens: u32,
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
        #[allow(dead_code)]
        tool: String,
        preview: String,
        allow_session: bool,
        respond: oneshot::Sender<ApprovalDecision>,
    },
    ToolResult {
        #[allow(dead_code)]
        id: String,
        #[allow(dead_code)]
        name: String,
        content: String,
        #[allow(dead_code)]
        is_error: bool,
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
    active: Option<(usize, ToolPhase)>, // (tool_call index, phase)
}

#[derive(Debug)]
pub enum TurnOutcome {
    Completed(Result<(), AgentError>),
    Cancelled,
}

// Settings for one run, fixed before it starts.
pub struct Config {
    pub max_turns: u32,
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
    mut state: TurnState<'_>,
    events: mpsc::Sender<AgentEvent>,
    cancel: F,
) -> TurnOutcome
where
    F: std::future::Future,
{
    let mut progress = TurnProgress::default();
    let outcome = tokio::select! {
        biased;
        _ = cancel => TurnOutcome::Cancelled,
        res = run_inner(rt, &mut state, &mut progress, events) => res,
    };
    let reason = match &outcome {
        TurnOutcome::Cancelled => TurnEndReason::Cancelled,
        // Also run on Completed(Ok(())) so an early stop (closed event receiver)
        // still repairs dangling messages; a cleanly finished turn is untouched.
        TurnOutcome::Completed(_) => TurnEndReason::Failed,
    };
    repair_history_with_session(
        state.history,
        &mut progress,
        reason,
        state.session.as_deref_mut(),
    );
    outcome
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
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            });
            history.push(Message::Assistant {
                text: Some("[interrupted]".into()),
                tool_calls: Vec::new(),
            });
            warnings.push("closed interrupted tool turn before resuming".into());
        }
        Some(Message::User(_)) => {
            events.push(SessionEvent::AssistantMessage {
                text: Some("[interrupted]".into()),
                tool_calls: Vec::new(),
                ts: session::utc_now_rfc3339(),
            });
            history.push(Message::Assistant {
                text: Some("[interrupted]".into()),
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
        Some(Message::Assistant { text, tool_calls })
            if tool_calls.is_empty() && text.as_deref().is_none_or(|t| t.trim().is_empty())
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
        // Tools always execute sequentially in `tool_calls` order, so matching by index
        // handles backends that emit empty or duplicate call IDs.
        tool_calls
            .iter()
            .enumerate()
            .skip(seen_count)
            .map(|(i, tc)| {
                let phase = progress
                    .active
                    .filter(|(active_idx, _)| *active_idx == i)
                    .map(|(_, p)| p);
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
                    tool_calls: Vec::new(),
                    ts: session::utc_now_rfc3339(),
                });
            }
            history.push(Message::Assistant {
                text: Some("[cancelled]".into()),
                tool_calls: Vec::new(),
            });
        }
        (Some(Message::ToolResult { .. }), TurnEndReason::Failed) => {
            if let Some(writer) = session {
                writer.append_or_warn(&SessionEvent::AssistantMessage {
                    text: Some("[failed]".into()),
                    tool_calls: Vec::new(),
                    ts: session::utc_now_rfc3339(),
                });
            }
            history.push(Message::Assistant {
                text: Some("[failed]".into()),
                tool_calls: Vec::new(),
            });
        }
        (Some(Message::User(_)), TurnEndReason::Failed) => {
            if let Some(writer) = session {
                // UserMessage is already flushed to the append-only JSONL file, so close
                // the turn on disk and in memory to keep transcript replay in sync.
                writer.append_or_warn(&SessionEvent::AssistantMessage {
                    text: Some("[failed]".into()),
                    tool_calls: Vec::new(),
                    ts: session::utc_now_rfc3339(),
                });
                history.push(Message::Assistant {
                    text: Some("[failed]".into()),
                    tool_calls: Vec::new(),
                });
            } else {
                history.pop();
            }
        }
        _ => {}
    }

    progress.active = None;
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
        TurnOutcome::Cancelled => Ok(()),
    }
}

async fn run_inner(
    rt: Runtime<'_>,
    state: &mut TurnState<'_>,
    progress: &mut TurnProgress,
    events: mpsc::Sender<AgentEvent>,
) -> TurnOutcome {
    let Runtime {
        provider,
        config: Config { max_turns },
        registry,
    } = rt;
    let TurnState {
        policy,
        history,
        session,
        context,
    } = state;
    let specs = registry.specs();
    let mut tools_run = 0;
    let mut stage2_disabled = false;
    let mut stage2_use_reasoning_effort = true;
    let mut min_stage2_middle_tokens: u32 = 150;
    for turn in 1..=*max_turns {
        let mut status = context.status(history, &specs);
        if status.over_threshold {
            let mut report = context.compact_stage1(history);
            if report.elided_count > 0 {
                status = context.status(history, &specs);
            }
            // Before escalating to a Stage 2 model call, try eliding down to the
            // single most recent assistant+tool exchange (still keeping fresh outputs verbatim).
            if status.over_threshold {
                let extra = context.compact_stage1_keeping(history, 1);
                report.elided_count += extra.elided_count;
                report.bytes_freed += extra.bytes_freed;
                if extra.elided_count > 0 {
                    status = context.status(history, &specs);
                }
            }
            if report.elided_count > 0 {
                let freed_tokens = report.bytes_freed.div_ceil(4);
                let summary = format!(
                    "elided {} tool output(s) (~{freed_tokens} tokens freed)",
                    report.elided_count
                );
                if !emit(&events, AgentEvent::Compacted { stage: 1, summary }).await {
                    return TurnOutcome::Completed(Ok(()));
                }
            }
            if status.over_threshold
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
                            if let Some((prompt_tokens, completion_tokens)) = summary_reply.usage
                                && let Some(writer) = session.as_deref_mut()
                            {
                                writer.append_or_warn(&SessionEvent::Usage {
                                    prompt_tokens,
                                    completion_tokens,
                                    ts: session::utc_now_rfc3339(),
                                });
                            }
                            if let Some(summary_text) =
                                summary_reply.text.filter(|text| !text.trim().is_empty())
                            {
                                let summary_tokens =
                                    context::estimate_message_tokens(&Message::Assistant {
                                        text: Some(summary_text.clone()),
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
                                    if !emit(&events, AgentEvent::Compacted { stage: 2, summary })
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

        let sent_msg_count = history.len();
        let (stx, srx) = mpsc::channel(64);
        // say what already happened: earlier commands' effects remain
        let (reply_res, receiver_closed) = tokio::join!(
            provider.chat_stream(history, &specs, ChatOptions::default(), Some(stx)),
            forward_stream(srx, &events),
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
            if !emit(
                &events,
                AgentEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                },
            )
            .await
            {
                return TurnOutcome::Completed(Ok(()));
            }
        }

        // Cloned because the loop below still reads `reply`. Pushing after the
        // tool loop would avoid it; one small copy per turn isn't worth the reorder.
        let has_content = !reply.tool_calls.is_empty()
            || reply.text.as_deref().is_some_and(|t| !t.trim().is_empty());
        if has_content && let Some(writer) = session.as_deref_mut() {
            writer.append_or_warn(&SessionEvent::AssistantMessage {
                text: reply.text.clone(),
                tool_calls: reply.tool_calls.clone(),
                ts: session::utc_now_rfc3339(),
            });
        }
        history.push(Message::Assistant {
            text: reply.text.clone(),
            tool_calls: reply.tool_calls.clone(),
        });

        if reply.tool_calls.is_empty() {
            return TurnOutcome::Completed(match reply.text {
                Some(t) if !t.trim().is_empty() => {
                    let _ = emit(&events, AgentEvent::TurnDone).await;
                    Ok(())
                }
                _ => Err(AgentError::EmptyReply),
            });
        }

        for (call_idx, tool_call) in reply.tool_calls.iter().enumerate() {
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
            let result = match registry.get(&tool_call.name) {
                None => Err(format!(
                    "unknown tool {}: available tools {}",
                    tool_call.name,
                    registry.names().join(", "),
                )),
                Some(tool) => {
                    enum ToolStep {
                        Output(String),
                        ReceiverClosed,
                        Cancelled,
                    }
                    // `?` in here leaves this block, not `run_inner`
                    let outcome: Result<ToolStep, tools::ToolError> = async {
                        let input = tools::parse_input(tool, &tool_call.arguments)?;
                        match policy.decide(tool.name(), &input) {
                            policy::Decision::Deny(reason) => Err(tools::ToolError::Denied(reason)),
                            policy::Decision::Allow => {
                                progress.active = Some((call_idx, ToolPhase::Running));
                                tools_run += 1;
                                tool.run(input).await.map(ToolStep::Output)
                            }
                            policy::Decision::Ask => {
                                let text = tool.preview(&input)?;
                                let allow_session =
                                    policy.can_allow_for_session(tool.name(), &input);
                                progress.active = Some((call_idx, ToolPhase::AwaitingApproval));
                                match request_approval(&events, tool.name(), &text, allow_session)
                                    .await
                                {
                                    None => Ok(ToolStep::ReceiverClosed),
                                    Some(ApprovalDecision::Approve) => {
                                        progress.active = Some((call_idx, ToolPhase::Running));
                                        tools_run += 1;
                                        tool.run(input).await.map(ToolStep::Output)
                                    }
                                    Some(ApprovalDecision::ApproveSession) => {
                                        policy.allow_for_session(tool.name(), &input);
                                        progress.active = Some((call_idx, ToolPhase::Running));
                                        tools_run += 1;
                                        tool.run(input).await.map(ToolStep::Output)
                                    }
                                    Some(ApprovalDecision::Decline) => {
                                        Ok(ToolStep::Output(declined(tool.name(), &text)))
                                    }
                                    Some(ApprovalDecision::Cancel) => Ok(ToolStep::Cancelled),
                                }
                            }
                        }
                    }
                    .await;
                    match outcome {
                        Ok(ToolStep::ReceiverClosed) => return TurnOutcome::Completed(Ok(())),
                        Ok(ToolStep::Cancelled) => return TurnOutcome::Cancelled,
                        Ok(ToolStep::Output(output)) => Ok(output),
                        Err(e) => Err(e.to_string()),
                    }
                }
            };

            let is_error = result.is_err();
            let content = result.unwrap_or_else(|e| format!("error: {e}"));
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
            progress.active = None;
            if !emit(
                &events,
                AgentEvent::ToolResult {
                    id: tool_call.id.clone(),
                    name: tool_call.name.clone(),
                    content,
                    is_error,
                },
            )
            .await
            {
                return TurnOutcome::Completed(Ok(()));
            }
        }
    }
    TurnOutcome::Completed(Err(AgentError::MaxTurns(*max_turns)))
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
    use crate::{
        testutil::{fake_ollama, text_reply, tool_reply},
        tools::DEFAULT_TIMEOUT,
    };
    use schemars::JsonSchema;
    use serde::Deserialize;
    use serde_json::{Value, json};
    use std::time::Duration;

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

    async fn run_with(
        replies: Vec<Value>,
        approve: impl Fn(&str) -> bool,
    ) -> (Result<String, AgentError>, Vec<Value>) {
        run_with_turns(replies, &default_registry(DEFAULT_TIMEOUT), approve, 10).await
    }

    async fn run_with_turns(
        replies: Vec<Value>,
        registry: &tools::Registry,
        approve: impl Fn(&str) -> bool,
        max_turns: u32,
    ) -> (Result<String, AgentError>, Vec<Value>) {
        let replies = replies.iter().map(|v| (200, v.to_string())).collect();
        run_raw(replies, registry, approve, max_turns).await
    }

    // Like run_with, but each reply is a raw (status, body), for failure cases.
    async fn run_raw(
        replies: Vec<(u16, String)>,
        registry: &tools::Registry,
        approve: impl Fn(&str) -> bool,
        max_turns: u32,
    ) -> (Result<String, AgentError>, Vec<Value>) {
        let (url, seen) = fake_ollama(replies).await;
        let out = run_at(&url, registry, approve, max_turns).await;
        let requests = seen.lock().unwrap().clone();
        (out, requests)
    }

    fn default_registry(timeout: Duration) -> tools::Registry {
        let mut registry = tools::Registry::new();
        registry.register(tools::ReadFileTool::boxed(
            tools::PathGuard::default_for(".").unwrap(),
        ));
        registry.register(tools::BashTool::boxed(timeout));
        registry
    }

    async fn run_at(
        url: &str,
        registry: &tools::Registry,
        approve: impl Fn(&str) -> bool,
        max_turns: u32,
    ) -> Result<String, AgentError> {
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns };
        let mut history = vec![Message::User("task".into())];
        let mut policy = policy::Policy::default();
        let (tx, mut rx) = mpsc::channel(64);
        let (res, answer) = tokio::join!(
            run(&provider, &config, registry, &mut policy, &mut history, tx,),
            async move {
                let mut text = String::new();
                while let Some(event) = rx.recv().await {
                    match event {
                        AgentEvent::TextDelta(chunk) => text.push_str(&chunk),
                        AgentEvent::ApprovalNeeded {
                            preview, respond, ..
                        } => {
                            let decision = if approve(&preview) {
                                ApprovalDecision::Approve
                            } else {
                                ApprovalDecision::Decline
                            };
                            let _ = respond.send(decision);
                        }
                        _ => {}
                    }
                }
                text
            }
        );
        res.map(|()| answer)
    }

    // The full error chain, as main and repl print it.
    fn err_chain(err: &dyn std::error::Error) -> String {
        let mut msg = err.to_string();
        let mut src = err.source();
        while let Some(cause) = src {
            msg.push_str(": ");
            msg.push_str(&cause.to_string());
            src = cause.source();
        }
        msg
    }

    fn err_text(out: Result<String, AgentError>) -> String {
        err_chain(&out.expect_err("expected the run to fail"))
    }

    // The `messages` array of request `i`.
    fn messages(requests: &[Value], i: usize) -> &Vec<Value> {
        requests[i]["messages"].as_array().unwrap()
    }

    #[tokio::test]
    async fn plain_answer_takes_one_turn() {
        let (out, requests) = run_with(vec![text_reply("hi")], |_| true).await;
        assert_eq!(out.unwrap(), "hi");
        assert_eq!(requests.len(), 1);
    }

    #[tokio::test]
    async fn empty_reply_is_an_error_without_looping() {
        let (out, requests) = run_with(vec![text_reply("  ")], |_| true).await;
        assert!(matches!(out, Err(AgentError::EmptyReply)), "{out:?}");
        let msg = err_text(out);
        assert!(msg.contains("without an answer"), "{msg}");
        assert_eq!(
            requests.len(),
            1,
            "called the model again after an empty answer"
        );
    }

    #[tokio::test]
    async fn http_errors_show_status_body_and_hint() {
        for (status, body, hint) in [
            (
                404,
                r#"{"error":"model \"fake\" not found"}"#,
                "ollama list",
            ),
            (
                400,
                r#"{"error":"fake does not support tools"}"#,
                "--dry-run",
            ),
            (500, r#"{"error":"out of memory"}"#, "server log"),
        ] {
            let (out, requests) = run_raw(
                vec![(status, body.into())],
                &default_registry(DEFAULT_TIMEOUT),
                |_| true,
                10,
            )
            .await;
            let msg = err_text(out);
            assert!(msg.contains(&status.to_string()), "{status}: {msg}");
            assert!(msg.contains("error"), "{status}: body missing: {msg}");
            assert!(msg.contains(hint), "{status}: {msg}");
            assert_eq!(requests.len(), 1, "{status}: retried");
        }
    }

    #[tokio::test]
    async fn unparseable_body_is_capped_and_sized() {
        let garbage = format!("data: {}\n\n", "x".repeat(10_000));
        let (out, _) = run_raw(
            vec![(200, garbage)],
            &default_registry(DEFAULT_TIMEOUT),
            |_| true,
            10,
        )
        .await;
        let msg = err_text(out);
        assert!(msg.contains("can't parse"), "{msg}");
        assert!(msg.contains("10000 bytes"), "{msg}");
        assert!(
            msg.len() < 1_000,
            "printed the whole body: {} bytes",
            msg.len()
        );
    }

    #[tokio::test]
    async fn unreachable_ollama_names_the_url() {
        // bind a free port, then close it, so nothing is listening there
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/chat/completions", listener.local_addr().unwrap());
        drop(listener);

        let msg = err_text(
            run_at(
                &url,
                &default_registry(tools::DEFAULT_TIMEOUT),
                |_| true,
                10,
            )
            .await,
        );
        assert!(msg.contains(&url), "{msg}");
    }

    #[tokio::test]
    async fn timed_out_command_is_an_error_result_and_the_run_continues() {
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "bash", json!({ "command": "sleep 5" }))]).to_string(),
            ),
            (200, text_reply("gave up on sleep").to_string()),
        ])
        .await;
        let start = std::time::Instant::now();
        let out = run_at(
            &url,
            &default_registry(Duration::from_millis(200)),
            |_| true,
            10,
        )
        .await;
        assert!(start.elapsed() < Duration::from_secs(2), "waited for sleep");
        assert_eq!(out.unwrap(), "gave up on sleep");

        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 2, "no second request after the timeout");
        let result = messages(&requests, 1)
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("a tool result")["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(result.starts_with("error:"), "{result}");
        assert!(
            result.contains("timed out") && result.contains("200ms"),
            "{result}"
        );
    }

    // The Gate 2 check as a test: a tool agent.rs has never seen works with one
    // `impl Tool` and one `register`, and no change to `agent::run`.
    #[tokio::test]
    async fn a_new_tool_needs_only_registering() {
        let mut registry = tools::Registry::new();
        registry.register(EchoTool::boxed());
        let (out, requests) = run_with_turns(
            vec![
                tool_reply(&[("c1", "echo", json!({ "input": "Hello World" }))]),
                text_reply("done"),
            ],
            &registry,
            |_| true,
            10,
        )
        .await;

        assert_eq!(out.unwrap(), "done");
        // the model was offered the tool...
        assert_eq!(requests[0]["tools"][0]["function"]["name"], "echo");
        // ...and its output came back on the next turn, paired with its call
        let tool_msg = messages(&requests, 1).last().unwrap();
        assert_eq!(tool_msg["role"], "tool");
        assert_eq!(tool_msg["tool_call_id"], "c1");
        assert_eq!(tool_msg["content"], "Hello World");
    }

    #[tokio::test]
    async fn mid_run_failure_says_what_already_ran() {
        let call = tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]);
        let (out, requests) = run_raw(
            vec![(200, call.to_string()), (500, "boom".into())],
            &default_registry(DEFAULT_TIMEOUT),
            |_| true,
            10,
        )
        .await;
        assert!(
            matches!(
                out,
                Err(AgentError::Provider {
                    turn: 2,
                    tools_run: 1,
                    ..
                })
            ),
            "{out:?}"
        );
        let msg = err_text(out);
        assert!(
            msg.contains("turn 2") && msg.contains("1 tool call"),
            "{msg}"
        );
        assert!(msg.contains("500"), "{msg}");
        assert_eq!(requests.len(), 2);
    }

    #[tokio::test]
    async fn declined_tool_is_not_counted_as_already_ran() {
        let call = tool_reply(&[("c1", "bash", json!({ "command": "echo nope" }))]);
        let (out, _) = run_raw(
            vec![(200, call.to_string()), (500, "boom".into())],
            &default_registry(DEFAULT_TIMEOUT),
            |_| false,
            10,
        )
        .await;
        let msg = err_text(out);
        assert!(msg.contains("turn 2"), "{msg}");
        assert!(
            !msg.contains("already ran"),
            "declined tool should not count as run: {msg}"
        );
    }

    #[tokio::test]
    async fn tool_result_follows_its_call_then_answer() {
        let (out, requests) = run_with(
            vec![
                tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]),
                text_reply("done"),
            ],
            |_| true,
        )
        .await;
        assert_eq!(out.unwrap(), "done");
        assert_eq!(requests.len(), 2);

        // second request: [user, assistant(call c1), tool(c1)]
        let m = messages(&requests, 1);
        assert_eq!(m.len(), 3, "{m:#?}");
        assert_eq!(m[1]["role"], "assistant");
        assert_eq!(m[1]["tool_calls"][0]["id"], "c1");
        assert_eq!(m[2]["role"], "tool");
        assert_eq!(m[2]["tool_call_id"], "c1");
        assert!(m[2]["content"].as_str().unwrap().contains("[package]"));
    }

    #[tokio::test]
    async fn every_call_gets_one_result_in_order() {
        let (out, requests) = run_with(
            vec![
                tool_reply(&[
                    ("c1", "read_file", json!({ "path": "Cargo.toml" })),
                    ("c2", "read_file", json!({ "path": "nope.txt" })),
                    ("c3", "bash", json!({ "command": "ls" })),
                ]),
                text_reply("done"),
            ],
            |_| false,
        )
        .await;
        assert_eq!(out.unwrap(), "done");

        let m = messages(&requests, 1);
        let results: Vec<&Value> = m.iter().filter(|x| x["role"] == "tool").collect();
        let ids: Vec<&str> = results
            .iter()
            .map(|r| r["tool_call_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["c1", "c2", "c3"]);

        let content: Vec<&str> = results
            .iter()
            .map(|r| r["content"].as_str().unwrap())
            .collect();
        // only a failed tool is marked; output and a decline are not
        assert!(!content[0].starts_with("error:"), "{}", content[0]);
        // failures reach the model as text instead of ending the run
        assert!(content[1].starts_with("error:"), "{}", content[1]);
        assert!(content[1].contains("nope.txt"), "{}", content[1]);
        assert!(!content[2].starts_with("error:"), "{}", content[2]);
        assert!(
            content[2].starts_with("The user declined this bash call: ls"),
            "{}",
            content[2]
        );
    }

    #[tokio::test]
    async fn stops_after_max_turns() {
        // the model asks for the same file forever
        let (out, requests) = run_with_turns(
            vec![tool_reply(&[(
                "c1",
                "read_file",
                json!({ "path": "Cargo.toml" }),
            )])],
            &default_registry(DEFAULT_TIMEOUT),
            |_| true,
            3,
        )
        .await;
        let err = out.expect_err("expected an error after 3 turns");
        assert!(matches!(err, AgentError::MaxTurns(3)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains('3') && msg.contains("--max-turns"), "{msg}");
        assert_eq!(requests.len(), 3);
    }

    // Bad arguments to a registry tool are results the model can correct, not the end of the run.
    #[tokio::test]
    async fn bad_arguments_are_results_and_the_run_continues() {
        let not_json = json!({ "choices": [{ "message": { "role": "assistant", "content": "",
            "tool_calls": [{ "id": "c1", "type": "function",
                             "function": { "name": "read_file", "arguments": "{oops" } }] } }] });
        let (out, requests) = run_with(
            vec![
                not_json,
                tool_reply(&[("c2", "read_file", json!({ "path": 7 }))]),
                text_reply("done"),
            ],
            |_| true,
        )
        .await;
        assert_eq!(out.unwrap(), "done");
        let m = messages(&requests, 2);
        for (i, got) in [(2, "{oops"), (4, "7")] {
            let content = m[i]["content"].as_str().unwrap();
            assert!(
                content.starts_with("error: read_file expected"),
                "{content}"
            );
            assert!(
                content.contains("\"path\"") && content.contains(got),
                "{content}"
            );
        }
    }

    // Runs one `touch {path}` call through the agent with the given approver.
    // Returns the tool message the model saw and whether the file now exists.
    async fn touch_through_agent(name: &str, approve: impl Fn(&str) -> bool) -> (String, bool) {
        let path = format!("target/capy_{name}_{}", std::process::id());
        std::fs::remove_file(&path).ok(); // a leftover would fake the result
        let (out, requests) = run_with(
            vec![
                tool_reply(&[("c1", "bash", json!({ "command": format!("touch {path}") }))]),
                text_reply("ok"),
            ],
            approve,
        )
        .await;
        assert_eq!(out.unwrap(), "ok");
        let tool_msg = messages(&requests, 1)
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("a tool result")["content"]
            .as_str()
            .unwrap()
            .to_string();
        let exists = std::path::Path::new(&path).exists();
        std::fs::remove_file(&path).ok();
        (tool_msg, exists)
    }

    #[tokio::test]
    async fn declined_command_does_not_run() {
        // Fn closures can't mutate captures directly; RefCell allows it at runtime
        let asked = std::cell::RefCell::new(Vec::new());
        let (tool_msg, exists) = touch_through_agent("declined", |cmd| {
            asked.borrow_mut().push(cmd.to_string());
            false
        })
        .await;
        assert!(!exists, "declined command ran anyway");
        assert!(
            tool_msg.starts_with("The user declined this bash call: touch "),
            "{tool_msg}"
        );
        assert!(
            !tool_msg.contains("variant"),
            "Gate 1: no 'or a variant of it'"
        );
        // the user must be shown the command itself, not the JSON arguments
        let asked = asked.into_inner();
        assert_eq!(asked.len(), 1, "asked {asked:?}");
        assert!(
            asked[0].starts_with("touch target/capy_declined_"),
            "{asked:?}"
        );
    }

    // The checks the agent makes before running anything: each is a result, and none asks.
    #[tokio::test]
    async fn unknown_tool_and_blank_command_are_results_without_asking() {
        let (out, requests) = run_with(
            vec![
                tool_reply(&[
                    ("c1", "web_search", json!({})),
                    ("c2", "bash", json!({ "command": "  " })),
                ]),
                text_reply("ok"),
            ],
            |cmd| panic!("asked to approve {cmd:?}"),
        )
        .await;
        assert_eq!(out.unwrap(), "ok");
        let m = messages(&requests, 1);
        let unknown = m[2]["content"].as_str().unwrap();
        assert!(
            unknown.starts_with("error: unknown tool web_search: available tools read_file, bash"),
            "{unknown}"
        );
        let blank = m[3]["content"].as_str().unwrap();
        assert!(blank.contains("non-empty command"), "{blank}");
    }

    #[tokio::test]
    async fn approved_command_runs() {
        let (tool_msg, exists) = touch_through_agent("approved", |_| true).await;
        assert!(exists, "approved command didn't run");
        assert!(tool_msg.contains("exit status: 0"), "{tool_msg}");
    }

    #[derive(Debug, PartialEq)]
    enum RecordedEvent {
        TextDelta(String),
        ReasoningDelta(String),
        Usage {
            prompt_tokens: u32,
            completion_tokens: u32,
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
        },
        ToolResult {
            id: String,
            name: String,
            content: String,
            is_error: bool,
        },
        TurnDone,
    }

    async fn collect_run(
        url: String,
        seen: crate::testutil::Seen,
        max_turns: u32,
        approve: impl Fn(&str) -> bool,
    ) -> (Result<(), AgentError>, Vec<RecordedEvent>, Vec<Value>) {
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut history = vec![Message::User("task".into())];
        let mut policy = policy::Policy::default();
        let (tx, mut rx) = mpsc::channel(256);

        let (res, events) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move {
                let mut log = Vec::new();
                while let Some(event) = rx.recv().await {
                    let recorded = match event {
                        AgentEvent::TextDelta(s) => RecordedEvent::TextDelta(s),
                        AgentEvent::ReasoningDelta(s) => RecordedEvent::ReasoningDelta(s),
                        AgentEvent::Usage {
                            prompt_tokens,
                            completion_tokens,
                        } => RecordedEvent::Usage {
                            prompt_tokens,
                            completion_tokens,
                        },
                        AgentEvent::ToolCallStarted { id, name } => {
                            RecordedEvent::ToolCallStarted { id, name }
                        }
                        AgentEvent::ToolCallArguments { id, arguments } => {
                            RecordedEvent::ToolCallArguments { id, arguments }
                        }
                        AgentEvent::ApprovalNeeded {
                            tool,
                            preview,
                            respond,
                            ..
                        } => {
                            let decision = if approve(&preview) {
                                ApprovalDecision::Approve
                            } else {
                                ApprovalDecision::Decline
                            };
                            let _ = respond.send(decision);
                            RecordedEvent::ApprovalNeeded { tool, preview }
                        }
                        AgentEvent::ToolResult {
                            id,
                            name,
                            content,
                            is_error,
                        } => RecordedEvent::ToolResult {
                            id,
                            name,
                            content,
                            is_error,
                        },
                        AgentEvent::ContextWarning { .. } | AgentEvent::Compacted { .. } => {
                            continue;
                        }
                        AgentEvent::TurnDone => RecordedEvent::TurnDone,
                    };
                    log.push(recorded);
                }
                log
            }
        );
        let requests = seen.lock().unwrap().clone();
        (res, events, requests)
    }

    async fn run_collecting(
        replies: Vec<(u16, String)>,
        max_turns: u32,
        approve: impl Fn(&str) -> bool,
    ) -> (Result<(), AgentError>, Vec<RecordedEvent>, Vec<Value>) {
        let (url, seen) = fake_ollama(replies).await;
        collect_run(url, seen, max_turns, approve).await
    }

    #[tokio::test]
    async fn plain_answer_emits_reasoning_text_usage_then_turn_done() {
        let reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning": "let me think"
                }
            }],
            "usage": { "prompt_tokens": 11, "completion_tokens": 7 }
        });
        let (res, events, _) = run_collecting(vec![(200, reply.to_string())], 10, |_| true).await;
        res.unwrap();
        assert_eq!(
            events,
            vec![
                RecordedEvent::ReasoningDelta("let me think".into()),
                RecordedEvent::TextDelta("hello".into()),
                RecordedEvent::Usage {
                    prompt_tokens: 11,
                    completion_tokens: 7,
                },
                RecordedEvent::TurnDone,
            ]
        );
    }

    #[tokio::test]
    async fn tool_turn_emits_started_approval_result_text_and_turn_done() {
        let args = json!({ "command": "echo hi" });
        let (res, events, _) = run_collecting(
            vec![
                (200, tool_reply(&[("c1", "bash", args.clone())]).to_string()),
                (200, text_reply("done").to_string()),
            ],
            10,
            |_| true,
        )
        .await;
        res.unwrap();
        assert_eq!(events.len(), 6, "{events:#?}");
        assert_eq!(
            events[0],
            RecordedEvent::ToolCallStarted {
                id: "c1".into(),
                name: "bash".into(),
            }
        );
        assert_eq!(
            events[1],
            RecordedEvent::ToolCallArguments {
                id: "c1".into(),
                arguments: args.to_string(),
            }
        );
        assert_eq!(
            events[2],
            RecordedEvent::ApprovalNeeded {
                tool: "bash".into(),
                preview: "echo hi".into(),
            }
        );
        match &events[3] {
            RecordedEvent::ToolResult {
                id,
                name,
                content,
                is_error,
            } => {
                assert_eq!(id, "c1");
                assert_eq!(name, "bash");
                assert!(!is_error);
                assert!(content.contains("hi"), "{content}");
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }
        assert_eq!(events[4], RecordedEvent::TextDelta("done".into()));
        assert_eq!(events[5], RecordedEvent::TurnDone);
    }

    #[tokio::test]
    async fn tool_turn_emits_text_before_tool_call_started() {
        let reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Checking Cargo.toml...",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": r#"{"path":"Cargo.toml"}"#
                        }
                    }]
                }
            }]
        });
        let (res, events, _) = run_collecting(
            vec![
                (200, reply.to_string()),
                (200, text_reply("done").to_string()),
            ],
            10,
            |_| true,
        )
        .await;
        res.unwrap();
        assert!(matches!(
            events.as_slice(),
            [
                RecordedEvent::TextDelta(pre),
                RecordedEvent::ToolCallStarted { id, name },
                RecordedEvent::ToolCallArguments { id: args_id, arguments },
                RecordedEvent::ToolResult { is_error: false, .. },
                RecordedEvent::TextDelta(final_text),
                RecordedEvent::TurnDone,
            ] if pre == "Checking Cargo.toml..."
                && id == "c1"
                && name == "read_file"
                && args_id == "c1"
                && arguments == r#"{"path":"Cargo.toml"}"#
                && final_text == "done"
        ));
    }

    #[tokio::test]
    async fn tool_error_sets_is_error_and_run_still_completes() {
        let (res, events, _) = run_collecting(
            vec![
                (
                    200,
                    tool_reply(&[("c1", "read_file", json!({ "path": "missing_file.txt" }))])
                        .to_string(),
                ),
                (200, text_reply("handled").to_string()),
            ],
            10,
            |_| true,
        )
        .await;
        res.unwrap();
        assert!(matches!(
            events.as_slice(),
            [
                RecordedEvent::ToolCallStarted { .. },
                RecordedEvent::ToolCallArguments { .. },
                RecordedEvent::ToolResult {
                    id,
                    name,
                    is_error: true,
                    ..
                },
                RecordedEvent::TextDelta(t),
                RecordedEvent::TurnDone,
            ] if id == "c1" && name == "read_file" && t == "handled"
        ));
    }

    #[tokio::test]
    async fn dropped_approval_responder_defaults_to_deny() {
        let path = format!("target/capy_drop_sender_{}", std::process::id());
        std::fs::remove_file(&path).ok();
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "bash", json!({ "command": format!("touch {path}") }))])
                    .to_string(),
            ),
            (200, text_reply("ok").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 10 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let (tx, mut rx) = mpsc::channel(64);

        let mut history = vec![Message::User("task".into())];
        let mut policy = policy::Policy::default();
        let (res, text) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move {
                let mut answer = String::new();
                while let Some(event) = rx.recv().await {
                    match event {
                        AgentEvent::ApprovalNeeded { respond, .. } => {
                            drop(respond); // never reply -> must default deny
                        }
                        AgentEvent::TextDelta(s) => answer.push_str(&s),
                        _ => {}
                    }
                }
                answer
            }
        );
        res.unwrap();
        assert_eq!(text, "ok");
        assert!(
            !std::path::Path::new(&path).exists(),
            "command ran despite dropped approval sender"
        );
        std::fs::remove_file(&path).ok();

        let requests = seen.lock().unwrap().clone();
        let tool_msg = messages(&requests, 1)[2]["content"].as_str().unwrap();
        assert!(
            tool_msg.starts_with("The user declined this bash call:"),
            "{tool_msg}"
        );
    }

    #[tokio::test]
    async fn closed_event_receiver_stops_agent_cleanly_without_running_tools() {
        let path = format!("target/capy_closed_rx_{}", std::process::id());
        std::fs::remove_file(&path).ok();
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "bash", json!({ "command": format!("touch {path}") }))])
                    .to_string(),
            ),
            (200, text_reply("should not reach").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 10 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let (tx, mut rx) = mpsc::channel(64);

        let mut history = vec![Message::User("task".into())];
        let mut policy = policy::Policy::default();
        let (res, ()) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move {
                // Close receiver right after ToolCallArguments (after Assistant was pushed),
                // before ApprovalNeeded.
                while let Some(ev) = rx.recv().await {
                    if matches!(ev, AgentEvent::ToolCallArguments { .. }) {
                        drop(rx);
                        break;
                    }
                }
            }
        );
        res.unwrap();
        assert!(
            !std::path::Path::new(&path).exists(),
            "tool ran after receiver closed"
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(seen.lock().unwrap().len(), 1, "started a second turn");
        assert_eq!(
            &history[2..],
            &[
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: "Failed before running (awaiting approval).".into(),
                    is_error: true,
                },
                Message::Assistant {
                    text: Some("[failed]".into()),
                    tool_calls: vec![],
                },
            ]
        );
    }

    #[tokio::test]
    async fn fatal_error_drops_sender_so_consumer_never_hangs() {
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            run_collecting(vec![(500, r#"{"error":"boom"}"#.into())], 10, |_| true),
        )
        .await
        .expect("timed out waiting for channel to close on 500 error");
        let msg = err_chain(&result.0.unwrap_err());
        assert!(msg.contains("500"), "{msg}");

        let max_turns_result = tokio::time::timeout(
            Duration::from_secs(2),
            run_collecting(
                vec![(
                    200,
                    tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]).to_string(),
                )],
                2,
                |_| true,
            ),
        )
        .await
        .expect("timed out waiting for channel to close on max_turns");
        let msg = err_chain(&max_turns_result.0.unwrap_err());
        assert!(msg.contains("--max-turns"), "{msg}");
    }

    #[tokio::test]
    async fn streaming_plain_fixture_emits_deltas_usage_and_turn_done() {
        let raw = include_str!("../fixtures/stream_plain.txt");
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "qwen3.8-27b");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let (tx, mut rx) = mpsc::channel(256);

        let mut history = vec![Message::User("say hi in three words".into())];
        let mut policy = policy::Policy::default();
        let (res, events) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move {
                let mut log = Vec::new();
                while let Some(ev) = rx.recv().await {
                    log.push(ev);
                }
                log
            }
        );
        res.unwrap();

        let reasoning_count = events
            .iter()
            .filter(|e| matches!(e, AgentEvent::ReasoningDelta(_)))
            .count();
        assert!(
            reasoning_count > 10,
            "expected many reasoning deltas, got {reasoning_count}"
        );

        let text_deltas: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text_deltas, vec!["Hi", " my", " friend"]);

        assert!(matches!(
            events.get(events.len() - 2),
            Some(AgentEvent::Usage {
                prompt_tokens: 57,
                completion_tokens: 170
            })
        ));
        assert!(matches!(events.last(), Some(AgentEvent::TurnDone)));
    }

    #[tokio::test]
    async fn streaming_receiver_drop_stops_cleanly() {
        let raw = include_str!("../fixtures/stream_plain.txt");
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "qwen3.8-27b");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let (tx, mut rx) = mpsc::channel(16);

        let mut history = vec![Message::User("say hi".into())];
        let mut policy = policy::Policy::default();
        let (res, ()) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move {
                let first = rx.recv().await;
                assert!(matches!(first, Some(AgentEvent::ReasoningDelta(_))));
                drop(rx);
            }
        );
        res.unwrap();
        assert!(history.is_empty(), "dangling user popped after closed rx");
    }

    #[tokio::test]
    async fn streaming_mid_stream_drop_reports_turn_and_partial_progress() {
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n";
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let (tx, mut rx) = mpsc::channel(16);

        let mut history = vec![Message::User("say hi".into())];
        let mut policy = policy::Policy::default();
        let (res, ()) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move { while rx.recv().await.is_some() {} }
        );
        let msg = err_chain(&res.unwrap_err());
        assert!(msg.contains("turn 1"), "{msg}");
        assert!(msg.contains("2 bytes of text"), "{msg}");
    }

    async fn run_stream_collecting(
        replies: Vec<(u16, &'static str, Vec<Vec<u8>>)>,
        approve: impl Fn(&str) -> bool,
    ) -> (Result<(), AgentError>, Vec<RecordedEvent>, Vec<Value>) {
        let (url, seen) = crate::testutil::fake_ollama_stream(replies).await;
        collect_run(url, seen, 5, approve).await
    }

    #[tokio::test]
    async fn streaming_tool_loop_replays_tool_call_and_plain_fixtures() {
        let turn1 = include_str!("../fixtures/stream_tool_call.txt");
        let turn2 = include_str!("../fixtures/stream_plain.txt");
        let (res, events, requests) = run_stream_collecting(
            vec![
                (200, "text/event-stream", vec![turn1.as_bytes().to_vec()]),
                (200, "text/event-stream", vec![turn2.as_bytes().to_vec()]),
            ],
            |_| panic!("read_file should not ask for approval"),
        )
        .await;
        res.unwrap();

        let answer: String = events
            .iter()
            .filter_map(|e| match e {
                RecordedEvent::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(answer, "Hi my friend");

        let started_pos = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    RecordedEvent::ToolCallStarted { id, name }
                        if id == "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T" && name == "read_file"
                )
            })
            .expect("missing ToolCallStarted");
        let usage_pos = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    RecordedEvent::Usage {
                        prompt_tokens: 336,
                        completion_tokens: 44
                    }
                )
            })
            .expect("missing turn 1 Usage");
        let args_pos = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    RecordedEvent::ToolCallArguments { id, arguments }
                        if id == "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T"
                            && arguments == r#"{"path":"Cargo.toml"}"#
                )
            })
            .expect("missing ToolCallArguments");
        let result_pos = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    RecordedEvent::ToolResult {
                        id,
                        name,
                        content,
                        is_error: false
                    } if id == "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T"
                        && name == "read_file"
                        && content.contains("[package]")
                )
            })
            .expect("missing ToolResult");
        assert!(started_pos < usage_pos && usage_pos < args_pos && args_pos < result_pos);
        assert!(matches!(events.last(), Some(RecordedEvent::TurnDone)));

        // Turn 2 must send [user, assistant(tool_calls), tool(call_id, Cargo.toml)].
        assert_eq!(requests.len(), 2);
        let turn2_msgs = messages(&requests, 1);
        assert_eq!(turn2_msgs.len(), 3);
        assert_eq!(turn2_msgs[0]["role"], "user");
        assert_eq!(turn2_msgs[1]["role"], "assistant");
        assert_eq!(
            turn2_msgs[1]["tool_calls"][0]["id"],
            "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T"
        );
        assert_eq!(
            turn2_msgs[1]["tool_calls"][0]["function"]["name"],
            "read_file"
        );
        assert_eq!(turn2_msgs[2]["role"], "tool");
        assert_eq!(
            turn2_msgs[2]["tool_call_id"],
            "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T"
        );
        assert!(
            turn2_msgs[2]["content"]
                .as_str()
                .unwrap()
                .contains("[package]")
        );
    }

    #[tokio::test]
    async fn streaming_fragmented_tool_loop_and_approval_work_end_to_end() {
        let frag = include_str!("../fixtures/stream_tool_call_fragmented.txt");
        let bash_stream = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"b1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"command\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"echo stream-ok\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n"
        );
        let plain = include_str!("../fixtures/stream_plain.txt");

        let (res, events, requests) = run_stream_collecting(
            vec![
                (
                    200,
                    "text/event-stream",
                    frag.as_bytes().chunks(13).map(|c| c.to_vec()).collect(),
                ),
                (
                    200,
                    "text/event-stream",
                    bash_stream
                        .as_bytes()
                        .chunks(11)
                        .map(|c| c.to_vec())
                        .collect(),
                ),
                (200, "text/event-stream", vec![plain.as_bytes().to_vec()]),
            ],
            |preview| preview == "echo stream-ok",
        )
        .await;
        res.unwrap();

        assert_eq!(requests.len(), 3);
        assert!(events.iter().any(|e| matches!(
            e,
            RecordedEvent::ApprovalNeeded { tool, preview }
                if tool == "bash" && preview == "echo stream-ok"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            RecordedEvent::ToolResult { id, name, content, is_error: false }
                if id == "b1" && name == "bash" && content.contains("stream-ok")
        )));
        let answer: String = events
            .iter()
            .filter_map(|e| match e {
                RecordedEvent::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(answer, "Hi my friend");
    }

    #[tokio::test]
    async fn streaming_malformed_arguments_become_tool_error_and_recover() {
        let bad_call = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{oo\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ps\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n"
        );
        let recovery = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n"
        );

        let (res, events, requests) = run_stream_collecting(
            vec![
                (200, "text/event-stream", vec![bad_call.as_bytes().to_vec()]),
                (200, "text/event-stream", vec![recovery.as_bytes().to_vec()]),
            ],
            |_| true,
        )
        .await;
        res.unwrap();

        assert!(events.iter().any(|e| matches!(
            e,
            RecordedEvent::ToolResult { id, name, content, is_error: true }
                if id == "c1" && name == "read_file" && content.starts_with("error: read_file expected")
        )));
        assert_eq!(requests.len(), 2);
        let tool_msg = messages(&requests, 1)[2]["content"].as_str().unwrap();
        assert!(
            tool_msg.starts_with("error: read_file expected"),
            "{tool_msg}"
        );
    }

    #[tokio::test]
    async fn streaming_empty_tool_name_returns_unknown_tool_error() {
        let empty_name_call = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n"
        );
        let recovery = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n"
        );

        let (res, events, requests) = run_stream_collecting(
            vec![
                (
                    200,
                    "text/event-stream",
                    vec![empty_name_call.as_bytes().to_vec()],
                ),
                (200, "text/event-stream", vec![recovery.as_bytes().to_vec()]),
            ],
            |_| true,
        )
        .await;
        res.unwrap();

        assert!(events.iter().any(|e| matches!(
            e,
            RecordedEvent::ToolResult { id, name, content, is_error: true }
                if id == "c1" && name.is_empty() && content.starts_with("error: unknown tool ")
        )));
        assert_eq!(requests.len(), 2);
    }

    #[tokio::test]
    async fn streaming_receiver_drop_on_tool_call_started_skips_execution() {
        let path = format!("target/capy_stream_drop_{}", std::process::id());
        std::fs::remove_file(&path).ok();
        let args_json =
            serde_json::to_string(&json!({ "command": format!("touch {path}") }).to_string())
                .unwrap();
        let bash_call = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"b1\",\"function\":{{\"name\":\"bash\",\"arguments\":\"\"}}}}]}}}}]}}\n\n\
             data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"function\":{{\"arguments\":{args_json}}}}}]}}}}]}}\n\n\
             data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
             data: [DONE]\n"
        );

        let (url, seen) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![bash_call.into_bytes()],
        )])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let (tx, mut rx) = mpsc::channel(16);

        let mut history = vec![Message::User("touch".into())];
        let mut policy = policy::Policy::default();
        let (res, ()) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move {
                let first = rx.recv().await;
                assert!(matches!(
                    first,
                    Some(AgentEvent::ToolCallStarted { id, name }) if id == "b1" && name == "bash"
                ));
                drop(rx);
            }
        );
        res.unwrap();
        assert!(
            !std::path::Path::new(&path).exists(),
            "tool executed after receiver dropped mid-stream"
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(seen.lock().unwrap().len(), 1);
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
                text: Some("hello".into()),
                tool_calls: vec![],
            },
        ];
        for reason in [TurnEndReason::Cancelled, TurnEndReason::Failed] {
            let mut h = base.clone();
            let mut p = TurnProgress::default();
            repair_history(&mut h, &mut p, reason);
            assert_eq!(h, base);
            assert_eq!(p.active, None);
        }
    }

    #[test]
    fn repair_history_handles_dangling_user_and_empty_assistant() {
        let completed = vec![
            Message::System("sys".into()),
            Message::User("q1".into()),
            Message::Assistant {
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
            text: Some("   ".into()),
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(h, completed);

        // Empty Assistant after User on Cancelled -> pops empty, pushes stub
        let mut h = completed.clone();
        h.push(Message::User("q2".into()));
        h.push(Message::Assistant {
            text: None,
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(h.len(), 5);
        assert_eq!(
            h.last(),
            Some(&Message::Assistant {
                text: Some("[cancelled]".into()),
                tool_calls: vec![],
            })
        );

        // Empty Assistant after completed ToolResult -> closes turn with stub on both Failed and Cancelled
        let with_tool = vec![
            Message::User("q".into()),
            Message::Assistant {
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
            text: Some("".into()),
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(h.len(), 4);
        assert_eq!(
            h.last(),
            Some(&Message::Assistant {
                text: Some("[failed]".into()),
                tool_calls: vec![],
            })
        );
        let once = h.clone();
        repair_history(&mut h, &mut p, TurnEndReason::Failed);
        assert_eq!(h, once, "idempotent");

        let mut h = with_tool.clone();
        h.push(Message::Assistant {
            text: None,
            tool_calls: vec![],
        });
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(h.len(), 4);
        assert_eq!(
            h.last(),
            Some(&Message::Assistant {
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
                text: None,
                tool_calls: vec![tc("c1"), tc("c2"), tc("c3")],
            },
        ];
        let mut p = TurnProgress {
            active: Some((0, ToolPhase::Running)),
        };
        repair_history(&mut h, &mut p, TurnEndReason::Cancelled);
        assert_eq!(p.active, None);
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
            active: Some((1, ToolPhase::AwaitingApproval)),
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
                    text: Some("[cancelled]".into()),
                    tool_calls: vec![],
                },
            ]
        );

        // Failed wording differs from Cancelled
        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
                text: None,
                tool_calls: vec![tc("c1"), tc("c2"), tc("c3")],
            },
        ];
        let mut p = TurnProgress {
            active: Some((0, ToolPhase::Running)),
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
                    text: Some("[failed]".into()),
                    tool_calls: vec![],
                },
            ]
        );

        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
                text: None,
                tool_calls: vec![tc("c1")],
            },
        ];
        let mut p = TurnProgress {
            active: Some((0, ToolPhase::AwaitingApproval)),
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
                    text: Some("[failed]".into()),
                    tool_calls: vec![],
                },
            ]
        );

        // Duplicate/empty tool call IDs still get one ToolResult per missing call.
        let mut h = vec![
            Message::User("run".into()),
            Message::Assistant {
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
            active: Some((1, ToolPhase::Running)),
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
                    text: Some("[cancelled]".into()),
                    tool_calls: vec![],
                },
            ]
        );
    }

    #[tokio::test]
    async fn multi_turn_shares_history_across_runs() {
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]).to_string(),
            ),
            (200, text_reply("read it").to_string()),
            (200, text_reply("edition 2024").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut history = vec![Message::User("read Cargo.toml".into())];
        let mut policy = policy::Policy::default();

        // Turn 1
        let (tx, mut rx) = mpsc::channel(32);
        let (res, ()) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move { while rx.recv().await.is_some() {} }
        );
        res.unwrap();

        // Turn 2
        history.push(Message::User("what edition does it use?".into()));
        let (tx, mut rx) = mpsc::channel(32);
        let (res, ()) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx,),
            async move { while rx.recv().await.is_some() {} }
        );
        res.unwrap();

        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 3);
        let roles: Vec<&str> = messages(&requests, 2)
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles,
            vec!["user", "assistant", "tool", "assistant", "user"]
        );
    }

    #[tokio::test]
    async fn cancel_mid_stream_stubs_assistant_and_next_turn_succeeds() {
        let first_chunks = vec![
            b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"content\":\"lo \"}}]}\n\n".to_vec(),
        ];
        let follow_up = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi again\"}}]}\n\n\
                          data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                          data: [DONE]\n"
            .to_vec();
        let (url, seen) = crate::testutil::fake_ollama_stream_hold(
            first_chunks,
            Duration::from_secs(5),
            vec![(200, "text/event-stream", vec![follow_up])],
        )
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut history = vec![Message::User("explain everything".into())];
        let mut policy = policy::Policy::default();
        let mut context = ContextManager::default();

        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
        let (tx, mut rx) = mpsc::channel(32);
        let (outcome, ()) = tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(
                run_cancellable(
                    Runtime {
                        provider: &provider,
                        config: &config,
                        registry: &registry,
                    },
                    TurnState {
                        policy: &mut policy,
                        history: &mut history,
                        session: None,
                        context: &mut context,
                    },
                    tx,
                    async move {
                        let _ = cancel_rx.await;
                    },
                ),
                async move {
                    let mut cancel_tx = Some(cancel_tx);
                    while let Some(ev) = rx.recv().await {
                        if matches!(ev, AgentEvent::TextDelta(_))
                            && let Some(tx) = cancel_tx.take()
                        {
                            let _ = tx.send(());
                        }
                    }
                }
            )
        })
        .await
        .expect("mid-stream cancel timed out");
        assert!(matches!(outcome, TurnOutcome::Cancelled));
        assert_eq!(
            history.last(),
            Some(&Message::Assistant {
                text: Some("[cancelled]".into()),
                tool_calls: vec![],
            })
        );

        // Follow-up turn succeeds with valid history.
        history.push(Message::User("say hi".into()));
        let (tx, mut rx) = mpsc::channel(32);
        let outcome = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move { while rx.recv().await.is_some() {} }
        )
        .0;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 2);
        let roles: Vec<&str> = messages(&requests, 1)
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, vec!["user", "assistant", "user"]);
    }

    #[tokio::test]
    async fn cancel_during_slow_bash_kills_child_and_repairs_history() {
        let marker = format!("target/capy_cancel_bash_{}", std::process::id());
        std::fs::remove_file(&marker).ok();
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[(
                    "b1",
                    "bash",
                    json!({ "command": format!("sleep 0.5; touch {marker}") }),
                )])
                .to_string(),
            ),
            (200, text_reply("ok after cancel").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut history = vec![Message::User("run slow command".into())];
        let mut policy = policy::Policy::default();
        let mut context = ContextManager::default();

        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
        let (tx, mut rx) = mpsc::channel(32);
        let started = std::time::Instant::now();
        let (outcome, ()) = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                async move {
                    let _ = cancel_rx.await;
                },
            ),
            async move {
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::ApprovalNeeded { respond, .. } = ev {
                        let _ = respond.send(ApprovalDecision::Approve);
                        let tx = cancel_tx;
                        tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_millis(100)).await;
                            let _ = tx.send(());
                        });
                        break;
                    }
                }
                while rx.recv().await.is_some() {}
            }
        );
        let elapsed = started.elapsed();
        assert!(matches!(outcome, TurnOutcome::Cancelled));
        assert!(
            elapsed < Duration::from_millis(450),
            "expected prompt cancel, took {elapsed:?}"
        );
        assert_eq!(
            &history[2..],
            &[
                Message::ToolResult {
                    call_id: "b1".into(),
                    content: "Cancelled by user while running; side effects may remain.".into(),
                    is_error: true,
                },
                Message::Assistant {
                    text: Some("[cancelled]".into()),
                    tool_calls: vec![],
                },
            ]
        );

        // Wait past the sleep duration to verify kill_on_drop terminated bash.
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            !std::path::Path::new(&marker).exists(),
            "slow bash command was not killed on drop"
        );
        std::fs::remove_file(&marker).ok();

        // Follow-up turn succeeds with valid history.
        history.push(Message::User("hi".into()));
        let (tx, mut rx) = mpsc::channel(32);
        let outcome = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move { while rx.recv().await.is_some() {} }
        )
        .0;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 2);
        let roles: Vec<&str> = messages(&requests, 1)
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles,
            vec!["user", "assistant", "tool", "assistant", "user"]
        );
    }

    #[tokio::test]
    async fn cancel_while_awaiting_approval_skips_tool_and_records_phase() {
        let marker = format!("target/capy_cancel_approval_{}", std::process::id());
        std::fs::remove_file(&marker).ok();
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[
                    ("b1", "bash", json!({ "command": "echo first" })),
                    (
                        "b2",
                        "bash",
                        json!({ "command": format!("touch {marker}") }),
                    ),
                    ("b3", "bash", json!({ "command": "echo third" })),
                ])
                .to_string(),
            ),
            (200, text_reply("recovered").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut history = vec![Message::User("run three".into())];
        let mut policy = policy::Policy::default();
        let mut context = ContextManager::default();

        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
        let (tx, mut rx) = mpsc::channel(32);
        let (outcome, ()) = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                async move {
                    let _ = cancel_rx.await;
                },
            ),
            async move {
                let mut approvals = 0;
                let mut _held_respond = None;
                let mut cancel_tx = Some(cancel_tx);
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::ApprovalNeeded { respond, .. } = ev {
                        approvals += 1;
                        if approvals == 1 {
                            let _ = respond.send(ApprovalDecision::Approve);
                        } else {
                            // Hold responder without replying and trigger cancel.
                            _held_respond = Some(respond);
                            if let Some(tx) = cancel_tx.take() {
                                let _ = tx.send(());
                            }
                        }
                    }
                }
            }
        );
        assert!(matches!(outcome, TurnOutcome::Cancelled));
        assert!(
            !std::path::Path::new(&marker).exists(),
            "tool ran despite cancel during approval"
        );
        std::fs::remove_file(&marker).ok();

        match &history[2..] {
            [
                Message::ToolResult {
                    call_id: id1,
                    content: c1,
                    ..
                },
                Message::ToolResult {
                    call_id: id2,
                    content: c2,
                    ..
                },
                Message::ToolResult {
                    call_id: id3,
                    content: c3,
                    ..
                },
                Message::Assistant {
                    text: Some(stub),
                    tool_calls,
                },
            ] => {
                assert_eq!(id1, "b1");
                assert!(c1.contains("first"), "{c1}");
                assert_eq!(id2, "b2");
                assert_eq!(c2, "Cancelled by user before running (awaiting approval).");
                assert_eq!(id3, "b3");
                assert_eq!(c3, "Not run because the turn was cancelled.");
                assert_eq!(stub, "[cancelled]");
                assert!(tool_calls.is_empty());
            }
            other => panic!("unexpected repaired tool results: {other:#?}"),
        }

        // Follow-up turn succeeds.
        history.push(Message::User("next".into()));
        let (tx, mut rx) = mpsc::channel(32);
        let outcome = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move { while rx.recv().await.is_some() {} }
        )
        .0;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert_eq!(seen.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn error_in_run_cancellable_pops_dangling_user() {
        let (url, seen) = fake_ollama(vec![
            (500, r#"{"error":"boom"}"#.into()),
            (200, text_reply("recovered").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("fail this".into()),
        ];
        let mut policy = policy::Policy::default();
        let mut context = ContextManager::default();

        let (tx, mut rx) = mpsc::channel(32);
        let outcome = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move { while rx.recv().await.is_some() {} }
        )
        .0;
        assert!(matches!(outcome, TurnOutcome::Completed(Err(_))));
        assert_eq!(history, vec![Message::System("sys".into())]);

        history.push(Message::User("retry".into()));
        let (tx, mut rx) = mpsc::channel(32);
        let outcome = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move { while rx.recv().await.is_some() {} }
        )
        .0;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        let requests = seen.lock().unwrap().clone();
        let roles: Vec<&str> = messages(&requests, 1)
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, vec!["system", "user"]);
    }

    #[tokio::test]
    async fn approval_cancel_decision_returns_cancelled_and_repairs_history() {
        let marker = format!("target/capy_approval_cancel_enum_{}", std::process::id());
        std::fs::remove_file(&marker).ok();
        let (url, seen) = fake_ollama(vec![(
            200,
            tool_reply(&[(
                "b1",
                "bash",
                json!({ "command": format!("touch {marker}") }),
            )])
            .to_string(),
        )])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut history = vec![Message::User("run it".into())];
        let mut policy = policy::Policy::default();
        let mut context = ContextManager::default();

        let (tx, mut rx) = mpsc::channel(32);
        let outcome = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move {
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::ApprovalNeeded { respond, .. } = ev {
                        let _ = respond.send(ApprovalDecision::Cancel);
                        break;
                    }
                }
            }
        )
        .0;
        assert!(matches!(outcome, TurnOutcome::Cancelled));
        assert!(
            !std::path::Path::new(&marker).exists(),
            "tool ran despite ApprovalDecision::Cancel"
        );
        std::fs::remove_file(&marker).ok();
        assert_eq!(
            &history[2..],
            &[
                Message::ToolResult {
                    call_id: "b1".into(),
                    content: "Cancelled by user before running (awaiting approval).".into(),
                    is_error: true,
                },
                Message::Assistant {
                    text: Some("[cancelled]".into()),
                    tool_calls: vec![],
                },
            ]
        );
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn denied_tool_never_asks_never_runs_and_is_not_counted() {
        let marker = format!("target/capy_denied_policy_{}", std::process::id());
        std::fs::remove_file(&marker).ok();
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[(
                    "c1",
                    "bash",
                    json!({ "command": format!("touch {marker}") }),
                )])
                .to_string(),
            ),
            (200, text_reply("switching approach").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut policy = policy::Policy::default().with_override(
            "bash",
            policy::Decision::Deny("shell execution disabled".into()),
        );
        let mut history = vec![Message::User("run it".into())];
        let (tx, mut rx) = mpsc::channel(32);

        let (res, (answer, tool_result_event)) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx),
            async move {
                let mut text = String::new();
                let mut tool_ev = None;
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::ApprovalNeeded { .. } => {
                            panic!("denied tool must never request approval");
                        }
                        AgentEvent::ToolResult {
                            content, is_error, ..
                        } => {
                            tool_ev = Some((content, is_error));
                        }
                        AgentEvent::TextDelta(s) => text.push_str(&s),
                        _ => {}
                    }
                }
                (text, tool_ev)
            }
        );

        res.unwrap();
        assert_eq!(answer, "switching approach");
        assert!(
            !std::path::Path::new(&marker).exists(),
            "denied tool must not execute"
        );
        std::fs::remove_file(&marker).ok();

        let (content, is_error) = tool_result_event.expect("expected ToolResult event");
        assert!(is_error, "policy denial must set is_error");
        assert!(
            content.starts_with("error: denied by policy: shell execution disabled"),
            "{content}"
        );

        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 2, "run must continue after denial");
        let tool_msg = messages(&requests, 1)
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("tool result sent to model");
        assert_eq!(tool_msg["content"], content);

        // Also confirm a denied call does not increment tools_run on a later provider failure.
        let (url, _) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "bash", json!({ "command": "echo nope" }))]).to_string(),
            ),
            (500, "boom".into()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let mut policy = policy::Policy::default().with_override(
            "bash",
            policy::Decision::Deny("shell execution disabled".into()),
        );
        let mut history = vec![Message::User("run it".into())];
        let (tx, mut rx) = mpsc::channel(32);
        let (res, ()) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx),
            async move {
                while let Some(ev) = rx.recv().await {
                    assert!(
                        !matches!(ev, AgentEvent::ApprovalNeeded { .. }),
                        "denied tool must never request approval"
                    );
                }
            }
        );
        assert!(
            matches!(
                res,
                Err(AgentError::Provider {
                    turn: 2,
                    tools_run: 0,
                    ..
                })
            ),
            "{res:?}"
        );
    }

    #[tokio::test]
    async fn read_only_tool_set_to_ask_prompts_and_honors_decline() {
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]).to_string(),
            ),
            (200, text_reply("ok, skipped reading").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut policy =
            policy::Policy::default().with_override("read_file", policy::Decision::Ask);
        let mut history = vec![Message::User("read Cargo.toml".into())];
        let (tx, mut rx) = mpsc::channel(32);

        let (res, (answer, prompt_seen)) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx),
            async move {
                let mut text = String::new();
                let mut prompt = None;
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::ApprovalNeeded {
                            tool,
                            preview,
                            allow_session,
                            respond,
                        } => {
                            assert!(!allow_session, "read_file should not offer session always");
                            prompt = Some((tool, preview));
                            let _ = respond.send(ApprovalDecision::Decline);
                        }
                        AgentEvent::TextDelta(s) => text.push_str(&s),
                        _ => {}
                    }
                }
                (text, prompt)
            }
        );

        res.unwrap();
        assert_eq!(answer, "ok, skipped reading");
        assert_eq!(
            prompt_seen,
            Some(("read_file".into(), "read Cargo.toml".into()))
        );

        let requests = seen.lock().unwrap().clone();
        let tool_msg = messages(&requests, 1)
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("tool result sent to model")["content"]
            .as_str()
            .unwrap();
        assert!(
            tool_msg.starts_with("The user declined this read_file call: read Cargo.toml"),
            "{tool_msg}"
        );
    }

    #[tokio::test]
    async fn approve_session_allows_identical_run_without_reprompting() {
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "run", json!({ "program": "echo", "args": ["hi"] }))])
                    .to_string(),
            ),
            (
                200,
                tool_reply(&[("c2", "run", json!({ "program": "echo", "args": ["hi"] }))])
                    .to_string(),
            ),
            (
                200,
                tool_reply(&[(
                    "c3",
                    "run",
                    json!({ "program": "echo", "args": ["different"] }),
                )])
                .to_string(),
            ),
            (200, text_reply("done").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 10 };
        let mut registry = tools::Registry::new();
        registry.register(tools::RunTool::boxed(DEFAULT_TIMEOUT));
        let mut policy = policy::Policy::default();
        let mut history = vec![Message::User("echo twice".into())];
        let (tx, mut rx) = mpsc::channel(32);

        let (res, (answer, prompts)) = tokio::join!(
            run(&provider, &config, &registry, &mut policy, &mut history, tx),
            async move {
                let mut text = String::new();
                let mut prompts = Vec::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::ApprovalNeeded {
                            preview,
                            allow_session,
                            respond,
                            ..
                        } => {
                            assert!(allow_session, "run should offer session always");
                            let decision = if prompts.is_empty() {
                                ApprovalDecision::ApproveSession
                            } else {
                                ApprovalDecision::Decline
                            };
                            prompts.push(preview);
                            let _ = respond.send(decision);
                        }
                        AgentEvent::TextDelta(s) => text.push_str(&s),
                        _ => {}
                    }
                }
                (text, prompts)
            }
        );

        res.unwrap();
        assert_eq!(answer, "done");
        assert_eq!(prompts, vec!["echo hi", "echo different"]);
        assert_eq!(seen.lock().unwrap().len(), 4);
    }

    #[tokio::test]
    async fn session_writer_logs_full_tool_turn_in_order() {
        let mut r1 = tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]);
        r1["usage"] = json!({ "prompt_tokens": 100, "completion_tokens": 25 });
        let mut r2 = text_reply("all good");
        r2["usage"] = json!({ "prompt_tokens": 250, "completion_tokens": 10 });
        let (url, _) = fake_ollama(vec![(200, r1.to_string()), (200, r2.to_string())]).await;

        let tmp = std::env::temp_dir().join(format!("capy_agent_session_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mut writer = SessionWriter::create_in(&tmp, std::path::Path::new("."), "fake").unwrap();

        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut policy = policy::Policy::default();
        let mut history = vec![Message::User("read Cargo.toml".into())];
        let mut context = ContextManager::default();
        writer
            .append(&SessionEvent::UserMessage {
                text: "read Cargo.toml".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let (tx, mut rx) = mpsc::channel(64);
        let (outcome, ()) = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: Some(&mut writer),
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move { while rx.recv().await.is_some() {} }
        );
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));

        let raw = std::fs::read_to_string(writer.path()).unwrap();
        let events: Vec<SessionEvent> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let kinds: Vec<&str> = events
            .iter()
            .map(|e| match e {
                SessionEvent::SessionStarted { .. } => "started",
                SessionEvent::SessionResumed { .. } => "resumed",
                SessionEvent::UserMessage { .. } => "user",
                SessionEvent::AssistantMessage { .. } => "assistant",
                SessionEvent::ToolResult { .. } => "tool",
                SessionEvent::Usage { .. } => "usage",
                SessionEvent::Compaction { .. } => "compaction",
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                "started",
                "user",
                "usage",
                "assistant",
                "tool",
                "usage",
                "assistant"
            ]
        );
        assert_eq!(writer.usage().prompt_tokens, 350);
        assert_eq!(writer.usage().completion_tokens, 35);
        assert_eq!(writer.usage().model_calls, 2);
        let _ = std::fs::remove_dir_all(&tmp);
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
    async fn context_warning_emits_when_bulky_tool_output_crosses_threshold() {
        let mut r1 = tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]);
        r1["usage"] = json!({ "prompt_tokens": 200, "completion_tokens": 20 });
        let mut r2 = text_reply("read it");
        r2["usage"] = json!({ "prompt_tokens": 500, "completion_tokens": 10 });
        let (url, _) = fake_ollama(vec![(200, r1.to_string()), (200, r2.to_string())]).await;

        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut policy = policy::Policy::default();
        let mut history = vec![Message::User("read Cargo.toml".into())];
        let mut context = ContextManager::new(crate::context::ContextBudget {
            context_window: 1024,
            reserve_output_tokens: 256,
            compact_threshold_pct: 50, // threshold = 384 tokens
        });

        let (tx, mut rx) = mpsc::channel(64);
        let (outcome, warnings) = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move {
                let mut warnings = Vec::new();
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::ContextWarning {
                        estimated_tokens,
                        threshold_tokens,
                        context_window,
                    } = ev
                    {
                        warnings.push((estimated_tokens, threshold_tokens, context_window));
                    }
                }
                warnings
            }
        );

        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(
            warnings
                .iter()
                .any(|&(est, thresh, win)| est >= thresh && thresh == 384 && win == 1024),
            "expected ContextWarning, got {warnings:?}"
        );
    }

    #[tokio::test]
    async fn stage1_compaction_elides_old_tool_result_while_preserving_jsonl() {
        let tmp = std::env::temp_dir().join(format!("capy_stage1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let project = tmp.join("repo");
        let data_dir = tmp.join("data");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&data_dir).unwrap();

        let big_content = (0..120)
            .map(|i| format!("line {i}: {}", "x".repeat(40)))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(project.join("a.txt"), &big_content).unwrap();
        std::fs::write(project.join("b.txt"), &big_content).unwrap();
        std::fs::write(project.join("c.txt"), &big_content).unwrap();

        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "read_file", json!({ "path": "a.txt" }))]).to_string(),
            ),
            (
                200,
                tool_reply(&[("c2", "read_file", json!({ "path": "b.txt" }))]).to_string(),
            ),
            (
                200,
                tool_reply(&[("c3", "read_file", json!({ "path": "c.txt" }))]).to_string(),
            ),
            (200, text_reply("all three read").to_string()),
        ])
        .await;

        let mut registry = tools::Registry::new();
        registry.register(tools::ReadFileTool::boxed(
            tools::PathGuard::default_for(&project).unwrap(),
        ));
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 6 };
        let mut policy = policy::Policy::default();
        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("read all".into()),
        ];
        // Tight window so after 3 bulky reads (~4500 tokens), turn 4 triggers Stage 1.
        let mut context = ContextManager::new(crate::context::ContextBudget {
            context_window: 4096,
            reserve_output_tokens: 1024,
            compact_threshold_pct: 70, // threshold = 2150 tokens
        });

        let (tx, mut rx) = mpsc::channel(64);
        let (outcome, compacted_stages) = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: Some(&mut writer),
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move {
                let mut stages = Vec::new();
                while let Some(ev) = rx.recv().await {
                    if let AgentEvent::Compacted { stage, summary } = ev {
                        stages.push((stage, summary));
                    }
                }
                stages
            }
        );

        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(
            compacted_stages.iter().any(|(stage, _)| *stage == 1),
            "expected Stage 1 compaction, got {compacted_stages:?}"
        );

        // Request 4 (index 3) should have turn 1's output elided and turn 3's output verbatim.
        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 4);
        let req4_msgs = messages(&requests, 3);
        let c1_msg = req4_msgs
            .iter()
            .find(|m| m["tool_call_id"] == "c1")
            .unwrap()["content"]
            .as_str()
            .unwrap();
        assert!(
            c1_msg.starts_with("[output of read_file (a.txt) elided:"),
            "{c1_msg}"
        );
        let c3_msg = req4_msgs
            .iter()
            .find(|m| m["tool_call_id"] == "c3")
            .unwrap()["content"]
            .as_str()
            .unwrap();
        assert!(c3_msg.contains("line 0:"), "recent c3 should stay verbatim");

        // JSONL transcript on disk must retain the full un-elided c1 output.
        let raw_jsonl = std::fs::read_to_string(writer.path()).unwrap();
        assert!(
            raw_jsonl.contains("line 119:"),
            "JSONL transcript should preserve full raw tool output"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn stage2_compaction_summarizes_tool_lessly_persists_checkpoint_and_replays() {
        let tmp = std::env::temp_dir().join(format!("capy_stage2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let project = tmp.join("repo");
        let data_dir = tmp.join("data");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&data_dir).unwrap();

        let mut summary_reply = text_reply("Summary: edited src/parse.rs line 25.");
        summary_reply["usage"] = json!({ "prompt_tokens": 180, "completion_tokens": 25 });
        let mut final_reply = text_reply("continuing after compaction");
        final_reply["usage"] = json!({ "prompt_tokens": 300, "completion_tokens": 15 });

        let (url, seen) = fake_ollama(vec![
            (200, summary_reply.to_string()),
            (200, final_reply.to_string()),
        ])
        .await;

        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 5 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut policy = policy::Policy::default();
        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();

        // Pre-populate 3 turns of prose (so Stage 1 has no bulky ToolResults to elide)
        // that push past a tight 1024-token window.
        let filler = "detailed architecture discussion ".repeat(40);
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("fix parse_duration in src/parse.rs".into()),
            Message::Assistant {
                text: Some(format!("turn 1: {filler}")),
                tool_calls: vec![],
            },
            Message::User(format!("turn 2: {filler}")),
            Message::Assistant {
                text: Some(format!("turn 2 reply: {filler}")),
                tool_calls: vec![],
            },
            Message::User("now check what we changed".into()),
        ];
        for msg in &history[1..] {
            match msg {
                Message::User(text) => writer
                    .append(&SessionEvent::UserMessage {
                        text: text.clone(),
                        ts: session::utc_now_rfc3339(),
                    })
                    .unwrap(),
                Message::Assistant { text, tool_calls } => writer
                    .append(&SessionEvent::AssistantMessage {
                        text: text.clone(),
                        tool_calls: tool_calls.clone(),
                        ts: session::utc_now_rfc3339(),
                    })
                    .unwrap(),
                _ => {}
            }
        }

        let mut context = ContextManager::new(crate::context::ContextBudget {
            context_window: 1024,
            reserve_output_tokens: 256,
            compact_threshold_pct: 60, // threshold = 460 tokens
        });

        let (tx, mut rx) = mpsc::channel(64);
        let (outcome, (text_out, compacted_stages)) = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: Some(&mut writer),
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move {
                let mut text = String::new();
                let mut stages = Vec::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::TextDelta(s) => text.push_str(&s),
                        AgentEvent::Compacted { stage, summary } => stages.push((stage, summary)),
                        _ => {}
                    }
                }
                (text, stages)
            }
        );

        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert_eq!(text_out, "continuing after compaction");
        assert!(
            compacted_stages.iter().any(|(stage, _)| *stage == 2),
            "expected Stage 2 compaction, got {compacted_stages:?}"
        );

        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 2);
        // Request 0 is the tool-less summarizer call with low reasoning effort.
        assert!(
            requests[0].get("tools").is_none(),
            "summarizer call must not pass tools: {}",
            requests[0]
        );
        assert_eq!(requests[0]["reasoning_effort"], "low");
        // Normal turns do not set reasoning_effort.
        assert!(requests[1].get("reasoning_effort").is_none());
        // Request 1 is the compacted conversation preserving original task + summary + latest user turn.
        let req1_msgs = messages(&requests, 1);
        assert_eq!(
            req1_msgs[1]["content"],
            "fix parse_duration in src/parse.rs"
        );
        assert!(
            req1_msgs[2]["content"]
                .as_str()
                .unwrap()
                .contains("edited src/parse.rs line 25."),
            "{req1_msgs:#?}"
        );
        assert_eq!(req1_msgs[3]["content"], "now check what we changed");

        // Summarizer usage (180+25) + real turn usage (300+15) both counted in TokenTotals.
        assert_eq!(writer.usage().prompt_tokens, 480);
        assert_eq!(writer.usage().completion_tokens, 40);
        assert_eq!(writer.usage().model_calls, 2);

        // Reloading the JSONL transcript reproduces the exact compacted history.
        let loaded = session::load_session(writer.path()).unwrap();
        assert_eq!(loaded.messages, history[1..]);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn stage2_loop_guard_never_summarizes_twice_on_same_turn() {
        // Return a huge summary that is STILL over threshold; agent must still make
        // only 1 summarizer call + 1 normal model call and emit ContextWarning.
        let huge_summary = "still very long summary ".repeat(150);
        let (url, seen) = fake_ollama(vec![
            (200, text_reply(&huge_summary).to_string()),
            (200, text_reply("final answer").to_string()),
        ])
        .await;

        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let config = Config { max_turns: 3 };
        let registry = default_registry(DEFAULT_TIMEOUT);
        let mut policy = policy::Policy::default();
        let filler = "long message ".repeat(100);
        let mut history = vec![
            Message::System("sys".into()),
            Message::User("orig".into()),
            Message::Assistant {
                text: Some(filler.clone()),
                tool_calls: vec![],
            },
            Message::User("latest".into()),
        ];
        let mut context = ContextManager::new(crate::context::ContextBudget {
            context_window: 1024,
            reserve_output_tokens: 256,
            compact_threshold_pct: 50,
        });

        let (tx, mut rx) = mpsc::channel(64);
        let (outcome, warned) = tokio::join!(
            run_cancellable(
                Runtime {
                    provider: &provider,
                    config: &config,
                    registry: &registry,
                },
                TurnState {
                    policy: &mut policy,
                    history: &mut history,
                    session: None,
                    context: &mut context,
                },
                tx,
                std::future::pending::<()>(),
            ),
            async move {
                let mut warned = false;
                while let Some(ev) = rx.recv().await {
                    if matches!(ev, AgentEvent::ContextWarning { .. }) {
                        warned = true;
                    }
                }
                warned
            }
        );

        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(
            warned,
            "expected ContextWarning after still-over-threshold Stage 2"
        );
        assert_eq!(seen.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn stage2_summary_times_out_cleanly() {
        let (url, _) = crate::testutil::fake_ollama_stream_hold(
            vec![b"data: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\"}}]}\n\n".to_vec()],
            Duration::from_secs(5),
            vec![],
        )
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "fake");
        let msgs = [
            Message::System("summarize".into()),
            Message::User("transcript".into()),
        ];

        let mut use_reasoning = true;
        let err = run_stage2_summary(
            &provider,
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
        let (url, seen) = fake_ollama(vec![
            (
                400,
                r#"{"error":{"message":"model does not support thinking"}}"#.into(),
            ),
            (200, text_reply("compact summary").to_string()),
        ])
        .await;
        let provider = crate::ollama::OllamaProvider::with_url(url, "llama3.1");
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

        let requests = seen.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0]["reasoning_effort"], "low");
        assert!(requests[1].get("reasoning_effort").is_none());
    }

    // In-memory Provider with zero HTTP or Ollama wire types, proving agent.rs
    // runs against any `dyn Provider` implementation.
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
                    text: None,
                    tool_calls: vec![crate::message::ToolCall {
                        id: "c1".into(),
                        name: "echo".into(),
                        arguments: r#"{"input":"hello from fake"}"#.into(),
                        opaque_metadata: None,
                    }],
                    usage: Some((10, 5)),
                },
            ),
            (
                vec![
                    StreamEvent::Text("echoed: ".into()),
                    StreamEvent::Text("hello from fake".into()),
                ],
                provider::Reply {
                    text: Some("echoed: hello from fake".into()),
                    tool_calls: Vec::new(),
                    usage: Some((20, 8)),
                },
            ),
        ]);

        let mut registry = tools::Registry::new();
        registry.register(EchoTool::boxed());
        let mut policy = policy::Policy::default().with_override("echo", policy::Decision::Allow);
        let config = Config { max_turns: 5 };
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
}
