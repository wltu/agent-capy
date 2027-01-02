use crate::ReplayError;
use capy_core::agent::{self, AgentEvent, ApprovalDecision, TurnOutcome};
use capy_core::context::ContextManager;
use capy_core::message::Message;
use capy_core::policy::Policy;
use capy_core::provider::{ChatFuture, ChatOptions, Provider, Reply, StreamEvent};
use capy_core::session::{
    self, RequestKind, SessionEvent, canonical_json_string, hash_messages, hash_tool_specs,
    read_raw_events, resolve_active_timeline,
};
use capy_core::tool::{Registry, SideEffect, Tool, ToolError, ToolFuture, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use similar::TextDiff;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DivergenceKind {
    RequestMismatch,
    ToolCallMismatch,
    ExtraStep,
    MissingStep,
    MissingMetadata,
}

impl DivergenceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RequestMismatch => "request_mismatch",
            Self::ToolCallMismatch => "tool_call_mismatch",
            Self::ExtraStep => "extra_step",
            Self::MissingStep => "missing_step",
            Self::MissingMetadata => "missing_metadata",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Divergence {
    pub step: u32,
    pub kind: DivergenceKind,
    pub field: String,
    pub unified_diff: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayReport {
    pub session_id: String,
    pub matched: bool,
    pub strict: bool,
    pub steps_replayed: u32,
    pub elapsed_ms: u64,
    pub project_root: Option<PathBuf>,
    pub divergences: Vec<Divergence>,
}

impl ReplayReport {
    pub fn format_summary(&self) -> String {
        if self.matched {
            format!(
                "replay OK ({}): {} step(s) verified in {} ms (0 divergences)",
                session::short_id_str(&self.session_id),
                self.steps_replayed,
                self.elapsed_ms
            )
        } else {
            let mut out = format!(
                "replay DIVERGED ({}): {} divergence(s) across {} step(s) ({} ms)",
                session::short_id_str(&self.session_id),
                self.divergences.len(),
                self.steps_replayed,
                self.elapsed_ms
            );
            if let Some(first) = self.divergences.first() {
                out.push_str(&format!(
                    "\nfirst divergence at step {} [{} · {}]:\n{}",
                    first.step,
                    first.kind.as_str(),
                    first.field,
                    first.unified_diff
                ));
            }
            out
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ReplayOverrides {
    /// Override the system prompt (e.g., to test harness prompt edits).
    pub system_prompt: Option<String>,
    /// Override the tool specs (e.g., to test tool schema/description changes).
    pub tool_specs: Option<Vec<ToolSpec>>,
    /// Override sampling temperature forwarded to the agent loop.
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct ReplayOptions {
    pub strict: bool,
    pub overrides: ReplayOverrides,
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    messages_hash: String,
    tools_hash: String,
    temperature: Option<f32>,
    reasoning_effort: Option<String>,
    request_json: Option<Value>,
}

#[derive(Debug, Clone)]
struct RecordedCall {
    step: u32,
    kind: RequestKind,
    request: Option<RecordedRequest>,
    expected_messages: Vec<Message>,
    expected_tools: Vec<ToolSpec>,
    reply: Reply,
}

#[derive(Debug, Clone)]
struct RecordedToolOutcome {
    content: String,
    is_error: bool,
}

#[derive(Debug, Clone)]
struct RecordedApproval {
    tool: String,
    decision: ApprovalDecision,
}

struct ParsedTranscript {
    session_id: String,
    model: String,
    project_root: Option<PathBuf>,
    system_prompt: String,
    tool_specs: Vec<ToolSpec>,
    prompt_turns: Vec<String>,
    main_calls: Vec<RecordedCall>,
    stage2_calls: Vec<RecordedCall>,
    tool_outcomes_by_args: BTreeMap<(String, String), VecDeque<RecordedToolOutcome>>,
    tool_outcomes_by_name: BTreeMap<String, VecDeque<RecordedToolOutcome>>,
    declined_previews_by_args: BTreeMap<(String, String), VecDeque<String>>,
    approvals_by_call_id: BTreeMap<String, ApprovalDecision>,
    approvals_by_tool: VecDeque<RecordedApproval>,
    temperature: Option<f32>,
    context_budget: Option<capy_core::context::ContextBudget>,
    has_compaction: bool,
    recorded_max_turns: Option<u32>,
}

fn canonical_args_key(raw_args: &str) -> String {
    match serde_json::from_str::<Value>(raw_args) {
        Ok(val) => canonical_json_string(&val),
        Err(_) => raw_args.trim().to_string(),
    }
}

fn build_unified_diff(expected: &str, actual: &str) -> String {
    let diff = TextDiff::from_lines(expected, actual);
    let mut rendered = diff
        .unified_diff()
        .context_radius(3)
        .header("recorded", "replayed")
        .to_string();
    const MAX_DIFF_CHARS: usize = 8_000;
    if rendered.len() > MAX_DIFF_CHARS {
        let cut = rendered.floor_char_boundary(MAX_DIFF_CHARS);
        rendered.truncate(cut);
        rendered.push_str("\n... [diff truncated]");
    }
    rendered
}

fn parse_transcript(path: &Path) -> Result<ParsedTranscript, ReplayError> {
    let (raw_events, _warnings, _truncate_to) = read_raw_events(path)?;
    let timeline = resolve_active_timeline(&raw_events);

    let mut session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let mut model = "replay-model".to_string();
    let mut project_root: Option<PathBuf> = None;
    let mut system_prompt = String::new();
    let mut saw_snapshot = false;
    let mut active_tool_specs: Vec<ToolSpec> = Vec::new();
    let mut initial_tool_specs: Vec<ToolSpec> = Vec::new();
    let mut seen_tool_names: BTreeSet<String> = BTreeSet::new();

    let mut prompt_turns: Vec<String> = Vec::new();
    let mut history_sim: Vec<Message> = Vec::new();
    let mut main_calls: Vec<RecordedCall> = Vec::new();
    let mut stage2_calls: Vec<RecordedCall> = Vec::new();
    let mut tool_outcomes_by_args: BTreeMap<(String, String), VecDeque<RecordedToolOutcome>> =
        BTreeMap::new();
    let mut tool_outcomes_by_name: BTreeMap<String, VecDeque<RecordedToolOutcome>> =
        BTreeMap::new();
    let mut declined_previews_by_args: BTreeMap<(String, String), VecDeque<String>> =
        BTreeMap::new();
    let mut approvals_by_call_id: BTreeMap<String, ApprovalDecision> = BTreeMap::new();
    let mut approvals_by_tool: VecDeque<RecordedApproval> = VecDeque::new();
    let mut declined_call_ids: BTreeSet<String> = BTreeSet::new();

    let mut pending_main_req: Option<(u32, RecordedRequest)> = None;
    let mut pending_stage2_req: Option<(u32, RecordedRequest)> = None;
    let mut pending_usage: Option<(u32, u32)> = None;
    let mut pending_tool_calls: VecDeque<(String, String, String)> = VecDeque::new();
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LastAssistantKind {
        None,
        Empty,
        TextOnly,
    }

    let mut step_counter = 0u32;
    let mut initial_temperature: Option<f32> = None;
    let mut context_budget: Option<capy_core::context::ContextBudget> = None;
    let mut has_compaction = false;
    let mut recorded_max_turns: Option<u32> = None;
    let mut last_assistant = LastAssistantKind::None;

    for ev in &timeline.events {
        let is_assistant_event = matches!(ev, SessionEvent::AssistantMessage { .. });
        let is_user_event = matches!(ev, SessionEvent::UserMessage { .. });
        if !is_assistant_event && !is_user_event {
            last_assistant = LastAssistantKind::None;
        }
        match ev {
            SessionEvent::SessionStarted {
                id,
                project_root: root,
                model: m,
                ..
            } => {
                session_id = id.clone();
                project_root = Some(root.clone());
                model = m.clone();
            }
            SessionEvent::SessionResumed { model: m, .. } => {
                model = m.clone();
            }
            SessionEvent::SessionSnapshot {
                system_prompt: sp,
                tool_specs: specs,
                context_budget: recorded_budget,
                ..
            } => {
                if recorded_budget.is_some() {
                    context_budget = *recorded_budget;
                }
                if !saw_snapshot {
                    system_prompt = sp.clone();
                    initial_tool_specs = specs.clone();
                    if !sp.is_empty() {
                        history_sim.insert(0, Message::System(sp.clone()));
                    }
                    saw_snapshot = true;
                } else if !sp.is_empty() {
                    if matches!(history_sim.first(), Some(Message::System(_))) {
                        history_sim[0] = Message::System(sp.clone());
                    } else {
                        history_sim.insert(0, Message::System(sp.clone()));
                    }
                }
                active_tool_specs = specs.clone();
            }
            SessionEvent::UserMessage { text, .. } => {
                let is_recovery_nudge = (last_assistant == LastAssistantKind::Empty
                    && (text == agent::TRUNCATED_EMPTY_NUDGE
                        || text == agent::REASONING_ONLY_NUDGE))
                    || (last_assistant == LastAssistantKind::TextOnly
                        && text == agent::TRUNCATED_REPLY_NUDGE);
                last_assistant = LastAssistantKind::None;
                let budget_max_turns = matches!(
                    history_sim.last(),
                    Some(Message::ToolResult { .. }) | Some(Message::Assistant { .. })
                )
                .then(|| agent::parse_turn_budget_notice_max_turns(text))
                .flatten();
                if is_recovery_nudge {
                    if let Some(last_call) = main_calls.last_mut() {
                        last_call.reply.truncated = text == agent::TRUNCATED_EMPTY_NUDGE
                            || text == agent::TRUNCATED_REPLY_NUDGE;
                    }
                } else if let Some(max_turns) = budget_max_turns {
                    recorded_max_turns = recorded_max_turns.or(Some(max_turns));
                } else {
                    prompt_turns.push(text.clone());
                }
                history_sim.push(Message::User(text.clone()));
            }
            SessionEvent::RequestSent {
                step,
                kind,
                messages_hash,
                tools_hash,
                temperature,
                reasoning_effort,
                request_json,
                ..
            } => {
                if initial_temperature.is_none() && *kind == RequestKind::Main {
                    initial_temperature = *temperature;
                }
                let rec = RecordedRequest {
                    messages_hash: messages_hash.clone(),
                    tools_hash: tools_hash.clone(),
                    temperature: *temperature,
                    reasoning_effort: reasoning_effort.clone(),
                    request_json: request_json.clone(),
                };
                match kind {
                    RequestKind::Main => pending_main_req = Some((*step, rec)),
                    RequestKind::Stage2Summary => pending_stage2_req = Some((*step, rec)),
                }
            }
            SessionEvent::Usage {
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                pending_usage = Some((*prompt_tokens, *completion_tokens));
            }
            SessionEvent::AssistantMessage {
                text,
                reasoning,
                tool_calls,
                ..
            } => {
                step_counter += 1;
                let (step, request) = match pending_main_req.take() {
                    Some((s, r)) => (s, Some(r)),
                    None => (step_counter, None),
                };
                let usage = pending_usage.take();
                pending_tool_calls.clear();
                for tc in tool_calls {
                    seen_tool_names.insert(tc.name.clone());
                    pending_tool_calls.push_back((
                        tc.id.clone(),
                        tc.name.clone(),
                        canonical_args_key(&tc.arguments),
                    ));
                }
                last_assistant = if !tool_calls.is_empty() {
                    LastAssistantKind::None
                } else if text.as_deref().is_none_or(|t| t.trim().is_empty()) {
                    LastAssistantKind::Empty
                } else {
                    LastAssistantKind::TextOnly
                };
                main_calls.push(RecordedCall {
                    step,
                    kind: RequestKind::Main,
                    request,
                    expected_messages: history_sim.clone(),
                    expected_tools: active_tool_specs.clone(),
                    reply: Reply {
                        text: text.clone(),
                        reasoning: reasoning.clone(),
                        tool_calls: tool_calls.clone(),
                        usage,
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    },
                });
                history_sim.push(Message::Assistant {
                    text: text.clone(),
                    reasoning: reasoning.clone(),
                    tool_calls: tool_calls.clone(),
                });
            }
            SessionEvent::ApprovalRecorded {
                call_id,
                tool,
                decision,
                ..
            } => {
                if !call_id.is_empty() {
                    approvals_by_call_id.insert(call_id.clone(), *decision);
                    if *decision == ApprovalDecision::Decline {
                        declined_call_ids.insert(call_id.clone());
                    }
                }
                approvals_by_tool.push_back(RecordedApproval {
                    tool: tool.clone(),
                    decision: *decision,
                });
            }
            SessionEvent::ToolResult {
                call_id,
                content,
                is_error,
                ..
            } => {
                let matched_call = if !call_id.is_empty()
                    && let Some(pos) = pending_tool_calls
                        .iter()
                        .position(|(id, _, _)| id == call_id)
                {
                    pending_tool_calls.remove(pos)
                } else {
                    pending_tool_calls.pop_front()
                };
                let is_truncated_tool_args =
                    *is_error && content.contains(agent::TRUNCATED_TOOL_ARGS_MARKER);
                if is_truncated_tool_args && let Some(last_call) = main_calls.last_mut() {
                    last_call.reply.truncated = true;
                }
                if let Some((matched_id, tool_name, args_key)) = matched_call {
                    if is_truncated_tool_args {
                        // Malformed truncated tool arguments fail inside `parse_input` before
                        // `Tool::run`, so do not enqueue a tool outcome.
                    } else {
                        let was_declined = (!matched_id.is_empty()
                            && declined_call_ids.contains(&matched_id))
                            || extract_declined_preview(&tool_name, content).is_some();
                        if was_declined
                            && let Some(preview) = extract_declined_preview(&tool_name, content)
                        {
                            // Declined calls are handled before `Tool::run`, so record their
                            // original preview text instead of queueing a `Tool::run` outcome.
                            declined_previews_by_args
                                .entry((tool_name, args_key))
                                .or_default()
                                .push_back(preview);
                        } else {
                            let outcome = RecordedToolOutcome {
                                content: content.clone(),
                                is_error: *is_error,
                            };
                            tool_outcomes_by_args
                                .entry((tool_name.clone(), args_key))
                                .or_default()
                                .push_back(outcome.clone());
                            tool_outcomes_by_name
                                .entry(tool_name)
                                .or_default()
                                .push_back(outcome);
                        }
                    }
                }
                history_sim.push(Message::ToolResult {
                    call_id: call_id.clone(),
                    content: content.clone(),
                    is_error: *is_error,
                });
            }
            SessionEvent::CompactionStage1 {
                kept_recent,
                reasoning_only,
                ..
            } => {
                has_compaction = true;
                if *reasoning_only {
                    capy_core::context::elide_old_reasoning_and_prose(
                        &mut history_sim,
                        *kept_recent,
                    );
                } else {
                    capy_core::context::elide_old_tool_outputs(&mut history_sim, *kept_recent);
                }
            }
            SessionEvent::Compaction {
                summary, kept_tail, ..
            } => {
                has_compaction = true;
                if let Some((step, req)) = pending_stage2_req.take() {
                    let usage = pending_usage.take();
                    stage2_calls.push(RecordedCall {
                        step,
                        kind: RequestKind::Stage2Summary,
                        request: Some(req),
                        expected_messages: Vec::new(),
                        expected_tools: Vec::new(),
                        reply: Reply {
                            text: Some(summary.clone()),
                            reasoning: None,
                            tool_calls: Vec::new(),
                            usage,
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        },
                    });
                }
                capy_core::context::apply_compaction_to_messages(
                    &mut history_sim,
                    *kept_tail,
                    summary,
                );
            }
            _ => {}
        }
    }

    // For legacy v0.1 transcripts lacking SessionSnapshot, synthesize stub ToolSpecs
    // for every tool name referenced in the transcript.
    if initial_tool_specs.is_empty() {
        for name in seen_tool_names {
            initial_tool_specs.push(ToolSpec {
                name,
                description: "replayed tool".to_string(),
                parameters: serde_json::json!({ "type": "object", "properties": {} }),
            });
        }
    }

    if !saw_snapshot {
        let cwd_str = project_root
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ".".to_string());
        system_prompt = capy_core::prompts::Prompts::builtin().system(&cwd_str);
    }

    Ok(ParsedTranscript {
        session_id,
        model,
        project_root,
        system_prompt,
        tool_specs: initial_tool_specs,
        prompt_turns,
        main_calls,
        stage2_calls,
        tool_outcomes_by_args,
        tool_outcomes_by_name,
        declined_previews_by_args,
        approvals_by_call_id,
        approvals_by_tool,
        temperature: initial_temperature,
        context_budget,
        has_compaction,
        recorded_max_turns,
    })
}

fn extract_declined_preview(tool_name: &str, content: &str) -> Option<String> {
    let prefix = format!("The user declined this {tool_name} call: ");
    let rest = content.strip_prefix(&prefix)?;
    let (preview, _) = rest.split_once("\nDo not run it again.")?;
    Some(preview.to_string())
}

struct ReplayProviderState {
    main_calls: VecDeque<RecordedCall>,
    stage2_calls: VecDeque<RecordedCall>,
    divergences: Vec<Divergence>,
    steps_replayed: u32,
    strict: bool,
}

/// Offline `Provider` that verifies incoming requests against a recorded transcript
/// and replays the recorded model replies with zero network I/O.
pub struct ReplayProvider {
    model: String,
    state: Arc<Mutex<ReplayProviderState>>,
    current_step: Arc<std::sync::atomic::AtomicU32>,
}

impl ReplayProvider {
    fn new(
        model: String,
        main_calls: Vec<RecordedCall>,
        stage2_calls: Vec<RecordedCall>,
        strict: bool,
        current_step: Arc<std::sync::atomic::AtomicU32>,
    ) -> Self {
        Self {
            model,
            state: Arc::new(Mutex::new(ReplayProviderState {
                main_calls: VecDeque::from(main_calls),
                stage2_calls: VecDeque::from(stage2_calls),
                divergences: Vec::new(),
                steps_replayed: 0,
                strict,
            })),
            current_step,
        }
    }

    pub fn divergences(&self) -> Vec<Divergence> {
        self.state
            .lock()
            .expect("replay provider lock")
            .divergences
            .clone()
    }

    pub fn steps_replayed(&self) -> u32 {
        self.state
            .lock()
            .expect("replay provider lock")
            .steps_replayed
    }

    fn record_missing_remaining(&self) {
        let mut st = self.state.lock().expect("replay provider lock");
        while let Some(call) = st.main_calls.pop_front() {
            st.divergences.push(Divergence {
                step: call.step,
                kind: DivergenceKind::MissingStep,
                field: "steps".into(),
                unified_diff: format!(
                    "--- recorded\n+++ replayed\n-step {} was recorded but never requested during replay",
                    call.step
                ),
            });
        }
    }
}

impl Provider for ReplayProvider {
    fn name(&self) -> &str {
        "replay"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn endpoint_display(&self) -> &str {
        "offline://replay"
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        let state = Arc::clone(&self.state);
        let current_step = Arc::clone(&self.current_step);
        Box::pin(async move {
            let reply = {
                let mut st = state.lock().expect("replay provider lock");
                let actual_msg_hash = hash_messages(messages);
                let actual_tools_hash = hash_tool_specs(tools);

                // Route Stage-2 summary requests to their dedicated queue so compaction
                // never steals or desyncs a `Main` assistant turn.
                let is_stage2_req = tools.is_empty()
                    && !st.stage2_calls.is_empty()
                    && (options.reasoning_effort.is_some()
                        || st.stage2_calls.front().is_some_and(|c| {
                            c.request
                                .as_ref()
                                .is_some_and(|r| r.messages_hash == actual_msg_hash)
                        }));

                let next_call = if is_stage2_req {
                    st.stage2_calls.pop_front()
                } else {
                    st.main_calls.pop_front()
                };

                let Some(call) = next_call else {
                    let extra_step = st.steps_replayed + 1;
                    let actual_pretty = serde_json::to_string_pretty(messages).unwrap_or_default();
                    st.divergences.push(Divergence {
                        step: extra_step,
                        kind: DivergenceKind::ExtraStep,
                        field: "steps".into(),
                        unified_diff: build_unified_diff("", &actual_pretty),
                    });
                    return Ok(Reply {
                        text: Some("[replay stopped: extra turn]".into()),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        usage: None,
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    });
                };

                if call.kind == RequestKind::Main {
                    st.steps_replayed += 1;
                    current_step.store(call.step, std::sync::atomic::Ordering::SeqCst);
                }

                match &call.request {
                    Some(req) => {
                        let mut mismatched_fields = Vec::new();
                        if actual_msg_hash != req.messages_hash {
                            mismatched_fields.push("messages");
                        }
                        if actual_tools_hash != req.tools_hash {
                            mismatched_fields.push("tools");
                        }
                        if req.temperature != options.temperature {
                            mismatched_fields.push("temperature");
                        }
                        if req.reasoning_effort.as_deref() != options.reasoning_effort {
                            mismatched_fields.push("reasoning_effort");
                        }

                        if !mismatched_fields.is_empty() {
                            let expected_val = req.request_json.clone().unwrap_or_else(|| {
                                serde_json::json!({
                                    "messages": &call.expected_messages,
                                    "tools": &call.expected_tools,
                                    "temperature": req.temperature,
                                    "reasoning_effort": &req.reasoning_effort,
                                })
                            });
                            let actual_val = serde_json::json!({
                                "messages": messages,
                                "tools": tools,
                                "temperature": options.temperature,
                                "reasoning_effort": options.reasoning_effort,
                            });
                            let expected_pretty = serde_json::to_string_pretty(
                                &session::canonicalize_json(&expected_val),
                            )
                            .unwrap_or_default();
                            let actual_pretty = serde_json::to_string_pretty(
                                &session::canonicalize_json(&actual_val),
                            )
                            .unwrap_or_default();
                            st.divergences.push(Divergence {
                                step: call.step,
                                kind: DivergenceKind::RequestMismatch,
                                field: mismatched_fields.join(","),
                                unified_diff: build_unified_diff(&expected_pretty, &actual_pretty),
                            });
                        }
                    }
                    None => {
                        if st.strict {
                            st.divergences.push(Divergence {
                                step: call.step,
                                kind: DivergenceKind::MissingMetadata,
                                field: "request_sent".into(),
                                unified_diff: format!(
                                    "--- recorded\n+++ replayed\n-step {} is missing RequestSent metadata required by --strict",
                                    call.step
                                ),
                            });
                        } else if !call.expected_messages.is_empty() {
                            // Compare message sequence skipping system prompt if legacy transcript had no SessionSnapshot.
                            let cmp_actual: &[Message] =
                                if matches!(messages.first(), Some(Message::System(_)))
                                    && !matches!(
                                        call.expected_messages.first(),
                                        Some(Message::System(_))
                                    )
                                {
                                    &messages[1..]
                                } else {
                                    messages
                                };
                            if cmp_actual != call.expected_messages.as_slice() {
                                let exp = serde_json::to_string_pretty(&call.expected_messages)
                                    .unwrap_or_default();
                                let act =
                                    serde_json::to_string_pretty(cmp_actual).unwrap_or_default();
                                st.divergences.push(Divergence {
                                    step: call.step,
                                    kind: DivergenceKind::RequestMismatch,
                                    field: "messages".into(),
                                    unified_diff: build_unified_diff(&exp, &act),
                                });
                            }
                        }
                    }
                }

                call.reply
            };

            if let Some(tx) = sink {
                if let Some(text) = &reply.text
                    && !text.is_empty()
                {
                    let _ = tx.send(StreamEvent::Text(text.clone())).await;
                }
                for tc in &reply.tool_calls {
                    let _ = tx
                        .send(StreamEvent::ToolCallStarted {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                        })
                        .await;
                }
            }

            Ok(reply)
        })
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        serde_json::json!({
            "model": self.model,
            "messages": messages,
            "tools": tools,
        })
    }
}

struct ReplayToolShared {
    by_args: BTreeMap<(String, String), VecDeque<RecordedToolOutcome>>,
    by_name: BTreeMap<String, VecDeque<RecordedToolOutcome>>,
    declined_previews: BTreeMap<(String, String), VecDeque<String>>,
    current_step: Arc<std::sync::atomic::AtomicU32>,
    divergences: Vec<Divergence>,
}

struct ReplayTool {
    spec: ToolSpec,
    shared: Arc<Mutex<ReplayToolShared>>,
}

impl Tool for ReplayTool {
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn preview(&self, input: &Value) -> Result<String, ToolError> {
        let key = canonical_json_string(input);
        let mut guard = self.shared.lock().expect("replay tool lock");
        if let Some(q) = guard
            .declined_previews
            .get_mut(&(self.spec.name.clone(), key.clone()))
            && let Some(prev) = q.pop_front()
        {
            return Ok(prev);
        }
        Ok(format!("{} {}", self.spec.name, key))
    }

    fn is_read_only(&self) -> bool {
        false
    }

    fn side_effect(&self) -> SideEffect {
        SideEffect::ReadOnly
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        let name = self.spec.name.clone();
        let shared = Arc::clone(&self.shared);
        Box::pin(async move {
            let key = canonical_json_string(&input);
            let outcome = {
                let mut guard = shared.lock().expect("replay tool lock");
                let step = guard.current_step.load(std::sync::atomic::Ordering::SeqCst);
                if let Some(q) = guard.by_args.get_mut(&(name.clone(), key.clone()))
                    && let Some(item) = q.pop_front()
                {
                    // Also pop matching item from fallback queue to keep counts aligned.
                    if let Some(nq) = guard.by_name.get_mut(&name) {
                        let _ = nq.pop_front();
                    }
                    Some(item)
                } else if let Some(nq) = guard.by_name.get_mut(&name)
                    && let Some(item) = nq.pop_front()
                {
                    guard.divergences.push(Divergence {
                        step,
                        kind: DivergenceKind::ToolCallMismatch,
                        field: format!("tool_args:{name}"),
                        unified_diff: format!(
                            "--- recorded\n+++ replayed\n+unexpected arguments for `{name}`: {key}"
                        ),
                    });
                    Some(item)
                } else {
                    guard.divergences.push(Divergence {
                        step,
                        kind: DivergenceKind::ToolCallMismatch,
                        field: format!("tool:{name}"),
                        unified_diff: format!(
                            "--- recorded\n+++ replayed\n+unrecorded tool call `{name}` with {key}"
                        ),
                    });
                    None
                }
            };

            match outcome {
                Some(RecordedToolOutcome { content, is_error }) => {
                    if is_error {
                        let stripped = content.strip_prefix("error: ").unwrap_or(&content);
                        Err(ToolError::Execution(stripped.to_string()))
                    } else {
                        Ok(content)
                    }
                }
                None => Err(ToolError::Execution(format!(
                    "no recorded tool result for `{name}`"
                ))),
            }
        })
    }
}

/// Builds a side-effect-free `capy_core::tool::Registry` serving recorded `ToolResult`s.
pub struct ReplayToolRegistry {
    registry: Registry,
    shared: Arc<Mutex<ReplayToolShared>>,
}

impl ReplayToolRegistry {
    fn new(
        specs: &[ToolSpec],
        by_args: BTreeMap<(String, String), VecDeque<RecordedToolOutcome>>,
        by_name: BTreeMap<String, VecDeque<RecordedToolOutcome>>,
        declined_previews: BTreeMap<(String, String), VecDeque<String>>,
        current_step: Arc<std::sync::atomic::AtomicU32>,
    ) -> Self {
        let shared = Arc::new(Mutex::new(ReplayToolShared {
            by_args,
            by_name,
            declined_previews,
            current_step,
            divergences: Vec::new(),
        }));
        let mut registry = Registry::new();
        let mut added = BTreeSet::new();
        for spec in specs {
            if added.insert(spec.name.clone()) {
                registry.register(Box::new(ReplayTool {
                    spec: spec.clone(),
                    shared: Arc::clone(&shared),
                }));
            }
        }
        Self { registry, shared }
    }

    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    pub fn divergences(&self) -> Vec<Divergence> {
        self.shared
            .lock()
            .expect("replay tool lock")
            .divergences
            .clone()
    }
}

/// Replays a saved JSONL session offline through the real `agent::run_cancellable` loop
/// with zero HTTP calls and zero real tool execution.
pub async fn replay_transcript(
    path: &Path,
    opts: ReplayOptions,
) -> Result<ReplayReport, ReplayError> {
    let started = Instant::now();
    let parsed = parse_transcript(path)?;

    let system_prompt = opts
        .overrides
        .system_prompt
        .unwrap_or_else(|| parsed.system_prompt.clone());
    let tool_specs = opts
        .overrides
        .tool_specs
        .unwrap_or_else(|| parsed.tool_specs.clone());
    let temperature = opts.overrides.temperature.or(parsed.temperature);

    let main_calls_len = parsed.main_calls.len() as u32;
    let current_step = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let provider = ReplayProvider::new(
        parsed.model.clone(),
        parsed.main_calls,
        parsed.stage2_calls,
        opts.strict,
        Arc::clone(&current_step),
    );
    let replay_tools = ReplayToolRegistry::new(
        &tool_specs,
        parsed.tool_outcomes_by_args,
        parsed.tool_outcomes_by_name,
        parsed.declined_previews_by_args,
        current_step,
    );

    let mut history: Vec<Message> = Vec::new();
    if !system_prompt.is_empty() {
        history.push(Message::System(system_prompt));
    }
    let mut policy = Policy::default();
    let mut context = if parsed.has_compaction {
        ContextManager::new(parsed.context_budget.unwrap_or_default())
    } else {
        // Avoid spurious Stage-1/Stage-2 compaction during replay unless the recorded
        // session itself contained compaction events.
        ContextManager::new(capy_core::context::ContextBudget {
            context_window: u32::MAX / 2,
            reserve_output_tokens: 0,
            compact_threshold_pct: 95,
        })
    };

    let agent_config = agent::Config {
        max_turns: parsed
            .recorded_max_turns
            .unwrap_or_else(|| main_calls_len.saturating_add(100).max(1000)),
        temperature,
    };

    let approvals_by_id = Arc::new(Mutex::new(parsed.approvals_by_call_id));
    let approvals_by_tool = Arc::new(Mutex::new(parsed.approvals_by_tool));

    for prompt in parsed.prompt_turns {
        history.push(Message::User(prompt));
        let (tx, mut rx) = mpsc::channel::<AgentEvent>(128);
        let approvals_id_task = Arc::clone(&approvals_by_id);
        let approvals_tool_task = Arc::clone(&approvals_by_tool);
        let consumer = tokio::spawn(async move {
            let mut active_call_id: Option<String> = None;
            while let Some(ev) = rx.recv().await {
                match ev {
                    AgentEvent::ToolCallArguments { id, .. } => {
                        active_call_id = (!id.is_empty()).then_some(id);
                    }
                    AgentEvent::ApprovalNeeded { tool, respond, .. } => {
                        let decision = {
                            let by_id = active_call_id.as_deref().and_then(|cid| {
                                approvals_id_task
                                    .lock()
                                    .expect("approvals id lock")
                                    .remove(cid)
                            });
                            if let Some(d) = by_id {
                                Some(d)
                            } else if approvals_id_task
                                .lock()
                                .expect("approvals id lock")
                                .is_empty()
                            {
                                // Fallback for legacy/empty call_id transcripts without recorded IDs.
                                let mut q =
                                    approvals_tool_task.lock().expect("approvals tool lock");
                                if q.front().is_some_and(|a| a.tool == tool) {
                                    q.pop_front().map(|a| a.decision)
                                } else {
                                    None
                                }
                            } else {
                                // Call was not in recorded approvals (e.g. originally auto-allowed).
                                None
                            }
                        }
                        .unwrap_or(ApprovalDecision::Approve);
                        let _ = respond.send(decision);
                    }
                    _ => {}
                }
            }
        });

        let rt = agent::Runtime {
            provider: &provider,
            config: &agent_config,
            registry: replay_tools.registry(),
        };
        let state = agent::TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };
        let outcome = agent::run_cancellable(rt, state, tx, std::future::pending::<()>()).await;
        let _ = consumer.await;
        if matches!(outcome, TurnOutcome::Cancelled) {
            break;
        }
    }

    provider.record_missing_remaining();

    let mut divergences = provider.divergences();
    divergences.extend(replay_tools.divergences());
    divergences.sort_by_key(|d| d.step);

    Ok(ReplayReport {
        session_id: parsed.session_id,
        matched: divergences.is_empty(),
        strict: opts.strict,
        steps_replayed: provider.steps_replayed(),
        elapsed_ms: started.elapsed().as_millis() as u64,
        project_root: parsed.project_root,
        divergences,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_core::message::ToolCall;
    use capy_core::provider::{ChatFuture, ChatOptions, Provider, Reply, StreamEvent};
    use capy_core::session::{SessionEvent, SessionWriter};
    use capy_core::tool::{Registry, SideEffect, Tool, ToolError, ToolFuture, ToolSpec};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::TempDir;

    struct ScriptedProvider {
        replies: Mutex<VecDeque<Reply>>,
    }

    impl Provider for ScriptedProvider {
        fn name(&self) -> &str {
            "scripted"
        }
        fn model(&self) -> &str {
            "test-model"
        }
        fn endpoint_display(&self) -> &str {
            "mock://test"
        }
        fn chat_stream<'a>(
            &'a self,
            _messages: &'a [Message],
            _tools: &'a [ToolSpec],
            _options: ChatOptions<'a>,
            _sink: Option<mpsc::Sender<StreamEvent>>,
        ) -> ChatFuture<'a> {
            let reply = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("scripted reply");
            Box::pin(async move { Ok(reply) })
        }
        fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
            serde_json::json!({ "messages": messages, "tools": tools })
        }
    }

    struct CountingEchoTool {
        calls: Arc<AtomicUsize>,
    }

    impl Tool for CountingEchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "echo".into(),
                description: "echo input".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "msg": { "type": "string" } },
                    "required": ["msg"]
                }),
            }
        }
        fn preview(&self, input: &Value) -> Result<String, ToolError> {
            Ok(format!("echo {}", input["msg"].as_str().unwrap_or("")))
        }
        fn is_read_only(&self) -> bool {
            true
        }
        fn side_effect(&self) -> SideEffect {
            SideEffect::ReadOnly
        }
        fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
            let calls = Arc::clone(&self.calls);
            Box::pin(async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(format!("echoed: {}", input["msg"].as_str().unwrap_or("")))
            })
        }
    }

    #[tokio::test]
    async fn exact_replay_and_prompt_divergence_detection() {
        let dir = TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let project = dir.path().join("repo");
        std::fs::create_dir_all(&project).unwrap();

        let real_calls = Arc::new(AtomicUsize::new(0));
        let mut registry = Registry::new();
        registry.register(Box::new(CountingEchoTool {
            calls: Arc::clone(&real_calls),
        }));

        let provider = ScriptedProvider {
            replies: Mutex::new(VecDeque::from([
                Reply {
                    reasoning: None,
                    text: None,
                    tool_calls: vec![ToolCall {
                        id: "c1".into(),
                        name: "echo".into(),
                        arguments: r#"{"msg":"hello"}"#.into(),
                        opaque_metadata: None,
                    }],
                    usage: Some((100, 20)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
                Reply {
                    reasoning: None,
                    text: Some("Done echoing hello!".into()),
                    tool_calls: Vec::new(),
                    usage: Some((150, 15)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ])),
        };

        let mut writer = SessionWriter::create_in(&data_dir, &project, "test-model").unwrap();
        let session_path = writer.path().to_path_buf();
        let mut history = vec![
            Message::System("You are capy in /repo.".into()),
            Message::User("echo hello".into()),
        ];
        writer
            .append(&SessionEvent::UserMessage {
                text: "echo hello".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let cfg = agent::Config {
            max_turns: 5,
            temperature: Some(0.2),
        };
        let mut policy = Policy::default();
        let mut context = ContextManager::default();
        let (tx, mut rx) = mpsc::channel(32);
        let drain = tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if let AgentEvent::ApprovalNeeded { respond, .. } = ev {
                    let _ = respond.send(ApprovalDecision::Approve);
                }
            }
        });
        let outcome = agent::run_cancellable(
            agent::Runtime {
                provider: &provider,
                config: &cfg,
                registry: &registry,
            },
            agent::TurnState {
                policy: &mut policy,
                history: &mut history,
                session: Some(&mut writer),
                context: &mut context,
            },
            tx,
            std::future::pending::<()>(),
        )
        .await;
        let _ = drain.await;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert_eq!(real_calls.load(Ordering::SeqCst), 1);
        drop(writer);

        // 1. Exact strict replay must succeed with 0 divergences and 0 real tool executions!
        let report = replay_transcript(
            &session_path,
            ReplayOptions {
                strict: true,
                overrides: ReplayOverrides::default(),
            },
        )
        .await
        .unwrap();
        assert!(report.matched, "{}", report.format_summary());
        assert_eq!(report.steps_replayed, 2);
        assert_eq!(real_calls.load(Ordering::SeqCst), 1);

        // 2. Mutating 1 line of system prompt must pinpoint step 1 with a unified diff!
        let diverged = replay_transcript(
            &session_path,
            ReplayOptions {
                strict: true,
                overrides: ReplayOverrides {
                    system_prompt: Some("You are capy in /repo (EDITED).".into()),
                    ..ReplayOverrides::default()
                },
            },
        )
        .await
        .unwrap();
        assert!(!diverged.matched);
        assert_eq!(diverged.divergences[0].step, 1);
        assert_eq!(
            diverged.divergences[0].kind,
            DivergenceKind::RequestMismatch
        );
        assert!(diverged.divergences[0].field.contains("messages"));
        assert!(diverged.divergences[0].unified_diff.contains("EDITED"));
    }

    #[tokio::test]
    async fn replay_handles_declined_tool_calls_and_empty_call_ids_under_strict() {
        struct FakeWriteTool {
            calls: Arc<AtomicUsize>,
        }
        impl Tool for FakeWriteTool {
            fn name(&self) -> &str {
                "write_file"
            }
            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    name: "write_file".into(),
                    description: "write file".into(),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }),
                }
            }
            fn preview(&self, input: &Value) -> Result<String, ToolError> {
                let p = input["path"].as_str().unwrap_or("");
                let len = input["content"].as_str().unwrap_or("").len();
                Ok(format!("write {p} ({len} bytes)"))
            }
            fn is_read_only(&self) -> bool {
                false
            }
            fn side_effect(&self) -> SideEffect {
                SideEffect::WorkspaceFiles
            }
            fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(format!("wrote {}", input["path"].as_str().unwrap_or("")))
                })
            }
        }

        let dir = TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        let mut registry = Registry::new();
        let real_calls = Arc::new(AtomicUsize::new(0));
        registry.register(Box::new(FakeWriteTool {
            calls: Arc::clone(&real_calls),
        }));

        // Step 1 calls write_file twice with empty call_id: first declined, second approved.
        let provider = ScriptedProvider {
            replies: Mutex::new(VecDeque::from([
                Reply {
                    reasoning: None,
                    text: None,
                    tool_calls: vec![
                        ToolCall {
                            id: String::new(),
                            name: "write_file".into(),
                            arguments: r#"{"path":"a.txt","content":"no"}"#.into(),
                            opaque_metadata: None,
                        },
                        ToolCall {
                            id: String::new(),
                            name: "write_file".into(),
                            arguments: r#"{"path":"b.txt","content":"yes"}"#.into(),
                            opaque_metadata: None,
                        },
                    ],
                    usage: Some((30, 10)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
                Reply {
                    reasoning: None,
                    text: Some("Handled both.".into()),
                    tool_calls: Vec::new(),
                    usage: Some((40, 12)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ])),
        };

        let mut writer = SessionWriter::create_in(&data_dir, &repo, "ollama-model").unwrap();
        let session_path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "try two writes".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let mut history = vec![
            Message::System("sys prompt".into()),
            Message::User("try two writes".into()),
        ];
        let mut policy = Policy::default();
        let mut context = ContextManager::default();
        let cfg = agent::Config {
            max_turns: 8,
            temperature: None,
        };
        let (tx, mut rx) = mpsc::channel(32);
        let approver = tokio::spawn(async move {
            let mut idx = 0usize;
            while let Some(ev) = rx.recv().await {
                if let AgentEvent::ApprovalNeeded { respond, .. } = ev {
                    let dec = if idx == 0 {
                        ApprovalDecision::Decline
                    } else {
                        ApprovalDecision::Approve
                    };
                    idx += 1;
                    let _ = respond.send(dec);
                }
            }
        });
        let outcome = agent::run_cancellable(
            agent::Runtime {
                provider: &provider,
                config: &cfg,
                registry: &registry,
            },
            agent::TurnState {
                policy: &mut policy,
                history: &mut history,
                session: Some(&mut writer),
                context: &mut context,
            },
            tx,
            std::future::pending::<()>(),
        )
        .await;
        let _ = approver.await;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert_eq!(real_calls.load(Ordering::SeqCst), 1);
        drop(writer);

        let report = replay_transcript(
            &session_path,
            ReplayOptions {
                strict: true,
                overrides: ReplayOverrides::default(),
            },
        )
        .await
        .unwrap();
        assert!(report.matched, "{}", report.format_summary());
        assert_eq!(report.steps_replayed, 2);
    }

    #[tokio::test]
    async fn strict_replay_matches_truncated_and_reasoning_only_recovery_turns() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        let registry = Registry::new();
        let provider = ScriptedProvider {
            replies: Mutex::new(VecDeque::from([
                Reply {
                    reasoning: Some("cut off mid-plan".into()),
                    text: None,
                    tool_calls: Vec::new(),
                    usage: Some((50, 16384)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: true,
                },
                Reply {
                    reasoning: Some("still thinking without text".into()),
                    text: None,
                    tool_calls: Vec::new(),
                    usage: Some((120, 40)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
                Reply {
                    reasoning: Some("partial explanation reasoning".into()),
                    text: Some("Started explaining the fix...".into()),
                    tool_calls: Vec::new(),
                    usage: Some((150, 16384)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: true,
                },
                Reply {
                    reasoning: None,
                    text: Some("Final answer.".into()),
                    tool_calls: Vec::new(),
                    usage: Some((180, 10)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                },
            ])),
        };

        let mut writer = SessionWriter::create_in(&data_dir, &repo, "or-model").unwrap();
        let session_path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "solve the issue".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let mut history = vec![
            Message::System("sys prompt".into()),
            Message::User("solve the issue".into()),
        ];
        let mut policy = Policy::default();
        let mut context = ContextManager::default();
        let cfg = agent::Config {
            max_turns: 8,
            temperature: None,
        };
        let (tx, mut rx) = mpsc::channel(32);
        let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
        let outcome = agent::run_cancellable(
            agent::Runtime {
                provider: &provider,
                config: &cfg,
                registry: &registry,
            },
            agent::TurnState {
                policy: &mut policy,
                history: &mut history,
                session: Some(&mut writer),
                context: &mut context,
            },
            tx,
            std::future::pending::<()>(),
        )
        .await;
        let _ = drain.await;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        drop(writer);

        let report = replay_transcript(
            &session_path,
            ReplayOptions {
                strict: true,
                overrides: ReplayOverrides::default(),
            },
        )
        .await
        .unwrap();
        assert!(report.matched, "{}", report.format_summary());
        assert_eq!(report.steps_replayed, 4);
    }

    #[tokio::test]
    async fn strict_replay_matches_turn_budget_notice_and_truncated_tool_call() {
        struct FakeWriteTool;
        impl Tool for FakeWriteTool {
            fn name(&self) -> &str {
                "write_file"
            }
            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    name: "write_file".into(),
                    description: "write file".into(),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }),
                }
            }
            fn preview(&self, input: &Value) -> Result<String, ToolError> {
                Ok(format!("write {}", input["path"].as_str().unwrap_or("")))
            }
            fn is_read_only(&self) -> bool {
                false
            }
            fn side_effect(&self) -> SideEffect {
                SideEffect::WorkspaceFiles
            }
            fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
                Box::pin(
                    async move { Ok(format!("wrote {}", input["path"].as_str().unwrap_or(""))) },
                )
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        let mut registry = Registry::new();
        registry.register(Box::new(FakeWriteTool));

        // Build a 17-turn run with max_turns = 20:
        // - Turn 1: truncated tool call JSON (triggers MalformedKind::Truncated)
        // - Turns 2..=15: valid tool calls
        // - Turn 16: receives `[HARNESS NOTICE] Only 5 turn(s) remaining out of 20...`, runs tool
        // - Turn 17: final plain answer
        let mut replies = VecDeque::new();
        replies.push_back(Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![ToolCall {
                id: "tc-trunc".into(),
                name: "write_file".into(),
                arguments: format!(r#"{{"path":"big.txt","content":"{}"#, "x".repeat(4096)),
                opaque_metadata: None,
            }],
            usage: Some((50, 16384)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: true,
        });
        for i in 2..=16 {
            replies.push_back(Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: format!("tc-{i}"),
                    name: "write_file".into(),
                    arguments: format!(r#"{{"path":"f{i}.txt","content":"v{i}"}}"#),
                    opaque_metadata: None,
                }],
                usage: Some((60 + i, 10)),
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            });
        }
        replies.push_back(Reply {
            reasoning: None,
            text: Some("All done.".into()),
            tool_calls: Vec::new(),
            usage: Some((200, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        });

        let provider = ScriptedProvider {
            replies: Mutex::new(replies),
        };
        let mut writer = SessionWriter::create_in(&data_dir, &repo, "or-model").unwrap();
        let session_path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "run long task".into(),
                ts: session::utc_now_rfc3339(),
            })
            .unwrap();

        let mut history = vec![
            Message::System("sys prompt".into()),
            Message::User("run long task".into()),
        ];
        let mut policy =
            Policy::default().with_override("write_file", capy_core::policy::Decision::Allow);
        let mut context = ContextManager::new(capy_core::context::ContextBudget {
            context_window: u32::MAX / 2,
            reserve_output_tokens: 0,
            compact_threshold_pct: 95,
        });
        let cfg = agent::Config {
            max_turns: 20,
            temperature: None,
        };
        let (tx, mut rx) = mpsc::channel(64);
        let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
        let outcome = agent::run_cancellable(
            agent::Runtime {
                provider: &provider,
                config: &cfg,
                registry: &registry,
            },
            agent::TurnState {
                policy: &mut policy,
                history: &mut history,
                session: Some(&mut writer),
                context: &mut context,
            },
            tx,
            std::future::pending::<()>(),
        )
        .await;
        let _ = drain.await;
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(
            history
                .iter()
                .any(|m| matches!(m, Message::User(t) if t.contains("Only 5 turn(s) remaining out of 20"))),
            "turn budget notice should have fired on turn 16"
        );
        drop(writer);

        let report = replay_transcript(
            &session_path,
            ReplayOptions {
                strict: true,
                overrides: ReplayOverrides::default(),
            },
        )
        .await
        .unwrap();
        assert!(report.matched, "{}", report.format_summary());
        assert_eq!(report.steps_replayed, 17);
    }
}
