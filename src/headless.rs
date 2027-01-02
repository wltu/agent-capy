use capy_core::agent::{AgentError, AgentEvent, ApprovalDecision, MalformedKind, TurnOutcome};
use capy_core::config::ModelPrice;
use capy_core::provider::ProviderError;
use capy_harness::judge::{AttemptSummary, JudgeVerdict};
use capy_harness::parallel::{ParallelProgressEvent, PrefillTelemetry};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Write};
use tokio::sync::mpsc;

pub const OUTPUT_SCHEMA_VERSION: u32 = 1;

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputFormat {
    #[default]
    Text,
    Json,
    #[value(name = "stream-json")]
    StreamJson,
}

impl OutputFormat {
    pub fn is_json(self) -> bool {
        matches!(self, Self::Json | Self::StreamJson)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Ok,
    MaxTurns,
    Error,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunMeta {
    pub session_id: Option<String>,
    pub provider: String,
    pub model: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub output: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub malformed_kind: Option<MalformedKind>,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageRecord {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    pub model_calls: u32,
    pub cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelSummary {
    pub attempts: Vec<AttemptSummary>,
    pub verdict: JudgeVerdict,
    pub telemetry: PrefillTelemetry,
    pub materialized_dirty: bool,
    pub applied: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_path: Option<String>,
    pub total_elapsed_ms: u64,
    pub go_nogo_row: String,
}

impl PartialEq for ParallelSummary {
    fn eq(&self, other: &Self) -> bool {
        self.verdict == other.verdict
            && self.telemetry == other.telemetry
            && self.materialized_dirty == other.materialized_dirty
            && self.applied == other.applied
            && self.patch_path == other.patch_path
            && self.total_elapsed_ms == other.total_elapsed_ms
            && self.go_nogo_row == other.go_nogo_row
            && self.attempts.len() == other.attempts.len()
            && self.attempts.iter().zip(&other.attempts).all(|(a, b)| {
                a.attempt_id == b.attempt_id
                    && a.session_id == b.session_id
                    && a.status == b.status
                    && a.turns == b.turns
                    && a.tool_calls == b.tool_calls
                    && a.malformed_tool_calls == b.malformed_tool_calls
                    && a.prompt_tokens == b.prompt_tokens
                    && a.completion_tokens == b.completion_tokens
                    && a.elapsed_ms == b.elapsed_ms
                    && a.check == b.check
                    && a.diff_added_lines == b.diff_added_lines
                    && a.diff_removed_lines == b.diff_removed_lines
                    && a.changed_files == b.changed_files
                    && a.answer == b.answer
                    && a.error == b.error
            })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonResult {
    pub schema_version: u32,
    pub status: RunStatus,
    pub session_id: Option<String>,
    pub provider: String,
    pub model: String,
    pub answer: Option<String>,
    pub turns: u32,
    pub tool_calls: Vec<ToolCallRecord>,
    pub usage: UsageRecord,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub malformed_kind: Option<MalformedKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub resets: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reorientation_turns: u32,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub reorientation_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub early_wrap_ups: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluator_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluator_model: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub eval_rounds: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel: Option<Box<ParallelSummary>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamJsonEvent {
    SessionStart {
        schema_version: u32,
        session_id: Option<String>,
        provider: String,
        model: String,
    },
    TextDelta {
        text: String,
    },
    ReasoningDelta {
        text: String,
    },
    ToolCallStarted {
        id: String,
        name: String,
    },
    ToolCallArguments {
        id: String,
        arguments: String,
    },
    ToolResult {
        id: String,
        name: String,
        content: String,
        is_error: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        malformed_kind: Option<MalformedKind>,
    },
    Usage {
        prompt_tokens: u32,
        completion_tokens: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cached_tokens: Option<u32>,
        cost_usd: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decode_tok_s: Option<f64>,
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
    SessionReset {
        next_session_id: String,
        reset_index: u32,
        synthesized: bool,
    },
    EarlyWrapUp {
        feature_id: String,
        attempt: u8,
        check_passed: bool,
        summary: String,
    },
    RolePhase {
        role: String,
        phase: String,
        round: u32,
        model: String,
    },
    ParallelProgress(ParallelProgressEvent),
    TurnDone,
    Result(Box<JsonResult>),
}

#[derive(Debug, Default)]
pub struct HeadlessCollector {
    answer: String,
    tool_calls: Vec<ToolCallRecord>,
    pending_args: HashMap<String, String>,
    pending_names: HashMap<String, String>,
    usage: UsageRecord,
    in_tool_batch: bool,
    needs_answer_sep: bool,
    observed_turns: u32,
    chain_id: Option<String>,
    resets: u32,
    reorienting: bool,
    turn_has_activity: bool,
    turn_productive: bool,
    turn_tokens: u64,
    reorientation_turns: u32,
    reorientation_tokens: u64,
    early_wrap_ups: u32,
    evaluator_enabled: Option<bool>,
    evaluator_model: Option<String>,
    eval_rounds: u32,
}

impl HeadlessCollector {
    pub fn set_chain_id(&mut self, chain_id: Option<String>) {
        self.chain_id = chain_id;
    }

    pub fn set_role_metadata(
        &mut self,
        evaluator_enabled: Option<bool>,
        evaluator_model: Option<String>,
    ) {
        self.evaluator_enabled = evaluator_enabled;
        self.evaluator_model = evaluator_model;
    }

    pub fn record_eval_round(&mut self) {
        self.eval_rounds = self.eval_rounds.saturating_add(1);
    }

    pub fn begin_reset_session(&mut self) {
        self.finish_pending_reorient_turn();
        self.resets = self.resets.saturating_add(1);
        self.reorienting = true;
        self.in_tool_batch = false;
        self.pending_args.clear();
        self.pending_names.clear();
    }

    fn finish_pending_reorient_turn(&mut self) {
        if self.reorienting && (self.turn_has_activity || self.turn_tokens > 0) {
            if self.turn_productive {
                self.reorienting = false;
            } else {
                self.reorientation_turns += 1;
                self.reorientation_tokens += self.turn_tokens;
            }
        }
        self.turn_has_activity = false;
        self.turn_productive = false;
        self.turn_tokens = 0;
    }

    fn observe(&mut self, event: &AgentEvent, price: Option<ModelPrice>) {
        match event {
            AgentEvent::TextDelta(chunk) => {
                if !chunk.is_empty() {
                    if self.needs_answer_sep {
                        if !self.answer.is_empty() && !self.answer.ends_with('\n') {
                            self.answer.push('\n');
                        }
                        self.needs_answer_sep = false;
                    }
                    self.answer.push_str(chunk);
                }
            }
            AgentEvent::Usage {
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                cost_usd,
                decode_ms,
            } => {
                self.usage.prompt_tokens += u64::from(*prompt_tokens);
                self.usage.completion_tokens += u64::from(*completion_tokens);
                if let Some(cached) = cached_tokens {
                    *self.usage.cached_tokens.get_or_insert(0) += u64::from(*cached);
                }
                self.usage.model_calls += 1;
                if let Some(rate) = decode_ms
                    .and_then(|ms| capy_core::provider::decode_tok_s(*completion_tokens, ms))
                {
                    self.usage.decode_tok_s = Some((rate * 100.0).round() / 100.0);
                }
                if self.reorienting {
                    self.turn_tokens += u64::from(*prompt_tokens) + u64::from(*completion_tokens);
                    self.turn_has_activity = true;
                }
                let turn_cost = (*cost_usd).or_else(|| {
                    price.map(|p| {
                        p.cost_usd(u64::from(*prompt_tokens), u64::from(*completion_tokens))
                    })
                });
                if let Some(delta) = turn_cost {
                    self.usage.cost_usd = Some(self.usage.cost_usd.unwrap_or(0.0) + delta);
                }
            }
            AgentEvent::ToolCallStarted { id, name } => {
                if !self.answer.is_empty() {
                    self.needs_answer_sep = true;
                }
                self.pending_names.insert(id.clone(), name.clone());
                if self.reorienting {
                    self.turn_has_activity = true;
                    if matches!(name.as_str(), "write_file" | "edit_file") {
                        self.turn_productive = true;
                    }
                }
                if !self.in_tool_batch {
                    self.in_tool_batch = true;
                    self.observed_turns += 1;
                }
            }
            AgentEvent::ToolCallArguments { id, arguments } => {
                if self.reorienting
                    && self.pending_names.get(id).is_some_and(|n| n == "features")
                    && is_mark_passing_args(arguments)
                {
                    self.turn_productive = true;
                }
                self.pending_args.insert(id.clone(), arguments.clone());
            }
            AgentEvent::ToolResult {
                id,
                name,
                content,
                is_error,
                malformed_kind,
            } => {
                // `agent.rs` only emits `TurnDone` after the final text-only turn, so
                // clearing `in_tool_batch` on `ToolResult` lets the next turn increment
                // `observed_turns` accurately when a provider omits `Usage`.
                self.in_tool_batch = false;
                let arguments = self.pending_args.remove(id).unwrap_or_default();
                self.pending_names.remove(id);
                if self.pending_names.is_empty() {
                    self.finish_pending_reorient_turn();
                }
                self.tool_calls.push(ToolCallRecord {
                    id: id.clone(),
                    name: name.clone(),
                    arguments,
                    output: capy_core::media::display_text(content).into_owned(),
                    is_error: *is_error,
                    malformed_kind: *malformed_kind,
                });
            }
            AgentEvent::EarlyWrapUp { .. } => {
                self.finish_pending_reorient_turn();
                self.early_wrap_ups = self.early_wrap_ups.saturating_add(1);
            }
            AgentEvent::TurnDone => {
                if !self.in_tool_batch {
                    self.observed_turns += 1;
                }
                self.finish_pending_reorient_turn();
                self.in_tool_batch = false;
            }
            AgentEvent::ReasoningDelta(_)
            | AgentEvent::ApprovalNeeded { .. }
            | AgentEvent::ContextStatus { .. }
            | AgentEvent::ContextWarning { .. }
            | AgentEvent::Compacted { .. }
            | AgentEvent::ResetRequested { .. } => {}
        }
    }

    pub fn into_result(
        mut self,
        meta: RunMeta,
        status: RunStatus,
        error: Option<String>,
        malformed_kind: Option<MalformedKind>,
    ) -> JsonResult {
        self.finish_pending_reorient_turn();
        let turns = if self.usage.model_calls > 0 {
            self.usage.model_calls
        } else {
            self.observed_turns
        };
        let answer = if self.answer.is_empty() {
            None
        } else {
            Some(self.answer)
        };
        JsonResult {
            schema_version: OUTPUT_SCHEMA_VERSION,
            status,
            session_id: meta.session_id,
            provider: meta.provider,
            model: meta.model,
            answer,
            turns,
            tool_calls: self.tool_calls,
            usage: self.usage,
            error,
            malformed_kind,
            chain_id: self.chain_id,
            resets: self.resets,
            reorientation_turns: self.reorientation_turns,
            reorientation_tokens: self.reorientation_tokens,
            early_wrap_ups: self.early_wrap_ups,
            evaluator_enabled: self.evaluator_enabled,
            evaluator_model: self.evaluator_model,
            eval_rounds: self.eval_rounds,
            parallel: None,
        }
    }
}

pub fn outcome_status_and_error(
    outcome: &TurnOutcome,
) -> (RunStatus, Option<String>, Option<MalformedKind>) {
    match outcome {
        TurnOutcome::Completed(Ok(())) => (RunStatus::Ok, None, None),
        TurnOutcome::Completed(Err(err)) => {
            let status = match err {
                AgentError::MaxTurns(_) => RunStatus::MaxTurns,
                AgentError::Provider { .. } | AgentError::EmptyReply => RunStatus::Error,
            };
            let malformed = truncated_malformed_kind(err);
            let msg = match err {
                AgentError::Provider { source, .. } => format!("{err}: {source}"),
                _ => err.to_string(),
            };
            (status, Some(msg), malformed)
        }
        TurnOutcome::Cancelled => (RunStatus::Cancelled, Some("cancelled".into()), None),
        TurnOutcome::ResetForced { reason } => (
            RunStatus::Error,
            Some(format!("context reset forced: {reason}")),
            None,
        ),
        TurnOutcome::EarlyWrapUp { attempts } => (
            RunStatus::Error,
            Some(format!(
                "early wrap-up: model stopped {attempts} time(s) while active feature check still failed"
            )),
            None,
        ),
    }
}

pub fn truncated_malformed_kind(err: &AgentError) -> Option<MalformedKind> {
    match err {
        AgentError::Provider {
            source:
                ProviderError::StreamDropped { progress } | ProviderError::ParseChunk { progress, .. },
            ..
        } if progress.tool_calls > 0 => Some(MalformedKind::Truncated),
        _ => None,
    }
}

pub fn startup_error_result(
    provider: impl Into<String>,
    model: impl Into<String>,
    error: impl Into<String>,
) -> JsonResult {
    JsonResult {
        schema_version: OUTPUT_SCHEMA_VERSION,
        status: RunStatus::Error,
        session_id: None,
        provider: provider.into(),
        model: model.into(),
        answer: None,
        turns: 0,
        tool_calls: Vec::new(),
        usage: UsageRecord::default(),
        error: Some(error.into()),
        malformed_kind: None,
        chain_id: None,
        resets: 0,
        reorientation_turns: 0,
        reorientation_tokens: 0,
        early_wrap_ups: 0,
        evaluator_enabled: None,
        evaluator_model: None,
        eval_rounds: 0,
        parallel: None,
    }
}

pub fn write_startup_error(
    format: OutputFormat,
    provider: impl Into<String>,
    model: impl Into<String>,
    error: impl Into<String>,
) -> io::Result<()> {
    write_startup_error_to(format, provider, model, error, io::stdout())
}

pub fn write_startup_error_to(
    format: OutputFormat,
    provider: impl Into<String>,
    model: impl Into<String>,
    error: impl Into<String>,
    mut out: impl Write,
) -> io::Result<()> {
    let result = startup_error_result(provider, model, error);
    match format {
        OutputFormat::Json => write_json_line(&mut out, &result),
        OutputFormat::StreamJson => {
            write_json_line(&mut out, &StreamJsonEvent::Result(Box::new(result)))
        }
        OutputFormat::Text => Ok(()),
    }
}

pub fn write_json_result(result: &JsonResult) -> io::Result<()> {
    ignore_broken_pipe(write_json_line(&mut io::stdout(), result))
}

pub fn write_stream_result(result: JsonResult) -> io::Result<()> {
    ignore_broken_pipe(write_json_line(
        &mut io::stdout(),
        &StreamJsonEvent::Result(Box::new(result)),
    ))
}

pub fn write_stream_event(event: &StreamJsonEvent) -> io::Result<()> {
    ignore_broken_pipe(write_json_line(&mut io::stdout(), event))
}

fn write_json_line(out: &mut impl Write, value: &impl Serialize) -> io::Result<()> {
    serde_json::to_writer(&mut *out, value).map_err(io::Error::other)?;
    writeln!(out)?;
    out.flush()
}

fn ignore_broken_pipe(res: io::Result<()>) -> io::Result<()> {
    match res {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

/// Renders headless plain-text output to stdout.
pub async fn render_text(
    rx: mpsc::Receiver<AgentEvent>,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();
    render_text_into(rx, price, &mut collector).await?;
    Ok(collector)
}

pub async fn render_text_into(
    rx: mpsc::Receiver<AgentEvent>,
    price: Option<ModelPrice>,
    collector: &mut HeadlessCollector,
) -> io::Result<()> {
    match render_text_into_writer(rx, io::stdout(), price, collector).await {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        res => res,
    }
}

#[cfg(test)]
pub async fn render_text_to(
    rx: mpsc::Receiver<AgentEvent>,
    out: impl Write,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();
    render_text_into_writer(rx, out, price, &mut collector).await?;
    Ok(collector)
}

async fn render_text_into_writer(
    mut rx: mpsc::Receiver<AgentEvent>,
    mut out: impl Write,
    price: Option<ModelPrice>,
    collector: &mut HeadlessCollector,
) -> io::Result<()> {
    let mut text_needs_nl = false;

    while let Some(event) = rx.recv().await {
        collector.observe(&event, price);
        match event {
            AgentEvent::TextDelta(chunk) => {
                if chunk.is_empty() {
                    continue;
                }
                write!(out, "{chunk}")?;
                out.flush()?;
                text_needs_nl = !chunk.ends_with('\n');
            }
            AgentEvent::ApprovalNeeded { tool, respond, .. } => {
                // Defense-in-depth: Policy denies Ask in headless mode, and we never touch stdin.
                let _ = tool;
                let _ = respond.send(ApprovalDecision::Decline);
            }
            AgentEvent::ToolCallStarted { .. } => {
                if text_needs_nl {
                    writeln!(out)?;
                    out.flush()?;
                    text_needs_nl = false;
                }
            }
            AgentEvent::TurnDone => {
                if text_needs_nl {
                    writeln!(out)?;
                    out.flush()?;
                    text_needs_nl = false;
                }
            }
            AgentEvent::Usage { .. }
            | AgentEvent::ReasoningDelta(_)
            | AgentEvent::ToolCallArguments { .. }
            | AgentEvent::ToolResult { .. }
            | AgentEvent::ContextStatus { .. }
            | AgentEvent::ContextWarning { .. }
            | AgentEvent::Compacted { .. }
            | AgentEvent::ResetRequested { .. }
            | AgentEvent::EarlyWrapUp { .. } => {}
        }
    }

    if text_needs_nl {
        writeln!(out)?;
        out.flush()?;
    }

    Ok(())
}

/// Collects events silently for `--output-format json`; caller writes the final `JsonResult`.
pub async fn collect_json(
    rx: mpsc::Receiver<AgentEvent>,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();
    collect_json_into(rx, price, &mut collector).await?;
    Ok(collector)
}

pub async fn collect_json_into(
    mut rx: mpsc::Receiver<AgentEvent>,
    price: Option<ModelPrice>,
    collector: &mut HeadlessCollector,
) -> io::Result<()> {
    while let Some(event) = rx.recv().await {
        collector.observe(&event, price);
        if let AgentEvent::ApprovalNeeded { tool, respond, .. } = event {
            let _ = tool;
            let _ = respond.send(ApprovalDecision::Decline);
        }
    }

    Ok(())
}

/// Streams NDJSON `StreamJsonEvent` lines to stdout (flushed per line); caller emits final `Result`.
pub async fn render_stream_json(
    rx: mpsc::Receiver<AgentEvent>,
    meta: &RunMeta,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();
    render_stream_json_into(rx, meta, price, true, &mut collector).await?;
    Ok(collector)
}

pub async fn render_stream_json_into(
    rx: mpsc::Receiver<AgentEvent>,
    meta: &RunMeta,
    price: Option<ModelPrice>,
    emit_session_start: bool,
    collector: &mut HeadlessCollector,
) -> io::Result<()> {
    match render_stream_json_into_writer(
        rx,
        io::stdout(),
        meta,
        price,
        emit_session_start,
        collector,
    )
    .await
    {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        res => res,
    }
}

#[cfg(test)]
pub async fn render_stream_json_to(
    rx: mpsc::Receiver<AgentEvent>,
    out: impl Write,
    meta: &RunMeta,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();
    render_stream_json_into_writer(rx, out, meta, price, true, &mut collector).await?;
    Ok(collector)
}

async fn render_stream_json_into_writer(
    mut rx: mpsc::Receiver<AgentEvent>,
    mut out: impl Write,
    meta: &RunMeta,
    price: Option<ModelPrice>,
    emit_session_start: bool,
    collector: &mut HeadlessCollector,
) -> io::Result<()> {
    if emit_session_start {
        write_json_line(
            &mut out,
            &StreamJsonEvent::SessionStart {
                schema_version: OUTPUT_SCHEMA_VERSION,
                session_id: meta.session_id.clone(),
                provider: meta.provider.clone(),
                model: meta.model.clone(),
            },
        )?;
    }

    while let Some(event) = rx.recv().await {
        collector.observe(&event, price);
        let stream_ev = match event {
            AgentEvent::TextDelta(text) => Some(StreamJsonEvent::TextDelta { text }),
            AgentEvent::ReasoningDelta(text) => Some(StreamJsonEvent::ReasoningDelta { text }),
            AgentEvent::ToolCallStarted { id, name } => {
                Some(StreamJsonEvent::ToolCallStarted { id, name })
            }
            AgentEvent::ToolCallArguments { id, arguments } => {
                Some(StreamJsonEvent::ToolCallArguments { id, arguments })
            }
            AgentEvent::ToolResult {
                id,
                name,
                content,
                is_error,
                malformed_kind,
            } => Some(StreamJsonEvent::ToolResult {
                id,
                name,
                content: capy_core::media::display_text(&content).into_owned(),
                is_error,
                malformed_kind,
            }),
            AgentEvent::Usage {
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                cost_usd,
                decode_ms,
            } => {
                let cost_usd = cost_usd.or_else(|| {
                    price
                        .map(|p| p.cost_usd(u64::from(prompt_tokens), u64::from(completion_tokens)))
                });
                let decode_tok_s = decode_ms
                    .and_then(|ms| capy_core::provider::decode_tok_s(completion_tokens, ms))
                    .map(|rate| (rate * 100.0).round() / 100.0);
                Some(StreamJsonEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    cost_usd,
                    decode_tok_s,
                })
            }
            AgentEvent::ContextWarning {
                estimated_tokens,
                threshold_tokens,
                context_window,
            } => Some(StreamJsonEvent::ContextWarning {
                estimated_tokens,
                threshold_tokens,
                context_window,
            }),
            AgentEvent::Compacted { stage, summary } => {
                Some(StreamJsonEvent::Compacted { stage, summary })
            }
            AgentEvent::ResetRequested {
                reason,
                turns_remaining,
            } => Some(StreamJsonEvent::ResetRequested {
                reason,
                turns_remaining,
            }),
            AgentEvent::EarlyWrapUp {
                feature_id,
                attempt,
                check_passed,
                summary,
            } => Some(StreamJsonEvent::EarlyWrapUp {
                feature_id,
                attempt,
                check_passed,
                summary,
            }),
            AgentEvent::ContextStatus { .. } => None,
            AgentEvent::TurnDone => Some(StreamJsonEvent::TurnDone),
            AgentEvent::ApprovalNeeded { tool, respond, .. } => {
                let _ = tool;
                let _ = respond.send(ApprovalDecision::Decline);
                None
            }
        };

        if let Some(ev) = stream_ev {
            write_json_line(&mut out, &ev)?;
        }
    }

    Ok(())
}

fn is_mark_passing_args(arguments: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(arguments)
        .ok()
        .and_then(|v| {
            v.get("action")
                .and_then(|a| a.as_str())
                .map(|a| a == "mark_passing")
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_core::prompts::Prompts;
    use capy_core::provider::StreamProgress;
    use tokio::sync::oneshot;

    fn fixed_meta() -> RunMeta {
        RunMeta {
            session_id: Some("019b0000-0000-7000-8000-000000000001".into()),
            provider: "anthropic".into(),
            model: "claude-sonnet-4-6".into(),
        }
    }

    #[tokio::test]
    async fn render_text_writes_only_text_deltas_with_trailing_newline() {
        let (tx, rx) = mpsc::channel(16);
        let producer = tokio::spawn(async move {
            tx.send(AgentEvent::ReasoningDelta("thinking...".into()))
                .await
                .unwrap();
            tx.send(AgentEvent::ToolCallStarted {
                id: "c1".into(),
                name: "read_file".into(),
            })
            .await
            .unwrap();
            tx.send(AgentEvent::ToolResult {
                id: "c1".into(),
                name: "read_file".into(),
                content: "file contents".into(),
                is_error: false,
                malformed_kind: None,
            })
            .await
            .unwrap();
            tx.send(AgentEvent::TextDelta("hello ".into()))
                .await
                .unwrap();
            tx.send(AgentEvent::TextDelta("world".into()))
                .await
                .unwrap();
            tx.send(AgentEvent::Usage {
                prompt_tokens: 100,
                completion_tokens: 25,
                decode_ms: None,
                cached_tokens: None,
                cost_usd: None,
            })
            .await
            .unwrap();
            tx.send(AgentEvent::TurnDone).await.unwrap();
        });

        let mut out = Vec::new();
        let collector = render_text_to(rx, &mut out, None).await.unwrap();
        producer.await.unwrap();

        assert_eq!(String::from_utf8(out).unwrap(), "hello world\n");
        let res = collector.into_result(fixed_meta(), RunStatus::Ok, None, None);
        assert_eq!(res.answer.as_deref(), Some("hello world"));
        assert_eq!(res.turns, 1);
        assert_eq!(res.usage.prompt_tokens, 100);
        assert_eq!(res.usage.completion_tokens, 25);
        assert_eq!(res.usage.model_calls, 1);
    }

    #[tokio::test]
    async fn render_text_declines_approval_immediately_without_stdin() {
        let (tx, rx) = mpsc::channel(4);
        let (resp_tx, resp_rx) = oneshot::channel();
        tx.send(AgentEvent::ApprovalNeeded {
            tool: "bash".into(),
            preview: "rm -rf /".into(),
            allow_session: false,
            respond: resp_tx,
        })
        .await
        .unwrap();
        drop(tx);

        let mut out = Vec::new();
        render_text_to(rx, &mut out, None).await.unwrap();
        assert_eq!(resp_rx.await.unwrap(), ApprovalDecision::Decline);
        assert!(out.is_empty());
    }

    #[tokio::test]
    async fn multi_turn_separates_preamble_text_and_counts_turns_without_usage() {
        let (tx, rx) = mpsc::channel(16);
        // Turn 1: preamble + tool call (no Usage, no TurnDone — matches real agent.rs).
        tx.send(AgentEvent::TextDelta("Reading Cargo.toml.".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::ToolCallStarted {
            id: "c1".into(),
            name: "read_file".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolResult {
            id: "c1".into(),
            name: "read_file".into(),
            content: "name = \"capy\"".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        // Turn 2: second tool call (still no Usage).
        tx.send(AgentEvent::ToolCallStarted {
            id: "c2".into(),
            name: "read_file".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolResult {
            id: "c2".into(),
            name: "read_file".into(),
            content: "ok".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        // Turn 3: final answer + TurnDone.
        tx.send(AgentEvent::TextDelta("The crate is capy.".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::TurnDone).await.unwrap();
        drop(tx);

        let mut out = Vec::new();
        let collector = render_text_to(rx, &mut out, None).await.unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Reading Cargo.toml.\nThe crate is capy.\n"
        );
        let res = collector.into_result(fixed_meta(), RunStatus::Ok, None, None);
        assert_eq!(
            res.answer.as_deref(),
            Some("Reading Cargo.toml.\nThe crate is capy.")
        );
        assert_eq!(res.turns, 3);
    }

    #[tokio::test]
    async fn snapshot_json_plain_answer_with_cost() {
        let (tx, rx) = mpsc::channel(16);
        let price = Some(ModelPrice {
            input_per_million: 3.0,
            output_per_million: 15.0,
        });
        tx.send(AgentEvent::TextDelta("Hello from capy.".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 1_000,
            completion_tokens: 200,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TurnDone).await.unwrap();
        drop(tx);

        let collector = collect_json(rx, price).await.unwrap();
        let result = collector.into_result(fixed_meta(), RunStatus::Ok, None, None);
        insta::assert_json_snapshot!("json_plain_answer_with_cost", result);
    }

    #[tokio::test]
    async fn snapshot_json_multi_turn_with_tool_calls_and_malformed() {
        let (tx, rx) = mpsc::channel(32);
        tx.send(AgentEvent::ToolCallStarted {
            id: "c1".into(),
            name: "read_file".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolCallArguments {
            id: "c1".into(),
            arguments: r#"{"path":"Cargo.toml"}"#.into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolResult {
            id: "c1".into(),
            name: "read_file".into(),
            content: "[package]\nname = \"demo\"\n".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolCallStarted {
            id: "c2".into(),
            name: "bash".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolCallArguments {
            id: "c2".into(),
            arguments: r#"{"command":"rm -rf /"}"#.into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolResult {
            id: "c2".into(),
            name: "bash".into(),
            content: "error: denied by policy: headless mode: `bash` requires interactive approval"
                .into(),
            is_error: true,
            malformed_kind: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolCallStarted {
            id: "c3".into(),
            name: "ghost_tool".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolCallArguments {
            id: "c3".into(),
            arguments: "{}".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolResult {
            id: "c3".into(),
            name: "ghost_tool".into(),
            content: "error: unknown tool ghost_tool".into(),
            is_error: true,
            malformed_kind: Some(MalformedKind::UnknownTool),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 400,
            completion_tokens: 80,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TextDelta("Package is named demo.".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 550,
            completion_tokens: 20,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TurnDone).await.unwrap();
        drop(tx);

        let collector = collect_json(rx, None).await.unwrap();
        let result = collector.into_result(fixed_meta(), RunStatus::Ok, None, None);
        insta::assert_json_snapshot!("json_multi_turn_tool_calls", result);
    }

    #[tokio::test]
    async fn snapshot_json_max_turns_and_error_outcomes() {
        let max_turns_err = TurnOutcome::Completed(Err(AgentError::MaxTurns(3)));
        let (status, err, malformed) = outcome_status_and_error(&max_turns_err);
        let max_turns_res =
            HeadlessCollector::default().into_result(fixed_meta(), status, err, malformed);
        insta::assert_json_snapshot!("json_max_turns_outcome", max_turns_res);

        let dropped_err = TurnOutcome::Completed(Err(AgentError::Provider {
            turn: 2,
            tools_run: 1,
            source: ProviderError::StreamDropped {
                progress: StreamProgress {
                    text_bytes: 0,
                    reasoning_bytes: 0,
                    tool_calls: 1,
                },
            },
        }));
        let (status, err, malformed) = outcome_status_and_error(&dropped_err);
        let dropped_res =
            HeadlessCollector::default().into_result(fixed_meta(), status, err, malformed);
        insta::assert_json_snapshot!("json_truncated_error_outcome", dropped_res);
    }

    #[tokio::test]
    async fn snapshot_stream_json_ndjson_sequence() {
        let (tx, rx) = mpsc::channel(32);
        let meta = fixed_meta();
        let price = Some(ModelPrice {
            input_per_million: 3.0,
            output_per_million: 15.0,
        });

        tx.send(AgentEvent::ReasoningDelta("checking Cargo.toml".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::ToolCallStarted {
            id: "c1".into(),
            name: "read_file".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolCallArguments {
            id: "c1".into(),
            arguments: r#"{"path":"Cargo.toml"}"#.into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolResult {
            id: "c1".into(),
            name: "read_file".into(),
            content: "name = \"demo\"".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 200,
            completion_tokens: 40,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TextDelta("It is demo.".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 260,
            completion_tokens: 10,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TurnDone).await.unwrap();
        drop(tx);

        let mut buf = Vec::new();
        let collector = render_stream_json_to(rx, &mut buf, &meta, price)
            .await
            .unwrap();
        let result = collector.into_result(meta, RunStatus::Ok, None, None);
        write_json_line(&mut buf, &StreamJsonEvent::Result(Box::new(result))).unwrap();

        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).expect("each NDJSON line must be valid JSON"))
            .collect();
        insta::assert_json_snapshot!("stream_json_sequence", lines);
    }

    #[test]
    fn snapshot_prompt_assembly_with_agents_md() {
        let prompt = Prompts::builtin().system_with_agents(
            "/workspace/demo",
            Some("Always run cargo test before finishing."),
        );
        insta::assert_snapshot!("prompt_system_with_agents", prompt);
    }

    #[test]
    fn write_startup_error_emits_valid_json_for_json_and_stream_json() {
        let mut json_buf = Vec::new();
        write_startup_error_to(
            OutputFormat::Json,
            "anthropic",
            "claude-sonnet-4-6",
            "missing ANTHROPIC_API_KEY",
            &mut json_buf,
        )
        .unwrap();
        let val: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(val["schema_version"], 1);
        assert_eq!(val["status"], "error");
        assert_eq!(val["error"], "missing ANTHROPIC_API_KEY");

        let mut stream_buf = Vec::new();
        write_startup_error_to(
            OutputFormat::StreamJson,
            "anthropic",
            "claude-sonnet-4-6",
            "missing ANTHROPIC_API_KEY",
            &mut stream_buf,
        )
        .unwrap();
        let sval: serde_json::Value = serde_json::from_slice(&stream_buf).unwrap();
        assert_eq!(sval["type"], "result");
        assert_eq!(sval["schema_version"], 1);
        assert_eq!(sval["status"], "error");
    }

    #[tokio::test]
    async fn collector_tracks_reorientation_overhead_and_early_wrap_ups_across_reset() {
        let mut collector = HeadlessCollector::default();
        collector.set_chain_id(Some("ch-test".into()));

        // Session 1 (initial): reads and edits do NOT count as reorientation.
        let (tx1, rx1) = mpsc::channel(16);
        tx1.send(AgentEvent::ToolCallStarted {
            id: "s1_1".into(),
            name: "read_file".into(),
        })
        .await
        .unwrap();
        tx1.send(AgentEvent::Usage {
            prompt_tokens: 500,
            completion_tokens: 50,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx1.send(AgentEvent::ToolResult {
            id: "s1_1".into(),
            name: "read_file".into(),
            content: "ok".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        drop(tx1);
        collect_json_into(rx1, None, &mut collector).await.unwrap();

        // Reset -> Session 2: 1 read turn (reorientation: 1 turn, 1000 tokens),
        // then 1 edit_file turn (productive, stops reorientation), plus 1 EarlyWrapUp.
        collector.begin_reset_session();
        let (tx2, rx2) = mpsc::channel(16);
        tx2.send(AgentEvent::ToolCallStarted {
            id: "s2_1".into(),
            name: "read_file".into(),
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::Usage {
            prompt_tokens: 900,
            completion_tokens: 100,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::ToolResult {
            id: "s2_1".into(),
            name: "read_file".into(),
            content: "src".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::ToolCallStarted {
            id: "s2_2".into(),
            name: "edit_file".into(),
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::Usage {
            prompt_tokens: 1200,
            completion_tokens: 80,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::ToolResult {
            id: "s2_2".into(),
            name: "edit_file".into(),
            content: "edited".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::EarlyWrapUp {
            feature_id: "F001".into(),
            attempt: 1,
            check_passed: false,
            summary: "still failing".into(),
        })
        .await
        .unwrap();
        drop(tx2);
        collect_json_into(rx2, None, &mut collector).await.unwrap();

        let res = collector.into_result(fixed_meta(), RunStatus::Ok, None, None);
        assert_eq!(res.chain_id.as_deref(), Some("ch-test"));
        assert_eq!(res.resets, 1);
        assert_eq!(res.reorientation_turns, 1);
        assert_eq!(res.reorientation_tokens, 1000);
        assert_eq!(res.early_wrap_ups, 1);
    }

    #[tokio::test]
    async fn direct_mark_passing_or_mixed_edit_turn_counts_zero_reorientation() {
        let mut collector = HeadlessCollector::default();
        collector.begin_reset_session();

        // Turn 1 after reset calls `features(action="mark_passing")` directly:
        // Usage arrives before ToolCallArguments, yet neither turns nor tokens may be counted.
        let (tx, rx) = mpsc::channel(16);
        tx.send(AgentEvent::ToolCallStarted {
            id: "m1".into(),
            name: "features".into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 700,
            completion_tokens: 40,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolCallArguments {
            id: "m1".into(),
            arguments: r#"{"action":"mark_passing","id":"F001"}"#.into(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ToolResult {
            id: "m1".into(),
            name: "features".into(),
            content: "verified".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TurnDone).await.unwrap();
        drop(tx);
        collect_json_into(rx, None, &mut collector).await.unwrap();

        let res = collector.into_result(fixed_meta(), RunStatus::Ok, None, None);
        assert_eq!(res.reorientation_turns, 0);
        assert_eq!(res.reorientation_tokens, 0);

        // Parallel [read_file, write_file] on turn 1 after reset also counts 0 turns and 0 tokens.
        let mut collector2 = HeadlessCollector::default();
        collector2.begin_reset_session();
        let (tx2, rx2) = mpsc::channel(16);
        tx2.send(AgentEvent::ToolCallStarted {
            id: "r1".into(),
            name: "read_file".into(),
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::ToolCallStarted {
            id: "w1".into(),
            name: "write_file".into(),
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::Usage {
            prompt_tokens: 600,
            completion_tokens: 60,
            decode_ms: None,
            cached_tokens: None,
            cost_usd: None,
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::ToolResult {
            id: "r1".into(),
            name: "read_file".into(),
            content: "a".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        tx2.send(AgentEvent::ToolResult {
            id: "w1".into(),
            name: "write_file".into(),
            content: "wrote".into(),
            is_error: false,
            malformed_kind: None,
        })
        .await
        .unwrap();
        drop(tx2);
        collect_json_into(rx2, None, &mut collector2).await.unwrap();

        let res2 = collector2.into_result(fixed_meta(), RunStatus::Ok, None, None);
        assert_eq!(res2.reorientation_turns, 0);
        assert_eq!(res2.reorientation_tokens, 0);
    }

    #[tokio::test]
    async fn stream_json_and_result_prefer_provider_cost_and_accumulate_cached_tokens() {
        let (tx, rx) = mpsc::channel(16);
        tx.send(AgentEvent::Usage {
            prompt_tokens: 2492,
            completion_tokens: 209,
            cached_tokens: Some(256),
            cost_usd: Some(0.000230784),
            decode_ms: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 8820,
            completion_tokens: 441,
            cached_tokens: Some(2688),
            cost_usd: Some(0.000596232),
            decode_ms: None,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TextDelta("done".into())).await.unwrap();
        tx.send(AgentEvent::TurnDone).await.unwrap();
        drop(tx);

        // Even with `price = None` (unknown model like OpenRouter DeepSeek), provider cost flows through.
        let mut buf: Vec<u8> = Vec::new();
        let meta = fixed_meta();
        let collector = render_stream_json_to(rx, &mut buf, &meta, None)
            .await
            .unwrap();
        let result = collector.into_result(meta, RunStatus::Ok, None, None);
        assert_eq!(result.usage.prompt_tokens, 11312);
        assert_eq!(result.usage.completion_tokens, 650);
        assert_eq!(result.usage.cached_tokens, Some(2944));
        assert!((result.usage.cost_usd.unwrap() - 0.000827016).abs() < 1e-12);

        let lines: Vec<serde_json::Value> = String::from_utf8(buf)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let usage_events: Vec<_> = lines.iter().filter(|v| v["type"] == "usage").collect();
        assert_eq!(usage_events.len(), 2);
        assert_eq!(usage_events[0]["cached_tokens"], 256);
        assert!((usage_events[0]["cost_usd"].as_f64().unwrap() - 0.000230784).abs() < 1e-12);
        assert_eq!(usage_events[1]["cached_tokens"], 2688);
        assert!((usage_events[1]["cost_usd"].as_f64().unwrap() - 0.000596232).abs() < 1e-12);

        // Provider-reported cost also takes precedence over a static ModelPrice fallback.
        let static_price = ModelPrice {
            input_per_million: 10.0,
            output_per_million: 30.0,
        };
        let (tx2, rx2) = mpsc::channel(8);
        tx2.send(AgentEvent::Usage {
            prompt_tokens: 10_000,
            completion_tokens: 1_000,
            cached_tokens: Some(9_000),
            cost_usd: Some(0.0015),
            decode_ms: None,
        })
        .await
        .unwrap();
        drop(tx2);
        let mut collector2 = HeadlessCollector::default();
        collect_json_into(rx2, Some(static_price), &mut collector2)
            .await
            .unwrap();
        let res2 = collector2.into_result(fixed_meta(), RunStatus::Ok, None, None);
        assert!((res2.usage.cost_usd.unwrap() - 0.0015).abs() < 1e-12);
    }
}
