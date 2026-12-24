use capy_core::agent::{AgentError, AgentEvent, ApprovalDecision, MalformedKind, TurnOutcome};
use capy_core::config::ModelPrice;
use capy_core::provider::ProviderError;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Write};
use tokio::sync::mpsc;

pub const OUTPUT_SCHEMA_VERSION: u32 = 1;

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
    pub model_calls: u32,
    pub cost_usd: Option<f64>,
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
        cost_usd: Option<f64>,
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
    Result(JsonResult),
}

#[derive(Debug, Default)]
pub struct HeadlessCollector {
    answer: String,
    tool_calls: Vec<ToolCallRecord>,
    pending_args: HashMap<String, String>,
    usage: UsageRecord,
    in_tool_batch: bool,
    needs_answer_sep: bool,
    observed_turns: u32,
}

impl HeadlessCollector {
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
            } => {
                self.usage.prompt_tokens += u64::from(*prompt_tokens);
                self.usage.completion_tokens += u64::from(*completion_tokens);
                self.usage.model_calls += 1;
                if let Some(p) = price {
                    let delta =
                        p.cost_usd(u64::from(*prompt_tokens), u64::from(*completion_tokens));
                    self.usage.cost_usd = Some(self.usage.cost_usd.unwrap_or(0.0) + delta);
                }
            }
            AgentEvent::ToolCallStarted { .. } => {
                if !self.answer.is_empty() {
                    self.needs_answer_sep = true;
                }
                if !self.in_tool_batch {
                    self.in_tool_batch = true;
                    self.observed_turns += 1;
                }
            }
            AgentEvent::ToolCallArguments { id, arguments } => {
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
                self.tool_calls.push(ToolCallRecord {
                    id: id.clone(),
                    name: name.clone(),
                    arguments,
                    output: content.clone(),
                    is_error: *is_error,
                    malformed_kind: *malformed_kind,
                });
            }
            AgentEvent::TurnDone => {
                if !self.in_tool_batch {
                    self.observed_turns += 1;
                }
                self.in_tool_batch = false;
            }
            AgentEvent::ReasoningDelta(_)
            | AgentEvent::ApprovalNeeded { .. }
            | AgentEvent::ContextWarning { .. }
            | AgentEvent::Compacted { .. } => {}
        }
    }

    pub fn into_result(
        self,
        meta: RunMeta,
        status: RunStatus,
        error: Option<String>,
        malformed_kind: Option<MalformedKind>,
    ) -> JsonResult {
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
        OutputFormat::StreamJson => write_json_line(&mut out, &StreamJsonEvent::Result(result)),
        OutputFormat::Text => Ok(()),
    }
}

pub fn write_json_result(result: &JsonResult) -> io::Result<()> {
    ignore_broken_pipe(write_json_line(&mut io::stdout(), result))
}

pub fn write_stream_result(result: JsonResult) -> io::Result<()> {
    ignore_broken_pipe(write_json_line(
        &mut io::stdout(),
        &StreamJsonEvent::Result(result),
    ))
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
    match render_text_to(rx, io::stdout(), price).await {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(HeadlessCollector::default()),
        res => res,
    }
}

pub async fn render_text_to(
    mut rx: mpsc::Receiver<AgentEvent>,
    mut out: impl Write,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();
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
            | AgentEvent::ContextWarning { .. }
            | AgentEvent::Compacted { .. } => {}
        }
    }

    if text_needs_nl {
        writeln!(out)?;
        out.flush()?;
    }

    Ok(collector)
}

/// Collects events silently for `--output-format json`; caller writes the final `JsonResult`.
pub async fn collect_json(
    mut rx: mpsc::Receiver<AgentEvent>,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();

    while let Some(event) = rx.recv().await {
        collector.observe(&event, price);
        if let AgentEvent::ApprovalNeeded { tool, respond, .. } = event {
            let _ = tool;
            let _ = respond.send(ApprovalDecision::Decline);
        }
    }

    Ok(collector)
}

/// Streams NDJSON `StreamJsonEvent` lines to stdout (flushed per line); caller emits final `Result`.
pub async fn render_stream_json(
    rx: mpsc::Receiver<AgentEvent>,
    meta: &RunMeta,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    match render_stream_json_to(rx, io::stdout(), meta, price).await {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(HeadlessCollector::default()),
        res => res,
    }
}

pub async fn render_stream_json_to(
    mut rx: mpsc::Receiver<AgentEvent>,
    mut out: impl Write,
    meta: &RunMeta,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessCollector> {
    let mut collector = HeadlessCollector::default();

    write_json_line(
        &mut out,
        &StreamJsonEvent::SessionStart {
            schema_version: OUTPUT_SCHEMA_VERSION,
            session_id: meta.session_id.clone(),
            provider: meta.provider.clone(),
            model: meta.model.clone(),
        },
    )?;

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
                content,
                is_error,
                malformed_kind,
            }),
            AgentEvent::Usage {
                prompt_tokens,
                completion_tokens,
            } => {
                let cost_usd = price
                    .map(|p| p.cost_usd(u64::from(prompt_tokens), u64::from(completion_tokens)));
                Some(StreamJsonEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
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

    Ok(collector)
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
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TextDelta("Package is named demo.".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 550,
            completion_tokens: 20,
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
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TextDelta("It is demo.".into()))
            .await
            .unwrap();
        tx.send(AgentEvent::Usage {
            prompt_tokens: 260,
            completion_tokens: 10,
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
        write_json_line(&mut buf, &StreamJsonEvent::Result(result)).unwrap();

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
}
