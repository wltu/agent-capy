use capy_core::agent::{AgentEvent, ApprovalDecision};
use capy_core::config::ModelPrice;
use std::io::{self, Write};
use tokio::sync::mpsc;

#[derive(Debug, Default, Clone, PartialEq)]
pub struct HeadlessSummary {
    pub answer: String,
    pub turns: u32,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub model_calls: u32,
    pub cost_usd: Option<f64>,
}

/// Renders headless plain-text output to stdout.
///
/// Stdout receives only the assistant's text chunks (with a trailing newline on completion).
/// Diagnostics stay silent on normal runs, and any `ApprovalNeeded` is declined immediately
/// without ever reading stdin.
pub async fn render_text(
    rx: mpsc::Receiver<AgentEvent>,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessSummary> {
    match render_text_to(rx, io::stdout(), price).await {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(HeadlessSummary::default()),
        res => res,
    }
}

pub async fn render_text_to(
    mut rx: mpsc::Receiver<AgentEvent>,
    mut out: impl Write,
    price: Option<ModelPrice>,
) -> io::Result<HeadlessSummary> {
    let mut summary = HeadlessSummary::default();
    let mut text_needs_nl = false;

    while let Some(event) = rx.recv().await {
        match event {
            AgentEvent::TextDelta(chunk) => {
                if chunk.is_empty() {
                    continue;
                }
                summary.answer.push_str(&chunk);
                write!(out, "{chunk}")?;
                out.flush()?;
                text_needs_nl = !chunk.ends_with('\n');
            }
            AgentEvent::Usage {
                prompt_tokens,
                completion_tokens,
            } => {
                summary.prompt_tokens += u64::from(prompt_tokens);
                summary.completion_tokens += u64::from(completion_tokens);
                summary.model_calls += 1;
                summary.turns += 1;
                if let Some(p) = price {
                    let delta = p.cost_usd(u64::from(prompt_tokens), u64::from(completion_tokens));
                    summary.cost_usd = Some(summary.cost_usd.unwrap_or(0.0) + delta);
                }
            }
            AgentEvent::ApprovalNeeded { respond, .. } => {
                // Defense-in-depth: Policy denies Ask in headless mode, and we never touch stdin.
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
            AgentEvent::ReasoningDelta(_)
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

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::oneshot;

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
        let summary = render_text_to(rx, &mut out, None).await.unwrap();
        producer.await.unwrap();

        assert_eq!(String::from_utf8(out).unwrap(), "hello world\n");
        assert_eq!(summary.answer, "hello world");
        assert_eq!(summary.turns, 1);
        assert_eq!(summary.prompt_tokens, 100);
        assert_eq!(summary.completion_tokens, 25);
        assert_eq!(summary.model_calls, 1);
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
}
