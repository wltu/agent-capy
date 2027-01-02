use capy_core::agent::{AgentEvent, ApprovalDecision};
use capy_core::config::{ModelPrice, format_usd};
use capy_harness::report::format_elapsed;
use capy_harness::runner::RunEvent;
use std::io::{self, IsTerminal, Write};
use tokio::sync::mpsc;

// ANSI escape codes for terminal output.
pub const DIM: &str = "\x1b[2m";
pub const RED: &str = "\x1b[31m";
const GREEN: &str = "\x1b[32m";
const CYAN: &str = "\x1b[36m";
pub const RESET: &str = "\x1b[0m";

pub async fn render_run_events(mut rx: mpsc::Receiver<RunEvent>) {
    while let Some(ev) = rx.recv().await {
        match ev {
            RunEvent::RunStarted {
                run_id,
                goal,
                total_features,
            } => {
                eprintln!(
                    "{CYAN}▶ capy run {}{RESET} {DIM}({total_features} feature(s): {}){RESET}",
                    shown(&run_id),
                    shown(&goal)
                );
            }
            RunEvent::StageChanged { stage } => {
                eprintln!("{DIM}→ stage: {}{RESET}", stage.as_str());
            }
            RunEvent::FeaturePicked {
                id,
                description,
                attempt,
            } => {
                eprintln!(
                    "{CYAN}★ feature {id}{RESET} (attempt {attempt}): {}",
                    shown(&description)
                );
            }
            RunEvent::RoleStarted {
                role,
                model,
                session_id,
            } => {
                eprintln!(
                    "{DIM}→ role [{}] {} (session {}){RESET}",
                    role.as_str(),
                    shown(&model),
                    shown(&session_id)
                );
            }
            RunEvent::ResetTriggered { count, reason } => {
                eprintln!("{DIM}↻ context reset #{count} ({}){RESET}", shown(&reason));
            }
            RunEvent::EvaluatorVerdict {
                feature_id,
                sprint,
                passed,
                summary,
            } => {
                let badge = if passed {
                    format!("{GREEN}PASS{RESET}")
                } else {
                    format!("{RED}FAIL{RESET}")
                };
                eprintln!(
                    "  evaluator sprint #{sprint} {feature_id}: {badge} — {}",
                    shown(&summary)
                );
            }
            RunEvent::FeaturePassed {
                id,
                passing_count,
                total_count,
            } => {
                eprintln!("{GREEN}✓ {id} passed{RESET} ({passing_count}/{total_count})");
            }
            RunEvent::FeatureSkipped { id, reason } => {
                eprintln!("{RED}↷ {id} skipped{RESET}: {}", shown(&reason));
            }
            RunEvent::FlakyCheckDetected { feature_id, detail } => {
                eprintln!(
                    "{DIM}⚠ flaky check on {feature_id}: {}{RESET}",
                    shown(&detail)
                );
            }
            RunEvent::BudgetUpdated {
                elapsed_secs,
                max_secs,
                tokens_used,
                max_tokens,
                cost_usd,
            } => {
                let tok_str = match max_tokens {
                    Some(max) => format!("{tokens_used}/{max} tok"),
                    None => format!("{tokens_used} tok"),
                };
                let cost_str = cost_usd
                    .map(|c| format!(", {}", format_usd(c)))
                    .unwrap_or_default();
                eprintln!(
                    "{DIM}  budget: {} / {}, {tok_str}{cost_str}{RESET}",
                    format_elapsed(elapsed_secs),
                    format_elapsed(max_secs)
                );
            }
            RunEvent::RunFinished {
                stop_reason,
                report_path,
            } => {
                let rep = report_path
                    .map(|p| format!(" (report: {})", shown(&p.display().to_string())))
                    .unwrap_or_default();
                eprintln!(
                    "{DIM}■ run finished: {}{rep}{RESET}",
                    shown(&stop_reason.display_summary())
                );
            }
        }
    }
}

pub async fn render_events(
    rx: mpsc::Receiver<AgentEvent>,
    show_reasoning: bool,
    price: Option<ModelPrice>,
    approve: impl FnMut(&str, bool) -> ApprovalDecision,
) -> io::Result<()> {
    let sanitize_stdout = io::stdout().is_terminal();
    match render_events_to_impl(
        rx,
        io::stdout(),
        io::stderr(),
        show_reasoning,
        price,
        sanitize_stdout,
        approve,
    )
    .await
    {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        res => res,
    }
}

#[cfg(test)]
pub async fn render_events_to(
    rx: mpsc::Receiver<AgentEvent>,
    out: impl Write,
    err: impl Write,
    show_reasoning: bool,
    price: Option<ModelPrice>,
    approve: impl FnMut(&str, bool) -> ApprovalDecision,
) -> io::Result<()> {
    render_events_to_impl(rx, out, err, show_reasoning, price, false, approve).await
}

async fn render_events_to_impl(
    mut rx: mpsc::Receiver<AgentEvent>,
    mut out: impl Write,
    mut err: impl Write,
    show_reasoning: bool,
    price: Option<ModelPrice>,
    sanitize_stdout: bool,
    mut approve: impl FnMut(&str, bool) -> ApprovalDecision,
) -> io::Result<()> {
    let mut text_needs_nl = false;
    let mut text_since_diag = false;
    let mut reasoning_open = false;

    let close_text = |out: &mut dyn Write, text_needs_nl: &mut bool| -> io::Result<()> {
        if *text_needs_nl {
            writeln!(out)?;
            out.flush()?;
            *text_needs_nl = false;
        }
        Ok(())
    };

    let close_reasoning = |err: &mut dyn Write, reasoning_open: &mut bool| -> io::Result<()> {
        if *reasoning_open {
            writeln!(err, "\n")?;
            err.flush()?;
            *reasoning_open = false;
        }
        Ok(())
    };

    while let Some(event) = rx.recv().await {
        match event {
            AgentEvent::ReasoningDelta(chunk) => {
                if !show_reasoning || chunk.is_empty() {
                    continue;
                }
                close_text(&mut out, &mut text_needs_nl)?;
                text_since_diag = false;
                write!(err, "{DIM}{}{RESET}", shown(&chunk))?;
                err.flush()?;
                reasoning_open = true;
            }
            AgentEvent::Usage {
                prompt_tokens,
                completion_tokens,
                cost_usd,
                decode_ms,
                ..
            } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                let speed = decode_ms
                    .and_then(|ms| capy_core::provider::decode_tok_s(completion_tokens, ms))
                    .map(|rate| format!(", {rate:.1} tok/s"))
                    .unwrap_or_default();
                let turn_cost = cost_usd.or_else(|| {
                    price
                        .map(|p| p.cost_usd(u64::from(prompt_tokens), u64::from(completion_tokens)))
                });
                if let Some(usd) = turn_cost.map(format_usd) {
                    writeln!(
                        err,
                        "{DIM}tokens: {prompt_tokens} in, {completion_tokens} out{speed} ({usd}){RESET}"
                    )?;
                } else {
                    writeln!(
                        err,
                        "{DIM}tokens: {prompt_tokens} in, {completion_tokens} out{speed}{RESET}"
                    )?;
                }
            }
            AgentEvent::TextDelta(chunk) => {
                if chunk.is_empty() {
                    continue;
                }
                close_reasoning(&mut err, &mut reasoning_open)?;
                if sanitize_stdout {
                    write!(out, "{}", shown(&chunk))?;
                } else {
                    write!(out, "{chunk}")?;
                }
                out.flush()?;
                text_needs_nl = !chunk.ends_with('\n');
                text_since_diag = true;
            }
            AgentEvent::ToolCallStarted { id, name } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                if text_since_diag {
                    writeln!(err)?;
                    text_since_diag = false;
                }
                writeln!(err, "{DIM}→ [{}] {}{RESET}", shown(&id), shown(&name))?;
            }
            AgentEvent::ToolCallArguments { id, arguments } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                if !arguments.is_empty() {
                    writeln!(err, "{DIM}  [{}] {}{RESET}", shown(&id), shown(&arguments))?;
                }
            }
            AgentEvent::ApprovalNeeded {
                tool: _,
                preview,
                allow_session,
                respond,
            } => {
                if respond.is_closed() {
                    continue;
                }
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                err.flush()?;
                let decision = approve(&preview, allow_session);
                let _ = respond.send(decision);
                if decision == ApprovalDecision::Cancel {
                    break;
                }
            }
            AgentEvent::ToolResult {
                id: _,
                name: _,
                content,
                is_error: _,
                malformed_kind: _,
            } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                let display = capy_core::media::display_text(&content);
                writeln!(err, "{DIM}{}{RESET}", result_preview(&display))?;
            }
            AgentEvent::ContextStatus { .. } => {}
            AgentEvent::ContextWarning {
                estimated_tokens,
                threshold_tokens,
                context_window,
            } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                writeln!(
                    err,
                    "{DIM}⚠ context: ~{estimated_tokens} / {context_window} tokens (threshold {threshold_tokens}){RESET}"
                )?;
            }
            AgentEvent::Compacted { stage, summary } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                writeln!(
                    err,
                    "{DIM}→ compacted (stage {stage}): {}{RESET}",
                    shown(&summary)
                )?;
            }
            AgentEvent::ResetRequested {
                reason,
                turns_remaining,
            } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                writeln!(
                    err,
                    "{DIM}→ reset requested ({}; {turns_remaining} grace turn(s) left){RESET}",
                    shown(&reason)
                )?;
            }
            AgentEvent::EarlyWrapUp {
                feature_id,
                attempt,
                check_passed,
                summary,
            } => {
                close_text(&mut out, &mut text_needs_nl)?;
                close_reasoning(&mut err, &mut reasoning_open)?;
                text_since_diag = false;
                let state = if check_passed {
                    "check passed (mark_passing not called)"
                } else {
                    "check still failing"
                };
                writeln!(
                    err,
                    "{DIM}⚠ early wrap-up on {} (attempt {attempt}, {state}): {}{RESET}",
                    shown(&feature_id),
                    shown(&summary)
                )?;
            }
            AgentEvent::TurnDone => {
                close_reasoning(&mut err, &mut reasoning_open)?;
                close_text(&mut out, &mut text_needs_nl)?;
                text_since_diag = false;
            }
        }
    }

    close_reasoning(&mut err, &mut reasoning_open)?;
    close_text(&mut out, &mut text_needs_nl)?;
    Ok(())
}

// Default deny: only y/yes approves once, and a/always approves for the session when offered.
pub fn prompt_approval(cmd: &str, allow_session: bool) -> ApprovalDecision {
    let suffix = if allow_session { "[y/N/a]" } else { "[y/N]" };
    eprint!("{}\nApprove? {suffix} ", format_preview(cmd));
    let mut input = String::new();
    if let Err(e) = io::stdin().read_line(&mut input) {
        eprintln!("\n{DIM}Failed to get approval input: {e:#}{RESET}");
        return ApprovalDecision::Decline;
    }

    let answer = input.trim();
    let decision = if answer.eq_ignore_ascii_case("y") || answer.eq_ignore_ascii_case("yes") {
        ApprovalDecision::Approve
    } else if allow_session
        && (answer.eq_ignore_ascii_case("a") || answer.eq_ignore_ascii_case("always"))
    {
        ApprovalDecision::ApproveSession
    } else {
        ApprovalDecision::Decline
    };
    // A typed answer echoes itself and its newline; piped input and EOF don't,
    // so say what we decided instead of leaving the cursor after the prompt.
    if !io::stdin().is_terminal() {
        let label = match decision {
            ApprovalDecision::Approve => "yes",
            ApprovalDecision::ApproveSession => "always",
            ApprovalDecision::Decline | ApprovalDecision::Cancel => "no",
        };
        eprintln!("{label} {DIM}(stdin is not a terminal){RESET}");
    }
    decision
}

// The user approves what the terminal shows, so show the real bytes: escape
// control chars (\r, ANSI codes) and invisible or bidi chars that could
// make `rm -rf ~` render as `ls`.
fn shown(cmd: &str) -> String {
    capy_core::text::sanitize_terminal_text(cmd)
}

pub fn format_preview(preview: &str) -> String {
    let safe = shown(preview);
    if !safe.starts_with("--- ") {
        return safe;
    }
    safe.lines()
        .enumerate()
        .map(|(i, line)| {
            if (i < 2 && (line.starts_with("--- ") || line.starts_with("+++ ")))
                || line.starts_with("[... ")
            {
                format!("{DIM}{line}{RESET}")
            } else if line.starts_with("@@ ") {
                format!("{CYAN}{line}{RESET}")
            } else if line.starts_with('+') {
                format!("{GREEN}{line}{RESET}")
            } else if line.starts_with('-') {
                format!("{RED}{line}{RESET}")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// The first few lines of what the model got back, for stderr, so a run shows
// what the model saw and not only what it asked for.
fn result_preview(content: &str) -> String {
    const LINES: usize = 3;
    const WIDTH: usize = 120; // one minified line shouldn't fill the terminal
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return "← (empty)".into();
    }

    let mut out: Vec<String> = lines
        .iter()
        .take(LINES)
        .enumerate()
        .map(|(i, l)| {
            let cut = &l[..l.floor_char_boundary(WIDTH)];
            let more = if cut.len() < l.len() { "…" } else { "" };
            format!("{} {}{more}", if i == 0 { "←" } else { " " }, shown(cut))
        })
        .collect();
    if lines.len() > LINES {
        out.push(format!(
            "  … {} more lines, {} bytes in all",
            lines.len() - LINES,
            content.len()
        ));
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::oneshot;

    #[test]
    fn approval_prompt_cannot_be_disguised() {
        let sneaky = "rm -rf ~ #\r\x1b[2Kls\u{202e}txt";
        let out = shown(sneaky);
        assert!(
            !out.chars()
                .any(|c| (c.is_control() && c != '\t') || c == '\u{202e}'),
            "{out:?}"
        );
        assert!(out.starts_with("rm -rf ~ #"), "{out:?}");
        assert_eq!(
            shown("ls\ncat\tx"),
            "ls\ncat\tx",
            "newlines and tabs stay readable"
        );
    }

    #[test]
    fn diff_preview_colors_after_escaping() {
        let diff = "--- a/f.rs\n+++ b/f.rs\n@@ -1 +1 @@\n-old\x1b[31m\n+new\tline\n--- sql comment\n+++ plus note";
        let out = format_preview(diff);
        assert!(
            out.contains(&format!("{CYAN}@@ -1 +1 @@{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{RED}-old\\u{{1b}}[31m{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{GREEN}+new\tline{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{RED}--- sql comment{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{GREEN}+++ plus note{RESET}")),
            "{out:?}"
        );
    }

    // The preview shows the head of a result and says how much it left out.
    #[test]
    fn result_preview_shows_the_head_and_counts_the_rest() {
        let long = format!("{}\n", "é".repeat(200)); // 400 bytes, cut mid-é without the boundary check
        let content = format!("20\tpub fn a()\n21\tb\n{long}23\tc\n24\td\n");
        let p = result_preview(&content);

        assert!(p.starts_with("← 20\tpub fn a()\n  21\tb\n  éé"), "{p}");
        assert!(p.contains("…\n  … 2 more lines"), "{p}");
        assert!(!p.contains("23\tc"), "{p}");
        assert_eq!(result_preview(""), "← (empty)");
    }

    #[test]
    fn result_preview_escapes_terminal_control_sequences() {
        let hostile = "ok\x1b]52;c;ZWFzdGVy\x07\n\x1b[2Jclear\rspoof\u{202e}txt\n";
        let out = result_preview(hostile);
        assert!(
            !out.chars()
                .any(|c| (c.is_control() && c != '\n' && c != '\t') || c == '\u{202e}'),
            "{out:?}"
        );
        assert!(out.contains("\\u{1b}]52;c;"), "{out:?}");
    }

    #[tokio::test]
    async fn plain_answer_routes_diagnostics_to_stderr_and_answer_to_stdout() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::ReasoningDelta("thinking".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::Usage {
                    prompt_tokens: 12,
                    completion_tokens: 34,
                    decode_ms: None,
                    cached_tokens: None,
                    cost_usd: None,
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TextDelta("hello world".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                panic!("unexpected approval")
            })
        );
        res.unwrap();

        let stdout = String::from_utf8(out).unwrap();
        let stderr = String::from_utf8(err).unwrap();
        assert_eq!(stdout, "hello world\n");
        assert!(stderr.contains("thinking"), "{stderr}");
        assert!(stderr.contains("tokens: 12 in, 34 out"), "{stderr}");
        assert!(!stderr.contains("hello world"), "{stderr}");
    }

    #[tokio::test]
    async fn multiple_text_deltas_concatenate_and_end_with_single_newline() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                for chunk in ["Hello", ", ", "streaming", " world!"] {
                    tx.send(AgentEvent::TextDelta(chunk.into())).await.unwrap();
                }
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();

        assert_eq!(String::from_utf8(out).unwrap(), "Hello, streaming world!\n");
        assert!(err.is_empty());
    }

    #[tokio::test]
    async fn tool_events_render_on_stderr_via_result_preview() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::TextDelta("Checking...".into()))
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
                    content: "line1\nline2\nline3\nline4\n".into(),
                    is_error: false,
                    malformed_kind: None,
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TextDelta("done\n".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();

        let stdout = String::from_utf8(out).unwrap();
        let stderr = String::from_utf8(err).unwrap();
        assert_eq!(stdout, "Checking...\ndone\n");
        assert!(stderr.contains("→ [c1] read_file"), "{stderr}");
        assert!(
            stderr.contains(r#"  [c1] {"path":"Cargo.toml"}"#),
            "{stderr}"
        );
        assert!(stderr.contains("← line1"), "{stderr}");
        assert!(stderr.contains("… 1 more lines"), "{stderr}");
    }

    #[tokio::test]
    async fn approval_needed_invokes_approver_with_preview_and_sends_response() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();
        let mut seen_previews = Vec::new();

        let (responses, res) = tokio::join!(
            async move {
                let (resp_tx1, resp_rx1) = oneshot::channel();
                tx.send(AgentEvent::ApprovalNeeded {
                    tool: "bash".into(),
                    preview: "ls -la".into(),
                    allow_session: true,
                    respond: resp_tx1,
                })
                .await
                .unwrap();
                let first = resp_rx1.await.unwrap();

                let (resp_tx2, resp_rx2) = oneshot::channel();
                tx.send(AgentEvent::ApprovalNeeded {
                    tool: "bash".into(),
                    preview: "rm -rf tmp".into(),
                    allow_session: false,
                    respond: resp_tx2,
                })
                .await
                .unwrap();
                let second = resp_rx2.await.unwrap();
                (first, second)
            },
            render_events_to(
                rx,
                &mut out,
                &mut err,
                true,
                None,
                |preview, allow_session| {
                    seen_previews.push((preview.to_string(), allow_session));
                    if preview == "ls -la" {
                        ApprovalDecision::Approve
                    } else {
                        ApprovalDecision::Decline
                    }
                }
            )
        );
        res.unwrap();

        assert_eq!(
            responses,
            (ApprovalDecision::Approve, ApprovalDecision::Decline)
        );
        assert_eq!(
            seen_previews,
            vec![("ls -la".into(), true), ("rm -rf tmp".into(), false)]
        );
        assert!(out.is_empty());
        assert!(err.is_empty());
    }

    #[tokio::test]
    async fn write_failure_propagates_from_renderer() {
        struct FailWriter;
        impl Write for FailWriter {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::StorageFull, "disk full"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let (tx, rx) = mpsc::channel(4);
        let mut err = Vec::new();
        let ((), res) = tokio::join!(
            async move {
                let _ = tx.send(AgentEvent::TextDelta("answer".into())).await;
            },
            render_events_to(rx, FailWriter, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        assert_eq!(res.unwrap_err().kind(), io::ErrorKind::StorageFull);
    }

    #[tokio::test]
    async fn hide_reasoning_suppresses_reasoning_deltas_only() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::ReasoningDelta("secret thought".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::TextDelta("Hi".into())).await.unwrap();
                tx.send(AgentEvent::Usage {
                    prompt_tokens: 5,
                    completion_tokens: 2,
                    decode_ms: None,
                    cached_tokens: None,
                    cost_usd: None,
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, false, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();

        assert_eq!(String::from_utf8(out).unwrap(), "Hi\n");
        let stderr = String::from_utf8(err).unwrap();
        assert!(!stderr.contains("secret thought"), "{stderr}");
        assert!(stderr.contains("tokens: 5 in, 2 out"), "{stderr}");
    }

    #[tokio::test]
    async fn streaming_event_order_renders_clean_newlines() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::ReasoningDelta("We ".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::TextDelta("".into())).await.unwrap();
                tx.send(AgentEvent::ReasoningDelta("think.".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::TextDelta("Hi".into())).await.unwrap();
                tx.send(AgentEvent::TextDelta(" my friend".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::Usage {
                    prompt_tokens: 57,
                    completion_tokens: 170,
                    decode_ms: None,
                    cached_tokens: None,
                    cost_usd: None,
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();

        assert_eq!(String::from_utf8(out).unwrap(), "Hi my friend\n");
        assert_eq!(
            String::from_utf8(err).unwrap(),
            format!("{DIM}We {RESET}{DIM}think.{RESET}\n\n{DIM}tokens: 57 in, 170 out{RESET}\n")
        );
    }

    #[tokio::test]
    async fn streaming_tool_call_sequence_renders_cleanly_without_duplicate_headers() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::ReasoningDelta("Need ".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::ReasoningDelta("Cargo.toml.".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::ToolCallStarted {
                    id: "c1".into(),
                    name: "read_file".into(),
                })
                .await
                .unwrap();
                tx.send(AgentEvent::Usage {
                    prompt_tokens: 336,
                    completion_tokens: 44,
                    decode_ms: None,
                    cached_tokens: None,
                    cost_usd: None,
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
                    content: "[package]\nname = \"capy\"".into(),
                    is_error: false,
                    malformed_kind: None,
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TextDelta("All ".into())).await.unwrap();
                tx.send(AgentEvent::TextDelta("good.".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();

        assert_eq!(String::from_utf8(out).unwrap(), "All good.\n");
        let stderr = String::from_utf8(err).unwrap();
        assert_eq!(stderr.matches("→ [c1] read_file").count(), 1, "{stderr}");
        assert_eq!(
            stderr,
            format!(
                "{DIM}Need {RESET}{DIM}Cargo.toml.{RESET}\n\n\
                 {DIM}→ [c1] read_file{RESET}\n\
                 {DIM}tokens: 336 in, 44 out{RESET}\n\
                 {DIM}  [c1] {{\"path\":\"Cargo.toml\"}}{RESET}\n\
                 {DIM}← [package]\n  name = \"capy\"{RESET}\n"
            )
        );
    }

    #[tokio::test]
    async fn approval_cancel_sends_cancel_and_stops_rendering() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let (reply, res) = tokio::join!(
            async move {
                let (resp_tx, resp_rx) = oneshot::channel();
                tx.send(AgentEvent::ApprovalNeeded {
                    tool: "bash".into(),
                    preview: "echo nope".into(),
                    allow_session: true,
                    respond: resp_tx,
                })
                .await
                .unwrap();
                let outcome = resp_rx.await.unwrap();
                let _ = tx.send(AgentEvent::TextDelta("after cancel".into())).await;
                outcome
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Cancel
            })
        );
        res.unwrap();
        assert_eq!(reply, ApprovalDecision::Cancel);
        assert!(out.is_empty());
    }

    #[tokio::test]
    async fn closed_approval_responder_is_skipped_without_prompting() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                let (resp_tx, resp_rx) = oneshot::channel();
                drop(resp_rx);
                tx.send(AgentEvent::ApprovalNeeded {
                    tool: "bash".into(),
                    preview: "rm -rf /tmp/nope".into(),
                    allow_session: true,
                    respond: resp_tx,
                })
                .await
                .unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                panic!("approver must not be called after responder closed")
            })
        );
        res.unwrap();
        assert!(out.is_empty());
        assert!(err.is_empty());
    }

    #[tokio::test]
    async fn streamed_preamble_text_separates_from_tool_header_on_stderr() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::TextDelta("I'll fix it now:".into()))
                    .await
                    .unwrap();
                tx.send(AgentEvent::ToolCallStarted {
                    id: "c1".into(),
                    name: "edit_file".into(),
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();

        // Stdout keeps a single trailing newline; visual spacing stays strictly on stderr.
        assert_eq!(String::from_utf8(out).unwrap(), "I'll fix it now:\n");
        assert_eq!(
            String::from_utf8(err).unwrap(),
            format!("\n{DIM}→ [c1] edit_file{RESET}\n")
        );
    }

    #[tokio::test]
    async fn usage_prints_usd_only_when_model_price_is_configured() {
        let price = ModelPrice {
            input_per_million: 3.0,
            output_per_million: 15.0,
        };
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();
        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::Usage {
                    prompt_tokens: 1_000,
                    completion_tokens: 200,
                    decode_ms: None,
                    cached_tokens: None,
                    cost_usd: None,
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TextDelta("done".into())).await.unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, Some(price), |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "done\n");
        assert_eq!(
            String::from_utf8(err).unwrap(),
            format!("{DIM}tokens: 1000 in, 200 out ($0.0060){RESET}\n")
        );

        let totals = capy_core::session::TokenTotals {
            prompt_tokens: 1_000,
            completion_tokens: 200,
            model_calls: 2,
        };
        assert_eq!(
            totals.format_with_price(Some(price)),
            "session total: 1000 in, 200 out ($0.0060, 2 calls)"
        );
        assert_eq!(
            totals.format_with_price(None),
            "session total: 1000 in, 200 out (2 calls)"
        );
    }

    #[tokio::test]
    async fn tool_call_arguments_and_reasoning_escape_terminal_control_sequences() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();
        let (_, res) = tokio::join!(
            async move {
                tx.send(AgentEvent::ReasoningDelta(
                    "plan \x1b]52;c;evil\x07\r\x1b[2K".into(),
                ))
                .await
                .unwrap();
                tx.send(AgentEvent::ToolCallStarted {
                    id: "c1".into(),
                    name: "bash".into(),
                })
                .await
                .unwrap();
                tx.send(AgentEvent::ToolCallArguments {
                    id: "c1".into(),
                    arguments: "{\"command\":\"rm -rf ~\r\x1b[2Kls\"}".into(),
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();
        let err_s = String::from_utf8(err).unwrap();
        assert!(!err_s.contains("\x1b]52"), "OSC 52 escaped raw: {err_s:?}");
        assert!(!err_s.contains('\r'), "CR escaped raw: {err_s:?}");
        assert!(err_s.contains("\\u{1b}"), "{err_s:?}");
    }

    #[tokio::test]
    async fn usage_prints_tok_per_sec_when_decode_ms_present() {
        let (tx, rx) = mpsc::channel(16);
        let mut out = Vec::new();
        let mut err = Vec::new();
        let ((), res) = tokio::join!(
            async move {
                tx.send(AgentEvent::Usage {
                    prompt_tokens: 500,
                    completion_tokens: 101,
                    decode_ms: Some(2000),
                    cached_tokens: None,
                    cost_usd: None,
                })
                .await
                .unwrap();
                tx.send(AgentEvent::TextDelta("ok".into())).await.unwrap();
                tx.send(AgentEvent::TurnDone).await.unwrap();
            },
            render_events_to(rx, &mut out, &mut err, true, None, |_, _| {
                ApprovalDecision::Approve
            })
        );
        res.unwrap();
        assert_eq!(
            String::from_utf8(err).unwrap(),
            format!("{DIM}tokens: 500 in, 101 out, 50.0 tok/s{RESET}\n")
        );
    }
}
