use crate::mascot::{self, compact_tokens};
use crate::protocol::BathLevel;
use crate::state::{AppState, ConversationItem, RunDashboardState, ToolStatus};
use capy_core::config::format_usd;
use capy_harness::report::format_elapsed;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};

const ASCII_BORDER: symbols::border::Set = symbols::border::Set {
    top_left: "+",
    top_right: "+",
    bottom_left: "+",
    bottom_right: "+",
    vertical_left: "|",
    vertical_right: "|",
    horizontal_top: "-",
    horizontal_bottom: "-",
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutBreakpoint {
    Wide,
    Medium,
    Tiny,
}

pub fn breakpoint_for(area: Rect) -> LayoutBreakpoint {
    if area.width < 70 || area.height < 16 {
        LayoutBreakpoint::Tiny
    } else if area.width < 100 {
        LayoutBreakpoint::Medium
    } else {
        LayoutBreakpoint::Wide
    }
}

fn styled_block<'a>(title: impl Into<String>, ascii_only: bool, border_color: Color) -> Block<'a> {
    let mut block = Block::default()
        .borders(Borders::ALL)
        .title(format!(" {} ", title.into()))
        .border_style(Style::default().fg(border_color));
    if ascii_only {
        block = block.border_set(ASCII_BORDER);
    } else {
        block = block.border_set(symbols::border::ROUNDED);
    }
    block
}

/// Pure immediate-mode renderer for the entire TUI. Updates scroll bounds inside
/// `state` from the rendered viewport sizes so keyboard scrolling and resizes
/// stay exact.
pub fn render(frame: &mut Frame, state: &mut AppState) {
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }

    match breakpoint_for(area) {
        LayoutBreakpoint::Wide => render_wide(frame, area, state),
        LayoutBreakpoint::Medium => render_medium(frame, area, state),
        LayoutBreakpoint::Tiny => render_tiny(frame, area, state),
    }

    if state.pending_approval.is_some() {
        render_approval_modal(frame, area, state);
    }
}

fn render_wide(frame: &mut Frame, area: Rect, state: &mut AppState) {
    let rail_width = 30.min(area.width / 3).max(24);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(40), Constraint::Length(rail_width)])
        .split(area);

    render_left_column(frame, cols[0], state, false);
    render_right_rail(frame, cols[1], state);
}

fn render_medium(frame: &mut Frame, area: Rect, state: &mut AppState) {
    if state.is_run_mode() {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(4),
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .split(area);
        if let Some(dash) = state.run_dashboard.as_ref() {
            render_compact_run_header(frame, rows[0], dash, state.ascii_only);
        }
        render_conversation(frame, rows[1], state, false);
        render_status_bar(frame, rows[2], state);
        render_run_footer(frame, rows[3], state);
    } else {
        render_left_column(frame, area, state, false);
    }
}

fn render_tiny(frame: &mut Frame, area: Rect, state: &mut AppState) {
    if area.height <= 2 {
        render_status_bar(frame, area, state);
        return;
    }
    if state.is_run_mode() {
        let header_h = if area.height >= 10 { 2 } else { 0 };
        let footer_h = if area.height >= 6 { 1 } else { 0 };
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(header_h),
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(footer_h),
            ])
            .split(area);
        if header_h > 0
            && let Some(dash) = state.run_dashboard.as_ref()
        {
            render_tiny_run_strip(frame, rows[0], dash, state.ascii_only);
        }
        render_conversation(frame, rows[1], state, true);
        render_status_bar(frame, rows[2], state);
        if footer_h > 0 {
            render_run_footer(frame, rows[3], state);
        }
        return;
    }

    let input_h = if area.height >= 10 { 3 } else { 1 };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(input_h),
        ])
        .split(area);
    render_conversation(frame, rows[0], state, true);
    render_status_bar(frame, rows[1], state);
    render_input_box(frame, rows[2], state, input_h == 1);
}

fn render_left_column(frame: &mut Frame, area: Rect, state: &mut AppState, compact: bool) {
    if state.is_run_mode() {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .split(area);
        render_conversation(frame, rows[0], state, compact);
        render_status_bar(frame, rows[1], state);
        render_run_footer(frame, rows[2], state);
    } else {
        let line_count = state.input.text.split('\n').count().clamp(1, 5) as u16;
        let input_h = (line_count + 2).min(area.height.saturating_sub(4).max(3));
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(input_h),
            ])
            .split(area);
        render_conversation(frame, rows[0], state, compact);
        render_status_bar(frame, rows[1], state);
        render_input_box(frame, rows[2], state, false);
    }
}

fn render_right_rail(frame: &mut Frame, area: Rect, state: &AppState) {
    let mascot_h: u16 = 13;
    if state.is_run_mode() {
        if state.show_activity && area.height >= 32 {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(mascot_h),
                    Constraint::Length(12),
                    Constraint::Min(5),
                ])
                .split(area);
            render_mascot_pane(frame, chunks[0], state);
            if let Some(dash) = state.run_dashboard.as_ref() {
                render_run_dashboard_pane(frame, chunks[1], dash, state.ascii_only);
            }
            render_activity_pane(frame, chunks[2], state);
        } else {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(mascot_h.min(area.height / 2)),
                    Constraint::Min(1),
                ])
                .split(area);
            render_mascot_pane(frame, chunks[0], state);
            if let Some(dash) = state.run_dashboard.as_ref() {
                render_run_dashboard_pane(frame, chunks[1], dash, state.ascii_only);
            }
        }
    } else if state.show_activity && area.height >= mascot_h + 4 {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(mascot_h), Constraint::Min(4)])
            .split(area);
        render_mascot_pane(frame, chunks[0], state);
        render_activity_pane(frame, chunks[1], state);
    } else {
        render_mascot_pane(frame, area, state);
    }
}

fn render_conversation(frame: &mut Frame, area: Rect, state: &mut AppState, compact: bool) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let bullet = if state.ascii_only { "*" } else { "·" };

    if state.messages.is_empty() {
        let welcome = if state.is_run_mode() {
            "Waiting for run events..."
        } else {
            "Ask capy anything. Commands: /clear  /usage  /reasoning  /exit"
        };
        lines.push(Line::from(Span::styled(
            welcome.to_string(),
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        for (idx, item) in state.messages.iter().enumerate() {
            if idx > 0 {
                lines.push(Line::default());
            }
            match item {
                ConversationItem::User(text) => {
                    for (line_idx, raw_line) in text.split('\n').enumerate() {
                        if line_idx == 0 {
                            lines.push(Line::from(vec![
                                Span::styled(
                                    "you> ",
                                    Style::default()
                                        .fg(Color::Cyan)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::raw(raw_line.to_string()),
                            ]));
                        } else {
                            lines.push(Line::from(vec![
                                Span::styled("     ", Style::default().fg(Color::DarkGray)),
                                Span::raw(raw_line.to_string()),
                            ]));
                        }
                    }
                }
                ConversationItem::Assistant {
                    text,
                    reasoning,
                    complete,
                } => {
                    if state.show_reasoning && !reasoning.trim().is_empty() {
                        lines.push(Line::from(Span::styled(
                            "thinking:".to_string(),
                            Style::default()
                                .fg(Color::DarkGray)
                                .add_modifier(Modifier::ITALIC),
                        )));
                        for rline in reasoning.split('\n') {
                            lines.push(Line::from(Span::styled(
                                format!("  {rline}"),
                                Style::default()
                                    .fg(Color::DarkGray)
                                    .add_modifier(Modifier::ITALIC),
                            )));
                        }
                    }
                    if !text.is_empty() {
                        for (line_idx, raw_line) in text.split('\n').enumerate() {
                            if line_idx == 0 {
                                lines.push(Line::from(vec![
                                    Span::styled(
                                        "capy> ",
                                        Style::default()
                                            .fg(Color::Green)
                                            .add_modifier(Modifier::BOLD),
                                    ),
                                    Span::raw(raw_line.to_string()),
                                ]));
                            } else {
                                lines.push(Line::from(raw_line.to_string()));
                            }
                        }
                    } else if !complete {
                        lines.push(Line::from(Span::styled(
                            "capy> ...".to_string(),
                            Style::default().fg(Color::DarkGray),
                        )));
                    }
                }
                ConversationItem::Notice(msg) => {
                    lines.push(Line::from(Span::styled(
                        format!("{bullet} {msg}"),
                        Style::default().fg(Color::DarkGray),
                    )));
                }
                ConversationItem::Error(msg) => {
                    lines.push(Line::from(Span::styled(
                        format!("error: {msg}"),
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    )));
                }
            }
        }
    }

    let title = if state.conv_follow {
        "Conversation".to_string()
    } else if state.ascii_only {
        "Conversation [scrolled - PgDn]".to_string()
    } else {
        "Conversation [↑ scrolled · PgDn]".to_string()
    };

    let (inner, block) = if compact && area.height < 6 {
        (area, None)
    } else {
        let blk = styled_block(title, state.ascii_only, Color::DarkGray);
        (blk.inner(area), Some(blk))
    };

    let viewport_h = inner.height.max(1);
    let inner_w = inner.width.max(1);
    let total_lines = wrapped_line_count(&lines, inner_w).min(usize::from(u16::MAX)) as u16;
    let max_scroll = total_lines.saturating_sub(viewport_h);
    let mut para = Paragraph::new(lines).wrap(Wrap { trim: false });

    state.conv_viewport_height = viewport_h;
    state.conv_max_scroll = max_scroll;
    if state.conv_follow {
        state.conv_scroll = max_scroll;
    } else {
        state.conv_scroll = state.conv_scroll.min(max_scroll);
    }

    para = para.scroll((state.conv_scroll, 0));
    if let Some(blk) = block {
        frame.render_widget(para.block(blk), area);
    } else {
        frame.render_widget(para, area);
    }
}

fn render_input_box(frame: &mut Frame, area: Rect, state: &AppState, borderless: bool) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let prompt_hint = if state.turn_active {
        "Running (Ctrl-C to cancel)"
    } else if state.ascii_only {
        "Prompt (Enter send, Alt+Enter newline)"
    } else {
        "Prompt · Enter send · Alt+Enter newline"
    };

    if borderless {
        let single = state.input.text.replace('\n', " ");
        let cursor_col = unicode_width::UnicodeWidthStr::width(
            state.input.text[..state.input.cursor]
                .replace('\n', " ")
                .as_str(),
        );
        let prefix_w = 2u16.min(area.width);
        let text_area = Rect::new(
            area.x.saturating_add(prefix_w),
            area.y,
            area.width.saturating_sub(prefix_w),
            1,
        );
        frame.render_widget(
            Paragraph::new(Span::styled("> ", Style::default().fg(Color::Cyan))),
            Rect::new(area.x, area.y, prefix_w, 1),
        );
        if text_area.width > 0 {
            let vis_w = usize::from(text_area.width);
            let scroll_x = cursor_col.saturating_sub(vis_w.saturating_sub(1));
            frame.render_widget(
                Paragraph::new(single).scroll((0, scroll_x.min(usize::from(u16::MAX)) as u16)),
                text_area,
            );
            if state.pending_approval.is_none() && !state.turn_active {
                let x = text_area
                    .x
                    .saturating_add(cursor_col.saturating_sub(scroll_x).min(vis_w - 1) as u16);
                frame.set_cursor_position(Position::new(x, text_area.y));
            }
        }
        return;
    }

    let border_color = if state.turn_active {
        Color::Yellow
    } else {
        Color::Cyan
    };
    let block = styled_block(prompt_hint, state.ascii_only, border_color);
    let inner = block.inner(area);
    let (row, col) = state.input.cursor_row_col();
    let vis_h = usize::from(inner.height.max(1));
    let vis_w = usize::from(inner.width.max(1));
    let scroll_y = row.saturating_sub(vis_h.saturating_sub(1));
    let scroll_x = col.saturating_sub(vis_w.saturating_sub(1));

    let para = Paragraph::new(state.input.text.as_str())
        .scroll((
            scroll_y.min(usize::from(u16::MAX)) as u16,
            scroll_x.min(usize::from(u16::MAX)) as u16,
        ))
        .block(block);
    frame.render_widget(para, area);

    if state.pending_approval.is_none() && !state.turn_active && inner.width > 0 && inner.height > 0
    {
        let cx = inner
            .x
            .saturating_add(col.saturating_sub(scroll_x).min(vis_w - 1) as u16);
        let cy = inner
            .y
            .saturating_add(row.saturating_sub(scroll_y).min(vis_h - 1) as u16);
        frame.set_cursor_position(Position::new(cx, cy));
    }
}

fn render_status_bar(frame: &mut Frame, area: Rect, state: &AppState) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let sep = if state.ascii_only { " | " } else { " · " };
    let mut spans: Vec<Span<'static>> = Vec::new();

    if state.turn_active {
        let spin = spinner_char(state.tick, state.ascii_only);
        spans.push(Span::styled(
            format!("{spin} "),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    }

    spans.push(Span::styled(
        state.model.clone(),
        Style::default()
            .fg(Color::White)
            .add_modifier(Modifier::BOLD),
    ));

    if let Some(sid) = state.session_short_id.as_deref() {
        spans.push(Span::styled(
            format!("{sep}s:{sid}"),
            Style::default().fg(Color::DarkGray),
        ));
    }

    if let Some(ctx) = state.context {
        let color = match ctx.level() {
            BathLevel::High => Color::Red,
            BathLevel::Warm => Color::Yellow,
            BathLevel::Calm => Color::Cyan,
        };
        spans.push(Span::styled(
            format!("{sep}ctx:{}%", ctx.pct()),
            Style::default().fg(color),
        ));
    }

    let usage = state.formatted_usage_inline();
    if !usage.is_empty() {
        spans.push(Span::styled(
            format!("{sep}{usage}"),
            Style::default().fg(Color::DarkGray),
        ));
    }

    let reasoning_badge = if state.show_reasoning { "on" } else { "off" };
    spans.push(Span::styled(
        format!("{sep}think:{reasoning_badge}"),
        Style::default().fg(Color::DarkGray),
    ));

    let bar = Paragraph::new(Line::from(spans)).style(Style::default().bg(Color::Rgb(24, 28, 36)));
    frame.render_widget(bar, area);
}

fn render_run_footer(frame: &mut Frame, area: Rect, state: &AppState) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let msg = if state.is_run_finished() {
        if state.ascii_only {
            "Run complete - press q, Enter, or Ctrl-D to exit"
        } else {
            "Run complete — press q, Enter, or Ctrl-D to exit"
        }
    } else if state.ctrl_c_in_run > 0 {
        "Saving WIP state... press Ctrl-C again to force exit"
    } else if state.ascii_only {
        "capy run active | Ctrl-C graceful stop | PgUp/PgDn scroll | Alt+R think | F2 tools"
    } else {
        "capy run active · Ctrl-C graceful stop · PgUp/PgDn scroll · Alt+R think · F2 tools"
    };
    let color = if state.is_run_finished() {
        Color::Green
    } else if state.ctrl_c_in_run > 0 {
        Color::Yellow
    } else {
        Color::DarkGray
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(msg, Style::default().fg(color)))),
        area,
    );
}

fn render_mascot_pane(frame: &mut Frame, area: Rect, state: &AppState) {
    let block = styled_block("Capybara", state.ascii_only, Color::Cyan);
    let lines = mascot::styled_lines(
        state.mascot_state(),
        state.tick,
        state.context,
        state.ascii_only,
    );
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_activity_pane(frame: &mut Frame, area: Rect, state: &AppState) {
    let active = state.active_tool_count();
    let title = if active > 0 {
        format!("Tools ({active} active)")
    } else {
        format!("Tools ({})", state.tools.len())
    };
    let block = styled_block(title, state.ascii_only, Color::DarkGray);
    let inner = block.inner(area);

    let mut lines: Vec<Line<'static>> = Vec::new();
    if state.tools.is_empty() {
        lines.push(Line::from(Span::styled(
            "No tool calls yet".to_string(),
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        let max_items = usize::from(inner.height.max(1));
        for entry in state.tools.iter().rev().take(max_items) {
            let (badge, color) = match entry.status {
                ToolStatus::Running => (
                    spinner_char(state.tick, state.ascii_only).to_string(),
                    Color::Yellow,
                ),
                ToolStatus::Ok => (
                    if state.ascii_only { "+" } else { "✓" }.to_string(),
                    Color::Green,
                ),
                ToolStatus::Err => (
                    if state.ascii_only { "x" } else { "✗" }.to_string(),
                    Color::Red,
                ),
            };
            let elapsed = entry.elapsed_display(state.tick);
            lines.push(Line::from(vec![
                Span::styled(format!("{badge} "), Style::default().fg(color)),
                Span::styled(
                    entry.name.clone(),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!(" {elapsed}"), Style::default().fg(Color::DarkGray)),
            ]));
            let detail = entry
                .preview
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| (!entry.arguments.is_empty()).then_some(entry.arguments.as_str()));
            if let Some(text) = detail {
                lines.push(Line::from(Span::styled(
                    format!("  {text}"),
                    Style::default().fg(Color::DarkGray),
                )));
            }
        }
    }

    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: true }).block(block),
        area,
    );
}

fn render_run_dashboard_pane(
    frame: &mut Frame,
    area: Rect,
    dash: &RunDashboardState,
    ascii_only: bool,
) {
    let border_color = if dash.is_finished() {
        Color::Green
    } else {
        Color::Magenta
    };
    let block = styled_block("Run Dashboard", ascii_only, border_color);

    let bar = progress_bar(dash.passing_features, dash.total_features, 10, ascii_only);
    let mut lines = vec![
        Line::from(vec![
            Span::styled("Feat ", Style::default().fg(Color::DarkGray)),
            Span::styled(bar, Style::default().fg(Color::Green)),
            Span::styled(
                format!(" {}/{}", dash.passing_features, dash.total_features),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled("Active ", Style::default().fg(Color::DarkGray)),
            Span::raw(
                dash.active_feature
                    .as_deref()
                    .map(|f| format!("{f} (att {})", dash.active_attempt))
                    .unwrap_or_else(|| "-".to_string()),
            ),
        ]),
        Line::from(vec![
            Span::styled("Stage  ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                dash.stage.as_str().to_string(),
                Style::default().fg(Color::Cyan),
            ),
            Span::styled(
                format!("  sp#{} rst:{}", dash.sprint, dash.resets),
                Style::default().fg(Color::DarkGray),
            ),
        ]),
        Line::from(vec![
            Span::styled("Role   ", Style::default().fg(Color::DarkGray)),
            Span::raw(match (dash.active_role, dash.active_model.as_deref()) {
                (Some(role), Some(model)) => format!("{} ({model})", role.as_str()),
                (Some(role), None) => role.as_str().to_string(),
                _ => "-".to_string(),
            }),
        ]),
        Line::from(vec![
            Span::styled("Time   ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!(
                "{} / {}",
                format_elapsed(dash.elapsed_secs),
                format_elapsed(dash.max_secs)
            )),
        ]),
        Line::from(vec![
            Span::styled("Tokens ", Style::default().fg(Color::DarkGray)),
            Span::raw(match dash.max_tokens {
                Some(max) => format!(
                    "{} / {}",
                    compact_tokens(dash.tokens_used.min(u64::from(u32::MAX)) as u32),
                    compact_tokens(max.min(u64::from(u32::MAX)) as u32)
                ),
                None => compact_tokens(dash.tokens_used.min(u64::from(u32::MAX)) as u32),
            }),
        ]),
    ];

    if dash.cost_usd.is_some() || dash.max_cost_usd.is_some() {
        let used = dash
            .cost_usd
            .map(format_usd)
            .unwrap_or_else(|| "$0.00".into());
        let cap = dash
            .max_cost_usd
            .map(|c| format!(" / {}", format_usd(c)))
            .unwrap_or_default();
        lines.push(Line::from(vec![
            Span::styled("Cost   ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!("{used}{cap}")),
        ]));
    }

    if let Some(last) = dash.recent_verdicts.last() {
        let (badge, color) = if last.passed {
            ("PASS", Color::Green)
        } else {
            ("FAIL", Color::Red)
        };
        lines.push(Line::from(vec![
            Span::styled("Eval   ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{badge} "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!("{} sp#{}", last.feature_id, last.sprint)),
        ]));
    }

    if let Some((reason, _)) = dash.finished.as_ref() {
        lines.push(Line::from(Span::styled(
            format!("Done: {}", reason.display_summary()),
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )));
    }

    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: true }).block(block),
        area,
    );
}

fn render_compact_run_header(
    frame: &mut Frame,
    area: Rect,
    dash: &RunDashboardState,
    ascii_only: bool,
) {
    let block = styled_block("Run Dashboard", ascii_only, Color::Magenta);
    let role = dash.active_role.map(|r| r.as_str()).unwrap_or("-");
    let feat = dash.active_feature.as_deref().unwrap_or("-");
    let tok = match dash.max_tokens {
        Some(m) => format!("{}/{}", dash.tokens_used, m),
        None => dash.tokens_used.to_string(),
    };
    let cost = dash
        .cost_usd
        .map(|c| format!("  {}", format_usd(c)))
        .unwrap_or_default();
    let lines = vec![
        Line::from(vec![
            Span::styled(
                format!("Feat {}/{} ", dash.passing_features, dash.total_features),
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                "active:{feat}  stage:{}  role:{role}  sp#{}  rst:{}",
                dash.stage.as_str(),
                dash.sprint,
                dash.resets
            )),
        ]),
        Line::from(Span::styled(
            format!(
                "Budget: {}/{}  tok:{tok}{cost}",
                format_elapsed(dash.elapsed_secs),
                format_elapsed(dash.max_secs)
            ),
            Style::default().fg(Color::DarkGray),
        )),
    ];
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_tiny_run_strip(
    frame: &mut Frame,
    area: Rect,
    dash: &RunDashboardState,
    ascii_only: bool,
) {
    let sep = if ascii_only { " | " } else { " · " };
    let feat = dash.active_feature.as_deref().unwrap_or("-");
    let role = dash.active_role.map(|r| r.as_str()).unwrap_or("-");
    let lines = vec![
        Line::from(Span::styled(
            format!(
                "run {}/{}{sep}{feat}{sep}{}{sep}{role}",
                dash.passing_features,
                dash.total_features,
                dash.stage.as_str()
            ),
            Style::default().fg(Color::Cyan),
        )),
        Line::from(Span::styled(
            format!(
                "sp#{} rst:{}{sep}{}/{}{sep}{}tok",
                dash.sprint,
                dash.resets,
                format_elapsed(dash.elapsed_secs),
                format_elapsed(dash.max_secs),
                dash.tokens_used
            ),
            Style::default().fg(Color::DarkGray),
        )),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_approval_modal(frame: &mut Frame, area: Rect, state: &mut AppState) {
    let Some(pending) = state.pending_approval.as_mut() else {
        return;
    };
    let popup = centered_rect(area, 84, 78);
    if popup.width < 10 || popup.height < 5 {
        return;
    }

    frame.render_widget(Clear, popup);

    let is_diff = pending.preview.starts_with("--- ");
    let body_lines: Vec<Line<'static>> = pending
        .preview
        .split('\n')
        .enumerate()
        .map(|(i, line)| {
            let style = if is_diff {
                if (i < 2 && (line.starts_with("--- ") || line.starts_with("+++ ")))
                    || line.starts_with("[... ")
                {
                    Style::default().fg(Color::DarkGray)
                } else if line.starts_with("@@ ") {
                    Style::default().fg(Color::Cyan)
                } else if line.starts_with('+') {
                    Style::default().fg(Color::Green)
                } else if line.starts_with('-') {
                    Style::default().fg(Color::Red)
                } else {
                    Style::default()
                }
            } else {
                Style::default()
            };
            Line::from(Span::styled(line.to_string(), style))
        })
        .collect();

    let outer = styled_block(
        format!("Approval needed: {}", pending.tool),
        state.ascii_only,
        Color::Yellow,
    );
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    if inner.height < 2 || inner.width == 0 {
        return;
    }

    let footer_h = if inner.height >= 4 { 2 } else { 1 };
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(footer_h)])
        .split(inner);

    let viewport_h = parts[0].height.max(1);
    let total_lines =
        wrapped_line_count(&body_lines, parts[0].width.max(1)).min(usize::from(u16::MAX)) as u16;
    let max_scroll = total_lines.saturating_sub(viewport_h);
    let mut para = Paragraph::new(body_lines).wrap(Wrap { trim: false });
    pending.viewport_height = viewport_h;
    pending.max_scroll = max_scroll;
    pending.scroll = pending.scroll.min(max_scroll);

    para = para.scroll((pending.scroll, 0));
    frame.render_widget(para, parts[0]);

    let always_part = if pending.allow_session {
        "  [a] Always (session)"
    } else {
        ""
    };
    let scroll_note = if max_scroll > 0 {
        format!("  [{}/{}]", pending.scroll, max_scroll)
    } else {
        String::new()
    };
    let footer_lines = vec![
        Line::from(vec![
            Span::styled(
                "[y] Approve",
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(
                "[n/Esc] Decline",
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            ),
            Span::styled(always_part.to_string(), Style::default().fg(Color::Cyan)),
            Span::styled("  [Ctrl-C] Cancel", Style::default().fg(Color::Yellow)),
        ]),
        Line::from(Span::styled(
            format!("Scroll: j/k, Up/Down, PgUp/PgDn{scroll_note}"),
            Style::default().fg(Color::DarkGray),
        )),
    ];
    frame.render_widget(Paragraph::new(footer_lines), parts[1]);
}

fn centered_rect(area: Rect, pct_x: u16, pct_y: u16) -> Rect {
    let w = ((u32::from(area.width) * u32::from(pct_x)) / 100)
        .clamp(16, 112)
        .min(u32::from(area.width)) as u16;
    let h = ((u32::from(area.height) * u32::from(pct_y)) / 100)
        .clamp(6, 36)
        .min(u32::from(area.height)) as u16;
    let x = area.x.saturating_add(area.width.saturating_sub(w) / 2);
    let y = area.y.saturating_add(area.height.saturating_sub(h) / 2);
    Rect::new(x, y, w, h)
}

fn progress_bar(done: usize, total: usize, width: usize, ascii_only: bool) -> String {
    let filled = ((done.min(total) * width) + (total / 2))
        .checked_div(total)
        .unwrap_or(0)
        .min(width);
    let empty = width - filled;
    let (f, e) = if ascii_only {
        ('#', '-')
    } else {
        ('█', '░')
    };
    format!(
        "{}{}",
        f.to_string().repeat(filled),
        e.to_string().repeat(empty)
    )
}

fn spinner_char(tick: u64, ascii_only: bool) -> char {
    let idx = ((tick / 3) as usize) % 4;
    if ascii_only {
        ['|', '/', '-', '\\'][idx]
    } else {
        ['⠋', '⠙', '⠹', '⠸'][idx]
    }
}

/// Counts visual rows produced by `Paragraph::wrap(Wrap { trim: false })` at
/// whitespace boundaries so auto-follow and `max_scroll` always reach the last line.
fn wrapped_line_count(lines: &[Line<'_>], width: u16) -> usize {
    let max_w = usize::from(width.max(1));
    lines
        .iter()
        .map(|line| count_wrapped_line(line, max_w))
        .sum()
}

fn count_wrapped_line(line: &Line<'_>, max_w: usize) -> usize {
    use unicode_width::UnicodeWidthChar;

    let mut rows = 1usize;
    let mut col = 0usize;
    let mut word_w = 0usize;
    let mut ws_w = 0usize;

    let flush_word = |rows: &mut usize, col: &mut usize, ws_w: &mut usize, word_w: &mut usize| {
        if *word_w == 0 {
            return;
        }
        if *col > 0 && *col + *ws_w + *word_w > max_w {
            *rows += 1;
            *col = 0;
            *ws_w = 0;
        } else {
            *col += *ws_w;
            *ws_w = 0;
        }
        if *col + *word_w <= max_w {
            *col += *word_w;
        } else {
            // Single word wider than max_w wraps across character boundaries.
            let rem = *col + *word_w;
            let extra = rem.saturating_sub(1) / max_w;
            *rows += extra;
            *col = rem - extra * max_w;
        }
        *word_w = 0;
    };

    for span in &line.spans {
        for ch in span.content.chars() {
            let cw = ch.width().unwrap_or(0);
            if ch.is_whitespace() {
                flush_word(&mut rows, &mut col, &mut ws_w, &mut word_w);
                if col + ws_w + cw > max_w {
                    rows += 1;
                    col = 0;
                    ws_w = cw.min(max_w);
                } else {
                    ws_w += cw;
                }
            } else {
                word_w += cw;
            }
        }
    }
    flush_word(&mut rows, &mut col, &mut ws_w, &mut word_w);
    rows
}
