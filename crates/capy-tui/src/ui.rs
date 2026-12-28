use crate::mascot::{self, compact_tokens};
use crate::protocol::BathLevel;
use crate::state::{
    AppState, ConversationItem, FeaturesModalState, ModelSwitchModalState, RunDashboardState,
    SessionsModalState, ThemePickerState, ToolStatus,
};
use crate::theme::ThemePalette;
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

pub(crate) fn styled_block<'a>(
    title: impl Into<String>,
    ascii_only: bool,
    border_color: Color,
) -> Block<'a> {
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

/// Top-only divider block with no left/right vertical border walls so native
/// terminal mouse-drag selection copies pure text with zero box-drawing chars.
fn section_header_block<'a>(
    title: impl Into<String>,
    ascii_only: bool,
    border_color: Color,
) -> Block<'a> {
    let mut block = Block::default()
        .borders(Borders::TOP)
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

    let pal = ThemePalette::resolve(state.theme, &state.theme_colors);

    if let Some(setup) = state.setup.as_ref() {
        let setup_pal = ThemePalette::resolve(setup.config.theme, &setup.config.theme_colors);
        crate::setup::render_setup(frame, area, setup, state.ascii_only, &setup_pal);
        return;
    }

    match breakpoint_for(area) {
        LayoutBreakpoint::Wide => render_wide(frame, area, state, &pal),
        LayoutBreakpoint::Medium => render_medium(frame, area, state, &pal),
        LayoutBreakpoint::Tiny => render_tiny(frame, area, state, &pal),
    }

    // Draw modals in exact reverse of `handle_key_event` capture order so the
    // highest-priority key-capturing modal always renders on top.
    if state.pending_approval.is_some() {
        render_approval_modal(frame, area, state, &pal);
    }
    if let Some(modal) = state.features_modal.as_ref() {
        render_features_modal(frame, area, state, modal, &pal);
    }
    if state.pending_confirm.is_some() {
        render_confirm_modal(frame, area, state, &pal);
    }
    if state.pending_plan_review.is_some() {
        render_plan_review_modal(frame, area, state, &pal);
    }
    if let Some(modal) = state.sessions_modal.as_ref() {
        render_sessions_modal(frame, area, state, modal, &pal);
    }
    if let Some(modal) = state.model_switcher.as_ref() {
        render_model_switcher(frame, area, state, modal, &pal);
    }
    if let Some(picker) = state.theme_picker {
        render_theme_picker(frame, area, state, picker, &pal);
    }
}

fn render_wide(frame: &mut Frame, area: Rect, state: &mut AppState, pal: &ThemePalette) {
    if state.is_run_mode() {
        if state.show_activity {
            let rail_width = 30.min(area.width / 3).max(24);
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Min(40), Constraint::Length(rail_width)])
                .split(area);

            render_left_column(frame, cols[0], state, false, pal);
            render_right_rail(frame, cols[1], state, pal);
        } else {
            render_medium(frame, area, state, pal);
        }
    } else {
        // REPL mode always renders single-column full-width so native terminal
        // text selection never copies a side-by-side Tools or Mascot column.
        render_left_column(frame, area, state, false, pal);
    }
}

fn render_medium(frame: &mut Frame, area: Rect, state: &mut AppState, pal: &ThemePalette) {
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
            render_compact_run_header(frame, rows[0], dash, state.ascii_only, pal);
        }
        render_conversation(frame, rows[1], state, false, pal);
        render_status_bar(frame, rows[2], state, pal);
        render_run_footer(frame, rows[3], state, pal);
    } else {
        render_left_column(frame, area, state, false, pal);
    }
}

fn render_tiny(frame: &mut Frame, area: Rect, state: &mut AppState, pal: &ThemePalette) {
    if area.height <= 2 {
        render_status_bar(frame, area, state, pal);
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
            render_tiny_run_strip(frame, rows[0], dash, state.ascii_only, pal);
        }
        render_conversation(frame, rows[1], state, true, pal);
        render_status_bar(frame, rows[2], state, pal);
        if footer_h > 0 {
            render_run_footer(frame, rows[3], state, pal);
        }
        return;
    }

    let input_h = if area.height >= 10 { 3 } else { 1 };
    let chips_h = if state.has_context_chips() && area.height >= 6 {
        1
    } else {
        0
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(chips_h),
            Constraint::Length(input_h),
        ])
        .split(area);
    render_conversation(frame, rows[0], state, true, pal);
    render_status_bar(frame, rows[1], state, pal);
    if chips_h > 0 {
        render_context_chips(frame, rows[2], state, pal);
    }
    render_input_box(frame, rows[3], state, input_h == 1, pal);
    render_slash_popup(frame, rows[0], state, pal);
}

fn render_left_column(
    frame: &mut Frame,
    area: Rect,
    state: &mut AppState,
    compact: bool,
    pal: &ThemePalette,
) {
    if state.is_run_mode() {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .split(area);
        render_conversation(frame, rows[0], state, compact, pal);
        render_status_bar(frame, rows[1], state, pal);
        render_run_footer(frame, rows[2], state, pal);
    } else {
        let line_count = state.input.text.split('\n').count().clamp(1, 5) as u16;
        let chips_h = if state.has_context_chips() { 1 } else { 0 };
        let input_h = (line_count + 2).min(area.height.saturating_sub(4 + chips_h).max(3));
        let max_tools_h = area.height.saturating_sub(input_h + chips_h + 8).min(5);
        let tools_h = if state.show_activity && !state.tools.is_empty() && max_tools_h >= 2 {
            ((state.tools.len().min(4) as u16) + 1).min(max_tools_h)
        } else {
            0
        };
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(1),
                Constraint::Length(tools_h),
                Constraint::Length(1),
                Constraint::Length(chips_h),
                Constraint::Length(input_h),
            ])
            .split(area);
        render_conversation(frame, rows[0], state, compact, pal);
        if tools_h > 0 {
            render_tools_strip(frame, rows[1], state, pal);
        }
        render_status_bar(frame, rows[2], state, pal);
        if chips_h > 0 {
            render_context_chips(frame, rows[3], state, pal);
        }
        render_input_box(frame, rows[4], state, false, pal);
        render_slash_popup(frame, rows[0], state, pal);
    }
}

fn render_context_chips(frame: &mut Frame, area: Rect, state: &AppState, pal: &ThemePalette) {
    use unicode_width::UnicodeWidthStr;

    if area.height == 0 || area.width == 0 {
        return;
    }
    let max_width = area.width as usize;
    let mut spans: Vec<Span<'static>> = Vec::new();
    spans.push(Span::raw(" "));
    let mut used = 1usize;

    let pinned_style = Style::default()
        .fg(pal.accent_fg)
        .bg(pal.accent)
        .add_modifier(Modifier::BOLD);
    let total_pinned = state.pinned_context.len();
    let mut shown_pinned = 0usize;
    for (idx, att) in state.pinned_context.iter().enumerate() {
        let chip = format!(" {} ", att.chip_label());
        let chip_w = UnicodeWidthStr::width(chip.as_str());
        let sep_w = usize::from(idx > 0);
        let remaining_after = total_pinned - (idx + 1);
        let overflow_reserve = if remaining_after > 0 {
            // Reserve room for ` (+N more)` so overflow is always visible.
            format!(" (+{remaining_after} more)").len()
        } else {
            0
        };
        if idx > 0 && used + sep_w + chip_w + overflow_reserve > max_width {
            break;
        }
        if idx > 0 {
            spans.push(Span::raw(" "));
            used += 1;
        }
        spans.push(Span::styled(chip, pinned_style));
        used += chip_w;
        shown_pinned += 1;
    }
    if shown_pinned < total_pinned {
        let hidden = total_pinned - shown_pinned;
        let badge = format!(" (+{hidden} more)");
        used += UnicodeWidthStr::width(badge.as_str());
        spans.push(Span::styled(badge, Style::default().fg(pal.highlight)));
    }
    if let Some(live) = state.visible_live_selection() {
        let prefix = if state.ascii_only { "*" } else { "✦" };
        let live_text = format!(" {prefix} {} (selected) ", live.chip_label());
        let live_w = UnicodeWidthStr::width(live_text.as_str());
        let sep_w = usize::from(shown_pinned > 0);
        if shown_pinned == 0 || used + sep_w + live_w <= max_width {
            if shown_pinned > 0 {
                spans.push(Span::raw(" "));
                used += 1;
            }
            spans.push(Span::styled(
                live_text,
                Style::default()
                    .fg(pal.secondary)
                    .add_modifier(Modifier::ITALIC),
            ));
            used += live_w;
        }
    }
    if !state.pinned_context.is_empty() {
        let hint = if state.ascii_only {
            "  Ctrl+X remove | /clear-context"
        } else {
            "  Ctrl+X remove · /clear-context"
        };
        let hint_w = UnicodeWidthStr::width(hint);
        if used + hint_w <= max_width {
            spans.push(Span::styled(hint, Style::default().fg(pal.muted)));
        }
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn render_slash_popup(frame: &mut Frame, conv_area: Rect, state: &AppState, pal: &ThemePalette) {
    let Some(matches) = state.active_slash_matches() else {
        return;
    };
    if conv_area.height < 3 || conv_area.width < 20 {
        return;
    }

    let row_count = matches.len().max(1) as u16;
    let max_popup_h = conv_area.height.min(10);
    let popup_h = (row_count + 2).min(max_popup_h);
    let popup_y = conv_area.y + conv_area.height.saturating_sub(popup_h);
    let popup_rect = Rect::new(conv_area.x, popup_y, conv_area.width, popup_h);

    frame.render_widget(Clear, popup_rect);
    let title = if matches.is_empty() {
        "Commands (no match)"
    } else if state.ascii_only {
        "Commands (Up/Down select | Tab complete | Enter run | Esc hide)"
    } else {
        "Commands (↑/↓ select · Tab complete · Enter run · Esc hide)"
    };
    let block = styled_block(title, state.ascii_only, pal.accent);
    let inner = block.inner(popup_rect);
    frame.render_widget(block, popup_rect);

    if inner.height == 0 {
        return;
    }

    let lines: Vec<Line<'static>> = if matches.is_empty() {
        vec![Line::from(Span::styled(
            format!("  No command matching `{}`", state.input.text),
            Style::default().fg(pal.muted),
        ))]
    } else {
        let selected = state.slash_selected.min(matches.len() - 1);
        let visible_h = inner.height as usize;
        let start = selected.saturating_sub(visible_h.saturating_sub(1));
        let marker_on = if state.ascii_only { "> " } else { "▸ " };
        matches
            .iter()
            .enumerate()
            .skip(start)
            .take(visible_h)
            .map(|(idx, cmd)| {
                let is_sel = idx == selected;
                if is_sel {
                    Line::from(vec![
                        Span::styled(
                            format!("{marker_on}{:<12} ", cmd.name),
                            Style::default()
                                .fg(pal.accent_fg)
                                .bg(pal.accent)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            cmd.description.to_string(),
                            Style::default().fg(pal.highlight),
                        ),
                    ])
                } else {
                    Line::from(vec![
                        Span::styled(
                            format!("  {:<12} ", cmd.name),
                            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(cmd.description.to_string(), Style::default().fg(pal.muted)),
                    ])
                }
            })
            .collect()
    };

    frame.render_widget(Paragraph::new(lines), inner);
}

/// Renders the scrollable list of all themes with live color swatches, shared by
/// `/theme` and `/setup -> General -> theme`.
pub(crate) fn render_theme_list_body(
    frame: &mut Frame,
    area: Rect,
    selected: usize,
    custom_colors: &capy_core::config::ThemeColorsConfig,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let all = capy_core::config::ThemeName::ALL;
    let selected = selected.min(all.len().saturating_sub(1));
    let visible_h = usize::from(area.height).max(1);
    let start = selected.saturating_sub(visible_h.saturating_sub(1));
    let marker_on = if ascii_only { "> " } else { "▸ " };
    let swatch = if ascii_only { "###" } else { "███" };
    let lines: Vec<Line<'static>> = all
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_h)
        .map(|(idx, &theme)| {
            let is_sel = idx == selected;
            let tpal = ThemePalette::resolve(theme, custom_colors);
            let name_style = if is_sel {
                Style::default()
                    .fg(pal.accent_fg)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.text)
            };
            let desc_style = if is_sel {
                Style::default().fg(pal.highlight)
            } else {
                Style::default().fg(pal.muted)
            };
            Line::from(vec![
                Span::styled(
                    format!(
                        "{}{:<18} ",
                        if is_sel { marker_on } else { "  " },
                        theme.display_name()
                    ),
                    name_style,
                ),
                Span::styled(swatch, Style::default().fg(tpal.accent)),
                Span::styled(swatch, Style::default().fg(tpal.secondary)),
                Span::styled(swatch, Style::default().fg(tpal.highlight)),
                Span::styled(format!("  {}", theme.description()), desc_style),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_theme_picker(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    picker: ThemePickerState,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 74, 52);
    if popup.width < 24 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block("Color Theme (live preview)", state.ascii_only, pal.accent);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(1)])
        .split(inner);

    render_theme_list_body(
        frame,
        chunks[0],
        picker.selected,
        &state.theme_colors,
        state.ascii_only,
        pal,
    );
    let footer = if state.ascii_only {
        "Up/Down preview | Enter save to config.toml | customize in /setup | Esc cancel"
    } else {
        "↑/↓ preview · Enter save to config.toml · customize colors in /setup · Esc cancel"
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            footer,
            Style::default().fg(pal.muted),
        ))),
        chunks[1],
    );
}

fn render_model_switcher(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    modal: &ModelSwitchModalState,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 82, 72);
    if popup.width < 28 || popup.height < 10 {
        return;
    }
    frame.render_widget(Clear, popup);
    let title = if state.ascii_only {
        "Switch Model (/model - saved per folder)"
    } else {
        "Switch Model (/model — saved per folder)"
    };
    let block = styled_block(title, state.ascii_only, pal.accent);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(1),
        ])
        .split(inner);

    // Provider filter bar
    let tabs = [
        (Some(capy_core::config::ProviderKind::Ollama), "Ollama"),
        (
            Some(capy_core::config::ProviderKind::Anthropic),
            "Anthropic",
        ),
        (Some(capy_core::config::ProviderKind::OpenAi), "OpenAI"),
        (Some(capy_core::config::ProviderKind::Gemini), "Gemini"),
        (
            Some(capy_core::config::ProviderKind::CapyInfer),
            "capy-infer",
        ),
        (None, "All"),
    ];
    let mut tab_spans = Vec::new();
    for (i, (kind, label)) in tabs.iter().enumerate() {
        if i > 0 {
            tab_spans.push(Span::raw(" "));
        }
        let active = *kind == modal.provider_filter;
        let style = if active {
            Style::default()
                .fg(pal.accent_fg)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.muted)
        };
        tab_spans.push(Span::styled(format!(" {label} "), style));
    }
    frame.render_widget(Paragraph::new(Line::from(tab_spans)), chunks[0]);

    if let Some((provider, ref text)) = modal.custom_input {
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    format!("Custom {} model ID: ", provider.as_str()),
                    Style::default().fg(pal.highlight),
                ),
                Span::styled(
                    format!("{text}_"),
                    Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
                ),
            ])),
            chunks[1],
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "Enter exact model name and press Enter to switch (keeps conversation history).",
                Style::default().fg(pal.muted),
            ))),
            chunks[2],
        );
        let hint = if state.ascii_only {
            "Enter switch | Esc back"
        } else {
            "Enter switch · Esc back"
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                hint,
                Style::default().fg(pal.muted),
            ))),
            chunks[3],
        );
        return;
    }

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("Filter: ", Style::default().fg(pal.muted)),
            Span::styled(&modal.filter, Style::default().fg(pal.highlight)),
        ])),
        chunks[1],
    );

    let entries = modal.filtered_entries(state.ascii_only);
    let selected = modal.selected.min(entries.len().saturating_sub(1));
    let visible_h = chunks[2].height as usize;
    let start = selected.saturating_sub(visible_h.saturating_sub(1));
    let marker_on = if state.ascii_only { "> " } else { "▸ " };
    let lines: Vec<Line<'static>> = entries
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_h.max(1))
        .map(|(i, e)| {
            let sel = i == selected;
            let style = if sel {
                Style::default()
                    .fg(pal.accent_fg)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else if e.is_custom {
                Style::default().fg(pal.highlight)
            } else {
                Style::default().fg(pal.text)
            };
            Line::from(Span::styled(
                format!("{}{}", if sel { marker_on } else { "  " }, e.label),
                style,
            ))
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), chunks[2]);
    let footer = if state.ascii_only {
        "Left/Right provider | Up/Down model | Enter switch (folder) | Ctrl+G global | Esc close"
    } else {
        "←/→ provider · ↑/↓ model · Enter switch (folder) · Ctrl+G save global · type filter · Esc close"
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            footer,
            Style::default().fg(pal.muted),
        ))),
        chunks[3],
    );
}

fn render_sessions_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    modal: &SessionsModalState,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 86, 72);
    if popup.width < 28 || popup.height < 10 {
        return;
    }
    frame.render_widget(Clear, popup);
    let title = if state.ascii_only {
        "Sessions (/sessions - Enter resume | Ctrl+R rename)"
    } else {
        "Sessions (/sessions — Enter resume · Ctrl+R rename)"
    };
    let block = styled_block(title, state.ascii_only, pal.accent);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(1),
        ])
        .split(inner);

    if let Some((ref sid, ref draft)) = modal.renaming {
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    format!("Rename {}: ", capy_core::session::short_id_str(sid)),
                    Style::default().fg(pal.highlight),
                ),
                Span::styled(
                    format!("{draft}_"),
                    Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
                ),
            ])),
            chunks[0],
        );
    } else {
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("Search: ", Style::default().fg(pal.muted)),
                Span::styled(&modal.filter, Style::default().fg(pal.highlight)),
            ])),
            chunks[0],
        );
    }

    let filtered = modal.filtered();
    let lines: Vec<Line<'static>> = if filtered.is_empty() {
        vec![Line::from(Span::styled(
            "  No matching saved sessions for this project.",
            Style::default().fg(pal.muted),
        ))]
    } else {
        let selected = modal.selected.min(filtered.len() - 1);
        let visible_h = chunks[1].height as usize;
        let start = selected.saturating_sub(visible_h.saturating_sub(1));
        let marker_on = if state.ascii_only { "> " } else { "▸ " };
        filtered
            .iter()
            .enumerate()
            .skip(start)
            .take(visible_h.max(1))
            .map(|(i, s)| {
                let sel = i == selected;
                let title = s
                    .name
                    .as_deref()
                    .map(|n| format!("[{n}]"))
                    .or_else(|| s.first_prompt.clone())
                    .unwrap_or_else(|| "(empty)".into());
                let model = s.model.as_deref().unwrap_or("-");
                let chain = s
                    .chain_badge
                    .as_deref()
                    .map(|c| format!(" {c}"))
                    .unwrap_or_default();
                let label = format!(
                    "{}{}  {:>2}t  {:<18}{chain}  {title}",
                    if sel { marker_on } else { "  " },
                    s.short_id,
                    s.turns,
                    model
                );
                let style = if sel {
                    Style::default()
                        .fg(pal.accent_fg)
                        .bg(pal.accent)
                        .add_modifier(Modifier::BOLD)
                } else if s.name.is_some() {
                    Style::default().fg(pal.secondary)
                } else {
                    Style::default().fg(pal.text)
                };
                Line::from(Span::styled(label, style))
            })
            .collect()
    };
    frame.render_widget(Paragraph::new(lines), chunks[1]);

    let footer = if modal.renaming.is_some() {
        if state.ascii_only {
            "Enter save name (blank clears name) | Esc cancel rename"
        } else {
            "Enter save name (blank clears name) · Esc cancel rename"
        }
    } else if state.ascii_only {
        "Up/Down select | Enter resume | Ctrl+R rename | type to search | Esc close"
    } else {
        "↑/↓ select · Enter resume · Ctrl+R rename · type to search · Esc close"
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            footer,
            Style::default().fg(pal.muted),
        ))),
        chunks[2],
    );
}

fn render_right_rail(frame: &mut Frame, area: Rect, state: &AppState, pal: &ThemePalette) {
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
            render_mascot_pane(frame, chunks[0], state, pal);
            if let Some(dash) = state.run_dashboard.as_ref() {
                render_run_dashboard_pane(frame, chunks[1], dash, state.ascii_only, pal);
            }
            render_activity_pane(frame, chunks[2], state, pal);
        } else {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(mascot_h.min(area.height / 2)),
                    Constraint::Min(1),
                ])
                .split(area);
            render_mascot_pane(frame, chunks[0], state, pal);
            if let Some(dash) = state.run_dashboard.as_ref() {
                render_run_dashboard_pane(frame, chunks[1], dash, state.ascii_only, pal);
            }
        }
    } else if state.show_activity && area.height >= mascot_h + 4 {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(mascot_h), Constraint::Min(4)])
            .split(area);
        render_mascot_pane(frame, chunks[0], state, pal);
        render_activity_pane(frame, chunks[1], state, pal);
    } else {
        render_mascot_pane(frame, area, state, pal);
    }
}

fn render_conversation(
    frame: &mut Frame,
    area: Rect,
    state: &mut AppState,
    compact: bool,
    pal: &ThemePalette,
) {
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
        let blk = section_header_block(title, state.ascii_only, pal.border);
        (blk.inner(area), Some(blk))
    };

    let viewport_h = inner.height.max(1);
    let inner_w = inner.width.max(1);

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut line_is_user: Vec<bool> = Vec::new();
    let bullet = if state.ascii_only { "*" } else { "·" };
    let user_prompt = if state.ascii_only { "> " } else { "❯ " };
    let rule_w = usize::from(inner_w.clamp(12, 48));
    let turn_rule = if state.ascii_only {
        "-".repeat(rule_w)
    } else {
        "─".repeat(rule_w)
    };

    // Scrollable Capybara welcome/mood banner at the top of REPL conversation:
    // sits above messages (never beside them) so mouse drag never captures it,
    // and scrolls smoothly out of the way as the conversation grows.
    let show_banner = !state.is_run_mode() && !compact && inner_w >= 54 && viewport_h >= 12;
    if show_banner {
        let banner = mascot::banner_lines(
            state.mascot_state(),
            state.tick,
            state.context,
            &state.model,
            &state.cwd_label,
            state.ascii_only,
            pal,
        );
        line_is_user.resize(line_is_user.len() + banner.len() + 1, false);
        lines.extend(banner);
        lines.push(Line::default());
    }

    if state.messages.is_empty() {
        let welcome = if state.is_run_mode() {
            "Waiting for run events..."
        } else {
            "Ask capy anything, or type / to search commands."
        };
        lines.push(Line::from(Span::styled(
            welcome.to_string(),
            Style::default().fg(pal.muted),
        )));
        line_is_user.push(false);
    } else {
        let show_reasoning = state.show_reasoning;
        let ascii_only = state.ascii_only;
        let user_text_style = if state.theme == capy_core::config::ThemeName::Mono {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        for (idx, item) in state.messages.iter().enumerate() {
            let prev = idx.checked_sub(1).and_then(|p| state.messages.get(p));
            if idx > 0 {
                // Place a subtle turn divider directly between a user message
                // and capy's response so the boundary is unmistakable without
                // repeating a `capy> ` prefix on every reply.
                if matches!(item, ConversationItem::Assistant { .. })
                    && matches!(prev, Some(ConversationItem::User(_)))
                {
                    lines.push(Line::from(Span::styled(
                        turn_rule.clone(),
                        Style::default().fg(pal.border),
                    )));
                    line_is_user.push(false);
                } else {
                    lines.push(Line::default());
                    line_is_user.push(false);
                }
            }
            match item {
                ConversationItem::User(text) => {
                    for (line_idx, raw_line) in text.split('\n').enumerate() {
                        if line_idx == 0 {
                            lines.push(Line::from(vec![
                                Span::styled(
                                    user_prompt,
                                    Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(raw_line.to_string(), user_text_style),
                            ]));
                        } else {
                            lines.push(Line::from(vec![
                                Span::raw("  "),
                                Span::styled(raw_line.to_string(), user_text_style),
                            ]));
                        }
                        line_is_user.push(true);
                    }
                }
                ConversationItem::Assistant {
                    text,
                    reasoning,
                    complete,
                } => {
                    let has_reasoning = show_reasoning && !reasoning.trim().is_empty();
                    if has_reasoning {
                        lines.push(Line::from(Span::styled(
                            "thinking:".to_string(),
                            Style::default()
                                .fg(pal.muted)
                                .add_modifier(Modifier::ITALIC),
                        )));
                        line_is_user.push(false);
                        for rline in reasoning.split('\n') {
                            lines.push(Line::from(Span::styled(
                                format!("  {rline}"),
                                Style::default()
                                    .fg(pal.muted)
                                    .add_modifier(Modifier::ITALIC),
                            )));
                            line_is_user.push(false);
                        }
                    }
                    if !text.is_empty() {
                        if *complete {
                            let cached =
                                state.md_cache.get_or_render(text, pal, ascii_only, inner_w);
                            if !cached.is_empty() {
                                if has_reasoning {
                                    lines.push(Line::default());
                                    line_is_user.push(false);
                                }
                                line_is_user.resize(line_is_user.len() + cached.len(), false);
                                lines.extend(cached.iter().cloned());
                            }
                        } else {
                            let rendered =
                                crate::markdown::render_markdown(text, pal, ascii_only, inner_w);
                            if rendered.is_empty() {
                                lines.push(Line::from(Span::styled(
                                    "...".to_string(),
                                    Style::default().fg(pal.muted),
                                )));
                                line_is_user.push(false);
                            } else {
                                if has_reasoning {
                                    lines.push(Line::default());
                                    line_is_user.push(false);
                                }
                                line_is_user.resize(line_is_user.len() + rendered.len(), false);
                                lines.extend(rendered);
                            }
                        }
                    } else if !complete {
                        lines.push(Line::from(Span::styled(
                            "...".to_string(),
                            Style::default().fg(pal.muted),
                        )));
                        line_is_user.push(false);
                    }
                }
                ConversationItem::Notice(msg) => {
                    for (line_idx, raw_line) in msg.split('\n').enumerate() {
                        let text = if line_idx == 0 {
                            format!("{bullet} {raw_line}")
                        } else {
                            format!("  {raw_line}")
                        };
                        lines.push(Line::from(Span::styled(
                            text,
                            Style::default().fg(pal.muted),
                        )));
                        line_is_user.push(false);
                    }
                }
                ConversationItem::Error(msg) => {
                    let style = Style::default().fg(pal.danger).add_modifier(Modifier::BOLD);
                    for (line_idx, raw_line) in msg.split('\n').enumerate() {
                        let text = if line_idx == 0 {
                            format!("error: {raw_line}")
                        } else {
                            format!("  {raw_line}")
                        };
                        lines.push(Line::from(Span::styled(text, style)));
                        line_is_user.push(false);
                    }
                }
            }
        }
    }

    let max_w = usize::from(inner_w.max(1));
    let mut visual_row_is_user: Vec<bool> = Vec::with_capacity(lines.len());
    for (line, &is_user) in lines.iter().zip(line_is_user.iter()) {
        let wrapped = count_wrapped_line(line, max_w);
        visual_row_is_user.resize(visual_row_is_user.len() + wrapped, is_user);
    }
    let total_lines = visual_row_is_user.len().min(usize::from(u16::MAX)) as u16;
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

    // Record visible conversation viewport cells for drag-to-select & copy,
    // tint user-message rows across full width, and paint selection highlight.
    state.conv_inner_area = inner;
    capture_conversation_cells_and_highlight(frame, inner, state, pal, &visual_row_is_user);
}

fn user_message_bg(theme: capy_core::config::ThemeName, pal: &ThemePalette) -> Option<Color> {
    use capy_core::config::ThemeName;
    match theme {
        ThemeName::Light => Some(Color::Rgb(232, 237, 245)),
        ThemeName::Mono => None,
        ThemeName::Gruvbox => Some(Color::Rgb(50, 48, 47)),
        ThemeName::Nord => Some(Color::Rgb(59, 66, 82)),
        ThemeName::Catppuccin => Some(Color::Rgb(42, 43, 60)),
        ThemeName::TokyoNight => Some(Color::Rgb(36, 40, 59)),
        ThemeName::Capy => Some(Color::Rgb(30, 35, 46)),
        ThemeName::Custom => match pal.text {
            Color::Black | Color::DarkGray => Some(Color::Rgb(232, 237, 245)),
            Color::White | Color::Gray => Some(Color::Rgb(30, 35, 46)),
            Color::Rgb(r, g, b) => {
                // Relative luminance proxy (0..=255): dark text implies a light background.
                let luma = (u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114) / 1000;
                if luma < 128 {
                    Some(Color::Rgb(232, 237, 245))
                } else {
                    Some(Color::Rgb(30, 35, 46))
                }
            }
            _ => None,
        },
    }
}

fn capture_conversation_cells_and_highlight(
    frame: &mut Frame,
    inner: Rect,
    state: &mut AppState,
    pal: &ThemePalette,
    visual_row_is_user: &[bool],
) {
    use unicode_width::UnicodeWidthStr;

    state.conv_visible_cells.clear();
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let sel_range = state
        .selection
        .filter(|s| s.is_non_empty())
        .map(crate::state::TextSelection::ordered);
    let sel_style = Style::default().bg(pal.accent).fg(pal.accent_fg);
    let user_bg = user_message_bg(state.theme, pal);
    let scroll_off = usize::from(state.conv_scroll);

    let buf = frame.buffer_mut();
    let h = usize::from(inner.height);
    let w = usize::from(inner.width);
    state.conv_visible_cells.reserve(h);

    for rel_y in 0..inner.height {
        let abs_y = inner.y.saturating_add(rel_y);
        let is_user_row = visual_row_is_user
            .get(scroll_off + usize::from(rel_y))
            .copied()
            .unwrap_or(false);
        let mut row: Vec<Option<String>> = vec![None; w];
        let mut skip_cols = 0usize;
        for rel_x in 0..inner.width {
            let abs_x = inner.x.saturating_add(rel_x);
            let Some(cell) = buf.cell_mut((abs_x, abs_y)) else {
                continue;
            };
            if skip_cols > 0 {
                skip_cols -= 1;
            } else {
                let sym = cell.symbol().to_string();
                let cw = UnicodeWidthStr::width(sym.as_str());
                if cw > 1 {
                    skip_cols = cw - 1;
                }
                row[usize::from(rel_x)] = Some(sym);
            }

            if is_user_row && let Some(bg) = user_bg {
                cell.set_bg(bg);
            }
            if let Some(((c0, r0), (c1, r1))) = sel_range
                && cell_in_selection(rel_x, rel_y, (c0, r0), (c1, r1))
            {
                cell.set_style(sel_style);
            }
        }
        state.conv_visible_cells.push(row);
    }
}

fn cell_in_selection(col: u16, row: u16, start: (u16, u16), end: (u16, u16)) -> bool {
    let pos = (row, col);
    pos >= (start.1, start.0) && pos <= (end.1, end.0)
}

/// Compact horizontal Tools strip stacked below Conversation in REPL mode so
/// tool activity stays visible without sharing rows with conversation text.
fn render_tools_strip(frame: &mut Frame, area: Rect, state: &AppState, pal: &ThemePalette) {
    use unicode_width::UnicodeWidthStr;

    if area.height == 0 || area.width == 0 {
        return;
    }
    let active = state.active_tool_count();
    let sep = if state.ascii_only { " | " } else { " · " };
    let title = if active > 0 {
        format!("Tools ({active} active){sep}F2 hide")
    } else {
        format!("Tools ({}){sep}F2 hide", state.tools.len())
    };
    let block = section_header_block(title, state.ascii_only, pal.border);
    let inner = block.inner(area);

    let max_items = usize::from(inner.height.max(1));
    let max_w = usize::from(inner.width);
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(max_items);

    for entry in state.tools.iter().rev().take(max_items) {
        let (badge, color) = match entry.status {
            ToolStatus::Running => (
                spinner_char(state.tick, state.ascii_only).to_string(),
                pal.highlight,
            ),
            ToolStatus::Ok => (
                if state.ascii_only { "+" } else { "✓" }.to_string(),
                pal.secondary,
            ),
            ToolStatus::Err => (
                if state.ascii_only { "x" } else { "✗" }.to_string(),
                pal.danger,
            ),
        };
        let elapsed = entry.elapsed_display(state.tick);
        let head = format!("  {badge} {} {elapsed}", entry.name);
        let head_w = UnicodeWidthStr::width(head.as_str());

        let mut spans = vec![
            Span::raw("  "),
            Span::styled(format!("{badge} "), Style::default().fg(color)),
            Span::styled(
                entry.name.clone(),
                Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" {elapsed}"), Style::default().fg(pal.muted)),
        ];

        let detail = entry
            .preview
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| (!entry.arguments.is_empty()).then_some(entry.arguments.as_str()));
        if let Some(text) = detail
            && max_w > head_w + 3
        {
            let avail = max_w - head_w - 2;
            let truncated = truncate_display(text, avail, state.ascii_only);
            spans.push(Span::styled(
                format!("  {truncated}"),
                Style::default().fg(pal.muted),
            ));
        }
        lines.push(Line::from(spans));
    }

    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn truncate_display(text: &str, max_cols: usize, ascii_only: bool) -> String {
    use unicode_width::UnicodeWidthChar;

    if max_cols == 0 {
        return String::new();
    }
    let ellipsis = if ascii_only { "..." } else { "…" };
    let ell_w = if ascii_only { 3 } else { 1 };
    let mut out = String::new();
    let mut used = 0usize;
    let mut truncated = false;
    for ch in text.chars() {
        let w = ch.width().unwrap_or(0);
        if used + w > max_cols {
            truncated = true;
            break;
        }
        out.push(ch);
        used += w;
    }
    if !truncated {
        return out;
    }
    while used + ell_w > max_cols && !out.is_empty() {
        if let Some(popped) = out.pop() {
            used = used.saturating_sub(popped.width().unwrap_or(0));
        }
    }
    if max_cols >= ell_w {
        out.push_str(ellipsis);
    }
    out
}

fn render_input_box(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    borderless: bool,
    pal: &ThemePalette,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let prompt_hint = if state.ctrl_c_exit_armed() {
        "Press Ctrl-C again (or Ctrl-D) to exit"
    } else if state.turn_active {
        if state.ascii_only {
            "Running (Ctrl-C cancel | 2x Ctrl-C / Ctrl-D exit)"
        } else {
            "Running · Ctrl-C cancel · 2x Ctrl-C / Ctrl-D exit"
        }
    } else if state.ascii_only {
        "Prompt (Enter send, Alt+Enter newline, Ctrl-D / 2x Ctrl-C exit)"
    } else {
        "Prompt · Enter send · Alt+Enter newline · Ctrl-D / 2x Ctrl-C exit"
    };
    let show_cursor = !state.has_modal_open() && !state.turn_active;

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
            Paragraph::new(Span::styled("> ", Style::default().fg(pal.accent))),
            Rect::new(area.x, area.y, prefix_w, 1),
        );
        if text_area.width > 0 {
            let vis_w = usize::from(text_area.width);
            let scroll_x = cursor_col.saturating_sub(vis_w.saturating_sub(1));
            frame.render_widget(
                Paragraph::new(single).scroll((0, scroll_x.min(usize::from(u16::MAX)) as u16)),
                text_area,
            );
            if show_cursor {
                let x = text_area
                    .x
                    .saturating_add(cursor_col.saturating_sub(scroll_x).min(vis_w - 1) as u16);
                frame.set_cursor_position(Position::new(x, text_area.y));
            }
        }
        return;
    }

    let border_color = if state.turn_active || state.ctrl_c_exit_armed() {
        pal.highlight
    } else {
        pal.accent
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

    if show_cursor && inner.width > 0 && inner.height > 0 {
        let cx = inner
            .x
            .saturating_add(col.saturating_sub(scroll_x).min(vis_w - 1) as u16);
        let cy = inner
            .y
            .saturating_add(row.saturating_sub(scroll_y).min(vis_h - 1) as u16);
        frame.set_cursor_position(Position::new(cx, cy));
    }
}

fn render_status_bar(frame: &mut Frame, area: Rect, state: &AppState, pal: &ThemePalette) {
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
                .fg(pal.highlight)
                .add_modifier(Modifier::BOLD),
        ));
    }

    spans.push(Span::styled(
        state.model.clone(),
        Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
    ));

    if let Some(name) = state.session_name.as_deref() {
        spans.push(Span::styled(
            format!("{sep}{name}"),
            Style::default().fg(pal.accent),
        ));
    } else if let Some(sid) = state.session_short_id.as_deref() {
        spans.push(Span::styled(
            format!("{sep}s:{sid}"),
            Style::default().fg(pal.muted),
        ));
    }

    if let Some(ctx) = state.context {
        let color = match ctx.level() {
            BathLevel::High => pal.danger,
            BathLevel::Warm => pal.highlight,
            BathLevel::Calm => pal.accent,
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
            Style::default().fg(pal.muted),
        ));
    }

    if let Some((speed, is_live)) = state.formatted_speed_inline() {
        let color = if is_live { pal.accent } else { pal.muted };
        spans.push(Span::styled(
            format!("{sep}{speed}"),
            Style::default().fg(color),
        ));
    }

    let reasoning_badge = if state.show_reasoning { "on" } else { "off" };
    spans.push(Span::styled(
        format!("{sep}think:{reasoning_badge}"),
        Style::default().fg(pal.muted),
    ));

    if let Some((toast, _)) = state.status_toast.as_ref() {
        spans.push(Span::styled(
            format!("{sep}{toast}"),
            Style::default()
                .fg(pal.secondary)
                .add_modifier(Modifier::BOLD),
        ));
    }

    let bar = if state.theme == capy_core::config::ThemeName::Light {
        Paragraph::new(Line::from(spans))
    } else {
        Paragraph::new(Line::from(spans)).style(Style::default().bg(Color::Rgb(24, 28, 36)))
    };
    frame.render_widget(bar, area);
}

fn render_run_footer(frame: &mut Frame, area: Rect, state: &AppState, pal: &ThemePalette) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let msg = if state.is_run_finished() {
        if state.return_to_repl_on_finish {
            if state.ascii_only {
                "Run complete - press Enter, q, or Esc to return to chat"
            } else {
                "Run complete — press Enter, q, or Esc to return to chat"
            }
        } else if state.ascii_only {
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
        pal.secondary
    } else if state.ctrl_c_in_run > 0 {
        pal.highlight
    } else {
        pal.muted
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(msg, Style::default().fg(color)))),
        area,
    );
}

fn render_mascot_pane(frame: &mut Frame, area: Rect, state: &AppState, pal: &ThemePalette) {
    let block = styled_block("Capybara", state.ascii_only, pal.accent);
    let lines = mascot::styled_lines(
        state.mascot_state(),
        state.tick,
        state.context,
        state.ascii_only,
    );
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_activity_pane(frame: &mut Frame, area: Rect, state: &AppState, pal: &ThemePalette) {
    let active = state.active_tool_count();
    let title = if active > 0 {
        format!("Tools ({active} active)")
    } else {
        format!("Tools ({})", state.tools.len())
    };
    let block = styled_block(title, state.ascii_only, pal.border);
    let inner = block.inner(area);

    let mut lines: Vec<Line<'static>> = Vec::new();
    if state.tools.is_empty() {
        lines.push(Line::from(Span::styled(
            "No tool calls yet".to_string(),
            Style::default().fg(pal.muted),
        )));
    } else {
        let max_items = usize::from(inner.height.max(1));
        for entry in state.tools.iter().rev().take(max_items) {
            let (badge, color) = match entry.status {
                ToolStatus::Running => (
                    spinner_char(state.tick, state.ascii_only).to_string(),
                    pal.highlight,
                ),
                ToolStatus::Ok => (
                    if state.ascii_only { "+" } else { "✓" }.to_string(),
                    pal.secondary,
                ),
                ToolStatus::Err => (
                    if state.ascii_only { "x" } else { "✗" }.to_string(),
                    pal.danger,
                ),
            };
            let elapsed = entry.elapsed_display(state.tick);
            lines.push(Line::from(vec![
                Span::styled(format!("{badge} "), Style::default().fg(color)),
                Span::styled(
                    entry.name.clone(),
                    Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!(" {elapsed}"), Style::default().fg(pal.muted)),
            ]));
            let detail = entry
                .preview
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| (!entry.arguments.is_empty()).then_some(entry.arguments.as_str()));
            if let Some(text) = detail {
                lines.push(Line::from(Span::styled(
                    format!("  {text}"),
                    Style::default().fg(pal.muted),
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
    pal: &ThemePalette,
) {
    let border_color = if dash.is_finished() {
        pal.secondary
    } else {
        pal.accent
    };
    let block = styled_block("Run Dashboard", ascii_only, border_color);

    let bar = progress_bar(dash.passing_features, dash.total_features, 10, ascii_only);
    let mut lines = vec![
        Line::from(vec![
            Span::styled("Feat ", Style::default().fg(pal.muted)),
            Span::styled(bar, Style::default().fg(pal.secondary)),
            Span::styled(
                format!(" {}/{}", dash.passing_features, dash.total_features),
                Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled("Active ", Style::default().fg(pal.muted)),
            Span::raw(
                dash.active_feature
                    .as_deref()
                    .map(|f| format!("{f} (att {})", dash.active_attempt))
                    .unwrap_or_else(|| "-".to_string()),
            ),
        ]),
        Line::from(vec![
            Span::styled("Stage  ", Style::default().fg(pal.muted)),
            Span::styled(
                dash.stage.as_str().to_string(),
                Style::default().fg(pal.accent),
            ),
            Span::styled(
                format!("  sp#{} rst:{}", dash.sprint, dash.resets),
                Style::default().fg(pal.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled("Role   ", Style::default().fg(pal.muted)),
            Span::raw(match (dash.active_role, dash.active_model.as_deref()) {
                (Some(role), Some(model)) => format!("{} ({model})", role.as_str()),
                (Some(role), None) => role.as_str().to_string(),
                _ => "-".to_string(),
            }),
        ]),
        Line::from(vec![
            Span::styled("Time   ", Style::default().fg(pal.muted)),
            Span::raw(format!(
                "{} / {}",
                format_elapsed(dash.elapsed_secs),
                format_elapsed(dash.max_secs)
            )),
        ]),
        Line::from(vec![
            Span::styled("Tokens ", Style::default().fg(pal.muted)),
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
            Span::styled("Cost   ", Style::default().fg(pal.muted)),
            Span::raw(format!("{used}{cap}")),
        ]));
    }

    if let Some(last) = dash.recent_verdicts.last() {
        let (badge, color) = if last.passed {
            ("PASS", pal.secondary)
        } else {
            ("FAIL", pal.danger)
        };
        lines.push(Line::from(vec![
            Span::styled("Eval   ", Style::default().fg(pal.muted)),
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
                .fg(pal.secondary)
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
    pal: &ThemePalette,
) {
    let block = styled_block("Run Dashboard", ascii_only, pal.accent);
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
                    .fg(pal.secondary)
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
            Style::default().fg(pal.muted),
        )),
    ];
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_tiny_run_strip(
    frame: &mut Frame,
    area: Rect,
    dash: &RunDashboardState,
    ascii_only: bool,
    pal: &ThemePalette,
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
            Style::default().fg(pal.accent),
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
            Style::default().fg(pal.muted),
        )),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_plan_review_modal(
    frame: &mut Frame,
    area: Rect,
    state: &mut AppState,
    pal: &ThemePalette,
) {
    let ascii_only = state.ascii_only;
    let Some(review) = state.pending_plan_review.as_mut() else {
        return;
    };
    let popup = centered_rect(area, 86, 80);
    if popup.width < 24 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block("Review Proposed Plan (/plan)", ascii_only, pal.highlight);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let footer_h = if review.revising.is_some() { 3 } else { 1 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(footer_h)])
        .split(inner);

    let lines: Vec<Line<'static>> = review
        .summary
        .split('\n')
        .map(|l| Line::from(l.to_string()))
        .collect();
    let total =
        wrapped_line_count(&lines, chunks[0].width.max(1)).min(usize::from(u16::MAX)) as u16;
    review.max_scroll = total.saturating_sub(chunks[0].height.max(1));
    review.scroll = review.scroll.min(review.max_scroll);

    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((review.scroll, 0)),
        chunks[0],
    );

    if let Some(ref fb) = review.revising {
        let rev_hint = if ascii_only {
            "Revision feedback (Enter submit | Esc cancel):"
        } else {
            "Revision feedback (Enter submit · Esc cancel):"
        };
        let rev_lines = vec![
            Line::from(Span::styled(rev_hint, Style::default().fg(pal.highlight))),
            Line::from(vec![
                Span::styled("> ", Style::default().fg(pal.accent)),
                Span::styled(
                    format!("{fb}_"),
                    Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
                ),
            ]),
        ];
        frame.render_widget(
            Paragraph::new(rev_lines).wrap(Wrap { trim: false }),
            chunks[1],
        );
    } else {
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    "[y] Approve & write  ",
                    Style::default()
                        .fg(pal.secondary)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    "[r] Revise  ",
                    Style::default()
                        .fg(pal.highlight)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    "[n/Esc] Abort  ",
                    Style::default().fg(pal.danger).add_modifier(Modifier::BOLD),
                ),
                Span::styled("j/k/PgUp/PgDn scroll", Style::default().fg(pal.muted)),
            ])),
            chunks[1],
        );
    }
}

fn render_confirm_modal(frame: &mut Frame, area: Rect, state: &mut AppState, pal: &ThemePalette) {
    let ascii_only = state.ascii_only;
    let Some(confirm) = state.pending_confirm.as_mut() else {
        return;
    };
    let popup = centered_rect(area, 82, 68);
    if popup.width < 24 || popup.height < 7 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block(&confirm.title, ascii_only, pal.highlight);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(inner);

    let lines: Vec<Line<'static>> = confirm
        .body
        .split('\n')
        .map(|l| Line::from(l.to_string()))
        .collect();
    let total =
        wrapped_line_count(&lines, chunks[0].width.max(1)).min(usize::from(u16::MAX)) as u16;
    confirm.max_scroll = total.saturating_sub(chunks[0].height.max(1));
    confirm.scroll = confirm.scroll.min(confirm.max_scroll);

    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((confirm.scroll, 0)),
        chunks[0],
    );
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                "[y] Yes  ",
                Style::default()
                    .fg(pal.secondary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "[n/Esc] No  ",
                Style::default().fg(pal.danger).add_modifier(Modifier::BOLD),
            ),
            Span::styled("j/k scroll", Style::default().fg(pal.muted)),
        ])),
        chunks[1],
    );
}

fn render_features_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    modal: &FeaturesModalState,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 84, 70);
    if popup.width < 28 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let passing = modal.items.iter().filter(|f| f.passes).count();
    let title = format!(
        "Features: {} ({}/{} passing)",
        modal.project,
        passing,
        modal.items.len()
    );
    let block = styled_block(title, state.ascii_only, pal.accent);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(inner);

    let selected = modal.selected.min(modal.items.len().saturating_sub(1));
    let visible_h = chunks[0].height as usize;
    let start = selected.saturating_sub(visible_h.saturating_sub(1));
    let marker_on = if state.ascii_only { "> " } else { "▸ " };
    let pass_icon = if state.ascii_only { "[ok]" } else { "✓" };
    let todo_icon = if state.ascii_only { "[ ]" } else { "○" };

    let lines: Vec<Line<'static>> = modal
        .items
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_h.max(1))
        .map(|(i, f)| {
            let sel = i == selected;
            let icon = if f.passes { pass_icon } else { todo_icon };
            let label = format!(
                "{}{icon} {:<5} P{} [{:<10}] {}",
                if sel { marker_on } else { "  " },
                f.id,
                f.priority,
                f.category,
                f.description
            );
            let style = if sel {
                Style::default()
                    .fg(pal.accent_fg)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else if f.passes {
                Style::default().fg(pal.secondary)
            } else {
                Style::default().fg(pal.text)
            };
            Line::from(Span::styled(label, style))
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), chunks[0]);
    let footer = if state.ascii_only {
        "Up/Down select | Enter /feature | r /run | Esc close"
    } else {
        "↑/↓ select · Enter /feature · r /run · Esc close"
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            footer,
            Style::default().fg(pal.muted),
        ))),
        chunks[1],
    );
}

fn render_approval_modal(frame: &mut Frame, area: Rect, state: &mut AppState, pal: &ThemePalette) {
    let ascii_only = state.ascii_only;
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
                    Style::default().fg(pal.muted)
                } else if line.starts_with("@@ ") {
                    Style::default().fg(pal.diff_hunk)
                } else if line.starts_with('+') {
                    Style::default().fg(pal.diff_add)
                } else if line.starts_with('-') {
                    Style::default().fg(pal.diff_del)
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
        ascii_only,
        pal.highlight,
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
                    .fg(pal.secondary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(
                "[n/Esc] Decline",
                Style::default().fg(pal.danger).add_modifier(Modifier::BOLD),
            ),
            Span::styled(always_part.to_string(), Style::default().fg(pal.accent)),
            Span::styled("  [Ctrl-C] Cancel", Style::default().fg(pal.highlight)),
        ]),
        Line::from(Span::styled(
            format!("Scroll: j/k, Up/Down, PgUp/PgDn{scroll_note}"),
            Style::default().fg(pal.muted),
        )),
    ];
    frame.render_widget(Paragraph::new(footer_lines), parts[1]);
}

pub(crate) fn centered_rect(area: Rect, pct_x: u16, pct_y: u16) -> Rect {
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
