use super::{
    CustomColorSlot, CustomColorsModalState, FieldEditor, ListModalState, McpModalState,
    ModelPickerOption, ModelPickerState, ProviderModalState, ProviderPickerState, SetupState,
    SetupTab, SetupThemeModalState, format_env_map, format_secs_human, provider_index,
    summarize_argv_list, summarize_list,
};
use crate::state::sanitize_single_line;
use crate::theme::ThemePalette;
use crate::ui::{centered_rect, render_theme_list_body, styled_block};
use capy_core::config::{ProviderKind, ThemeName, WorkUnitSize, format_usd};
use capy_core::context::ContextStrategy;
use capy_core::credentials::{env_var_for, mask_secret};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, List, ListItem, Paragraph, Wrap};

fn clean(raw: &str, ascii_only: bool) -> String {
    let s = sanitize_single_line(raw);
    if !ascii_only {
        return s;
    }
    s.replace('·', "|")
        .replace('—', "-")
        .replace('•', "*")
        .replace('…', "...")
        .replace('↑', "Up")
        .replace('↓', "Down")
        .replace('←', "Left")
        .replace('→', "Right")
}

/// Shared scrollable key-value list renderer used by the main setup screen and popout menus.
fn render_kv_list(
    frame: &mut Frame,
    area: Rect,
    rows: Vec<(String, String, Option<String>)>,
    selected: usize,
    label_width: usize,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let visible_h = usize::from(area.height).max(1);
    let sel = selected.min(rows.len().saturating_sub(1));
    let start = sel.saturating_sub(visible_h.saturating_sub(1));
    let marker_on = if ascii_only { "> " } else { "▸ " };
    let items: Vec<ListItem> = rows
        .into_iter()
        .enumerate()
        .skip(start)
        .take(visible_h)
        .map(|(idx, (label, value, detail))| {
            let is_sel = idx == sel;
            let label = clean(&label, ascii_only);
            let value = clean(&value, ascii_only);
            let label_style = if is_sel {
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD)
            } else if label.starts_with('[') {
                Style::default().fg(pal.accent)
            } else {
                Style::default().fg(pal.text)
            };
            let val_style = if is_sel {
                Style::default()
                    .fg(pal.highlight)
                    .add_modifier(Modifier::BOLD)
            } else if value.starts_with("NOT SET") {
                Style::default().fg(pal.danger)
            } else {
                Style::default().fg(pal.secondary)
            };
            let mut spans = vec![
                Span::styled(if is_sel { marker_on } else { "  " }, label_style),
                Span::styled(format!("{label:<label_width$} "), label_style),
                Span::styled(value, val_style),
            ];
            if let Some(d) = detail {
                spans.push(Span::styled(
                    format!("  ({})", clean(&d, ascii_only)),
                    Style::default().fg(pal.muted),
                ));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();
    frame.render_widget(List::new(items), area);
}

/// Renders the full-screen setup wizard or `/setup` tabbed settings screen.
pub fn render_setup(
    frame: &mut Frame,
    area: Rect,
    setup: &SetupState,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    frame.render_widget(Clear, area);

    let title = if setup.quick_mode {
        clean("Welcome to capy — First-Run Setup", ascii_only)
    } else if setup.dirty {
        clean("capy /setup — Settings (unsaved changes)", ascii_only)
    } else {
        clean("capy /setup — Settings", ascii_only)
    };

    let outer = styled_block(title, ascii_only, pal.accent);
    let inner = outer.inner(area);
    frame.render_widget(outer, area);

    if inner.height < 6 || inner.width < 24 {
        return;
    }

    let header_h = if setup.quick_mode {
        3
    } else if inner.width < 105 {
        2
    } else {
        1
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(header_h),
            Constraint::Min(4),
            Constraint::Length(2),
            Constraint::Length(1),
        ])
        .split(inner);

    // Header / Tabs
    if setup.quick_mode {
        let intro = Paragraph::new(vec![
            Line::from(Span::styled(
                clean(
                    "Pick your default provider & model to start chatting — or press Tab for all 9 tabs (General, Pricing, Sandbox, Permissions, MCP).",
                    ascii_only,
                ),
                Style::default().fg(pal.text),
            )),
            Line::from(Span::styled(
                clean(
                    &format!(
                        "Saves {} (comments preserved) · API keys stay out of config.toml (env vars or 0600 {})",
                        setup.config_path, setup.credentials_path
                    ),
                    ascii_only,
                ),
                Style::default().fg(pal.muted),
            )),
        ])
        .wrap(Wrap { trim: true });
        frame.render_widget(intro, chunks[0]);
    } else {
        let mut spans = Vec::new();
        for (i, tab) in SetupTab::ALL.iter().enumerate() {
            if i > 0 {
                spans.push(Span::raw(" "));
            }
            let style = if *tab == setup.tab {
                Style::default()
                    .fg(pal.accent_fg)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.muted)
            };
            spans.push(Span::styled(format!(" {} ", tab.label()), style));
        }
        frame.render_widget(
            Paragraph::new(Line::from(spans)).wrap(Wrap { trim: false }),
            chunks[0],
        );
    }

    // Body rows (scrollable)
    let list_block = styled_block(
        if setup.quick_mode {
            "Quick Start"
        } else {
            setup.tab.label()
        },
        ascii_only,
        pal.border,
    );
    let list_inner = list_block.inner(chunks[1]);
    frame.render_widget(list_block, chunks[1]);
    render_kv_list(
        frame,
        list_inner,
        build_display_rows(setup),
        setup.row,
        28,
        ascii_only,
        pal,
    );

    // Status / Error line
    let status_line = if let Some(err) = setup.error_message.as_deref() {
        Line::from(Span::styled(
            format!("Error: {}", clean(err, ascii_only)),
            Style::default().fg(pal.danger).add_modifier(Modifier::BOLD),
        ))
    } else if let Some(msg) = setup.status_message.as_deref() {
        Line::from(Span::styled(
            clean(msg, ascii_only),
            Style::default().fg(pal.secondary),
        ))
    } else if let Some(pstat) =
        setup.provider_status[provider_index(setup.selected_provider_for_action())].as_deref()
    {
        Line::from(Span::styled(
            format!("Discovery: {}", clean(pstat, ascii_only)),
            Style::default().fg(pal.muted),
        ))
    } else {
        Line::from(Span::styled(
            format!("Catalog: {}", clean(&setup.catalog.age_label(), ascii_only)),
            Style::default().fg(pal.muted),
        ))
    };
    frame.render_widget(
        Paragraph::new(status_line).wrap(Wrap { trim: true }),
        chunks[2],
    );

    // Footer key hints
    let footer = if setup.quick_mode {
        "↑/↓ navigate · Enter pick/edit · f fetch models · t test · Tab all 9 tabs · Ctrl+S save · Esc quit"
    } else {
        match setup.tab {
            SetupTab::Providers => {
                "←/→ or 1-9 switch tab · ↑/↓ select · Enter open menu · f fetch · t test · Ctrl+S save · Esc close"
            }
            SetupTab::Pricing => {
                "←/→ or 1-9 switch tab · r refresh models.dev · Enter add/edit · d delete · Ctrl+S save · Esc close"
            }
            SetupTab::Profiles | SetupTab::Mcp => {
                "←/→ or 1-9 switch tab · ↑/↓ select · Enter add/edit · d delete · Ctrl+S save · Esc close"
            }
            _ => "←/→ or 1-9 switch tab · ↑/↓ row · Enter edit/toggle · Ctrl+S save · Esc close",
        }
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(footer, ascii_only),
            Style::default().fg(pal.muted),
        ))),
        chunks[3],
    );

    // Popout sub-modals (layered in strict capture order).
    if let Some(modal) = setup.theme_modal.as_ref() {
        render_setup_theme_modal(frame, area, setup, modal, ascii_only, pal);
    }
    if let Some(modal) = setup.custom_colors_modal.as_ref() {
        render_custom_colors_modal(frame, area, setup, modal, ascii_only, pal);
    }
    if let Some(modal) = setup.list_modal.as_ref() {
        render_list_modal(frame, area, setup, modal, ascii_only, pal);
    }
    if let Some(modal) = setup.provider_modal.as_ref() {
        render_provider_modal(frame, area, setup, modal, ascii_only, pal);
    }
    if let Some(modal) = setup.mcp_modal.as_ref() {
        render_mcp_modal(
            frame,
            area,
            modal,
            setup.error_message.as_deref(),
            ascii_only,
            pal,
        );
    }
    if let Some(picker) = setup.provider_picker.as_ref() {
        render_provider_picker(frame, area, setup, picker, ascii_only, pal);
    }
    if let Some(picker) = setup.model_picker.as_ref() {
        render_model_picker(frame, area, picker, ascii_only, pal);
    }
    if let Some(ed) = setup.editor.as_ref() {
        render_field_editor(
            frame,
            area,
            ed,
            setup.error_message.as_deref(),
            ascii_only,
            pal,
        );
    }
}

fn build_display_rows(setup: &SetupState) -> Vec<(String, String, Option<String>)> {
    if setup.quick_mode {
        let kind = setup.config.provider;
        let model = setup
            .config
            .providers
            .get(kind)
            .model
            .clone()
            .or_else(|| setup.config.model.clone())
            .unwrap_or_else(|| "<select model>".into());
        let third_row = if kind.is_local() {
            (
                format!("{} Endpoint", kind.display_name()),
                setup.config.resolved_endpoint_for(kind).to_string(),
                Some("Enter to edit".into()),
            )
        } else {
            let hint = setup.api_key_hint(kind);
            let value = if let Some(saved) = setup.credentials.get(kind) {
                mask_secret(saved)
            } else {
                hint.clone()
            };
            let detail = setup.credentials.get(kind).map(|_| hint);
            (format!("{} API Key", kind.as_str()), value, detail)
        };
        let live_hint = setup.provider_status[provider_index(kind)].clone();
        return vec![
            (
                "Default Provider".into(),
                kind.display_name().into(),
                Some(format!(
                    "Enter to view all {} providers & status",
                    ProviderKind::ALL.len()
                )),
            ),
            ("Default Model".into(), model, live_hint),
            third_row,
            (
                "[ Save & Start Chatting ]".into(),
                "Ctrl+S or Enter".into(),
                None,
            ),
            (
                "[ All Settings (9 Tabs) ]".into(),
                "Tab or Enter".into(),
                Some(
                    "General (max_turns/timeout/reasoning), Pricing, Roles, Sandbox, Perms, MCP"
                        .into(),
                ),
            ),
        ];
    }

    match setup.tab {
        SetupTab::Providers => {
            let mut rows = vec![(
                "Active Default Provider".into(),
                setup.config.provider.display_name().into(),
                Some(format!(
                    "Enter to choose from all {} providers",
                    ProviderKind::ALL.len()
                )),
            )];
            for kind in ProviderKind::ALL {
                let badge = if kind == setup.config.provider {
                    format!("Configure {} [default]", kind.display_name())
                } else {
                    format!("Configure {}", kind.display_name())
                };
                rows.push((
                    badge,
                    setup.provider_readiness_summary(kind),
                    Some("Enter to open menu".into()),
                ));
            }
            rows
        }
        SetupTab::Pricing => {
            let mut rows = vec![(
                "models.dev Catalog".into(),
                setup.catalog.age_label(),
                Some(format!(
                    "{} models · press r or Enter to refresh",
                    setup.catalog.models.len()
                )),
            )];
            for (model, price) in &setup.config.pricing {
                rows.push((
                    model.clone(),
                    format!(
                        "{} in / {} out per 1M",
                        format_usd(price.input_per_million),
                        format_usd(price.output_per_million)
                    ),
                    Some("Enter edit · d delete".into()),
                ));
            }
            rows.push((
                "[ + Add Pricing Rule ]".into(),
                "Enter or a".into(),
                Some("override USD/1M token rates for a model".into()),
            ));
            rows
        }
        SetupTab::General => {
            let reserve = setup
                .config
                .reserve_output_tokens
                .map(|v| v.to_string())
                .unwrap_or_else(|| {
                    format!("auto ({})", setup.config.effective_reserve_output_tokens())
                });
            let strat = match setup.config.context_strategy {
                None => "auto (provider default)".into(),
                Some(ContextStrategy::Compact) => "compact".into(),
                Some(ContextStrategy::Reset) => "reset".into(),
            };
            vec![
                ("max_turns".into(), setup.config.max_turns.to_string(), None),
                (
                    "timeout_secs".into(),
                    format!("{}s", setup.config.timeout_secs),
                    None,
                ),
                (
                    "show_reasoning".into(),
                    bool_badge(setup.config.show_reasoning),
                    None,
                ),
                (
                    "load_agents_md".into(),
                    bool_badge(setup.config.load_agents_md),
                    None,
                ),
                (
                    "context_window".into(),
                    setup.config.context_window.to_string(),
                    None,
                ),
                ("reserve_output_tokens".into(), reserve, None),
                (
                    "compact_threshold_pct".into(),
                    format!("{}%", setup.config.compact_threshold_pct),
                    None,
                ),
                ("context_strategy".into(), strat, None),
                (
                    "max_resets".into(),
                    setup.config.max_resets.to_string(),
                    None,
                ),
                (
                    "theme".into(),
                    setup.config.theme.display_name().into(),
                    Some("Enter to select theme (including Custom colors)".into()),
                ),
            ]
        }
        SetupTab::Profiles => {
            let mut rows: Vec<(String, String, Option<String>)> = setup
                .config
                .profiles
                .iter()
                .map(|(pat, prof)| {
                    let summary = format!(
                        "win={} strat={} unit={}",
                        prof.context_window
                            .map(|w| w.to_string())
                            .unwrap_or_else(|| "auto".into()),
                        match prof.strategy {
                            Some(ContextStrategy::Compact) => "compact",
                            Some(ContextStrategy::Reset) => "reset",
                            None => "auto",
                        },
                        prof.unit_size.map(WorkUnitSize::as_str).unwrap_or("auto"),
                    );
                    (pat.clone(), summary, Some("Enter edit · d delete".into()))
                })
                .collect();
            rows.push((
                "[ + Add Model Profile ]".into(),
                "Enter or a".into(),
                Some("e.g. qwen* 32768 reset small".into()),
            ));
            rows
        }
        SetupTab::Roles => {
            let role = setup.edit_role;
            let rc = setup.config.roles.get(role);
            vec![
                (
                    "v2.use_planner".into(),
                    bool_badge(setup.config.v2.use_planner),
                    None,
                ),
                (
                    "v2.use_evaluator".into(),
                    bool_badge(setup.config.v2.use_evaluator),
                    None,
                ),
                (
                    "v2.use_sprint_contracts".into(),
                    bool_badge(setup.config.v2.use_sprint_contracts),
                    None,
                ),
                (
                    "v2.use_resets".into(),
                    bool_badge(setup.config.v2.use_resets),
                    None,
                ),
                (
                    "v2.max_contract_rounds".into(),
                    setup.config.v2.max_contract_rounds.to_string(),
                    None,
                ),
                (
                    "v2.max_eval_rounds".into(),
                    setup.config.v2.max_eval_rounds.to_string(),
                    None,
                ),
                (
                    "Editing Role".into(),
                    role.as_str().into(),
                    Some("Enter/Space to switch planner/generator/evaluator".into()),
                ),
                (
                    format!("roles.{}.provider", role.as_str()),
                    rc.provider
                        .map(|p| p.as_str().to_string())
                        .unwrap_or_else(|| "inherit".into()),
                    None,
                ),
                (
                    format!("roles.{}.model", role.as_str()),
                    rc.model.clone().unwrap_or_else(|| "inherit".into()),
                    None,
                ),
                (
                    format!("roles.{}.profile", role.as_str()),
                    rc.profile.clone().unwrap_or_else(|| "auto".into()),
                    None,
                ),
                (
                    format!("roles.{}.max_turns", role.as_str()),
                    rc.max_turns
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "inherit".into()),
                    None,
                ),
                (
                    format!("roles.{}.temperature", role.as_str()),
                    rc.temperature
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "default".into()),
                    None,
                ),
            ]
        }
        SetupTab::Run => vec![
            (
                "run.max_duration".into(),
                format_secs_human(setup.config.run.max_duration_secs),
                None,
            ),
            (
                "run.max_feature_duration".into(),
                format_secs_human(setup.config.run.max_feature_duration_secs),
                None,
            ),
            (
                "run.max_tokens".into(),
                setup
                    .config
                    .run
                    .max_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "unlimited".into()),
                None,
            ),
            (
                "run.max_feature_tokens".into(),
                setup
                    .config
                    .run
                    .max_feature_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "unlimited".into()),
                None,
            ),
            (
                "run.max_cost_usd".into(),
                setup
                    .config
                    .run
                    .max_cost_usd
                    .map(format_usd)
                    .unwrap_or_else(|| "unlimited".into()),
                None,
            ),
            (
                "run.max_feature_attempts".into(),
                setup.config.run.max_feature_attempts.to_string(),
                None,
            ),
            (
                "run.max_consecutive_skips".into(),
                setup.config.run.max_consecutive_skips.to_string(),
                None,
            ),
            (
                "run.notify".into(),
                bool_badge(setup.config.run.notify),
                None,
            ),
        ],
        SetupTab::Sandbox => vec![
            (
                "Platform Backend".into(),
                setup.sandbox_backend.clone(),
                Some("read-only".into()),
            ),
            (
                "sandbox.enabled".into(),
                bool_badge(setup.config.sandbox.enabled),
                None,
            ),
            (
                "sandbox.network".into(),
                bool_badge(setup.config.sandbox.network),
                None,
            ),
            (
                "sandbox.allow_network_for".into(),
                summarize_argv_list(&setup.config.sandbox.allow_network_for),
                Some("Enter to manage list".into()),
            ),
            (
                "sandbox.extra_writable_paths".into(),
                summarize_list(&setup.config.sandbox.extra_writable_paths),
                Some("Enter to manage list".into()),
            ),
            (
                "sandbox.extra_readable_paths".into(),
                summarize_list(&setup.config.sandbox.extra_readable_paths),
                Some("Enter to manage list".into()),
            ),
        ],
        SetupTab::Permissions => vec![
            (
                "permissions.allow_run".into(),
                summarize_argv_list(&setup.config.permissions.allow_run),
                Some("Enter to manage auto-allowed commands".into()),
            ),
            (
                "permissions.deny_run".into(),
                summarize_argv_list(&setup.config.permissions.deny_run),
                Some("Enter to manage denied commands".into()),
            ),
            (
                "permissions.allow_bash".into(),
                summarize_list(&setup.config.permissions.allow_bash),
                Some("Enter to manage exact bash commands".into()),
            ),
            (
                "permissions.deny_bash".into(),
                summarize_list(&setup.config.permissions.deny_bash),
                Some("Enter to manage denied bash patterns".into()),
            ),
            (
                "permissions.deny_tools".into(),
                summarize_list(&setup.config.permissions.deny_tools),
                Some("Enter to manage denied tool names".into()),
            ),
            (
                "permissions.deny_paths".into(),
                summarize_list(&setup.config.permissions.deny_paths),
                Some("Enter to manage denied file globs".into()),
            ),
        ],
        SetupTab::Mcp => {
            let mut rows: Vec<(String, String, Option<String>)> = setup
                .config
                .mcp_servers
                .iter()
                .map(|(name, srv)| {
                    if let Some(url) = srv.trimmed_url() {
                        let tr = srv.transport.as_deref().unwrap_or("sse");
                        let value = format!("{tr} · {url}");
                        let hint = if srv.headers.is_empty() {
                            "edit in config.toml · d delete".into()
                        } else {
                            format!(
                                "{} header(s) · edit in config.toml · d delete",
                                srv.headers.len()
                            )
                        };
                        (name.clone(), value, Some(hint))
                    } else {
                        let cmd = if srv.args.is_empty() {
                            srv.command.clone()
                        } else {
                            format!("{} {}", srv.command, srv.args.join(" "))
                        };
                        let env_hint = if srv.env.is_empty() {
                            "Enter edit · d delete".into()
                        } else {
                            format!("{} env · Enter edit · d delete", srv.env.len())
                        };
                        (name.clone(), cmd, Some(env_hint))
                    }
                })
                .collect();
            rows.push((
                "[ + Add MCP Server ]".into(),
                "Enter or a".into(),
                Some("configure stdio MCP server (name, command, args, env)".into()),
            ));
            rows
        }
    }
}

fn render_setup_theme_modal(
    frame: &mut Frame,
    area: Rect,
    setup: &SetupState,
    modal: &SetupThemeModalState,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 76, 52);
    if popup.width < 24 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block("Select Color Theme", ascii_only, pal.highlight);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(1)])
        .split(inner);

    render_theme_list_body(
        frame,
        chunks[0],
        modal.selected,
        &setup.config.theme_colors,
        ascii_only,
        pal,
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(
                "↑/↓ choose · Enter select (Custom opens color editor) · Esc cancel",
                ascii_only,
            ),
            Style::default().fg(pal.muted),
        ))),
        chunks[1],
    );
}

fn render_custom_colors_modal(
    frame: &mut Frame,
    area: Rect,
    setup: &SetupState,
    modal: &CustomColorsModalState,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 78, 54);
    if popup.width < 24 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block(
        "Custom Theme Colors ([theme_colors])",
        ascii_only,
        pal.accent,
    );
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(1)])
        .split(inner);

    let swatch = if ascii_only { "###" } else { "███" };
    let marker_on = if ascii_only { "> " } else { "▸ " };
    let resolved = ThemePalette::resolve(ThemeName::Custom, &setup.config.theme_colors);

    let total_rows = CustomColorSlot::ALL.len() + 1;
    let selected = modal.row.min(total_rows.saturating_sub(1));
    let visible_h = usize::from(chunks[0].height).max(1);
    let start = selected.saturating_sub(visible_h.saturating_sub(1));

    let mut items: Vec<ListItem> = CustomColorSlot::ALL
        .iter()
        .enumerate()
        .map(|(idx, &slot)| {
            let sel = idx == selected;
            let raw = setup
                .custom_color_value(slot)
                .map(|v| clean(v, ascii_only))
                .unwrap_or_else(|| "(default)".into());
            let sample_color = match slot {
                CustomColorSlot::Accent => resolved.accent,
                CustomColorSlot::Secondary => resolved.secondary,
                CustomColorSlot::Highlight => resolved.highlight,
                CustomColorSlot::Danger => resolved.danger,
                CustomColorSlot::Muted => resolved.muted,
                CustomColorSlot::Text => resolved.text,
                CustomColorSlot::Border => resolved.border,
            };
            let lstyle = if sel {
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.text)
            };
            let vstyle = if sel {
                Style::default()
                    .fg(pal.highlight)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.secondary)
            };
            ListItem::new(Line::from(vec![
                Span::styled(if sel { marker_on } else { "  " }, lstyle),
                Span::styled(format!("{:<12} ", slot.label()), lstyle),
                Span::styled(format!("{swatch} "), Style::default().fg(sample_color)),
                Span::styled(format!("{raw:<12} "), vstyle),
                Span::styled(slot.desc(), Style::default().fg(pal.muted)),
            ]))
        })
        .collect();

    let done_sel = selected == CustomColorSlot::ALL.len();
    items.push(ListItem::new(Line::from(Span::styled(
        format!("{}[ Done / Back ]", if done_sel { marker_on } else { "  " }),
        if done_sel {
            Style::default()
                .fg(pal.highlight)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.accent)
        },
    ))));

    let visible_items: Vec<ListItem> = items.into_iter().skip(start).take(visible_h).collect();
    frame.render_widget(List::new(visible_items), chunks[0]);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(
                "↑/↓ slot · Enter set #RRGGBB or named color · Esc back",
                ascii_only,
            ),
            Style::default().fg(pal.muted),
        ))),
        chunks[1],
    );
}

fn render_list_modal(
    frame: &mut Frame,
    area: Rect,
    setup: &SetupState,
    modal: &ListModalState,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 78, 56);
    if popup.width < 24 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block(
        format!("Manage {}", modal.field.title()),
        ascii_only,
        pal.accent,
    );
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(4),
            Constraint::Length(1),
        ])
        .split(inner);

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(modal.field.item_hint(), ascii_only),
            Style::default().fg(pal.muted),
        )))
        .wrap(Wrap { trim: true }),
        chunks[0],
    );

    let items_raw = setup.list_items(modal.field);
    let mut rows: Vec<(String, String, Option<String>)> = items_raw
        .iter()
        .enumerate()
        .map(|(i, val)| {
            (
                format!("{}. {val}", i + 1),
                String::new(),
                Some("Enter edit · d delete".into()),
            )
        })
        .collect();
    rows.push((
        modal.field.add_label().into(),
        String::new(),
        Some("Enter or a".into()),
    ));
    rows.push((
        "[ Done / Back ]".into(),
        String::new(),
        Some("Esc or Enter".into()),
    ));

    render_kv_list(frame, chunks[1], rows, modal.row, 0, ascii_only, pal);

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(
                "↑/↓ select · Enter add/edit · d delete rule · Esc back",
                ascii_only,
            ),
            Style::default().fg(pal.muted),
        ))),
        chunks[2],
    );
}

fn render_provider_picker(
    frame: &mut Frame,
    area: Rect,
    setup: &SetupState,
    picker: &ProviderPickerState,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 78, 42);
    if popup.width < 24 || popup.height < 7 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block("Select Active Default Provider", ascii_only, pal.highlight);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(1)])
        .split(inner);

    let visible_h = usize::from(chunks[0].height).max(1);
    let sel = picker
        .selected
        .min(ProviderKind::ALL.len().saturating_sub(1));
    let start = sel.saturating_sub(visible_h.saturating_sub(1));
    let marker_on = if ascii_only { "> " } else { "▸ " };
    let items: Vec<ListItem> = ProviderKind::ALL
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_h)
        .map(|(idx, &kind)| {
            let is_sel = idx == sel;
            let active_tag = if kind == setup.config.provider {
                " [active]"
            } else {
                ""
            };
            let style = if is_sel {
                Style::default()
                    .fg(pal.accent_fg)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.text)
            };
            let summary = clean(&setup.provider_readiness_summary(kind), ascii_only);
            let line = format!(
                "{}{:<22}{active_tag:<10}  {summary}",
                if is_sel { marker_on } else { "  " },
                kind.display_name()
            );
            ListItem::new(Line::from(Span::styled(line, style)))
        })
        .collect();
    frame.render_widget(List::new(items), chunks[0]);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(
                "↑/↓ choose provider · Enter select · Esc cancel",
                ascii_only,
            ),
            Style::default().fg(pal.muted),
        ))),
        chunks[1],
    );
}

fn render_provider_modal(
    frame: &mut Frame,
    area: Rect,
    setup: &SetupState,
    modal: &ProviderModalState,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let kind = modal.provider;
    let popup = centered_rect(area, 82, 58);
    if popup.width < 24 || popup.height < 9 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block(
        format!("Configure {}", kind.display_name()),
        ascii_only,
        pal.accent,
    );
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(5),
            Constraint::Length(2),
            Constraint::Length(1),
        ])
        .split(inner);

    let p = setup.config.providers.get(kind);
    let model = p
        .model
        .clone()
        .unwrap_or_else(|| "<unset — Enter to pick>".into());
    let endpoint = p
        .endpoint
        .clone()
        .unwrap_or_else(|| format!("default ({})", kind.default_endpoint()));
    let max_tokens = p
        .max_tokens
        .map(|v| v.to_string())
        .unwrap_or_else(|| "auto".into());

    let mut rows: Vec<(String, String, Option<String>)> = vec![
        (
            "Model".into(),
            model,
            setup.provider_status[provider_index(kind)].clone(),
        ),
        (
            "Endpoint".into(),
            endpoint,
            Some("Enter to override".into()),
        ),
        (
            "Max Output Tokens".into(),
            max_tokens,
            Some("Enter to set".into()),
        ),
    ];
    if !kind.is_local() {
        let hint = setup.api_key_hint(kind);
        let key_val = if let Some(saved) = setup.credentials.get(kind) {
            mask_secret(saved)
        } else {
            hint.clone()
        };
        let detail = setup.credentials.get(kind).map(|_| hint);
        rows.push(("API Key".into(), key_val, detail));
    }
    let default_label = if setup.config.provider == kind {
        "Already active default".into()
    } else {
        "Enter to make default".into()
    };
    rows.push(("[ Set as Default Provider ]".into(), default_label, None));
    rows.push(("[ Done / Back ]".into(), "Esc or Enter".into(), None));

    render_kv_list(frame, chunks[0], rows, modal.row, 28, ascii_only, pal);

    let note = if let Some(var) = env_var_for(kind) {
        format!(
            "Tip: Exporting `export {var}=\"...\"` in ~/.zshrc is safest; keys entered here are masked and written only to 0600 credentials.toml (never config.toml)."
        )
    } else {
        format!(
            "Tip: {} runs locally — press f to discover installed models or t to test connectivity.",
            kind.display_name()
        )
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(&note, ascii_only),
            Style::default().fg(pal.muted),
        )))
        .wrap(Wrap { trim: true }),
        chunks[1],
    );

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(
                "↑/↓ row · Enter edit · f fetch live models · t test connection · Ctrl+S save · Esc back",
                ascii_only,
            ),
            Style::default().fg(pal.muted),
        ))),
        chunks[2],
    );
}

fn render_mcp_modal(
    frame: &mut Frame,
    area: Rect,
    modal: &McpModalState,
    error_message: Option<&str>,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 78, 48);
    if popup.width < 24 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let title = match modal.original_name.as_deref() {
        Some(n) => format!("Edit MCP Server: {}", clean(n, ascii_only)),
        None => "Add MCP Server".into(),
    };
    let block = styled_block(title, ascii_only, pal.accent);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let err_h = u16::from(error_message.is_some());
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(4),
            Constraint::Length(err_h),
            Constraint::Length(1),
        ])
        .split(inner);

    let rows = vec![
        (
            "Server Name".into(),
            non_empty_or(&modal.name, "<required>"),
            None,
        ),
        (
            "Command".into(),
            non_empty_or(&modal.command, "<required>"),
            None,
        ),
        (
            "Args".into(),
            non_empty_or(&modal.args.join(" "), "(none)"),
            None,
        ),
        (
            "Env Vars".into(),
            non_empty_or(&format_env_map(&modal.env), "(none)"),
            None,
        ),
        ("[ Save Server ]".into(), "Enter to apply".into(), None),
        ("[ Cancel ]".into(), "Esc or Enter".into(), None),
    ];

    render_kv_list(frame, chunks[0], rows, modal.row, 18, ascii_only, pal);
    if let Some(err) = error_message {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("Error: {}", clean(err, ascii_only)),
                Style::default().fg(pal.danger).add_modifier(Modifier::BOLD),
            ))),
            chunks[1],
        );
    }
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean("↑/↓ field · Enter edit/save · Esc cancel", ascii_only),
            Style::default().fg(pal.muted),
        ))),
        chunks[2],
    );
}

fn render_model_picker(
    frame: &mut Frame,
    area: Rect,
    picker: &ModelPickerState,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 76, 70);
    if popup.width < 24 || popup.height < 8 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block(
        format!("Pick {} Model (type to filter)", picker.provider.as_str()),
        ascii_only,
        pal.highlight,
    );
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

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("Filter: ", Style::default().fg(pal.muted)),
            Span::styled(
                clean(&picker.filter, ascii_only),
                Style::default().fg(pal.highlight),
            ),
        ])),
        chunks[0],
    );

    let q = picker.filter.to_ascii_lowercase();
    let filtered: Vec<&ModelPickerOption> = picker
        .options
        .iter()
        .filter(|o| {
            o.is_custom
                || q.is_empty()
                || o.id.to_ascii_lowercase().contains(&q)
                || o.label.to_ascii_lowercase().contains(&q)
        })
        .collect();

    let selected = picker.selected.min(filtered.len().saturating_sub(1));
    let visible_h = chunks[1].height as usize;
    let start = selected.saturating_sub(visible_h.saturating_sub(1));
    let items: Vec<ListItem> = filtered
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_h.max(1))
        .map(|(i, opt)| {
            let is_sel = i == selected;
            let style = if is_sel {
                Style::default()
                    .fg(pal.accent_fg)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else if opt.is_custom {
                Style::default().fg(pal.highlight)
            } else {
                Style::default().fg(pal.text)
            };
            ListItem::new(Line::from(Span::styled(
                clean(&opt.label, ascii_only),
                style,
            )))
        })
        .collect();
    frame.render_widget(List::new(items), chunks[1]);

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            clean(
                "↑/↓ select · Enter choose · type to filter · Esc cancel",
                ascii_only,
            ),
            Style::default().fg(pal.muted),
        ))),
        chunks[2],
    );
}

fn render_field_editor(
    frame: &mut Frame,
    area: Rect,
    ed: &FieldEditor,
    error_message: Option<&str>,
    ascii_only: bool,
    pal: &ThemePalette,
) {
    let popup = centered_rect(area, 76, 36);
    if popup.width < 24 || popup.height < 6 {
        return;
    }
    frame.render_widget(Clear, popup);
    let block = styled_block(clean(&ed.title, ascii_only), ascii_only, pal.highlight);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let shown_val = if ed.secret {
        let mask = if ascii_only { "*" } else { "•" };
        mask.repeat(ed.value.chars().count())
    } else {
        clean(&ed.value, ascii_only)
    };

    let mut lines = vec![
        Line::from(Span::styled(
            clean(&ed.hint, ascii_only),
            Style::default().fg(pal.muted),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled("> ", Style::default().fg(pal.accent)),
            Span::styled(
                format!("{shown_val}_"),
                Style::default().fg(pal.text).add_modifier(Modifier::BOLD),
            ),
        ]),
    ];
    if let Some(err) = error_message {
        lines.push(Line::from(Span::styled(
            format!("Error: {}", clean(err, ascii_only)),
            Style::default().fg(pal.danger).add_modifier(Modifier::BOLD),
        )));
    } else {
        lines.push(Line::from(""));
    }
    lines.push(Line::from(Span::styled(
        clean("Enter apply · Ctrl+U clear · Esc cancel", ascii_only),
        Style::default().fg(pal.muted),
    )));
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn bool_badge(v: bool) -> String {
    if v { "on".into() } else { "off".into() }
}

fn non_empty_or(s: &str, fallback: &str) -> String {
    if s.trim().is_empty() {
        fallback.into()
    } else {
        s.to_string()
    }
}
