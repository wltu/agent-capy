use crate::protocol::{BathLevel, ContextMeter};
use crate::theme::ThemePalette;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// Visual state of the capybara mascot, derived purely from `AppState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MascotState {
    Idle,
    Thinking,
    RunningTools { active_count: usize },
    WaitingApproval,
    Done,
}

impl MascotState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "soaking",
            Self::Thinking => "thinking",
            Self::RunningTools { active_count } if active_count > 1 => "tools x2+",
            Self::RunningTools { .. } => "running tool",
            Self::WaitingApproval => "approval?",
            Self::Done => "done (yuzu!)",
        }
    }
}

pub const ART_WIDTH: usize = 17;
pub const ART_HEIGHT: usize = 8;

/// Returns the raw 8×17 text-art lines for a given mascot state, animation tick,
/// and ASCII-safety mode. Every line has exact terminal display width `ART_WIDTH`.
pub fn frame_lines(state: MascotState, tick: u64, ascii_only: bool) -> [&'static str; ART_HEIGHT] {
    // Advance animation gently (~2.5 fps from a 30 fps tick).
    let phase = (tick / 12) % 3;
    let (tub_top, tub_mid_calm, tub_mid_ripple, tub_mid_q, tub_bot) = if ascii_only {
        (
            "+---------------+",
            "| ~~~~~~~~~~~~~ |",
            "|  ~ ~ ~ ~ ~ ~  |",
            "| ~~~~~~?~~~~~~ |",
            "+---------------+",
        )
    } else {
        (
            "╭─┴───────────┴─╮",
            "│ ~~~~~~~~~~~~~ │",
            "│  ~ ~ ~ ~ ~ ~  │",
            "│ ~~~~~~?~~~~~~ │",
            "╰───────────────╯",
        )
    };

    match state {
        MascotState::Idle => [
            "                 ",
            "                 ",
            "    o_______o    ",
            "   /  -   -  \\   ",
            "  |    _w_    |  ",
            tub_top,
            if phase == 1 {
                tub_mid_ripple
            } else {
                tub_mid_calm
            },
            tub_bot,
        ],
        MascotState::Thinking => {
            let (steam0, steam1, eyes) = match phase {
                0 => (
                    "   (     )    (  ",
                    "    )   (      ) ",
                    "   /  .   .  \\   ",
                ),
                1 => (
                    "    )   (      ) ",
                    "   (     )    (  ",
                    "   /  .   .  \\   ",
                ),
                _ => (
                    "     (     )  (  ",
                    "    )     (    ) ",
                    "   /  o   o  \\   ",
                ),
            };
            [
                steam0,
                steam1,
                "    o_______o    ",
                eyes,
                "  |    _w_    |  ",
                tub_top,
                if phase == 1 {
                    tub_mid_ripple
                } else {
                    tub_mid_calm
                },
                tub_bot,
            ]
        }
        MascotState::RunningTools { active_count } => {
            let (top0, top1) = if active_count > 1 {
                if phase.is_multiple_of(2) {
                    ("   _(o)>  (oo)   ", "   (==)   (__)   ")
                } else {
                    ("   (oo)  <(o)_   ", "   (__)   (==)   ")
                }
            } else if phase.is_multiple_of(2) {
                ("      _(o)>      ", "      (===)      ")
            } else {
                ("      <(o)_      ", "      (===)      ")
            };
            [
                top0,
                top1,
                "    o_______o    ",
                "   /  -   -  \\   ",
                "  |    _w_    |  ",
                tub_top,
                if phase == 1 {
                    tub_mid_ripple
                } else {
                    tub_mid_calm
                },
                tub_bot,
            ]
        }
        MascotState::WaitingApproval => [
            "                 ",
            "     /\\   /\\     ",
            "    /_______\\    ",
            "   /  O   O  \\   ",
            "  |    _w_    |  ",
            tub_top,
            tub_mid_q,
            tub_bot,
        ],
        MascotState::Done => [
            "       \\|/       ",
            "      ( o )      ",
            "    o_______o    ",
            "   /  ^   ^  \\   ",
            "  |    _w_    |  ",
            tub_top,
            tub_mid_calm,
            tub_bot,
        ],
    }
}

struct MascotVisuals {
    raw: [&'static str; ART_HEIGHT],
    water_color: Color,
    top_accent: Style,
    body_style: Style,
    tub_style: Style,
    water_style: Style,
    pct: u8,
    detail: String,
    bar: String,
}

impl MascotVisuals {
    fn build(
        state: MascotState,
        tick: u64,
        context: Option<ContextMeter>,
        ascii_only: bool,
        pal: &ThemePalette,
    ) -> Self {
        let raw = frame_lines(state, tick, ascii_only);
        let water_color = match context.map(|c| c.level()) {
            Some(BathLevel::High) => pal.danger,
            Some(BathLevel::Warm) => pal.highlight,
            _ => pal.accent,
        };
        let top_accent = match state {
            MascotState::Done | MascotState::WaitingApproval => Style::default()
                .fg(pal.highlight)
                .add_modifier(Modifier::BOLD),
            MascotState::RunningTools { .. } => Style::default().fg(pal.secondary),
            MascotState::Thinking | MascotState::Idle => Style::default().fg(pal.muted),
        };
        let bar_width: usize = 10;
        let (pct, detail) = match context {
            Some(c) => (
                c.pct(),
                format!(
                    "{} / {}",
                    compact_tokens(c.estimated_tokens),
                    compact_tokens(c.context_window)
                ),
            ),
            None => (0, "0 / ?".to_string()),
        };
        let filled = (((usize::from(pct) * bar_width) + 50) / 100).min(bar_width);
        let empty = bar_width - filled;
        let (fill_ch, empty_ch) = if ascii_only {
            ('#', '-')
        } else {
            ('█', '░')
        };
        let bar = format!(
            "{}{}",
            fill_ch.to_string().repeat(filled),
            empty_ch.to_string().repeat(empty)
        );
        Self {
            raw,
            water_color,
            top_accent,
            body_style: Style::default().fg(Color::Rgb(210, 175, 130)),
            tub_style: Style::default().fg(Color::Rgb(165, 115, 70)),
            water_style: Style::default().fg(water_color),
            pct,
            detail,
            bar,
        }
    }

    fn row_style(&self, idx: usize) -> Style {
        match idx {
            0 | 1 => self.top_accent,
            2..=4 => self.body_style,
            5 | 7 => self.tub_style,
            _ => self.water_style,
        }
    }
}

/// Builds styled `ratatui::text::Line`s for the mascot + integrated bath-level
/// context meter.
pub fn styled_lines(
    state: MascotState,
    tick: u64,
    context: Option<ContextMeter>,
    ascii_only: bool,
) -> Vec<Line<'static>> {
    let default_pal = ThemePalette::for_theme(capy_core::config::ThemeName::Capy);
    let vis = MascotVisuals::build(state, tick, context, ascii_only, &default_pal);

    let mut lines = Vec::with_capacity(ART_HEIGHT + 3);
    for (idx, row) in vis.raw.into_iter().enumerate() {
        lines.push(Line::from(Span::styled(
            row.to_string(),
            vis.row_style(idx),
        )));
    }
    lines.push(Line::from(Span::styled(
        format!("  [{}]", state.label()),
        Style::default().fg(default_pal.muted),
    )));
    lines.push(Line::from(vec![
        Span::styled("Bath ", Style::default().fg(default_pal.muted)),
        Span::styled(vis.bar, Style::default().fg(vis.water_color)),
        Span::styled(
            format!(" {:>3}%", vis.pct),
            Style::default().fg(vis.water_color),
        ),
    ]));
    lines.push(Line::from(Span::styled(
        format!(" {} tok", vis.detail),
        Style::default().fg(default_pal.muted),
    )));
    lines
}

/// Builds a compact 8-row horizontal banner placing the capybara art on the
/// left and live status + Bath context meter to its right. Used at the top of
/// the scrollable REPL conversation so it never sits beside chat messages.
pub fn banner_lines(
    state: MascotState,
    tick: u64,
    context: Option<ContextMeter>,
    model: &str,
    cwd_label: &str,
    ascii_only: bool,
    pal: &ThemePalette,
) -> Vec<Line<'static>> {
    let vis = MascotVisuals::build(state, tick, context, ascii_only, pal);
    let sep = if ascii_only { " | " } else { " · " };

    let mut lines = Vec::with_capacity(ART_HEIGHT);
    for (idx, row) in vis.raw.into_iter().enumerate() {
        let mut spans = vec![Span::styled(row.to_string(), vis.row_style(idx))];
        match idx {
            2 => {
                spans.push(Span::raw("   "));
                spans.push(Span::styled(
                    "Capybara",
                    Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                ));
                spans.push(Span::styled(
                    format!("{sep}{model}{sep}{cwd_label}"),
                    Style::default().fg(pal.muted),
                ));
            }
            3 => {
                spans.push(Span::raw("   "));
                spans.push(Span::styled(
                    format!("[{}]", state.label()),
                    Style::default().fg(pal.muted),
                ));
            }
            4 => {
                spans.push(Span::raw("   "));
                spans.push(Span::styled("Bath ", Style::default().fg(pal.muted)));
                spans.push(Span::styled(
                    vis.bar.clone(),
                    Style::default().fg(vis.water_color),
                ));
                spans.push(Span::styled(
                    format!(" {:>3}%", vis.pct),
                    Style::default().fg(vis.water_color),
                ));
                spans.push(Span::styled(
                    format!("  ({} tok)", vis.detail),
                    Style::default().fg(pal.muted),
                ));
            }
            5 => {
                spans.push(Span::raw("   "));
                let hint = if ascii_only {
                    "/ commands | /copy reply | F2 tools | Ctrl-D / 2x Ctrl-C exit"
                } else {
                    "/ commands · /copy reply · F2 tools · Ctrl-D / 2x Ctrl-C exit"
                };
                spans.push(Span::styled(hint, Style::default().fg(pal.muted)));
            }
            _ => {}
        }
        lines.push(Line::from(spans));
    }
    lines
}

pub fn compact_tokens(tokens: u32) -> String {
    if tokens >= 1_000_000 {
        format!("{:.1}M", f64::from(tokens) / 1_000_000.0)
    } else if tokens >= 1_000 {
        format!("{:.1}k", f64::from(tokens) / 1_000.0)
    } else {
        tokens.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unicode_width::UnicodeWidthStr;

    #[test]
    fn every_mascot_frame_has_exact_unicode_display_width() {
        let states = [
            MascotState::Idle,
            MascotState::Thinking,
            MascotState::RunningTools { active_count: 1 },
            MascotState::RunningTools { active_count: 3 },
            MascotState::WaitingApproval,
            MascotState::Done,
        ];
        for state in states {
            for tick in [0_u64, 12, 24, 36] {
                for ascii in [false, true] {
                    let lines = frame_lines(state, tick, ascii);
                    assert_eq!(lines.len(), ART_HEIGHT);
                    for (idx, line) in lines.iter().enumerate() {
                        assert_eq!(
                            UnicodeWidthStr::width(*line),
                            ART_WIDTH,
                            "state={state:?} tick={tick} ascii={ascii} line {idx}: `{line}`"
                        );
                        if ascii {
                            assert!(
                                line.is_ascii(),
                                "ascii mode produced non-ascii in state={state:?} line {idx}: `{line}`"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compact_tokens_formats_scales_cleanly() {
        assert_eq!(compact_tokens(512), "512");
        assert_eq!(compact_tokens(12_400), "12.4k");
        assert_eq!(compact_tokens(1_250_000), "1.2M");
    }
}
