use crate::protocol::{BathLevel, ContextMeter};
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

/// Builds styled `ratatui::text::Line`s for the mascot + integrated bath-level
/// context meter.
pub fn styled_lines(
    state: MascotState,
    tick: u64,
    context: Option<ContextMeter>,
    ascii_only: bool,
) -> Vec<Line<'static>> {
    let raw = frame_lines(state, tick, ascii_only);
    let water_color = match context.map(|c| c.level()) {
        Some(BathLevel::High) => Color::Red,
        Some(BathLevel::Warm) => Color::Yellow,
        _ => Color::Cyan,
    };
    let top_accent = match state {
        MascotState::Done => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
        MascotState::Thinking => Style::default().fg(Color::DarkGray),
        MascotState::RunningTools { .. } => Style::default().fg(Color::Green),
        MascotState::WaitingApproval => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
        MascotState::Idle => Style::default().fg(Color::DarkGray),
    };
    let body_style = Style::default().fg(Color::Rgb(210, 175, 130));
    let tub_style = Style::default().fg(Color::Rgb(165, 115, 70));
    let water_style = Style::default().fg(water_color);

    let mut lines = Vec::with_capacity(ART_HEIGHT + 3);
    for (idx, row) in raw.into_iter().enumerate() {
        let style = match idx {
            0 | 1 => top_accent,
            2..=4 => body_style,
            5 | 7 => tub_style,
            _ => water_style,
        };
        lines.push(Line::from(Span::styled(row.to_string(), style)));
    }

    // Status label
    lines.push(Line::from(Span::styled(
        format!("  [{}]", state.label()),
        Style::default().fg(Color::DarkGray),
    )));

    // Bath-level context meter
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
    let filled = ((usize::from(pct) * bar_width) + 50) / 100;
    let filled = filled.min(bar_width);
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
    lines.push(Line::from(vec![
        Span::styled("Bath ", Style::default().fg(Color::DarkGray)),
        Span::styled(bar, Style::default().fg(water_color)),
        Span::styled(format!(" {pct:>3}%"), Style::default().fg(water_color)),
    ]));
    lines.push(Line::from(Span::styled(
        format!(" {detail} tok"),
        Style::default().fg(Color::DarkGray),
    )));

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
