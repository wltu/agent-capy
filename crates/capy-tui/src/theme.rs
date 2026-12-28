use capy_core::config::{ThemeColorsConfig, ThemeName};
use ratatui::style::Color;

/// Semantic color palette driving every widget in `capy-tui`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    pub accent: Color,
    pub accent_fg: Color,
    pub secondary: Color,
    pub highlight: Color,
    pub danger: Color,
    pub muted: Color,
    pub text: Color,
    pub border: Color,
    pub diff_add: Color,
    pub diff_del: Color,
    pub diff_hunk: Color,
}

/// Parses `#RRGGBB` or standard named ANSI terminal colors into a `ratatui::style::Color`.
pub fn parse_color(raw: &str) -> Option<Color> {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 6 && hex.is_ascii() {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            return Some(Color::Rgb(r, g, b));
        }
        return None;
    }
    match s.to_ascii_lowercase().as_str() {
        "black" => Some(Color::Black),
        "red" => Some(Color::Red),
        "green" => Some(Color::Green),
        "yellow" => Some(Color::Yellow),
        "blue" => Some(Color::Blue),
        "magenta" => Some(Color::Magenta),
        "cyan" => Some(Color::Cyan),
        "gray" | "grey" => Some(Color::Gray),
        "darkgray" | "darkgrey" => Some(Color::DarkGray),
        "white" => Some(Color::White),
        _ => None,
    }
}

impl ThemePalette {
    pub fn for_theme(theme: ThemeName) -> Self {
        Self::resolve(theme, &ThemeColorsConfig::default())
    }

    pub fn resolve(theme: ThemeName, custom: &ThemeColorsConfig) -> Self {
        match theme {
            ThemeName::Capy => Self {
                accent: Color::Cyan,
                accent_fg: Color::Black,
                secondary: Color::Green,
                highlight: Color::Yellow,
                danger: Color::Red,
                muted: Color::DarkGray,
                text: Color::White,
                border: Color::DarkGray,
                diff_add: Color::Green,
                diff_del: Color::Red,
                diff_hunk: Color::Cyan,
            },
            ThemeName::TokyoNight => Self {
                accent: Color::Rgb(122, 162, 247),
                accent_fg: Color::Rgb(26, 27, 38),
                secondary: Color::Rgb(158, 206, 106),
                highlight: Color::Rgb(224, 175, 104),
                danger: Color::Rgb(247, 118, 142),
                muted: Color::Rgb(86, 95, 137),
                text: Color::Rgb(192, 202, 245),
                border: Color::Rgb(65, 72, 104),
                diff_add: Color::Rgb(115, 218, 202),
                diff_del: Color::Rgb(247, 118, 142),
                diff_hunk: Color::Rgb(187, 154, 247),
            },
            ThemeName::Gruvbox => Self {
                accent: Color::Rgb(250, 189, 47),
                accent_fg: Color::Rgb(40, 40, 40),
                secondary: Color::Rgb(184, 187, 38),
                highlight: Color::Rgb(254, 128, 25),
                danger: Color::Rgb(251, 73, 52),
                muted: Color::Rgb(146, 131, 116),
                text: Color::Rgb(235, 219, 178),
                border: Color::Rgb(102, 92, 84),
                diff_add: Color::Rgb(184, 187, 38),
                diff_del: Color::Rgb(251, 73, 52),
                diff_hunk: Color::Rgb(131, 165, 152),
            },
            ThemeName::Catppuccin => Self {
                accent: Color::Rgb(180, 190, 254),
                accent_fg: Color::Rgb(30, 30, 46),
                secondary: Color::Rgb(166, 227, 161),
                highlight: Color::Rgb(250, 179, 135),
                danger: Color::Rgb(243, 139, 168),
                muted: Color::Rgb(127, 132, 156),
                text: Color::Rgb(205, 214, 244),
                border: Color::Rgb(88, 91, 112),
                diff_add: Color::Rgb(166, 227, 161),
                diff_del: Color::Rgb(243, 139, 168),
                diff_hunk: Color::Rgb(137, 220, 235),
            },
            ThemeName::Nord => Self {
                accent: Color::Rgb(136, 192, 208),
                accent_fg: Color::Rgb(46, 52, 64),
                secondary: Color::Rgb(163, 190, 140),
                highlight: Color::Rgb(235, 203, 139),
                danger: Color::Rgb(191, 97, 106),
                muted: Color::Rgb(129, 161, 193),
                text: Color::Rgb(236, 239, 244),
                border: Color::Rgb(76, 86, 106),
                diff_add: Color::Rgb(163, 190, 140),
                diff_del: Color::Rgb(191, 97, 106),
                diff_hunk: Color::Rgb(143, 188, 187),
            },
            ThemeName::Light => Self {
                accent: Color::Blue,
                accent_fg: Color::White,
                secondary: Color::Green,
                highlight: Color::Magenta,
                danger: Color::Red,
                muted: Color::Gray,
                text: Color::Black,
                border: Color::Gray,
                diff_add: Color::Green,
                diff_del: Color::Red,
                diff_hunk: Color::Blue,
            },
            ThemeName::Mono => Self {
                accent: Color::White,
                accent_fg: Color::Black,
                secondary: Color::White,
                highlight: Color::White,
                danger: Color::White,
                muted: Color::DarkGray,
                text: Color::White,
                border: Color::DarkGray,
                diff_add: Color::White,
                diff_del: Color::DarkGray,
                diff_hunk: Color::White,
            },
            ThemeName::Custom => {
                let mut pal = Self::for_theme(ThemeName::Capy);
                if let Some(c) = custom.accent.as_deref().and_then(parse_color) {
                    pal.accent = c;
                    pal.diff_hunk = c;
                }
                if let Some(c) = custom.secondary.as_deref().and_then(parse_color) {
                    pal.secondary = c;
                    pal.diff_add = c;
                }
                if let Some(c) = custom.highlight.as_deref().and_then(parse_color) {
                    pal.highlight = c;
                }
                if let Some(c) = custom.danger.as_deref().and_then(parse_color) {
                    pal.danger = c;
                    pal.diff_del = c;
                }
                if let Some(c) = custom.muted.as_deref().and_then(parse_color) {
                    pal.muted = c;
                }
                if let Some(c) = custom.text.as_deref().and_then(parse_color) {
                    pal.text = c;
                }
                if let Some(c) = custom.border.as_deref().and_then(parse_color) {
                    pal.border = c;
                }
                pal
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_color_handles_hex_named_and_rejects_multibyte_without_panicking() {
        assert_eq!(parse_color("#ff9e64"), Some(Color::Rgb(255, 158, 100)));
        assert_eq!(parse_color("  CYAN "), Some(Color::Cyan));
        assert_eq!(parse_color("darkgrey"), Some(Color::DarkGray));
        // 6-byte non-ASCII strings must return None, never panic on char boundary slicing.
        assert_eq!(parse_color("#中中"), None);
        assert_eq!(parse_color("#a中bc"), None);
        assert_eq!(parse_color("#12345"), None);
        assert_eq!(parse_color("bogus"), None);
    }

    #[test]
    fn custom_theme_resolves_overrides_and_falls_back_cleanly() {
        let custom = ThemeColorsConfig {
            accent: Some("#112233".into()),
            danger: Some("magenta".into()),
            text: Some("#中中".into()),
            ..ThemeColorsConfig::default()
        };
        let pal = ThemePalette::resolve(ThemeName::Custom, &custom);
        assert_eq!(pal.accent, Color::Rgb(0x11, 0x22, 0x33));
        assert_eq!(pal.diff_hunk, Color::Rgb(0x11, 0x22, 0x33));
        assert_eq!(pal.danger, Color::Magenta);
        assert_eq!(pal.diff_del, Color::Magenta);
        assert_eq!(pal.text, ThemePalette::for_theme(ThemeName::Capy).text);
    }
}
