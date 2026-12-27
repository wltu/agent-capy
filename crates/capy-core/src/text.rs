/// Escapes control characters (except `\n` and `\t`) as well as invisible
/// zero-width and bidirectional override code points so terminal previews show
/// the real bytes instead of spoofing text (e.g. `rm -rf ~` disguised as `ls`).
pub fn sanitize_terminal_text(input: &str) -> String {
    input
        .chars()
        .map(|c| {
            let hidden = (c.is_control() && c != '\n' && c != '\t')
                || matches!(
                    c,
                    '\u{200b}'..='\u{200f}'
                        | '\u{202a}'..='\u{202e}'
                        | '\u{2060}'..='\u{2069}'
                        | '\u{feff}'
                );
            if hidden {
                c.escape_unicode().to_string()
            } else {
                c.to_string()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::sanitize_terminal_text;

    #[test]
    fn preserves_plain_text_newlines_and_tabs() {
        assert_eq!(sanitize_terminal_text("hello\n\tworld"), "hello\n\tworld");
    }

    #[test]
    fn escapes_ansi_carriage_return_and_bidi_controls() {
        let evil = "safe\r\x1b[31m\u{202e}evil\u{200b}\u{feff}";
        let out = sanitize_terminal_text(evil);
        assert!(!out.contains('\r'));
        assert!(!out.contains('\x1b'));
        assert!(!out.contains('\u{202e}'));
        assert!(!out.contains('\u{200b}'));
        assert!(!out.contains('\u{feff}'));
        assert!(out.contains("\\u{d}"));
        assert!(out.contains("\\u{1b}"));
        assert!(out.contains("\\u{202e}"));
    }
}
