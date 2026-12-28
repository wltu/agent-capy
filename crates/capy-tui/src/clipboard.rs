use crate::markdown::{is_closing_fence, parse_opening_fence};
use crate::state::ConversationItem;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Conservative raw-byte cap for OSC 52 clipboard sequences (~100 KB base64),
/// matching common terminal limits (xterm, iTerm2, kitty, tmux, WezTerm).
const MAX_OSC52_RAW_BYTES: usize = 74 * 1024;
const NATIVE_CLIPBOARD_TIMEOUT: Duration = Duration::from_secs(1);

/// Target slice to extract when running `/copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyTarget {
    /// Latest assistant response (or the Nth-most-recent assistant response, 1-indexed).
    Assistant(usize),
    /// Last fenced code block from the latest assistant response containing one.
    LastCodeBlock,
    /// Full conversation transcript (user + assistant turns, excluding UI notices).
    AllConversation,
}

impl CopyTarget {
    pub fn parse(arg: &str) -> Result<Self, String> {
        let trimmed = arg.trim();
        if trimmed.is_empty() {
            return Ok(Self::Assistant(1));
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "code" | "block" => Ok(Self::LastCodeBlock),
            "all" | "chat" => Ok(Self::AllConversation),
            other => match other.parse::<usize>() {
                Ok(n) if n >= 1 => Ok(Self::Assistant(n)),
                _ => Err(format!("usage: /copy [code | all | <n>] (got `{trimmed}`)")),
            },
        }
    }
}

/// Extracts clean text from conversation history for clipboard copying.
/// Returns `(label, text)` on success.
pub fn extract_copy_payload(
    messages: &[ConversationItem],
    target: CopyTarget,
) -> Result<(String, String), String> {
    match target {
        CopyTarget::Assistant(nth) => {
            let text = messages
                .iter()
                .rev()
                .filter_map(|item| match item {
                    ConversationItem::Assistant { text, .. } if !text.trim().is_empty() => {
                        Some(text.as_str())
                    }
                    _ => None,
                })
                .nth(nth.saturating_sub(1))
                .ok_or_else(|| {
                    if nth == 1 {
                        "no assistant response to copy yet".to_string()
                    } else {
                        format!("fewer than {nth} assistant responses in this session")
                    }
                })?;
            let label = if nth == 1 {
                "last response".to_string()
            } else {
                format!("response #{nth} from bottom")
            };
            Ok((label, text.to_string()))
        }
        CopyTarget::LastCodeBlock => {
            for item in messages.iter().rev() {
                if let ConversationItem::Assistant { text, .. } = item
                    && let Some((lang, code)) = extract_last_fenced_code_block(text)
                {
                    let label = if lang.is_empty() {
                        "last code block".to_string()
                    } else {
                        format!("last {lang} code block")
                    };
                    return Ok((label, code));
                }
            }
            Err("no fenced code block found in assistant responses".to_string())
        }
        CopyTarget::AllConversation => {
            let mut parts: Vec<String> = Vec::new();
            for item in messages {
                match item {
                    ConversationItem::User(text) => parts.push(format!("you:\n{text}")),
                    ConversationItem::Assistant { text, .. } if !text.trim().is_empty() => {
                        parts.push(format!("capy:\n{text}"));
                    }
                    _ => {}
                }
            }
            if parts.is_empty() {
                return Err("no conversation messages to copy yet".to_string());
            }
            Ok(("conversation".to_string(), parts.join("\n\n")))
        }
    }
}

/// Extracts `(lang, body)` of the last fenced code block in `markdown`.
pub fn extract_last_fenced_code_block(markdown: &str) -> Option<(String, String)> {
    let mut last: Option<(String, String)> = None;
    let mut active: Option<(char, usize, String, Vec<&str>)> = None;

    for raw_line in markdown.split('\n') {
        let line = raw_line.trim_end_matches('\r');
        if let Some((fence_ch, fence_len, lang, mut lines)) = active.take() {
            if is_closing_fence(line, fence_ch, fence_len) {
                last = Some((lang, lines.join("\n")));
            } else {
                lines.push(line);
                active = Some((fence_ch, fence_len, lang, lines));
            }
        } else if let Some((fence_ch, fence_len, lang)) = parse_opening_fence(line) {
            active = Some((fence_ch, fence_len, lang, Vec::new()));
        }
    }

    // Handle an unclosed streaming fence gracefully.
    if let Some((_, _, lang, lines)) = active
        && !lines.is_empty()
    {
        last = Some((lang, lines.join("\n")));
    }

    last
}

fn is_remote_ssh_session() -> bool {
    std::env::var_os("SSH_TTY").is_some() || std::env::var_os("SSH_CONNECTION").is_some()
}

/// Copies `text` to the system clipboard using the native OS utility, or via an
/// OSC 52 escape sequence for SSH/remote terminals (and as a fallback).
pub fn copy_to_clipboard(text: &str) -> Result<(), String> {
    if is_remote_ssh_session() {
        return write_osc52(text);
    }
    if try_native_clipboard(text) {
        return Ok(());
    }
    write_osc52(text)
}

fn try_native_clipboard(text: &str) -> bool {
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("pbcopy", &[])]
    } else if cfg!(target_os = "windows") {
        &[("clip", &[])]
    } else {
        &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ]
    };

    for (cmd, args) in candidates {
        if let Ok(mut child) = Command::new(cmd)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            let wrote = child
                .stdin
                .as_mut()
                .is_some_and(|stdin| stdin.write_all(text.as_bytes()).is_ok());
            drop(child.stdin.take());
            if !wrote {
                let _ = child.kill();
                let _ = child.wait();
                continue;
            }
            let deadline = Instant::now() + NATIVE_CLIPBOARD_TIMEOUT;
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        if status.success() {
                            return true;
                        }
                        break;
                    }
                    Ok(None) => {
                        if Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                }
            }
        }
    }
    false
}

fn format_osc52_sequence(text: &str) -> Result<String, String> {
    if text.len() > MAX_OSC52_RAW_BYTES {
        return Err(format!(
            "selection too large for terminal OSC 52 clipboard ({} KB > {} KB limit); copy a smaller slice or use `/copy code`",
            text.len() / 1024,
            MAX_OSC52_RAW_BYTES / 1024
        ));
    }
    let encoded = base64_encode(text.as_bytes());
    Ok(format!("\x1b]52;c;{encoded}\x07"))
}

fn write_osc52(text: &str) -> Result<(), String> {
    let seq = format_osc52_sequence(text)?;
    let mut stdout = std::io::stdout();
    stdout
        .write_all(seq.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(|e| format!("failed to copy to clipboard: {e}"))
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
        let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_last_response_nth_response_code_block_and_all() {
        let msgs = vec![
            ConversationItem::Notice("config loaded".into()),
            ConversationItem::User("first".into()),
            ConversationItem::Assistant {
                text: "First answer".into(),
                reasoning: String::new(),
                complete: true,
            },
            ConversationItem::User("show code".into()),
            ConversationItem::Assistant {
                text: "Here:\n```rust\nfn hi() {}\n```\nAnd:\n```sh\necho ok\n```".into(),
                reasoning: String::new(),
                complete: true,
            },
        ];

        let (lbl, txt) = extract_copy_payload(&msgs, CopyTarget::Assistant(1)).unwrap();
        assert_eq!(lbl, "last response");
        assert!(txt.contains("echo ok"));

        let (_, prev) = extract_copy_payload(&msgs, CopyTarget::Assistant(2)).unwrap();
        assert_eq!(prev, "First answer");

        let (code_lbl, code) = extract_copy_payload(&msgs, CopyTarget::LastCodeBlock).unwrap();
        assert_eq!(code_lbl, "last sh code block");
        assert_eq!(code, "echo ok");

        let (_, all) = extract_copy_payload(&msgs, CopyTarget::AllConversation).unwrap();
        assert!(all.contains("you:\nfirst"));
        assert!(all.contains("capy:\nFirst answer"));
        assert!(!all.contains("config loaded"));
    }

    #[test]
    fn base64_encodes_standard_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"hello world"), "aGVsbG8gd29ybGQ=");
    }

    #[test]
    fn copy_target_parses_all_variants_and_rejects_invalid() {
        assert_eq!(CopyTarget::parse(""), Ok(CopyTarget::Assistant(1)));
        assert_eq!(CopyTarget::parse("  "), Ok(CopyTarget::Assistant(1)));
        assert_eq!(CopyTarget::parse("code"), Ok(CopyTarget::LastCodeBlock));
        assert_eq!(CopyTarget::parse("BLOCK"), Ok(CopyTarget::LastCodeBlock));
        assert_eq!(CopyTarget::parse("all"), Ok(CopyTarget::AllConversation));
        assert_eq!(CopyTarget::parse("chat"), Ok(CopyTarget::AllConversation));
        assert_eq!(CopyTarget::parse("3"), Ok(CopyTarget::Assistant(3)));
        assert!(CopyTarget::parse("0").is_err());
        assert!(CopyTarget::parse("bogus").is_err());
    }

    #[test]
    fn osc52_rejects_oversized_payloads_and_four_space_fences_are_ignored() {
        let ok = format_osc52_sequence("hi").unwrap();
        assert_eq!(ok, "\x1b]52;c;aGk=\x07");

        let huge = "x".repeat(MAX_OSC52_RAW_BYTES + 1);
        assert!(format_osc52_sequence(&huge).is_err());

        // 4-space indented backticks are not CommonMark fences.
        assert_eq!(
            extract_last_fenced_code_block("    ```rust\n    let x = 1;\n    ```"),
            None
        );
    }
}
