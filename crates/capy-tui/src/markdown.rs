use crate::theme::ThemePalette;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

/// Renders Markdown into styled, theme-aware, ASCII-safe `ratatui` lines.
///
/// Streaming-safe: incomplete/unclosed fences, partial tables, and unclosed
/// inline delimiters render gracefully without panicking or swallowing text.
pub fn render_markdown(
    text: &str,
    pal: &ThemePalette,
    ascii_only: bool,
    max_width: u16,
) -> Vec<Line<'static>> {
    let raw_lines: Vec<&str> = text.split('\n').collect();
    let rule_w = usize::from(max_width.clamp(16, 48));

    let mut out: Vec<Line<'static>> = Vec::new();
    let mut seen_content = false;
    let mut consecutive_blanks = 0usize;

    let mut in_fence: Option<(char, usize, String)> = None;
    let mut i = 0usize;

    while i < raw_lines.len() {
        let raw = raw_lines[i].trim_end_matches('\r');

        // 1. Inside a fenced code block.
        if let Some((fence_ch, fence_len, ref lang)) = in_fence {
            if is_closing_fence(raw, fence_ch, fence_len) {
                out.push(code_rule_line(None, rule_w, pal, ascii_only));
                in_fence = None;
            } else {
                out.push(highlight_code_line(raw, lang, pal));
            }
            i += 1;
            continue;
        }

        // 2. Opening a fenced code block.
        if let Some((fence_ch, fence_len, lang)) = parse_opening_fence(raw) {
            seen_content = true;
            consecutive_blanks = 0;
            let label = (!lang.is_empty()).then_some(lang.as_str());
            out.push(code_rule_line(label, rule_w, pal, ascii_only));
            in_fence = Some((fence_ch, fence_len, lang));
            i += 1;
            continue;
        }

        // 3. Blank line (collapse runs of >1 blank lines).
        if raw.trim().is_empty() {
            if seen_content && consecutive_blanks == 0 {
                out.push(Line::default());
                consecutive_blanks = 1;
            }
            i += 1;
            continue;
        }

        // 4. Markdown table: header row + separator row (+ 0..N body rows).
        if i + 1 < raw_lines.len()
            && looks_like_table_row(raw)
            && let Some(alignments) = parse_table_separator(raw_lines[i + 1].trim_end_matches('\r'))
        {
            seen_content = true;
            consecutive_blanks = 0;

            let header = split_table_cells(raw);
            let mut body_rows: Vec<Vec<String>> = Vec::new();
            let mut j = i + 2;
            while j < raw_lines.len() {
                let row_line = raw_lines[j].trim_end_matches('\r');
                if row_line.trim().is_empty() || !looks_like_table_row(row_line) {
                    break;
                }
                body_rows.push(split_table_cells(row_line));
                j += 1;
            }
            render_table(&header, &alignments, &body_rows, pal, ascii_only, &mut out);
            i = j;
            continue;
        }

        // 5. Horizontal rule (---, ***, ___).
        if is_horizontal_rule(raw) {
            seen_content = true;
            consecutive_blanks = 0;
            let ch = if ascii_only { "-" } else { "─" };
            out.push(Line::from(Span::styled(
                ch.repeat(rule_w),
                Style::default().fg(pal.border),
            )));
            i += 1;
            continue;
        }

        // 6. ATX Heading (# .. ######).
        if let Some((level, heading_text)) = parse_heading(raw) {
            if !seen_content {
                seen_content = true;
            } else if consecutive_blanks == 0 && !out.is_empty() {
                out.push(Line::default());
            }
            consecutive_blanks = 0;
            let style = match level {
                1 => Style::default()
                    .fg(pal.accent)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                2 => Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                3 => Style::default()
                    .fg(pal.highlight)
                    .add_modifier(Modifier::BOLD),
                _ => Style::default().add_modifier(Modifier::BOLD),
            };
            let spans = parse_inline(heading_text, style, pal, 0);
            out.push(Line::from(spans));
            i += 1;
            continue;
        }

        // 7. Blockquote (> ...).
        if let Some((depth, quote_body)) = parse_blockquote(raw) {
            seen_content = true;
            consecutive_blanks = 0;
            let bar = if ascii_only { "| " } else { "▎ " };
            let mut spans: Vec<Span<'static>> = Vec::new();
            spans.push(Span::styled(
                format!("  {}", bar.repeat(depth)),
                Style::default().fg(pal.accent),
            ));
            let base = Style::default()
                .fg(pal.muted)
                .add_modifier(Modifier::ITALIC);
            spans.extend(parse_inline(quote_body, base, pal, 0));
            out.push(Line::from(spans));
            i += 1;
            continue;
        }

        // 8. Unordered list item (-, *, +) and task list items (- [x], - [ ]).
        if let Some((indent_cols, rest)) = parse_unordered_list_item(raw) {
            seen_content = true;
            consecutive_blanks = 0;
            let level = indent_cols / 2;
            let pad = "  ".repeat(level + 1);
            let mut spans: Vec<Span<'static>> = Vec::new();

            if let Some((checked, task_text)) = parse_task_checkbox(rest) {
                let (marker, color) = if checked {
                    (if ascii_only { "[x] " } else { "✓ " }, pal.secondary)
                } else {
                    (if ascii_only { "[ ] " } else { "○ " }, pal.muted)
                };
                spans.push(Span::raw(pad));
                spans.push(Span::styled(marker.to_string(), Style::default().fg(color)));
                let body_style = if checked {
                    Style::default().fg(pal.muted)
                } else {
                    Style::default()
                };
                spans.extend(parse_inline(task_text, body_style, pal, 0));
            } else {
                let bullet = if ascii_only {
                    "- "
                } else if level == 0 {
                    "• "
                } else {
                    "◦ "
                };
                spans.push(Span::raw(pad));
                spans.push(Span::styled(
                    bullet.to_string(),
                    Style::default().fg(pal.accent),
                ));
                spans.extend(parse_inline(rest, Style::default(), pal, 0));
            }
            out.push(Line::from(spans));
            i += 1;
            continue;
        }

        // 9. Ordered list item (1. item / 1) item).
        if let Some((indent_cols, num_label, rest)) = parse_ordered_list_item(raw) {
            seen_content = true;
            consecutive_blanks = 0;
            let level = indent_cols / 2;
            let pad = "  ".repeat(level + 1);
            let mut spans: Vec<Span<'static>> = vec![
                Span::raw(pad),
                Span::styled(
                    format!("{num_label} "),
                    Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                ),
            ];
            spans.extend(parse_inline(rest, Style::default(), pal, 0));
            out.push(Line::from(spans));
            i += 1;
            continue;
        }

        // 10. Regular paragraph line.
        seen_content = true;
        consecutive_blanks = 0;
        let spans = parse_inline(raw, Style::default(), pal, 0);
        out.push(Line::from(spans));
        i += 1;
    }

    out
}

fn code_rule_line(
    lang: Option<&str>,
    rule_w: usize,
    pal: &ThemePalette,
    ascii_only: bool,
) -> Line<'static> {
    let ch = if ascii_only { "-" } else { "─" };
    match lang {
        Some(l) if !l.is_empty() => {
            let lead = ch.repeat(3);
            let label = format!(" {l} ");
            let used = 2 + 3 + label.width();
            let tail = ch.repeat(rule_w.saturating_sub(used).max(4));
            Line::from(vec![
                Span::raw("  "),
                Span::styled(lead, Style::default().fg(pal.border)),
                Span::styled(label, Style::default().fg(pal.accent)),
                Span::styled(tail, Style::default().fg(pal.border)),
            ])
        }
        _ => Line::from(vec![
            Span::raw("  "),
            Span::styled(
                ch.repeat(rule_w.saturating_sub(2).max(8)),
                Style::default().fg(pal.border),
            ),
        ]),
    }
}

pub(crate) fn parse_opening_fence(line: &str) -> Option<(char, usize, String)> {
    let trimmed = strip_up_to_3_spaces(line);
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }
    let rest = trimmed[count..].trim();
    // CommonMark: backtick info strings cannot contain backticks.
    if first == '`' && rest.contains('`') {
        return None;
    }
    let lang = rest.split_whitespace().next().unwrap_or("").to_string();
    Some((first, count, lang))
}

pub(crate) fn is_closing_fence(line: &str, fence_ch: char, min_len: usize) -> bool {
    let trimmed = strip_up_to_3_spaces(line);
    let count = trimmed.chars().take_while(|&c| c == fence_ch).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

fn strip_up_to_3_spaces(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut n = 0;
    while n < 3 && n < bytes.len() && bytes[n] == b' ' {
        n += 1;
    }
    &line[n..]
}

fn is_horizontal_rule(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.len() < 3 {
        return false;
    }
    let mut marker: Option<char> = None;
    let mut count = 0usize;
    for ch in trimmed.chars() {
        if ch == ' ' || ch == '\t' {
            continue;
        }
        if matches!(ch, '-' | '*' | '_') {
            match marker {
                None => {
                    marker = Some(ch);
                    count = 1;
                }
                Some(m) if m == ch => count += 1,
                Some(_) => return false,
            }
        } else {
            return false;
        }
    }
    count >= 3
}

fn parse_heading(line: &str) -> Option<(usize, &str)> {
    let trimmed = strip_up_to_3_spaces(line);
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let after = &trimmed[hashes..];
    if !after.is_empty() && !after.starts_with(' ') && !after.starts_with('\t') {
        return None;
    }
    let body = after.trim();
    // CommonMark: only strip a closing `#` sequence when preceded by space/tab (or filling the heading).
    let stripped = body.trim_end_matches('#');
    let text = if stripped.is_empty() {
        ""
    } else if stripped.len() < body.len() && (stripped.ends_with(' ') || stripped.ends_with('\t')) {
        stripped.trim_end()
    } else {
        body
    };
    Some((hashes, text))
}

fn parse_blockquote(line: &str) -> Option<(usize, &str)> {
    let mut rest = strip_up_to_3_spaces(line);
    let mut depth = 0usize;
    while let Some(after) = rest.strip_prefix('>') {
        depth += 1;
        rest = after.strip_prefix(' ').unwrap_or(after);
    }
    (depth > 0).then_some((depth, rest))
}

fn parse_unordered_list_item(line: &str) -> Option<(usize, &str)> {
    let indent = line.bytes().take_while(|&b| b == b' ').count();
    let rest = &line[indent..];
    let bytes = rest.as_bytes();
    if bytes.len() >= 2 && matches!(bytes[0], b'-' | b'*' | b'+') && bytes[1] == b' ' {
        Some((indent, &rest[2..]))
    } else {
        None
    }
}

fn parse_task_checkbox(rest: &str) -> Option<(bool, &str)> {
    if let Some(after) = rest
        .strip_prefix("[x] ")
        .or_else(|| rest.strip_prefix("[X] "))
    {
        Some((true, after))
    } else if let Some(after) = rest.strip_prefix("[ ] ") {
        Some((false, after))
    } else {
        None
    }
}

fn parse_ordered_list_item(line: &str) -> Option<(usize, &str, &str)> {
    let indent = line.bytes().take_while(|&b| b == b' ').count();
    let rest = &line[indent..];
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 || digits > 6 {
        return None;
    }
    let after_digits = &rest[digits..];
    let bytes = after_digits.as_bytes();
    if bytes.len() >= 2 && matches!(bytes[0], b'.' | b')') && bytes[1] == b' ' {
        Some((indent, &rest[..digits + 1], &after_digits[2..]))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColAlign {
    Left,
    Center,
    Right,
}

fn looks_like_table_row(line: &str) -> bool {
    let t = line.trim();
    if !t.contains('|') || t.starts_with("```") || t.starts_with("~~~") {
        return false;
    }
    let cells = split_table_cells(t);
    cells.len() >= 2 || (t.starts_with('|') && t.ends_with('|') && t.len() >= 2)
}

fn split_table_cells(line: &str) -> Vec<String> {
    let mut trimmed = line.trim();
    if let Some(s) = trimmed.strip_prefix('|') {
        trimmed = s;
    }
    if let Some(s) = trimmed.strip_suffix('|')
        && !s.ends_with('\\')
    {
        trimmed = s;
    }

    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_code = false;
    let mut chars = trimmed.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' && !in_code && chars.peek() == Some(&'|') {
            cur.push('|');
            chars.next();
            continue;
        }
        if ch == '`' {
            in_code = !in_code;
            cur.push(ch);
            continue;
        }
        if ch == '|' && !in_code {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

fn parse_table_separator(line: &str) -> Option<Vec<ColAlign>> {
    let t = line.trim();
    if !t.contains('|') || !t.contains('-') {
        return None;
    }
    let cells = split_table_cells(t);
    if cells.is_empty() || (cells.len() == 1 && !(t.starts_with('|') && t.ends_with('|'))) {
        return None;
    }
    let mut aligns = Vec::with_capacity(cells.len());
    for cell in cells {
        let c = cell.trim();
        if c.is_empty() {
            return None;
        }
        let left = c.starts_with(':');
        let right = c.ends_with(':');
        let core = c.trim_start_matches(':').trim_end_matches(':');
        if core.is_empty() || !core.chars().all(|ch| ch == '-') {
            return None;
        }
        aligns.push(match (left, right) {
            (true, true) => ColAlign::Center,
            (false, true) => ColAlign::Right,
            _ => ColAlign::Left,
        });
    }
    Some(aligns)
}

fn render_table(
    header: &[String],
    alignments: &[ColAlign],
    body_rows: &[Vec<String>],
    pal: &ThemePalette,
    ascii_only: bool,
    out: &mut Vec<Line<'static>>,
) {
    let col_count = header
        .len()
        .max(alignments.len())
        .max(body_rows.iter().map(Vec::len).max().unwrap_or(0));
    if col_count == 0 {
        return;
    }

    let header_style = Style::default().fg(pal.accent).add_modifier(Modifier::BOLD);
    let rendered_header: Vec<Vec<Span<'static>>> = (0..col_count)
        .map(|c| {
            let raw = header.get(c).map(String::as_str).unwrap_or("");
            parse_inline(raw, header_style, pal, 0)
        })
        .collect();
    let rendered_body: Vec<Vec<Vec<Span<'static>>>> = body_rows
        .iter()
        .map(|row| {
            (0..col_count)
                .map(|c| {
                    let raw = row.get(c).map(String::as_str).unwrap_or("");
                    parse_inline(raw, Style::default(), pal, 0)
                })
                .collect()
        })
        .collect();

    let mut widths = vec![3usize; col_count];
    for (c, cell) in rendered_header.iter().enumerate() {
        widths[c] = widths[c].max(spans_display_width(cell));
    }
    for row in &rendered_body {
        for (c, cell) in row.iter().enumerate() {
            widths[c] = widths[c].max(spans_display_width(cell));
        }
    }

    let sep_cell = if ascii_only { " | " } else { " │ " };
    let h_bar = if ascii_only { "-" } else { "─" };
    let cross = if ascii_only { "-+-" } else { "─┼─" };

    // Header row.
    out.push(build_table_line(
        &rendered_header,
        &widths,
        alignments,
        sep_cell,
        pal.border,
    ));

    // Separator row.
    let mut sep_str = String::from("  ");
    for (c, &w) in widths.iter().enumerate() {
        if c > 0 {
            sep_str.push_str(cross);
        }
        sep_str.push_str(&h_bar.repeat(w));
    }
    out.push(Line::from(Span::styled(
        sep_str,
        Style::default().fg(pal.border),
    )));

    // Body rows.
    for row in &rendered_body {
        out.push(build_table_line(
            row, &widths, alignments, sep_cell, pal.border,
        ));
    }
}

fn build_table_line(
    cells: &[Vec<Span<'static>>],
    widths: &[usize],
    alignments: &[ColAlign],
    sep: &str,
    border_color: ratatui::style::Color,
) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = vec![Span::raw("  ")];
    for (c, cell) in cells.iter().enumerate() {
        if c > 0 {
            spans.push(Span::styled(
                sep.to_string(),
                Style::default().fg(border_color),
            ));
        }
        let w = widths[c];
        let cell_w = spans_display_width(cell);
        let pad = w.saturating_sub(cell_w);
        let align = alignments.get(c).copied().unwrap_or(ColAlign::Left);
        let (left_pad, right_pad) = match align {
            ColAlign::Left => (0, pad),
            ColAlign::Right => (pad, 0),
            ColAlign::Center => (pad / 2, pad - pad / 2),
        };
        if left_pad > 0 {
            spans.push(Span::raw(" ".repeat(left_pad)));
        }
        spans.extend(cell.iter().cloned());
        if right_pad > 0 {
            spans.push(Span::raw(" ".repeat(right_pad)));
        }
    }
    Line::from(spans)
}

fn spans_display_width(spans: &[Span<'_>]) -> usize {
    spans.iter().map(|s| s.content.as_ref().width()).sum()
}

/// Parses inline Markdown spans (inline code, bold, italic, strikethrough, links,
/// backslash escapes) safely on UTF-8 boundaries.
pub fn parse_inline(
    input: &str,
    base_style: Style,
    pal: &ThemePalette,
    depth: u8,
) -> Vec<Span<'static>> {
    if input.is_empty() {
        return Vec::new();
    }
    if depth >= 4 {
        return vec![Span::styled(input.to_string(), base_style)];
    }

    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut plain = String::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;

    let flush_plain = |plain: &mut String, spans: &mut Vec<Span<'static>>| {
        if !plain.is_empty() {
            spans.push(Span::styled(std::mem::take(plain), base_style));
        }
    };

    while i < bytes.len() {
        let b = bytes[i];

        // 1. Backslash escape for ASCII punctuation.
        if b == b'\\' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_punctuation() {
            plain.push(bytes[i + 1] as char);
            i += 2;
            continue;
        }

        // 2. Inline code (`...` or ``...``).
        if b == b'`' {
            let tick_len = bytes[i..].iter().take_while(|&&c| c == b'`').count();
            if let Some(close_rel) = find_closing_ticks(&input[i + tick_len..], tick_len) {
                flush_plain(&mut plain, &mut spans);
                let mut code = &input[i + tick_len..i + tick_len + close_rel];
                if code.len() >= 2
                    && code.starts_with(' ')
                    && code.ends_with(' ')
                    && code.chars().any(|c| c != ' ')
                {
                    code = &code[1..code.len() - 1];
                }
                spans.push(Span::styled(
                    code.to_string(),
                    Style::default().fg(pal.highlight),
                ));
                i += tick_len + close_rel + tick_len;
                continue;
            }
            // Unclosed backtick run: emit literally.
            plain.push_str(&input[i..i + tick_len]);
            i += tick_len;
            continue;
        }

        // 3. Markdown image `![alt](url)` or link `[label](url)`.
        if (b == b'[' || (b == b'!' && i + 1 < bytes.len() && bytes[i + 1] == b'['))
            && let Some((is_image, label, url, consumed)) = parse_link_or_image(&input[i..])
        {
            flush_plain(&mut plain, &mut spans);
            if is_image {
                let tag = if label.is_empty() {
                    format!("[image: {url}]")
                } else {
                    format!("[image: {label}]")
                };
                spans.push(Span::styled(
                    tag,
                    Style::default()
                        .fg(pal.muted)
                        .add_modifier(Modifier::ITALIC),
                ));
            } else {
                let link_style = base_style.fg(pal.accent).add_modifier(Modifier::UNDERLINED);
                spans.extend(parse_inline(label, link_style, pal, depth + 1));
                if !url.is_empty() && url != label {
                    spans.push(Span::styled(
                        format!(" ({url})"),
                        Style::default().fg(pal.muted),
                    ));
                }
            }
            i += consumed;
            continue;
        }

        // 4. Strikethrough `~~...~~`.
        if b == b'~'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'~'
            && let Some((inner, end_idx)) = find_delimited(&input[i + 2..], "~~", false)
        {
            flush_plain(&mut plain, &mut spans);
            let strike_style = base_style.fg(pal.muted).add_modifier(Modifier::CROSSED_OUT);
            spans.extend(parse_inline(inner, strike_style, pal, depth + 1));
            i = i + 2 + end_idx;
            continue;
        }

        // 5. Bold + Italic `***...***` or `___...___`.
        if (b == b'*' || b == b'_') && i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b
        {
            let delim = if b == b'*' { "***" } else { "___" };
            let word_bound = b == b'_';
            let prev_ok = !word_bound || prev_char_is_word_boundary(input, i);
            if prev_ok
                && let Some((inner, end_idx)) = find_delimited(&input[i + 3..], delim, word_bound)
            {
                flush_plain(&mut plain, &mut spans);
                let bi_style = base_style.add_modifier(Modifier::BOLD | Modifier::ITALIC);
                spans.extend(parse_inline(inner, bi_style, pal, depth + 1));
                i = i + 3 + end_idx;
                continue;
            }
        }

        // 6. Bold `**...**` or `__...__`.
        if (b == b'*' || b == b'_') && i + 1 < bytes.len() && bytes[i + 1] == b {
            let delim = if b == b'*' { "**" } else { "__" };
            let word_bound = b == b'_';
            let prev_ok = !word_bound || prev_char_is_word_boundary(input, i);
            if prev_ok
                && let Some((inner, end_idx)) = find_delimited(&input[i + 2..], delim, word_bound)
            {
                flush_plain(&mut plain, &mut spans);
                let bold_style = base_style.add_modifier(Modifier::BOLD);
                spans.extend(parse_inline(inner, bold_style, pal, depth + 1));
                i = i + 2 + end_idx;
                continue;
            }
        }

        // 7. Italic `*...*` or `_..._`.
        if b == b'*' || b == b'_' {
            let delim = if b == b'*' { "*" } else { "_" };
            let word_bound = b == b'_';
            let prev_ok = !word_bound || prev_char_is_word_boundary(input, i);
            if prev_ok
                && let Some((inner, end_idx)) = find_delimited(&input[i + 1..], delim, word_bound)
            {
                flush_plain(&mut plain, &mut spans);
                let italic_style = base_style.add_modifier(Modifier::ITALIC);
                spans.extend(parse_inline(inner, italic_style, pal, depth + 1));
                i = i + 1 + end_idx;
                continue;
            }
        }

        // Regular UTF-8 character.
        let ch = input[i..].chars().next().unwrap();
        plain.push(ch);
        i += ch.len_utf8();
    }

    flush_plain(&mut plain, &mut spans);
    spans
}

fn prev_char_is_word_boundary(full: &str, idx: usize) -> bool {
    match full[..idx].chars().next_back() {
        None => true,
        Some(ch) => !ch.is_alphanumeric(),
    }
}

fn next_char_is_word_boundary(rest: &str, idx: usize) -> bool {
    match rest[idx..].chars().next() {
        None => true,
        Some(ch) => !ch.is_alphanumeric(),
    }
}

fn find_closing_ticks(rest: &str, tick_len: usize) -> Option<usize> {
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&c| c == b'`').count();
            if run == tick_len {
                return Some(i);
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

/// Finds a closing delimiter inside `rest` (the slice immediately after the
/// opening delimiter), respecting inline code spans, backslash escapes,
/// whitespace-flanking rules, and optional word boundaries for `_`.
/// Returns `(inner_slice, bytes_consumed_including_closing_delim)`.
fn find_delimited<'a>(
    rest: &'a str,
    delim: &str,
    require_word_boundary: bool,
) -> Option<(&'a str, usize)> {
    // Opening delimiter must not be immediately followed by whitespace or itself.
    let first_ch = rest.chars().next()?;
    if first_ch.is_whitespace() || rest.starts_with(delim) {
        return None;
    }

    let d_bytes = delim.as_bytes();
    let d_len = d_bytes.len();
    let d_byte = d_bytes[0];
    let bytes = rest.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        // Skip escaped punctuation.
        if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_punctuation() {
            i += 2;
            continue;
        }
        // Skip inline code spans so `*` inside `` `a * b` `` does not close emphasis.
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&c| c == b'`').count();
            if let Some(close_rel) = find_closing_ticks(&rest[i + run..], run) {
                i += run + close_rel + run;
                continue;
            }
            i += run;
            continue;
        }

        if bytes[i] == d_byte && rest[i..].starts_with(delim) {
            let run = bytes[i..].iter().take_while(|&&c| c == d_byte).count();
            if d_len == 1 && run >= 2 {
                // Skip past `**` (e.g. bold inside italic) so `*foo **bar** baz*` matches outer `*`.
                i += run;
                continue;
            }
            // When closing `**` against `***` (e.g. `**bold *and italic***`), match the
            // rightmost `d_len` delimiters so the inner `*...*` stays paired.
            let close_start = if d_len == 2 && run > d_len {
                i + run - d_len
            } else {
                i
            };
            let inner = &rest[..close_start];
            let prev_ok = inner
                .chars()
                .next_back()
                .is_some_and(|c| !c.is_whitespace());
            let after_idx = close_start + d_len;
            let next_ok = !require_word_boundary || next_char_is_word_boundary(rest, after_idx);
            if prev_ok && next_ok && !inner.is_empty() {
                return Some((inner, after_idx));
            }
            i += run.max(1);
            continue;
        }

        let ch = rest[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    None
}

fn parse_link_or_image(rest: &str) -> Option<(bool, &str, &str, usize)> {
    let (is_image, start) = if rest.starts_with("![") {
        (true, 2usize)
    } else if rest.starts_with('[') {
        (false, 1usize)
    } else {
        return None;
    };

    let bytes = rest.as_bytes();
    let mut i = start;
    let mut bracket_depth = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b'[' {
            bracket_depth += 1;
        } else if bytes[i] == b']' {
            bracket_depth -= 1;
            if bracket_depth == 0 {
                break;
            }
        }
        i += 1;
    }
    if bracket_depth != 0 || i + 1 >= bytes.len() || bytes[i + 1] != b'(' {
        return None;
    }
    let label = &rest[start..i];
    let url_start = i + 2;
    let mut j = url_start;
    let mut paren_depth = 1usize;
    while j < bytes.len() {
        if bytes[j] == b'\\' && j + 1 < bytes.len() {
            j += 2;
            continue;
        }
        if bytes[j] == b'(' {
            paren_depth += 1;
        } else if bytes[j] == b')' {
            paren_depth -= 1;
            if paren_depth == 0 {
                break;
            }
        }
        j += 1;
    }
    if paren_depth != 0 {
        return None;
    }
    let url = rest[url_start..j].trim();
    Some((is_image, label, url, j + 1))
}

/// Lightweight, allocation-minimal syntax coloring for fenced code lines.
/// Indents every line with 2 spaces and zero border characters so mouse drag
/// copies clean, directly pasteable code.
fn highlight_code_line(line: &str, lang: &str, pal: &ThemePalette) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = vec![Span::raw("  ")];
    if line.is_empty() {
        return Line::from(spans);
    }

    let lang_lc = lang.to_ascii_lowercase();
    let hash_comments = matches!(
        lang_lc.as_str(),
        "py" | "python"
            | "sh"
            | "bash"
            | "zsh"
            | "shell"
            | "toml"
            | "yaml"
            | "yml"
            | "rb"
            | "ruby"
            | "r"
            | "dockerfile"
            | "makefile"
    );
    let slash_comments = matches!(
        lang_lc.as_str(),
        "" | "rs"
            | "rust"
            | "js"
            | "jsx"
            | "ts"
            | "tsx"
            | "go"
            | "c"
            | "h"
            | "cpp"
            | "cc"
            | "hpp"
            | "java"
            | "kt"
            | "kotlin"
            | "swift"
            | "cs"
            | "csharp"
            | "jsonc"
            | "zig"
    );
    let dash_comments = matches!(lang_lc.as_str(), "sql" | "lua" | "hs" | "haskell");

    let comment_style = Style::default()
        .fg(pal.muted)
        .add_modifier(Modifier::ITALIC);
    let string_style = Style::default().fg(pal.secondary);
    let keyword_style = Style::default().fg(pal.accent);
    let number_style = Style::default().fg(pal.highlight);
    let base_style = Style::default();

    let bytes = line.as_bytes();
    let mut buf = String::new();
    let mut i = 0usize;

    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), base_style));
        }
    };

    while i < bytes.len() {
        // Line comments.
        if (slash_comments && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/')
            || (dash_comments && i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-')
            || (hash_comments && bytes[i] == b'#')
        {
            flush(&mut buf, &mut spans);
            spans.push(Span::styled(line[i..].to_string(), comment_style));
            return Line::from(spans);
        }

        // Double-quoted strings (and single-quoted strings outside Rust where `'a` is a lifetime).
        let is_single_string = bytes[i] == b'\''
            && !matches!(lang_lc.as_str(), "rs" | "rust")
            && bytes[i + 1..].contains(&b'\'');
        if bytes[i] == b'"' || is_single_string {
            let quote = bytes[i];
            flush(&mut buf, &mut spans);
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    if let Some(escaped) = line[i..].chars().next() {
                        i += escaped.len_utf8();
                    }
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                let ch = line[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
            spans.push(Span::styled(line[start..i].to_string(), string_style));
            continue;
        }

        // Identifiers & keywords.
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &line[start..i];
            if is_code_keyword(word) {
                flush(&mut buf, &mut spans);
                spans.push(Span::styled(word.to_string(), keyword_style));
            } else {
                buf.push_str(word);
            }
            continue;
        }

        // Numeric literals (not immediately following an identifier char).
        if bytes[i].is_ascii_digit()
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            flush(&mut buf, &mut spans);
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_hexdigit()
                    || matches!(bytes[i], b'.' | b'_' | b'x' | b'X' | b'b' | b'o'))
            {
                i += 1;
            }
            spans.push(Span::styled(line[start..i].to_string(), number_style));
            continue;
        }

        let ch = line[i..].chars().next().unwrap();
        buf.push(ch);
        i += ch.len_utf8();
    }

    flush(&mut buf, &mut spans);
    Line::from(spans)
}

fn is_code_keyword(word: &str) -> bool {
    matches!(
        word,
        "fn" | "let"
            | "mut"
            | "pub"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "match"
            | "if"
            | "else"
            | "for"
            | "while"
            | "loop"
            | "in"
            | "return"
            | "break"
            | "continue"
            | "async"
            | "await"
            | "use"
            | "mod"
            | "const"
            | "static"
            | "type"
            | "where"
            | "ref"
            | "move"
            | "unsafe"
            | "extern"
            | "crate"
            | "def"
            | "class"
            | "import"
            | "from"
            | "as"
            | "try"
            | "except"
            | "finally"
            | "with"
            | "yield"
            | "lambda"
            | "pass"
            | "raise"
            | "function"
            | "var"
            | "export"
            | "default"
            | "interface"
            | "extends"
            | "implements"
            | "new"
            | "throw"
            | "catch"
            | "switch"
            | "case"
            | "package"
            | "func"
            | "go"
            | "defer"
            | "chan"
            | "select"
            | "true"
            | "false"
            | "null"
            | "nil"
            | "None"
            | "Some"
            | "Ok"
            | "Err"
            | "self"
            | "Self"
            | "this"
            | "super"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_core::config::ThemeName;

    fn line_text(line: &Line<'_>) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    #[test]
    fn bold_with_curly_apostrophe_strips_asterisks_and_applies_bold() {
        let pal = ThemePalette::for_theme(ThemeName::Capy);
        let lines = render_markdown(
            "**The inputs aren\u{2019}t logged, only the outcomes.**",
            &pal,
            false,
            80,
        );
        assert_eq!(lines.len(), 1);
        assert_eq!(
            line_text(&lines[0]),
            "The inputs aren\u{2019}t logged, only the outcomes."
        );
        assert!(!line_text(&lines[0]).contains("**"));
        assert!(
            lines[0]
                .spans
                .iter()
                .all(|s| s.style.add_modifier.contains(Modifier::BOLD))
        );
    }

    #[test]
    fn inline_code_italic_strike_links_and_snake_case_preserve_semantics() {
        let pal = ThemePalette::for_theme(ThemeName::TokyoNight);
        let input = "Use `my_func_name` with *italic*, ~~old~~, snake_case_var, and [docs](https://example.com/a_b).";
        let lines = render_markdown(input, &pal, false, 100);
        let plain = line_text(&lines[0]);
        assert_eq!(
            plain,
            "Use my_func_name with italic, old, snake_case_var, and docs (https://example.com/a_b)."
        );
        assert!(
            lines[0]
                .spans
                .iter()
                .any(|s| s.content == "my_func_name" && s.style.fg == Some(pal.highlight))
        );
        assert!(
            lines[0]
                .spans
                .iter()
                .any(|s| s.content == "italic" && s.style.add_modifier.contains(Modifier::ITALIC))
        );
        assert!(lines[0].spans.iter().any(|s| {
            s.content == "old" && s.style.add_modifier.contains(Modifier::CROSSED_OUT)
        }));
        assert!(
            lines[0]
                .spans
                .iter()
                .any(|s| s.content == "docs" && s.style.add_modifier.contains(Modifier::UNDERLINED))
        );
    }

    #[test]
    fn headings_lists_blockquotes_rules_and_code_blocks_render_cleanly() {
        let pal = ThemePalette::for_theme(ThemeName::Capy);
        let md = "\
## Summary
- **First** item
- [x] Done task
- [ ] Open task
1. Step one

> Quoted *note*

---

```rust
fn main() {
    let x = 42; // answer
}
```";
        let lines = render_markdown(md, &pal, false, 80);
        let joined: String = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(joined.contains("Summary"));
        assert!(!joined.contains("## Summary"));
        assert!(!joined.contains("**First**"));
        assert!(joined.contains("• First item"));
        assert!(joined.contains("✓ Done task"));
        assert!(joined.contains("○ Open task"));
        assert!(joined.contains("1. Step one"));
        assert!(joined.contains("▎ Quoted note"));
        assert!(joined.contains("─── rust ───"));
        // Code lines must not contain vertical border glyphs so mouse copy is clean.
        assert!(joined.contains("  fn main() {"));
        assert!(joined.contains("      let x = 42; // answer"));
        assert!(!joined.contains("```"));
    }

    #[test]
    fn markdown_table_aligns_columns_even_with_inline_formatting() {
        let pal = ThemePalette::for_theme(ThemeName::Capy);
        let md = "\
| Tool | Status |
| :--- | ---: |
| `read_file` | **ok** |
| `edit_file` | done |";
        let lines = render_markdown(md, &pal, false, 80);
        assert_eq!(lines.len(), 4);
        assert_eq!(line_text(&lines[0]), "  Tool      │ Status");
        assert_eq!(line_text(&lines[1]), "  ──────────┼───────");
        assert_eq!(line_text(&lines[2]), "  read_file │     ok");
        assert_eq!(line_text(&lines[3]), "  edit_file │   done");
    }

    #[test]
    fn streaming_unclosed_markdown_never_panics_and_ascii_stays_7bit() {
        let pal = ThemePalette::for_theme(ThemeName::Capy);
        let partial = "## Heading\n- item with **unclosed bold and `unclosed code\n> quote\n```python\n# comment\nx = 1";
        let lines = render_markdown(partial, &pal, true, 60);
        let joined: String = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(joined.is_ascii(), "expected pure ASCII:\n{joined}");
        assert!(joined.contains("--- python ---"));
        assert!(joined.contains("  # comment"));
    }

    #[test]
    fn edge_cases_utf8_backslash_csharp_heading_pipe_before_rule_and_nested_emphasis() {
        let pal = ThemePalette::for_theme(ThemeName::Capy);

        // 1. Backslash + multi-byte UTF-8 inside a code string must never panic.
        let code_utf8 = "```rust\nlet s = \"a\\—b\\é\";\n```";
        let lines = render_markdown(code_utf8, &pal, false, 80);
        let joined: String = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(joined.contains("a\\—b\\é"), "{joined}");

        // 2. Trailing `#` in `## Migrating from C#` must stay intact; spaced closing `##` still strips.
        let h_lines = render_markdown("## Migrating from C#\n## Title ##", &pal, false, 80);
        let h_text: Vec<String> = h_lines.iter().map(line_text).collect();
        assert_eq!(h_text[0], "Migrating from C#");
        assert_eq!(h_text.last().unwrap(), "Title");

        // 3. Prose containing `|` followed by `---` must render as paragraph + rule, not a table.
        let pipe_rule = render_markdown("Run `foo | bar`\n---", &pal, false, 40);
        assert_eq!(pipe_rule.len(), 2);
        assert_eq!(line_text(&pipe_rule[0]), "Run foo | bar");
        assert!(line_text(&pipe_rule[1]).starts_with("───"));

        // 4. Bold ending in italic `**bold *and italic***` must not leak `*`.
        let nested = render_markdown("**bold *and italic***", &pal, false, 80);
        assert_eq!(line_text(&nested[0]), "bold and italic");
        assert!(nested[0].spans.iter().any(|s| {
            s.content == "and italic"
                && s.style
                    .add_modifier
                    .contains(Modifier::BOLD | Modifier::ITALIC)
        }));
    }
}
