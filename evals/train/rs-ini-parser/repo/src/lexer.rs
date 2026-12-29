pub fn strip_comment(line: &str) -> &str {
    let mut end = line.len();
    for (idx, ch) in line.char_indices() {
        if ch == '#' || ch == ';' {
            end = idx;
            break;
        }
    }
    line[..end].trim()
}

pub fn parse_value(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        Ok(trimmed[1..trimmed.len() - 1].to_string())
    } else {
        Ok(trimmed.to_string())
    }
}
