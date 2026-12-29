#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HunkLine {
    Context(String),
    Add(String),
    Remove(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hunk {
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub lines: Vec<HunkLine>,
}

pub fn parse_hunks(patch: &str) -> Result<Vec<Hunk>, String> {
    let mut hunks = Vec::new();
    let mut cur: Option<Hunk> = None;

    for raw in patch.lines() {
        if raw.starts_with("--- ") || raw.starts_with("+++ ") {
            continue;
        }
        if raw.starts_with("@@ ") {
            if let Some(h) = cur.take() {
                hunks.push(h);
            }
            let (os, oc, ns, nc) = parse_header(raw)?;
            cur = Some(Hunk {
                old_start: os,
                old_count: oc,
                new_start: ns,
                new_count: nc,
                lines: Vec::new(),
            });
            continue;
        }
        if let Some(h) = cur.as_mut() {
            if let Some(rest) = raw.strip_prefix(' ') {
                h.lines.push(HunkLine::Context(rest.to_string()));
            } else if let Some(rest) = raw.strip_prefix('+') {
                h.lines.push(HunkLine::Add(rest.to_string()));
            } else if let Some(rest) = raw.strip_prefix('-') {
                h.lines.push(HunkLine::Remove(rest.to_string()));
            }
        }
    }
    if let Some(h) = cur {
        hunks.push(h);
    }
    Ok(hunks)
}

fn parse_header(line: &str) -> Result<(usize, usize, usize, usize), String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 4 {
        return Err(format!("bad hunk header: {line}"));
    }
    let (os, oc) = parse_range(parts[1].trim_start_matches('-'))?;
    let (ns, nc) = parse_range(parts[2].trim_start_matches('+'))?;
    Ok((os, oc, ns, nc))
}

fn parse_range(raw: &str) -> Result<(usize, usize), String> {
    let (s, c) = raw.split_once(',').ok_or_else(|| format!("bad range: {raw}"))?;
    Ok((
        s.parse().map_err(|_| format!("bad start: {s}"))?,
        c.parse().map_err(|_| format!("bad count: {c}"))?,
    ))
}
