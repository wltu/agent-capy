use crate::diff::{HunkLine, parse_hunks};

pub fn apply_unified_diff(original: &str, patch: &str) -> Result<String, String> {
    let hunks = parse_hunks(patch)?;
    let mut lines: Vec<String> = original.lines().map(str::to_string).collect();

    for hunk in &hunks {
        // BUG: ignores cumulative offset from previous hunks and doesn't verify context strictly
        let idx = hunk.old_start.saturating_sub(1);
        let mut replacement = Vec::new();
        let mut consumed = 0usize;
        for hl in &hunk.lines {
            match hl {
                HunkLine::Context(s) => {
                    replacement.push(s.clone());
                    consumed += 1;
                }
                HunkLine::Add(s) => replacement.push(s.clone()),
                HunkLine::Remove(_) => consumed += 1,
            }
        }
        lines.splice(idx..idx + consumed, replacement);
    }

    let mut out = lines.join("\n");
    if original.ends_with('\n') && !out.is_empty() {
        out.push('\n');
    }
    Ok(out)
}
