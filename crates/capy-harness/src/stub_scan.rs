use crate::HarnessError;
use regex::Regex;

/// One stub-pattern match detected on an added (`+`) line of a unified diff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StubMatch {
    pub file: String,
    pub line: usize,
    pub pattern: String,
    pub snippet: String,
}

/// Compiles regex patterns from `.capy/verify.toml` (`stub_patterns`).
pub fn compile_stub_patterns(patterns: &[String]) -> Result<Vec<(String, Regex)>, HarnessError> {
    let mut compiled = Vec::with_capacity(patterns.len());
    for raw in patterns {
        if raw.trim().is_empty() {
            return Err(HarnessError::Validation(
                "stub_patterns entries must not be empty".into(),
            ));
        }
        let re = Regex::new(raw).map_err(|e| {
            HarnessError::Validation(format!("invalid stub_patterns regex `{raw}`: {e}"))
        })?;
        compiled.push((raw.clone(), re));
    }
    Ok(compiled)
}

/// Scans only **added lines** (`+`) in a unified git diff against `patterns`.
///
/// - Ignores removed lines (`-`) and context lines (` `).
/// - Ignores pure comment lines (`//`, `/*`, `*`, `#`, `--`) unless the pattern
///   itself explicitly targets a comment (such as Python's `pass # TODO`).
pub fn stub_scan(diff: &str, patterns: &[(String, Regex)]) -> Vec<StubMatch> {
    if patterns.is_empty() || diff.is_empty() {
        return Vec::new();
    }

    let mut matches = Vec::new();
    let mut current_file = String::from("<unknown>");
    let mut current_line: usize = 0;

    for raw_line in diff.lines() {
        if let Some(rest) = raw_line.strip_prefix("+++ ") {
            let trimmed = rest.trim();
            if trimmed == "/dev/null" {
                current_file = String::from("/dev/null");
            } else {
                current_file = trimmed
                    .strip_prefix("b/")
                    .unwrap_or(trimmed)
                    .trim_matches('"')
                    .to_string();
            }
            continue;
        }
        if raw_line.starts_with("@@ ") {
            if let Some(new_start) = parse_hunk_new_start(raw_line) {
                current_line = new_start;
            }
            continue;
        }
        if raw_line.starts_with("--- ")
            || raw_line.starts_with("diff --git ")
            || raw_line.starts_with("index ")
            || raw_line.starts_with("\\ No newline")
        {
            continue;
        }

        if let Some(added) = raw_line.strip_prefix('+') {
            let line_no = current_line.max(1);
            current_line = current_line.saturating_add(1);

            if current_file == "/dev/null" {
                continue;
            }
            let trimmed = added.trim_start();
            let pure_comment = is_pure_comment_line(trimmed);

            for (pat_str, re) in patterns {
                if pure_comment && !pattern_targets_comment(pat_str) {
                    continue;
                }
                if re.is_match(added) {
                    matches.push(StubMatch {
                        file: current_file.clone(),
                        line: line_no,
                        pattern: pat_str.clone(),
                        snippet: truncate_snippet(trimmed, 160),
                    });
                    break;
                }
            }
        } else if raw_line.starts_with(' ') {
            current_line = current_line.saturating_add(1);
        }
        // Removed lines (`-`) do not advance new-file line numbers and are ignored.
    }

    matches
}

/// Renders detected stub matches as a red-flag section for the Evaluator prompt.
pub fn format_stub_warnings(matches: &[StubMatch]) -> String {
    if matches.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "## ⚠ AUTOMATIC STUB DETECTION RED FLAGS ({} match(es))\n\
         The harness detected potential stub/unimplemented code on added diff lines.\n\
         Inspect every match below carefully — unless it is genuinely unreachable doc/test fixture text, \
         you MUST fail the corresponding criterion in `grade_sprint`:\n",
        matches.len()
    );
    for m in matches {
        out.push_str(&format!(
            "- `{}:{}` matched `{}`: `{}`\n",
            m.file, m.line, m.pattern, m.snippet
        ));
    }
    out
}

fn parse_hunk_new_start(hunk_header: &str) -> Option<usize> {
    // Format: @@ -old_start,old_len +new_start,new_len @@
    let plus_pos = hunk_header.find('+')?;
    let after_plus = &hunk_header[plus_pos + 1..];
    let digits: String = after_plus
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<usize>().ok()
}

fn is_pure_comment_line(trimmed: &str) -> bool {
    trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || trimmed.starts_with('#')
        || trimmed.starts_with("--")
}

fn pattern_targets_comment(pattern: &str) -> bool {
    pattern.contains('#') || pattern.contains("//")
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let short: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{short}…")
    } else {
        short
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::DetectedLanguage;
    use tempfile::TempDir;

    #[test]
    fn catches_added_stubs_across_rust_python_go_and_ts_while_ignoring_removals_and_comments() {
        let dir = TempDir::new().unwrap();

        // Rust
        let rust_cfg = DetectedLanguage::Rust.default_verify_config(dir.path());
        let rust_pats = compile_stub_patterns(&rust_cfg.stub_patterns).unwrap();
        let rust_diff = "\
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,4 +1,7 @@
-// old note
-pub fn old() { todo!(); }
+// mentioning todo!() in a comment should be ignored
+pub fn real_work() -> i32 {
+    unimplemented!()
+}
+pub fn other() { panic!(\"not implemented yet\"); }
";
        let hits = stub_scan(rust_diff, &rust_pats);
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert_eq!(hits[0].file, "src/lib.rs");
        assert_eq!(hits[0].line, 3);
        assert!(hits[0].snippet.contains("unimplemented!()"));
        assert_eq!(hits[1].line, 5);
        assert!(hits[1].snippet.contains("not implemented"));

        // Python (including `pass # TODO` vs plain `# raise NotImplementedError` comment)
        let py_cfg = DetectedLanguage::Python.default_verify_config(dir.path());
        let py_pats = compile_stub_patterns(&py_cfg.stub_patterns).unwrap();
        let py_diff = "\
diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,2 +1,6 @@
-# raise NotImplementedError
+# comment mentioning NotImplementedError
+def handle():
+    raise NotImplementedError('later')
+def noop():
+    pass # TODO finish
";
        let py_hits = stub_scan(py_diff, &py_pats);
        assert_eq!(py_hits.len(), 2, "{py_hits:?}");
        assert_eq!(py_hits[0].line, 3);
        assert_eq!(py_hits[1].line, 5);

        // Go
        let go_cfg = DetectedLanguage::Go.default_verify_config(dir.path());
        let go_pats = compile_stub_patterns(&go_cfg.stub_patterns).unwrap();
        let go_diff = "\
diff --git a/main.go b/main.go
--- a/main.go
+++ b/main.go
@@ -1,1 +1,4 @@
+// panic(\"TODO\") in comment is ignored
+func run() {
+    panic(\"TODO: wire handler\")
+}
";
        let go_hits = stub_scan(go_diff, &go_pats);
        assert_eq!(go_hits.len(), 1, "{go_hits:?}");
        assert_eq!(go_hits[0].file, "main.go");
        assert_eq!(go_hits[0].line, 3);

        // Node / TypeScript
        let node_cfg = DetectedLanguage::Node.default_verify_config(dir.path());
        let node_pats = compile_stub_patterns(&node_cfg.stub_patterns).unwrap();
        let ts_diff = "\
diff --git a/src/index.ts b/src/index.ts
--- a/src/index.ts
+++ b/src/index.ts
@@ -1,1 +1,3 @@
+export function parse() {
+  throw new Error('not implemented');
+}
";
        let ts_hits = stub_scan(ts_diff, &node_pats);
        assert_eq!(ts_hits.len(), 1, "{ts_hits:?}");
        assert_eq!(ts_hits[0].file, "src/index.ts");
        assert_eq!(ts_hits[0].line, 2);

        let warning = format_stub_warnings(&ts_hits);
        assert!(warning.contains("src/index.ts:2"), "{warning}");
    }
}
