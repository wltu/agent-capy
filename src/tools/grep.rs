use super::{READ_LIMIT, Tool, ToolFuture, Typed, TypedTool, resolve_in_project, walk_files};
use anyhow::Context;
use globset::GlobMatcher;
use regex::Regex;
use schemars::JsonSchema;
use serde::Deserialize;
use std::ops::ControlFlow;
use std::path::Path;

const MAX_MATCHES: usize = 100;
const MAX_LINE_BYTES: usize = 250;
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

pub struct GrepTool;

impl GrepTool {
    pub fn boxed() -> Box<dyn Tool> {
        Box::new(Typed::new(
            "grep",
            format!(
                "Search file contents in the project using a Rust regular expression. \
                 Returns matching lines as `path:line:text` with 1-based line numbers \
                 matching `read_file` (sorted deterministically). `path` can be a file or \
                 a directory (default `.`). Respects `.gitignore`, skips `.git/`, binary \
                 files, and files over {} MB. Stops at {MAX_MATCHES} matches or {} KB \
                 (truncating lines over {MAX_LINE_BYTES} bytes).",
                MAX_FILE_BYTES / (1024 * 1024),
                READ_LIMIT / 1000,
            ),
            GrepTool,
        ))
    }
}

impl TypedTool for GrepTool {
    type Input = GrepArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            anyhow::ensure!(
                !input.pattern.trim().is_empty(),
                "grep needs a non-empty pattern"
            );

            let raw_path = input.path.as_deref().unwrap_or(".");
            let (start, root) = resolve_in_project(raw_path).await?;
            anyhow::ensure!(
                start.is_file() || start.is_dir(),
                "{raw_path} is not a file or directory"
            );

            let pattern = input.pattern;
            let glob = input.glob;
            tokio::task::spawn_blocking(move || grep_in(&root, &start, &pattern, glob.as_deref()))
                .await?
        })
    }

    // Reading never asks for approval.
    fn preview(&self, _: &Self::Input) -> anyhow::Result<Option<String>> {
        Ok(None)
    }
}

fn grep_in(
    root: &Path,
    start: &Path,
    pattern: &str,
    glob_pat: Option<&str>,
) -> anyhow::Result<String> {
    anyhow::ensure!(!pattern.trim().is_empty(), "grep needs a non-empty pattern");

    let regex =
        Regex::new(pattern).with_context(|| format!("invalid regex pattern `{pattern}`"))?;
    let glob_filter = glob_pat
        .map(|pat| -> anyhow::Result<(GlobMatcher, bool)> {
            Ok((super::glob::compile_glob(pat)?, !pat.contains('/')))
        })
        .transpose()?;

    let mut out = String::new();
    let mut count = 0;
    let truncated = if start.is_file() {
        if matches_glob(glob_filter.as_ref(), root, start) {
            let rel_str = start
                .strip_prefix(root)
                .unwrap_or(start)
                .to_str()
                .context("path is not valid UTF-8")?;
            let text = read_searchable(start, rel_str)?;
            search_text(&regex, rel_str, &text, &mut out, &mut count).is_break()
        } else {
            false
        }
    } else {
        walk_files(start)
            .filter(|p| matches_glob(glob_filter.as_ref(), root, p))
            .try_for_each(|p| {
                let Some(rel_str) = p.strip_prefix(root).unwrap_or(&p).to_str() else {
                    return ControlFlow::Continue(());
                };
                let Ok(text) = read_searchable(&p, rel_str) else {
                    return ControlFlow::Continue(());
                };
                search_text(&regex, rel_str, &text, &mut out, &mut count)
            })
            .is_break()
    };

    if count == 0 {
        return Ok(format!("no matches for `{pattern}`"));
    }
    if truncated {
        out.push_str(&format!(
            "[truncated: showing {count} matches; narrow `pattern`, `path`, or `glob`]"
        ));
    }
    Ok(out)
}

fn matches_glob(filter: Option<&(GlobMatcher, bool)>, base: &Path, path: &Path) -> bool {
    let Some((matcher, by_name)) = filter else {
        return true;
    };
    if *by_name {
        matcher.is_match(path.file_name().map(Path::new).unwrap_or(path))
    } else {
        matcher.is_match(path.strip_prefix(base).unwrap_or(path))
    }
}

fn read_searchable(path: &Path, display: &str) -> anyhow::Result<String> {
    let meta = std::fs::metadata(path).with_context(|| format!("can't read {display}"))?;
    anyhow::ensure!(
        meta.len() <= MAX_FILE_BYTES,
        "{display} is {} bytes, over grep's {} MB limit; use bash to search it",
        meta.len(),
        MAX_FILE_BYTES / (1024 * 1024),
    );
    let bytes = std::fs::read(path).with_context(|| format!("can't read {display}"))?;
    // Skip binary files (NUL bytes or invalid UTF-8).
    anyhow::ensure!(!bytes.contains(&0), "{display} is a binary file");
    String::from_utf8(bytes).map_err(|_| anyhow::anyhow!("{display} is not UTF-8 text"))
}

fn search_text(
    regex: &Regex,
    rel_str: &str,
    text: &str,
    out: &mut String,
    count: &mut usize,
) -> ControlFlow<()> {
    for (i, line) in text.lines().enumerate() {
        if !regex.is_match(line) {
            continue;
        }

        let snippet = if line.len() > MAX_LINE_BYTES {
            let cut = line.floor_char_boundary(MAX_LINE_BYTES);
            format!("{}…", &line[..cut])
        } else {
            line.to_string()
        };

        let entry = format!("{rel_str}:{}:{snippet}\n", i + 1);
        if *count == MAX_MATCHES || (!out.is_empty() && out.len() + entry.len() > READ_LIMIT) {
            return ControlFlow::Break(());
        }
        out.push_str(&entry);
        *count += 1;
    }
    ControlFlow::Continue(())
}

#[derive(Deserialize, JsonSchema)]
pub struct GrepArgs {
    /// Rust regex pattern to search for (use `(?i)` for case-insensitive)
    pattern: String,
    /// File or directory to search, relative to the project root. Default ".".
    path: Option<String>,
    /// Optional glob to filter searched files (e.g. "*.rs" or "src/**/*.rs")
    glob: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::{MAX_FILE_BYTES, MAX_LINE_BYTES, MAX_MATCHES, grep_in};
    use crate::tools::tests::{TempTree, grep, model_sees, read};
    use serde_json::json;

    #[test]
    fn the_model_sees_a_flat_schema_from_the_args_struct() {
        assert_eq!(
            grep().spec().parameters,
            json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Rust regex pattern to search for (use `(?i)` for case-insensitive)"
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search, relative to the project root. Default \".\"."
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional glob to filter searched files (e.g. \"*.rs\" or \"src/**/*.rs\")"
                    }
                },
                "required": ["pattern"]
            })
        );
    }

    #[tokio::test]
    async fn finds_matches_with_one_based_line_numbers_matching_read_file() {
        let out = grep()
            .run(json!({ "pattern": r"fn\s+prompt_approval\b", "path": "src/main.rs" }))
            .await
            .unwrap();
        let line = out.lines().next().expect("expected match in src/main.rs");
        let (path, rest) = line.split_once(':').unwrap();
        let (num, text) = rest.split_once(':').unwrap();
        assert_eq!(path, "src/main.rs");
        let line_num: u64 = num.parse().unwrap();

        let from_read = read()
            .run(json!({ "path": "src/main.rs", "offset": line_num, "limit": 1 }))
            .await
            .unwrap();
        assert_eq!(
            from_read.lines().next().unwrap(),
            format!("{line_num}\t{text}")
        );
    }

    #[tokio::test]
    async fn regex_features_work_and_invalid_or_blank_pattern_is_err() {
        let out = grep()
            .run(json!({ "pattern": r"(?i)PROMPT_APPROVAL", "path": "src/main.rs" }))
            .await
            .unwrap();
        assert!(out.contains("fn prompt_approval"), "{out}");

        let invalid = grep()
            .run(json!({ "pattern": "[unclosed" }))
            .await
            .unwrap_err();
        assert!(format!("{invalid:#}").contains("[unclosed"), "{invalid:#}");

        let blank = grep().run(json!({ "pattern": "   " })).await.unwrap_err();
        assert!(format!("{blank:#}").contains("non-empty"), "{blank:#}");
    }

    #[tokio::test]
    async fn works_for_single_file_and_subdirectory() {
        let single = grep()
            .run(json!({ "pattern": "pub struct GrepTool", "path": "src/tools/grep.rs" }))
            .await
            .unwrap();
        assert!(single.starts_with("src/tools/grep.rs:"), "{single}");

        let dir = grep()
            .run(json!({ "pattern": "pub struct GlobTool", "path": "src/tools" }))
            .await
            .unwrap();
        assert!(dir.starts_with("src/tools/glob.rs:"), "{dir}");
    }

    #[test]
    fn glob_filter_restricts_which_files_are_searched() {
        let tree = TempTree::new("glob_filter");
        tree.write("src/lib.rs", b"needle\n");
        tree.write("src/sub/mod.rs", b"needle\n");
        tree.write("docs/readme.md", b"needle\n");

        let only_rs = grep_in(&tree.root, &tree.root, "needle", Some("*.rs")).unwrap();
        assert!(only_rs.contains("src/lib.rs:1:needle"), "{only_rs}");
        assert!(!only_rs.contains("readme.md"), "{only_rs}");

        // Path globs match relative to project root even when `path` is a subdirectory.
        let sub_glob = grep_in(
            &tree.root,
            &tree.root.join("src"),
            "needle",
            Some("src/**/*.rs"),
        )
        .unwrap();
        assert!(sub_glob.contains("src/lib.rs:1:needle"), "{sub_glob}");
        assert!(sub_glob.contains("src/sub/mod.rs:1:needle"), "{sub_glob}");
        assert!(!sub_glob.contains("readme.md"), "{sub_glob}");

        let bad_glob = grep_in(&tree.root, &tree.root, "needle", Some("[bad")).unwrap_err();
        assert!(format!("{bad_glob:#}").contains("[bad"), "{bad_glob:#}");

        let empty_glob = grep_in(&tree.root, &tree.root, "needle", Some("")).unwrap_err();
        assert!(
            format!("{empty_glob:#}").contains("non-empty"),
            "{empty_glob:#}"
        );
    }

    #[test]
    fn skips_binary_and_oversized_files_without_error() {
        let tree = TempTree::new("skip_bin_big");
        tree.write("nul.bin", b"needle\0more");
        tree.write(
            "bad_utf8.bin",
            [b'n', b'e', b'e', b'd', b'l', b'e', 0xff, 0xfe],
        );
        tree.write("good.txt", b"needle here\n");
        tree.write("huge.txt", b"needle");
        std::fs::File::options()
            .write(true)
            .open(tree.root.join("huge.txt"))
            .unwrap()
            .set_len(MAX_FILE_BYTES + 1)
            .unwrap();

        let out = grep_in(&tree.root, &tree.root, "needle", None).unwrap();
        assert_eq!(out, "good.txt:1:needle here\n");

        // Explicitly targeting a single skipped file reports why instead of "no matches".
        for (file, expected) in [
            ("huge.txt", "MB limit"),
            ("nul.bin", "binary"),
            ("bad_utf8.bin", "UTF-8"),
        ] {
            let err = grep_in(&tree.root, &tree.root.join(file), "needle", None).unwrap_err();
            assert!(format!("{err:#}").contains(expected), "{file}: {err:#}");
        }
    }

    #[test]
    fn truncates_long_multibyte_lines_safely_without_crowding_later_matches() {
        let tree = TempTree::new("long_utf8");
        // Prefix 'a' + 200 * "é" (400 bytes) ensures MAX_LINE_BYTES falls mid-char.
        let long_line = format!("a{} needle\n", "é".repeat(200));
        tree.write("a.txt", long_line.as_bytes());
        tree.write("b.txt", b"second needle\n");

        let out = grep_in(&tree.root, &tree.root, "needle|aé", None).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 2, "{out}");
        assert!(lines[0].starts_with("a.txt:1:"), "{out}");
        assert!(lines[0].ends_with('…'), "{out}");
        assert!(
            lines[0].len() <= "a.txt:1:".len() + MAX_LINE_BYTES + "…".len(),
            "{out}"
        );
        assert_eq!(lines[1], "b.txt:1:second needle");
    }

    #[tokio::test]
    async fn respects_gitignore_skips_git_dir_ignores_symlinks_and_refuses_outside_paths() {
        let tree = TempTree::new("security");
        tree.mkdir(".git/objects");
        tree.write(".git/HEAD", b"needle\n");
        tree.write(".gitignore", b"ignored.txt\n");
        tree.write("ignored.txt", b"needle\n");
        tree.write(".github/ci.yml", b"needle\n");
        tree.write("kept.txt", b"needle\n");
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc", tree.root.join("etc_link")).unwrap();

        let out = grep_in(&tree.root, &tree.root, "needle", None).unwrap();
        assert!(out.contains(".github/ci.yml:1:needle"), "{out}");
        assert!(out.contains("kept.txt:1:needle"), "{out}");
        assert!(!out.contains("ignored.txt"), "{out}");
        assert!(!out.contains(".git/"), "{out}");
        assert!(!out.contains("etc_link"), "{out}");

        for outside in ["..", "/etc", "src/../../"] {
            let out = model_sees(&*grep(), json!({ "pattern": "x", "path": outside })).await;
            assert!(out.contains("outside the project"), "{outside}: {out}");
        }

        #[cfg(unix)]
        {
            let link = format!("target/capy_grep_link_{}", std::process::id());
            std::os::unix::fs::symlink("/etc/hosts", &link).unwrap();
            let out = model_sees(&*grep(), json!({ "pattern": "localhost", "path": link })).await;
            std::fs::remove_file(&link).ok();
            assert!(out.contains("outside the project"), "{out}");
        }
    }

    #[test]
    fn match_cap_and_byte_cap_truncate_honestly() {
        let exact = TempTree::new("exact_cap");
        let exact_body: String = (0..MAX_MATCHES).map(|i| format!("hit {i}\n")).collect();
        exact.write("a.txt", exact_body.as_bytes());
        let exact_out = grep_in(&exact.root, &exact.root, "hit", None).unwrap();
        assert!(!exact_out.contains("[truncated"), "{exact_out}");
        assert_eq!(exact_out.lines().count(), MAX_MATCHES);

        let over = TempTree::new("over_cap");
        let over_body: String = (0..=MAX_MATCHES).map(|i| format!("hit {i}\n")).collect();
        over.write("a.txt", over_body.as_bytes());
        let over_out = grep_in(&over.root, &over.root, "hit", None).unwrap();
        assert!(over_out.contains("[truncated"), "{over_out}");
        assert!(
            over_out.contains(&format!("{MAX_MATCHES} matches")),
            "{over_out}"
        );
        assert_eq!(over_out.lines().count(), MAX_MATCHES + 1);

        // Byte cap: 80 lines * ~220 bytes > READ_LIMIT (10_000), under MAX_MATCHES (100)
        let bytes = TempTree::new("byte_cap");
        let wide_body: String = (0..80)
            .map(|i| format!("hit {i:02} {}\n", "x".repeat(200)))
            .collect();
        bytes.write("wide.txt", wide_body.as_bytes());
        let byte_out = grep_in(&bytes.root, &bytes.root, "hit", None).unwrap();
        assert!(byte_out.contains("[truncated"), "{byte_out}");
        assert!(!byte_out.contains("hit 79"), "{byte_out}");
    }

    #[tokio::test]
    async fn zero_matches_is_ok_not_err() {
        let out = model_sees(
            &*grep(),
            json!({ "pattern": "definitely_no_such_symbol_xyz_123", "path": "Cargo.toml" }),
        )
        .await;
        assert!(!out.starts_with("error:"), "{out}");
        assert!(out.contains("no matches"), "{out}");
    }
}
