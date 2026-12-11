use super::{READ_LIMIT, Tool, ToolFuture, Typed, TypedTool, resolve_in_project};
use anyhow::Context;
use globset::GlobBuilder;
use ignore::WalkBuilder;
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::Path;

// Max glob results
const MAX_RESULTS: usize = 200;

pub struct GlobTool;

impl GlobTool {
    pub fn boxed() -> Box<dyn Tool> {
        Box::new(Typed::new(
            "glob",
            format!(
                "Find files in the project matching a glob pattern. Paths are returned relative \
                 to the project root (sorted deterministically, one per line). `*` does not match \
                 `/` — use `**` to search subdirectories (e.g. `**/*.rs`). The pattern is matched \
                 relative to `path` (default `.`). Respects `.gitignore`, skips `.git/`, and stops \
                 at {MAX_RESULTS} files or {} KB.",
                READ_LIMIT / 1000,
            ),
            GlobTool,
        ))
    }
}

impl TypedTool for GlobTool {
    type Input = GlobArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            let raw_path = input.path.as_deref().unwrap_or(".");
            let (start, root) = resolve_in_project(raw_path).await?;
            anyhow::ensure!(start.is_dir(), "{raw_path} is not a directory");

            let pattern = input.pattern;
            tokio::task::spawn_blocking(move || glob_in(&root, &start, &pattern)).await?
        })
    }

    // Reading never asks for approval.
    fn preview(&self, _: &Self::Input) -> anyhow::Result<Option<String>> {
        Ok(None)
    }
}

fn glob_in(root: &Path, start: &Path, pattern: &str) -> anyhow::Result<String> {
    let matcher = GlobBuilder::new(pattern)
        .literal_separator(true)
        .build()
        .with_context(|| format!("invalid glob pattern `{pattern}`"))?
        .compile_matcher();

    let mut matches = String::new();
    let mut count = 0;
    let mut truncated = false;

    let walker = WalkBuilder::new(start)
        .hidden(false)
        .follow_links(false)
        .sort_by_file_path(Ord::cmp)
        .filter_entry(|e| e.file_name() != ".git")
        .build();
    for entry in walker.filter_map(Result::ok) {
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }

        let path = entry.path();
        let match_path = path.strip_prefix(start).unwrap_or(path);
        if !matcher.is_match(match_path) {
            continue;
        }

        let rel_path = path.strip_prefix(root).unwrap_or(path);
        let Some(rel_str) = rel_path.to_str() else {
            continue;
        };
        if count == MAX_RESULTS
            || (!matches.is_empty() && matches.len() + rel_str.len() + 1 > READ_LIMIT)
        {
            truncated = true;
            break;
        }

        matches.push_str(rel_str);
        matches.push('\n');
        count += 1;
    }

    if count == 0 {
        return Ok(format!("no files matched `{pattern}`"));
    }
    if truncated {
        matches.push_str(&format!(
            "[truncated: showing {count} files; narrow `pattern` or `path`]"
        ));
    }
    Ok(matches)
}

#[derive(Deserialize, JsonSchema)]
pub struct GlobArgs {
    /// Glob pattern relative to `path` (e.g. "**/*.rs" or "src/*.toml")
    pattern: String,
    /// Directory to search, relative to the project root. Default ".".
    path: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::{MAX_RESULTS, glob_in};
    use crate::tools::tests::{glob, model_sees};
    use serde_json::json;
    use std::path::PathBuf;

    struct TempTree {
        root: PathBuf,
    }

    impl TempTree {
        fn new(name: &str) -> Self {
            let raw = std::env::temp_dir().join(format!("capy_glob_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&raw);
            std::fs::create_dir_all(&raw).unwrap();
            // Canonicalize so /var -> /private/var on macOS matches WalkBuilder paths.
            let root = raw.canonicalize().unwrap();
            Self { root }
        }

        fn write(&self, rel: &str, contents: &str) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(p, contents).unwrap();
        }

        fn mkdir(&self, rel: &str) {
            std::fs::create_dir_all(self.root.join(rel)).unwrap();
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn the_model_sees_a_flat_schema_from_the_args_struct() {
        assert_eq!(
            glob().spec().parameters,
            json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern relative to `path` (e.g. \"**/*.rs\" or \"src/*.toml\")"
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory to search, relative to the project root. Default \".\"."
                    }
                },
                "required": ["pattern"]
            })
        );
    }

    #[tokio::test]
    async fn matches_recursively_and_in_subdirectory_with_project_relative_paths() {
        let all_rs = glob().run(json!({ "pattern": "**/*.rs" })).await.unwrap();
        assert!(all_rs.lines().any(|l| l == "src/main.rs"), "{all_rs}");
        assert!(all_rs.lines().any(|l| l == "src/tools/glob.rs"), "{all_rs}");
        assert!(
            !all_rs.lines().any(|l| l.starts_with("./")),
            "paths must not start with ./: {all_rs}"
        );

        let sub_rs = glob()
            .run(json!({ "pattern": "*.rs", "path": "src/tools" }))
            .await
            .unwrap();
        assert!(sub_rs.lines().any(|l| l == "src/tools/glob.rs"), "{sub_rs}");
        assert!(
            !sub_rs.lines().any(|l| l == "src/main.rs"),
            "should only search under src/tools: {sub_rs}"
        );
    }

    #[test]
    fn literal_separator_keeps_star_from_crossing_slashes() {
        let tree = TempTree::new("literal_sep");
        tree.write("top.rs", "");
        tree.write("nested/inner.rs", "");

        let top_only = glob_in(&tree.root, &tree.root, "*.rs").unwrap();
        assert_eq!(top_only, "top.rs\n");

        let recursive = glob_in(&tree.root, &tree.root, "**/*.rs").unwrap();
        assert_eq!(recursive, "nested/inner.rs\ntop.rs\n");
    }

    #[test]
    fn respects_gitignore_skips_git_dir_and_keeps_dotfiles() {
        let tree = TempTree::new("gitignore");
        // WalkBuilder only honors .gitignore when a .git directory is present.
        tree.mkdir(".git/objects");
        tree.write(".git/HEAD", "ref: refs/heads/main\n");
        tree.write(".git/objects/abc.rs", "");
        tree.write(".gitignore", "ignored.rs\nbuild/\n");
        tree.write(".github/ci.yml", "name: ci\n");
        tree.write("src/lib.rs", "");
        tree.write("ignored.rs", "");
        tree.write("build/out.rs", "");

        let out = glob_in(&tree.root, &tree.root, "**/*").unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines.contains(&".gitignore"), "{out}");
        assert!(lines.contains(&".github/ci.yml"), "{out}");
        assert!(lines.contains(&"src/lib.rs"), "{out}");
        assert!(!lines.contains(&"ignored.rs"), "{out}");
        assert!(!lines.contains(&"build/out.rs"), "{out}");
        assert!(!lines.iter().any(|l| l.starts_with(".git/")), "{out}");
    }

    #[cfg(unix)]
    #[test]
    fn does_not_follow_symlinks_pointing_outside_project() {
        let tree = TempTree::new("symlink_skip");
        tree.write("inside.txt", "ok");
        std::os::unix::fs::symlink("/etc", tree.root.join("etc_link")).unwrap();

        let out = glob_in(&tree.root, &tree.root, "**/*").unwrap();
        assert_eq!(out, "inside.txt\n");
    }

    #[tokio::test]
    async fn refuses_paths_outside_project_and_non_directories() {
        for outside in ["..", "/etc", "src/../../"] {
            let out = model_sees(&*glob(), json!({ "pattern": "*", "path": outside })).await;
            assert!(out.contains("outside the project"), "{outside}: {out}");
        }

        #[cfg(unix)]
        {
            let link = format!("target/capy_glob_link_{}", std::process::id());
            std::os::unix::fs::symlink("/etc", &link).unwrap();
            let out = model_sees(&*glob(), json!({ "pattern": "*", "path": link })).await;
            std::fs::remove_file(&link).ok();
            assert!(out.contains("outside the project"), "{out}");
        }

        let file_err = model_sees(&*glob(), json!({ "pattern": "*", "path": "Cargo.toml" })).await;
        assert!(file_err.contains("not a directory"), "{file_err}");
    }

    #[tokio::test]
    async fn invalid_glob_is_err_naming_pattern_and_zero_matches_is_ok() {
        let err = glob()
            .run(json!({ "pattern": "[unclosed" }))
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("[unclosed"), "{msg}");

        let empty = model_sees(&*glob(), json!({ "pattern": "**/*.nonexistent_ext" })).await;
        assert!(!empty.starts_with("error:"), "{empty}");
        assert!(empty.contains("no files matched"), "{empty}");
    }

    #[test]
    fn match_cap_truncates_honestly_without_false_positive_at_exact_cap() {
        let exact = TempTree::new("exact_cap");
        for i in 0..MAX_RESULTS {
            exact.write(&format!("f{i:03}.txt"), "");
        }
        let exact_out = glob_in(&exact.root, &exact.root, "*.txt").unwrap();
        assert!(!exact_out.contains("[truncated"), "{exact_out}");
        assert_eq!(exact_out.lines().count(), MAX_RESULTS);

        let over = TempTree::new("over_cap");
        for i in 0..=MAX_RESULTS {
            over.write(&format!("f{i:03}.txt"), "");
        }
        let over_out = glob_in(&over.root, &over.root, "*.txt").unwrap();
        assert!(over_out.contains("[truncated"), "{over_out}");
        assert!(
            over_out.contains(&format!("{MAX_RESULTS} files")),
            "{over_out}"
        );
        // MAX_RESULTS file lines + 1 truncation notice line
        assert_eq!(over_out.lines().count(), MAX_RESULTS + 1);
    }

    #[test]
    fn byte_cap_truncates_honestly_before_exceeding_read_limit() {
        let tree = TempTree::new("byte_cap");
        let long_name = "a".repeat(120);
        // 100 * ~126 bytes > READ_LIMIT (10_000) while staying well under MAX_RESULTS (200)
        for i in 0..100 {
            tree.write(&format!("{i:03}_{long_name}.txt"), "");
        }
        let out = glob_in(&tree.root, &tree.root, "*.txt").unwrap();
        assert!(out.contains("[truncated"), "{out}");
        assert!(!out.contains("099_"), "should stop before walking all 100");
    }
}
