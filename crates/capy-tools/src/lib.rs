mod agents_md;
mod bash;
mod bg_jobs;
mod edit_file;
mod exec;
mod file_ops;
pub mod git;
mod glob;
mod grep;
mod path_guard;
mod read_file;
mod run;
mod todo_write;
mod write_file;

pub use agents_md::{LoadedAgentsMd, MAX_AGENTS_MD_BYTES, load_agents_md};
pub use bash::BashTool;
pub use bg_jobs::{BackgroundJobManager, BashJobTool, MAX_COMMAND_TIMEOUT_SECS};
pub use capy_core::tool::limits::{
    DEFAULT_TIMEOUT, GLOB_MAX_RESULTS, GREP_MAX_FILE_BYTES, GREP_MAX_MATCHES, MAX_FILE_BYTES,
    MAX_LINE_BYTES, READ_LIMIT,
};
pub use capy_core::tool::{
    Registry, Tool, ToolError, ToolFuture, ToolSpec, Typed, TypedTool, parse_input, truncate,
    truncate_line,
};
pub use edit_file::EditFileTool;
pub use exec::{
    ExecOutput, exec_in_dir, exec_in_dir_sandboxed, exec_in_dir_sandboxed_with_env,
    exec_in_dir_with_env,
};
pub use file_ops::write_atomic;
pub use glob::GlobTool;
pub use grep::GrepTool;
use ignore::WalkBuilder;
pub use path_guard::PathGuard;
pub use read_file::ReadFileTool;
pub use run::RunTool;
use std::path::{Path, PathBuf};
pub use todo_write::{
    DEFAULT_MAX_TODO_NUDGES, TodoItem, TodoPriority, TodoState, TodoStatus, TodoWrapUpChecker,
    TodoWriteTool,
};
pub use write_file::WriteFileTool;

fn is_build_target_dir(dir: &Path) -> bool {
    dir.join("CACHEDIR.TAG").is_file()
        || dir.join("debug").is_dir()
        || dir.join("release").is_dir()
        || dir
            .parent()
            .is_some_and(|p| p.join("Cargo.toml").is_file() || p.join("pom.xml").is_file())
}

fn is_default_ignored_dir(dir: &Path, name: &std::ffi::OsStr) -> bool {
    if name == "target" {
        return is_build_target_dir(dir);
    }
    name == "node_modules" || name == ".venv" || name == "__pycache__" || name == ".worktrees"
}

// Regular files under `start`, respecting `.gitignore` files strictly within `guard.root()`
// (never leaking ancestor `.gitignore` files above the project root), skipping `.git/`,
// common dependency/build directories, denied paths, and symlinks.
pub(crate) fn walk_files<'a>(
    start: &Path,
    guard: &'a PathGuard,
) -> impl Iterator<Item = PathBuf> + 'a {
    let filter_guard = guard.clone();
    let mut builder = WalkBuilder::new(start);
    builder
        .hidden(false)
        .require_git(false)
        .parents(false)
        .follow_links(false)
        .sort_by_file_path(Ord::cmp);

    // Register `.gitignore` files from `guard.root()` down to `start.parent()` so subdirectory
    // searches honor repo-local `.gitignore` rules without ever walking above `guard.root()`.
    if let Ok(rel) = start.strip_prefix(guard.root()) {
        let mut cur = guard.root().to_path_buf();
        let components: Vec<_> = rel.components().collect();
        for comp in components {
            let gi = cur.join(".gitignore");
            if gi.is_file() {
                let _ = builder.add_ignore(&gi);
            }
            cur.push(comp);
        }
    }

    builder
        .filter_entry(move |e| {
            if e.file_name().eq_ignore_ascii_case(".git") {
                return false;
            }
            if e.depth() > 0 {
                if e.file_type().is_some_and(|ft| ft.is_dir())
                    && is_default_ignored_dir(e.path(), e.file_name())
                {
                    return false;
                }
                if filter_guard.is_denied(e.path()) {
                    return false;
                }
            }
            true
        })
        .build()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()))
        .map(ignore::DirEntry::into_path)
        .filter(move |p| !guard.is_denied(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) struct TempTree {
        pub(super) root: PathBuf,
    }

    impl TempTree {
        pub(super) fn new(name: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let raw = std::env::temp_dir().join(format!("capy_{name}_{}_{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&raw);
            std::fs::create_dir_all(&raw).unwrap();
            let root = raw.canonicalize().unwrap();
            Self { root }
        }

        pub(super) fn write(&self, rel: &str, contents: impl AsRef<[u8]>) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(p, contents).unwrap();
        }

        pub(super) fn mkdir(&self, rel: &str) {
            std::fs::create_dir_all(self.root.join(rel)).unwrap();
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    pub(super) async fn model_sees(tool: &dyn Tool, input: Value) -> String {
        match tool.run(input).await {
            Ok(text) => text,
            Err(e) => e.to_string(),
        }
    }

    pub(super) fn run_cmd() -> Box<dyn Tool> {
        RunTool::boxed(DEFAULT_TIMEOUT)
    }

    pub(super) fn bash() -> Box<dyn Tool> {
        BashTool::boxed(DEFAULT_TIMEOUT)
    }

    pub(super) fn read() -> Box<dyn Tool> {
        ReadFileTool::boxed(PathGuard::default_for(".").unwrap())
    }

    pub(super) fn glob() -> Box<dyn Tool> {
        GlobTool::boxed(PathGuard::default_for(".").unwrap())
    }

    pub(super) fn grep() -> Box<dyn Tool> {
        GrepTool::boxed(PathGuard::default_for(".").unwrap())
    }

    pub(super) fn write_file() -> Box<dyn Tool> {
        WriteFileTool::boxed(PathGuard::default_for(".").unwrap())
    }

    pub(super) fn edit_file() -> Box<dyn Tool> {
        EditFileTool::boxed(PathGuard::default_for(".").unwrap())
    }

    #[test]
    fn specs_are_valid_object_schemas() {
        for spec in [
            read().spec(),
            run_cmd().spec(),
            bash().spec(),
            glob().spec(),
            grep().spec(),
            write_file().spec(),
            edit_file().spec(),
        ] {
            let p = &spec.parameters;
            assert_eq!(p["type"], "object", "{}", spec.name);
            for key in p["required"].as_array().expect("required list") {
                let key = key.as_str().unwrap();
                assert!(
                    p["properties"].get(key).is_some(),
                    "{}: required `{key}` missing from properties",
                    spec.name
                );
            }
        }
    }

    #[test]
    fn approval_preview_contract() {
        let read = read().preview(&json!({ "path": "Cargo.toml" }));
        assert_eq!(read.unwrap(), "read Cargo.toml");
        let glob = glob().preview(&json!({ "pattern": "*.rs" }));
        assert_eq!(glob.unwrap(), "glob *.rs");
        let grep = grep().preview(&json!({ "pattern": "fn main" }));
        assert_eq!(grep.unwrap(), "grep fn main");
        let run_preview = run_cmd().preview(&json!({ "program": "cargo", "args": ["test"] }));
        assert_eq!(run_preview.unwrap(), "cargo test");
        let cmd = bash().preview(&json!({ "command": "ls -la" }));
        assert_eq!(cmd.unwrap(), "ls -la");
        let write = write_file().preview(&json!({
            "path": "target/capy_preview_contract_test.txt",
            "content": "hello\n"
        }));
        assert!(!write.unwrap().is_empty());
        let edit = edit_file().preview(&json!({
            "path": "Cargo.toml",
            "old_string": "name = \"capy-tools\"",
            "new_string": "name = \"capy\""
        }));
        assert!(!edit.unwrap().is_empty());
    }

    #[tokio::test]
    async fn bad_arguments_are_err() {
        let raw_err = parse_input(&*read(), "{oops").unwrap_err();
        assert!(
            matches!(raw_err, ToolError::InvalidArgs { .. }),
            "{raw_err:?}"
        );
        let err = raw_err.to_string();
        assert!(err.contains("read_file") && err.contains("path"), "{err}");
        for input in [json!({}), json!({ "path": 7 })] {
            let err = model_sees(&*read(), input).await;
            assert!(err.contains("read_file") && err.contains("path"), "{err}");
        }
        for input in [json!({}), json!({ "command": 7 })] {
            let err = bash().preview(&input).unwrap_err();
            assert!(matches!(err, ToolError::InvalidArgs { .. }), "{err:?}");
            let msg = err.to_string();
            assert!(msg.contains("bash") && msg.contains("command"), "{msg}");
        }
    }

    fn registry_with_tools() -> Registry {
        let mut registry = Registry::new();
        registry.register(read());
        registry.register(run_cmd());
        registry.register(bash());
        registry.register(glob());
        registry.register(grep());
        registry.register(write_file());
        registry.register(edit_file());
        registry
    }

    #[test]
    fn registry_keeps_registration_order() {
        let registry = registry_with_tools();
        let expected = [
            "read_file",
            "run",
            "bash",
            "glob",
            "grep",
            "write_file",
            "edit_file",
        ];
        assert_eq!(registry.names(), expected);
        let specs: Vec<String> = registry.specs().into_iter().map(|s| s.name).collect();
        assert_eq!(specs, expected);
    }

    #[test]
    fn registry_finds_tools_by_name_and_not_others() {
        let registry = registry_with_tools();
        assert_eq!(registry.get("bash").map(|t| t.name()), Some("bash"));
        assert!(registry.get("web_search").is_none());
        assert!(registry.get("Bash").is_none(), "names are case-sensitive");
        assert!(Registry::new().get("bash").is_none());
    }

    #[test]
    #[should_panic(expected = "tool bash registered twice")]
    fn registering_a_name_twice_panics() {
        let mut registry = registry_with_tools();
        registry.register(bash());
    }

    #[test]
    fn walk_files_ignores_ancestor_gitignore_and_keeps_non_build_target_dirs() {
        let outer = tempfile::TempDir::new().unwrap();
        // Outer directory has a `.gitignore` hiding `secret_name.rs` and `src/debug/`.
        std::fs::write(outer.path().join(".gitignore"), "secret_name.rs\ndebug/\n").unwrap();

        let project = outer.path().join("workspace");
        std::fs::create_dir_all(project.join("src/debug")).unwrap();
        std::fs::create_dir_all(project.join("src/target")).unwrap();
        std::fs::create_dir_all(project.join("cargo_pkg/target")).unwrap();
        std::fs::write(project.join(".gitignore"), "local_ignored.rs\n").unwrap();
        std::fs::write(project.join("secret_name.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(project.join("src/debug/mod.rs"), "pub fn d() {}\n").unwrap();
        std::fs::write(project.join("src/target/x86.rs"), "pub fn x() {}\n").unwrap();
        std::fs::write(project.join("src/local_ignored.rs"), "pub fn skip() {}\n").unwrap();
        std::fs::write(project.join("cargo_pkg/Cargo.toml"), "[package]\n").unwrap();
        std::fs::write(project.join("cargo_pkg/target/out.rs"), "pub fn b() {}\n").unwrap();

        let guard = PathGuard::new(&project, &[]).unwrap();
        let files: Vec<String> = walk_files(guard.root(), &guard)
            .map(|p| {
                p.strip_prefix(guard.root())
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert!(files.contains(&"secret_name.rs".to_string()), "{files:?}");
        assert!(files.contains(&"src/debug/mod.rs".to_string()), "{files:?}");
        assert!(
            files.contains(&"src/target/x86.rs".to_string()),
            "non-build src/target must remain visible: {files:?}"
        );
        assert!(
            !files.contains(&"src/local_ignored.rs".to_string()),
            "project .gitignore must still apply: {files:?}"
        );
        assert!(
            !files.contains(&"cargo_pkg/target/out.rs".to_string()),
            "Cargo build target/ must be skipped: {files:?}"
        );

        // Subdirectory walk still applies `<project>/.gitignore` without reading outer `.gitignore`.
        let sub_files: Vec<String> = walk_files(&guard.root().join("src"), &guard)
            .map(|p| {
                p.strip_prefix(guard.root())
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert!(sub_files.contains(&"src/debug/mod.rs".to_string()));
        assert!(!sub_files.contains(&"src/local_ignored.rs".to_string()));
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_does_not_force_0600_on_new_files_and_preserves_existing_mode() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();
        let new_file = dir.path().join("hello.rs");
        file_ops::write_atomic(&new_file, b"fn main() {}\n").unwrap();
        let mode = std::fs::metadata(&new_file).unwrap().permissions().mode() & 0o777;
        assert_ne!(
            mode, 0o600,
            "new project files must inherit umask instead of hardcoded 0600 (got {mode:o})"
        );

        // Existing executable/group-writable permissions survive atomic overwrite.
        std::fs::set_permissions(&new_file, std::fs::Permissions::from_mode(0o775)).unwrap();
        file_ops::write_atomic(&new_file, b"#!/bin/sh\necho ok\n").unwrap();
        let updated = std::fs::metadata(&new_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(updated, 0o775);
    }
}
