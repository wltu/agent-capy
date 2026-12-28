use crate::CodeIntelError;
use crate::index::CodeIndex;
use crate::model::Language;
use notify_debouncer_mini::notify::{RecommendedWatcher, RecursiveMode};
use notify_debouncer_mini::{
    DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer,
};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

const DEFAULT_DEBOUNCE_MS: u64 = 100;

/// Watches a project root and incrementally re-parses only modified/created/deleted
/// source files in a shared [`CodeIndex`].
pub struct IndexWatcher {
    _debouncer: Debouncer<RecommendedWatcher>,
}

impl IndexWatcher {
    /// Starts a debounced recursive filesystem watcher for `root`.
    pub fn start(
        root: impl AsRef<Path>,
        index: Arc<RwLock<CodeIndex>>,
    ) -> Result<Self, CodeIntelError> {
        Self::start_with_debounce(root, index, Duration::from_millis(DEFAULT_DEBOUNCE_MS))
    }

    /// Starts a recursive filesystem watcher with a custom debounce interval.
    pub fn start_with_debounce(
        root: impl AsRef<Path>,
        index: Arc<RwLock<CodeIndex>>,
        debounce: Duration,
    ) -> Result<Self, CodeIntelError> {
        let root_path = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());

        let index_cb = Arc::clone(&index);
        let root_for_rescan = root_path.clone();
        let mut debouncer = new_debouncer(debounce, move |result: DebounceEventResult| {
            let Ok(batch) = result else {
                return;
            };

            match batch {
                DebouncedEventBatch::Events(events) => {
                    let mut changed = BTreeSet::new();
                    for ev in events {
                        let p = ev.path;
                        if should_ignore_watch_path(&p) {
                            continue;
                        }
                        if Language::from_path(&p).is_none() {
                            continue;
                        }
                        changed.insert(p);
                    }

                    if changed.is_empty() {
                        return;
                    }

                    if let Ok(mut idx) = index_cb.write() {
                        for path in changed {
                            if let Err(err) = idx.refresh_file(&path) {
                                tracing::debug!(
                                    path = %path.display(),
                                    %err,
                                    "incremental reparse skipped"
                                );
                            }
                        }
                    }
                }
                DebouncedEventBatch::Rescan => {
                    tracing::debug!("filesystem watcher requested rescan; rebuilding code index");
                    if let Ok(rebuilt) = CodeIndex::build(&root_for_rescan)
                        && let Ok(mut idx) = index_cb.write()
                    {
                        *idx = rebuilt;
                    }
                }
                _ => {}
            }
        })
        .map_err(|err| CodeIntelError::Io {
            path: root_path.clone(),
            source: std::io::Error::other(err.to_string()),
        })?;

        debouncer
            .watcher()
            .watch(&root_path, RecursiveMode::Recursive)
            .map_err(|err| CodeIntelError::Io {
                path: root_path,
                source: std::io::Error::other(err.to_string()),
            })?;

        Ok(Self {
            _debouncer: debouncer,
        })
    }
}

fn should_ignore_watch_path(path: &Path) -> bool {
    path.components().any(|c| {
        let name = c.as_os_str();
        name.eq_ignore_ascii_case(".git")
            || name == "target"
            || name == "node_modules"
            || name == ".worktrees"
    })
}

/// Refreshes a single file synchronously inside a shared [`CodeIndex`].
///
/// Used by `PostEditHook` immediately after `edit_file`/`write_file` completes so
/// subsequent tool calls in the same or next turn never observe stale line numbers.
pub fn refresh_index_sync(index: &Arc<RwLock<CodeIndex>>, abs_path: &Path) -> bool {
    match index.write() {
        Ok(mut idx) => idx.refresh_file(abs_path).unwrap_or(false),
        Err(_) => false,
    }
}

/// Standalone `PostEditHook` that only refreshes the tree-sitter [`CodeIndex`]
/// (used in `treesitter`-only mode when LSP is disabled or unavailable).
pub struct IndexOnlyPostEditHook {
    index: Arc<RwLock<CodeIndex>>,
}

impl IndexOnlyPostEditHook {
    pub fn new(index: Arc<RwLock<CodeIndex>>) -> Self {
        Self { index }
    }
}

impl capy_core::tool::PostEditHook for IndexOnlyPostEditHook {
    fn on_file_written<'a>(
        &'a self,
        abs_path: PathBuf,
        _rel_display: String,
        _content: String,
    ) -> capy_core::tool::PostEditFuture<'a> {
        let index = Arc::clone(&self.index);
        Box::pin(async move {
            let _ = tokio::task::spawn_blocking(move || refresh_index_sync(&index, &abs_path))
                .await;
            None
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::OutlineTool;
    use capy_core::tool::PostEditHook;
    use capy_tools::{EditFileTool, PathGuard};
    use serde_json::json;
    use std::fs;
    use tempfile::TempDir;

    fn write_file(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    #[tokio::test]
    async fn watcher_reparses_only_one_changed_file_in_200_file_repo() {
        let dir = TempDir::new().unwrap();
        for i in 0..200 {
            write_file(
                dir.path(),
                &format!("src/mod_{i:03}.rs"),
                &format!("pub fn func_{i:03}() -> usize {{ {i} }}\n"),
            );
        }

        let index = Arc::new(RwLock::new(CodeIndex::build(dir.path()).unwrap()));
        assert_eq!(index.read().unwrap().stats().parse_count, 200);

        let _watcher =
            IndexWatcher::start_with_debounce(dir.path(), Arc::clone(&index), Duration::from_millis(50))
                .unwrap();

        // Give OS watcher a moment to arm, then modify exactly 1 file.
        tokio::time::sleep(Duration::from_millis(80)).await;
        write_file(
            dir.path(),
            "src/mod_042.rs",
            "pub fn func_042() -> usize { 42 }\npub fn newly_added_symbol() -> bool { true }\n",
        );

        // Wait up to 2.5s for the debounced event to trigger a single incremental reparse.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(2500);
        loop {
            let count = index.read().unwrap().stats().parse_count;
            if count > 200 {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                panic!("watcher did not reparse modified file within timeout (parse_count={count})");
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        // Wait briefly to confirm no spurious extra reparses fire.
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(
            index.read().unwrap().stats().parse_count,
            201,
            "expected only the 1 modified file to be reparsed"
        );

        let guard = PathGuard::default_for(dir.path()).unwrap();
        let outline = OutlineTool::boxed(Arc::clone(&index), guard, "outline");
        let rendered = outline
            .run(json!({ "path": "src/mod_042.rs" }))
            .await
            .unwrap();
        assert!(rendered.contains("newly_added_symbol"), "{rendered}");
    }

    #[tokio::test]
    async fn post_edit_hook_refreshes_index_synchronously_for_immediate_outline() {
        let dir = TempDir::new().unwrap();
        write_file(dir.path(), "src/lib.rs", "pub fn before() {}\n");

        let index = Arc::new(RwLock::new(CodeIndex::build(dir.path()).unwrap()));
        assert_eq!(index.read().unwrap().stats().parse_count, 1);

        let guard = PathGuard::default_for(dir.path()).unwrap();
        let hook: Arc<dyn PostEditHook> = Arc::new(IndexOnlyPostEditHook::new(Arc::clone(&index)));
        let edit = EditFileTool::boxed_with_description_and_hook(
            guard.clone(),
            "edit_file",
            Some(hook),
        );
        let outline = OutlineTool::boxed(Arc::clone(&index), guard, "outline");

        let edit_out = edit
            .run(json!({
                "path": "src/lib.rs",
                "old_string": "pub fn before() {}",
                "new_string": "pub fn before() {}\npub fn added_immediately() -> i32 { 7 }"
            }))
            .await
            .unwrap();
        assert!(edit_out.contains("edited src/lib.rs"), "{edit_out}");
        assert_eq!(index.read().unwrap().stats().parse_count, 2);

        // Immediately querying outline sees the newly added symbol with exact line numbers!
        let outline_out = outline.run(json!({ "path": "src/lib.rs" })).await.unwrap();
        assert!(
            outline_out.contains("pub fn added_immediately() -> i32 [L2]"),
            "{outline_out}"
        );
    }
}
