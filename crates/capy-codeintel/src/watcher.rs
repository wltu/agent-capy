use crate::CodeIntelError;
use crate::index::{CodeIndex, IndexOptions, is_ignored_dir_name};
use crate::model::Language;
#[cfg(not(target_os = "linux"))]
use notify_debouncer_mini::Debouncer;
#[cfg(not(target_os = "linux"))]
use notify_debouncer_mini::notify::RecommendedWatcher;
use notify_debouncer_mini::notify::{RecursiveMode, Watcher};
use notify_debouncer_mini::{DebounceEventResult, DebouncedEventBatch, new_debouncer};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::Duration;

const DEFAULT_DEBOUNCE_MS: u64 = 100;

/// Watches a project root and incrementally re-parses only modified/created/deleted
/// source files in a shared [`CodeIndex`].
pub struct IndexWatcher {
    #[cfg(not(target_os = "linux"))]
    _debouncer: Debouncer<RecommendedWatcher>,
    #[cfg(target_os = "linux")]
    cmd_tx: Option<std::sync::mpsc::Sender<LinuxWatchCmd>>,
    #[cfg(target_os = "linux")]
    owner_thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(target_os = "linux")]
enum LinuxWatchCmd {
    AddDir(std::path::PathBuf),
    Shutdown,
}

#[cfg(target_os = "linux")]
impl Drop for IndexWatcher {
    fn drop(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(LinuxWatchCmd::Shutdown);
        }
        if let Some(handle) = self.owner_thread.take() {
            let _ = handle.join();
        }
    }
}

impl IndexWatcher {
    /// Starts a debounced filesystem watcher for `root`.
    pub fn start(
        root: impl AsRef<Path>,
        index: Arc<RwLock<CodeIndex>>,
    ) -> Result<Self, CodeIntelError> {
        Self::start_with_debounce(root, index, Duration::from_millis(DEFAULT_DEBOUNCE_MS))
    }

    /// Starts a filesystem watcher with a custom debounce interval.
    pub fn start_with_debounce(
        root: impl AsRef<Path>,
        index: Arc<RwLock<CodeIndex>>,
        debounce: Duration,
    ) -> Result<Self, CodeIntelError> {
        let root_path = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());
        let rescan_options = index
            .read()
            .ok()
            .map(|idx| idx.options().clone())
            .unwrap_or_default();

        #[cfg(target_os = "linux")]
        {
            let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<LinuxWatchCmd>();
            let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<(), CodeIntelError>>();
            let cb_cmd_tx = cmd_tx.clone();
            let root_for_owner = root_path.clone();
            let owner_thread = std::thread::spawn(move || {
                let index_cb = Arc::clone(&index);
                let root_for_cb = root_for_owner.clone();
                let mut debouncer =
                    match new_debouncer(debounce, move |result: DebounceEventResult| {
                        handle_debounce_result(
                            result,
                            &root_for_cb,
                            &rescan_options,
                            &index_cb,
                            Some(&cb_cmd_tx),
                        );
                    }) {
                        Ok(d) => d,
                        Err(err) => {
                            let _ = init_tx.send(Err(CodeIntelError::Io {
                                path: root_for_owner,
                                source: std::io::Error::other(err.to_string()),
                            }));
                            return;
                        }
                    };
                if let Err(err) = register_watches(debouncer.watcher(), &root_for_owner) {
                    let _ = init_tx.send(Err(err));
                    return;
                }
                let _ = init_tx.send(Ok(()));

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        LinuxWatchCmd::AddDir(dir) => {
                            let _ = register_watches(debouncer.watcher(), &dir);
                        }
                        LinuxWatchCmd::Shutdown => break,
                    }
                }
            });
            init_rx.recv().map_err(|_| CodeIntelError::Io {
                path: root_path,
                source: std::io::Error::other("watcher thread exited before init"),
            })??;
            Ok(Self {
                cmd_tx: Some(cmd_tx),
                owner_thread: Some(owner_thread),
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            let index_cb = Arc::clone(&index);
            let root_for_cb = root_path.clone();
            let mut debouncer = new_debouncer(debounce, move |result: DebounceEventResult| {
                handle_debounce_result(result, &root_for_cb, &rescan_options, &index_cb);
            })
            .map_err(|err| CodeIntelError::Io {
                path: root_path.clone(),
                source: std::io::Error::other(err.to_string()),
            })?;

            register_watches(debouncer.watcher(), &root_path)?;

            Ok(Self {
                _debouncer: debouncer,
            })
        }
    }
}

fn handle_debounce_result(
    result: DebounceEventResult,
    root_for_cb: &Path,
    rescan_options: &IndexOptions,
    index_cb: &Arc<RwLock<CodeIndex>>,
    #[cfg(target_os = "linux")] linux_cmd_tx: Option<&std::sync::mpsc::Sender<LinuxWatchCmd>>,
) {
    let batch = match result {
        Ok(b) => b,
        Err(errs) => {
            tracing::debug!(?errs, "filesystem watcher reported error");
            return;
        }
    };

    match batch {
        DebouncedEventBatch::Events(events) => {
            let mut changed_files = BTreeSet::new();
            let mut changed_dirs = BTreeSet::new();
            for ev in events {
                let p = ev.path;
                if should_ignore_watch_path(root_for_cb, &p) {
                    continue;
                }
                if Language::from_path(&p).is_some() {
                    changed_files.insert(p);
                } else {
                    // Route all non-source paths (including dotted directories like `src/v1.0`)
                    // to directory reconciliation so deletions/creations never leave stale entries.
                    changed_dirs.insert(p);
                }
            }

            for path in changed_files {
                if let Ok(mut idx) = index_cb.write()
                    && let Err(err) = idx.refresh_file(&path)
                {
                    tracing::debug!(
                        path = %path.display(),
                        %err,
                        "incremental reparse skipped"
                    );
                }
            }

            for dir in changed_dirs {
                let is_new_dir = reconcile_dir_event(index_cb, &dir);
                #[cfg(target_os = "linux")]
                if is_new_dir && let Some(tx) = linux_cmd_tx {
                    let _ = tx.send(LinuxWatchCmd::AddDir(dir));
                }
                #[cfg(not(target_os = "linux"))]
                let _ = is_new_dir;
            }
        }
        DebouncedEventBatch::Rescan => {
            tracing::debug!("filesystem watcher requested rescan; rebuilding code index");
            rebuild_index_preserving_options(root_for_cb, rescan_options, index_cb);
        }
        _ => {}
    }
}

fn register_watches(watcher: &mut dyn Watcher, root_path: &Path) -> Result<(), CodeIntelError> {
    #[cfg(target_os = "linux")]
    {
        // Avoid exhausting inotify watches on target/, node_modules/, .git/, .worktrees/.
        let walker = ignore::WalkBuilder::new(root_path)
            .hidden(false)
            .require_git(false)
            .parents(false)
            .follow_links(false)
            .filter_entry(|entry| {
                entry.depth() == 0
                    || !entry.file_type().is_some_and(|ft| ft.is_dir())
                    || !is_ignored_dir_name(entry.file_name())
            })
            .build();
        for entry in walker.filter_map(Result::ok) {
            if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                let _ = watcher.watch(entry.path(), RecursiveMode::NonRecursive);
            }
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        watcher
            .watch(root_path, RecursiveMode::Recursive)
            .map_err(|err| CodeIntelError::Io {
                path: root_path.to_path_buf(),
                source: std::io::Error::other(err.to_string()),
            })
    }
}

fn reconcile_dir_event(index: &Arc<RwLock<CodeIndex>>, dir: &Path) -> bool {
    let lmeta = std::fs::symlink_metadata(dir);
    match lmeta {
        Err(_) => {
            if let Ok(mut idx) = index.write() {
                idx.remove_dir_prefix(dir);
            }
            false
        }
        Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {
            // Skip recursive walks on directories already known to the index (atomic file saves
            // update the parent directory's mtime, while individual file changes arrive separately).
            if index.read().is_ok_and(|idx| idx.has_indexed_dir(dir)) {
                return false;
            }
            let walker = ignore::WalkBuilder::new(dir)
                .hidden(false)
                .require_git(false)
                .parents(false)
                .follow_links(false)
                .filter_entry(|entry| {
                    entry.depth() == 0
                        || !entry.file_type().is_some_and(|ft| ft.is_dir())
                        || !is_ignored_dir_name(entry.file_name())
                })
                .build();
            for entry in walker.filter_map(Result::ok) {
                if entry.file_type().is_some_and(|ft| ft.is_file())
                    && Language::from_path(entry.path()).is_some()
                    && let Ok(mut idx) = index.write()
                {
                    let _ = idx.refresh_file(entry.path());
                }
            }
            true
        }
        _ => false,
    }
}

fn rebuild_index_preserving_options(
    root: &Path,
    options: &IndexOptions,
    index: &Arc<RwLock<CodeIndex>>,
) {
    if let Ok(rebuilt) = CodeIndex::build_with_options(root, options.clone())
        && let Ok(mut idx) = index.write()
    {
        *idx = rebuilt;
    }
}

fn should_ignore_watch_path(root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components().any(|c| is_ignored_dir_name(c.as_os_str()))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CodeIntel;
    use crate::tools::OutlineTool;
    use capy_core::config::CodeIntelConfig;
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

        let _watcher = IndexWatcher::start_with_debounce(
            dir.path(),
            Arc::clone(&index),
            Duration::from_millis(50),
        )
        .unwrap();

        // Give OS watcher a moment to arm, then modify exactly 1 file.
        tokio::time::sleep(Duration::from_millis(80)).await;
        write_file(
            dir.path(),
            "src/mod_042.rs",
            "pub fn func_042() -> usize { 42 }\npub fn newly_added_symbol() -> bool { true }\n",
        );

        let deadline = tokio::time::Instant::now() + Duration::from_millis(2500);
        loop {
            let count = index.read().unwrap().stats().parse_count;
            if count > 200 {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                panic!(
                    "watcher did not reparse modified file within timeout (parse_count={count})"
                );
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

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

    #[test]
    fn watch_ignore_strips_workspace_root_so_worktrees_are_watched() {
        let root = Path::new("/repo/.worktrees/feat-1");
        assert!(!should_ignore_watch_path(
            root,
            Path::new("/repo/.worktrees/feat-1/src/lib.rs")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/repo/.worktrees/feat-1/target/debug/out.rs")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/repo/.worktrees/feat-1/.worktrees/nested/lib.rs")
        ));
    }

    #[test]
    fn rescan_rebuild_preserves_path_guard_and_reconciles_deleted_dirs() {
        let dir = TempDir::new().unwrap();
        write_file(dir.path(), "src/ok.rs", "pub fn ok() {}\n");
        write_file(dir.path(), "src/old/mod.rs", "pub fn gone() {}\n");
        write_file(
            dir.path(),
            "secrets/keys.rs",
            "pub const KEY: &str = \"x\";\n",
        );

        let guard = PathGuard::with_extra_denies(dir.path(), &["secrets/**".into()]).unwrap();
        let opts = IndexOptions {
            path_guard: Some(guard),
            ..IndexOptions::default()
        };
        let index = Arc::new(RwLock::new(
            CodeIndex::build_with_options(dir.path(), opts.clone()).unwrap(),
        ));
        assert!(index.read().unwrap().get("secrets/keys.rs").is_none());

        // Simulated Rescan must keep deny_paths excluded.
        rebuild_index_preserving_options(dir.path(), &opts, &index);
        assert!(index.read().unwrap().get("secrets/keys.rs").is_none());
        assert!(index.read().unwrap().get("src/ok.rs").is_some());

        // Deleting a directory reconciles all entries under that prefix.
        let old_dir = dir.path().join("src/old");
        fs::remove_dir_all(&old_dir).unwrap();
        reconcile_dir_event(&index, &old_dir);
        assert!(index.read().unwrap().get("src/old/mod.rs").is_none());
    }

    #[tokio::test]
    async fn post_edit_hook_refreshes_index_synchronously_for_immediate_outline() {
        let dir = TempDir::new().unwrap();
        write_file(dir.path(), "src/lib.rs", "pub fn before() {}\n");

        let guard = PathGuard::default_for(dir.path()).unwrap();
        let ci = CodeIntel::with_lsp_manager(
            dir.path(),
            guard.clone(),
            CodeIntelConfig {
                lsp: false,
                ..CodeIntelConfig::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(ci.stats().0.parse_count, 1);

        let edit = EditFileTool::boxed_with_description_and_hook(
            guard.clone(),
            "edit_file",
            Some(ci.post_edit_hook()),
        );
        let mut reg = capy_core::tool::Registry::new();
        ci.register_tools(&mut reg, &capy_core::prompts::Prompts::builtin(), 30);

        let edit_out = edit
            .run(json!({
                "path": "src/lib.rs",
                "old_string": "pub fn before() {}",
                "new_string": "pub fn before() {}\npub fn added_immediately() -> i32 { 7 }"
            }))
            .await
            .unwrap();
        assert!(edit_out.contains("edited src/lib.rs"), "{edit_out}");
        assert_eq!(ci.stats().0.parse_count, 2);

        let outline_out = reg
            .get("outline")
            .unwrap()
            .run(json!({ "path": "src/lib.rs" }))
            .await
            .unwrap();
        assert!(
            outline_out.contains("pub fn added_immediately() -> i32 [L2]"),
            "{outline_out}"
        );
    }
}
