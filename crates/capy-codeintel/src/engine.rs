use crate::index::{CodeIndex, IndexOptions, IndexStats, count_supported_files_up_to};
use crate::lsp::{LspManager, LspStatusEntry};
use crate::model::Language;
use crate::repomap::{RepoMap, RepoMapOptions, build_repo_map};
use crate::tools::{FindDefinitionTool, FindReferencesTool, LspNavProvider, OutlineTool};
use crate::watcher::{IndexWatcher, refresh_index_sync};
use capy_core::config::CodeIntelConfig;
use capy_core::prompts::Prompts;
use capy_core::tool::{PostEditFuture, PostEditHook, Registry};
use capy_tools::PathGuard;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

/// Unified code intelligence service owning the tree-sitter index, incremental watcher,
/// optional background LSP manager, structural navigation tools, and post-edit hook.
pub struct CodeIntel {
    root: PathBuf,
    config: CodeIntelConfig,
    index: Arc<RwLock<CodeIndex>>,
    _watcher: Option<IndexWatcher>,
    lsp: Option<Arc<LspManager>>,
    guard: PathGuard,
}

impl CodeIntel {
    /// Starts code intelligence only when `config.enabled` is true and the repository
    /// contains at least `config.min_files` supported source files (`0` disables size gating).
    ///
    /// Returns `Ok(None)` without parsing or spawning watchers/LSP servers for small repos.
    pub async fn start_if_eligible(
        root: impl AsRef<Path>,
        guard: PathGuard,
        config: CodeIntelConfig,
        watch: bool,
    ) -> Result<Option<Arc<Self>>, crate::CodeIntelError> {
        if !config.enabled {
            return Ok(None);
        }
        if config.min_files > 0 {
            let root_in = root.as_ref().to_path_buf();
            let guard_bg = guard.clone();
            let min_files = config.min_files;
            let found = tokio::task::spawn_blocking(move || {
                count_supported_files_up_to(&root_in, Some(&guard_bg), min_files)
            })
            .await
            .map_err(|err| crate::CodeIntelError::Io {
                path: root.as_ref().to_path_buf(),
                source: std::io::Error::other(err.to_string()),
            })?;
            if found < min_files {
                return Ok(None);
            }
        }
        Self::start_with_options(root, guard, config, watch)
            .await
            .map(Some)
    }

    /// Initializes code intelligence with explicit control over filesystem watching
    /// (pass `watch = false` for one-shot `--dry-run` invocations).
    pub async fn start_with_options(
        root: impl AsRef<Path>,
        guard: PathGuard,
        config: CodeIntelConfig,
        watch: bool,
    ) -> Result<Arc<Self>, crate::CodeIntelError> {
        let root_in = root.as_ref().to_path_buf();
        let guard_bg = guard.clone();
        let (root_path, shared_index, watcher, detected_languages) =
            tokio::task::spawn_blocking(move || {
                let root_path = root_in
                    .canonicalize()
                    .unwrap_or_else(|_| root_in.to_path_buf());
                let index = CodeIndex::build_with_options(
                    &root_path,
                    IndexOptions {
                        path_guard: Some(guard_bg),
                        ..IndexOptions::default()
                    },
                )?;
                let detected_languages: BTreeSet<Language> =
                    index.files().values().map(|f| f.language).collect();
                let shared_index = Arc::new(RwLock::new(index));
                let watcher = if watch {
                    match IndexWatcher::start(&root_path, Arc::clone(&shared_index)) {
                        Ok(w) => Some(w),
                        Err(err) => {
                            tracing::debug!(
                                %err,
                                "codeintel watcher unavailable; relying on post-edit refreshes"
                            );
                            None
                        }
                    }
                } else {
                    None
                };
                Ok::<_, crate::CodeIntelError>((
                    root_path,
                    shared_index,
                    watcher,
                    detected_languages,
                ))
            })
            .await
            .map_err(|err| crate::CodeIntelError::Io {
                path: root.as_ref().to_path_buf(),
                source: std::io::Error::other(err.to_string()),
            })??;

        let lsp = if config.lsp && !detected_languages.is_empty() {
            Some(LspManager::start_background(
                &root_path,
                detected_languages,
                config.lsp_timeout_ms,
                config.diagnostic_severity,
                config.max_diagnostics,
            ))
        } else {
            None
        };

        Ok(Arc::new(Self {
            root: root_path,
            config,
            index: shared_index,
            _watcher: watcher,
            lsp,
            guard,
        }))
    }

    /// Creates a `CodeIntel` instance backed by a pre-constructed `LspManager` (for tests).
    #[doc(hidden)]
    pub fn with_lsp_manager(
        root: impl AsRef<Path>,
        guard: PathGuard,
        config: CodeIntelConfig,
        lsp: Option<Arc<LspManager>>,
    ) -> Result<Arc<Self>, crate::CodeIntelError> {
        let root_path = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());
        let index = CodeIndex::build_with_options(
            &root_path,
            IndexOptions {
                path_guard: Some(guard.clone()),
                ..IndexOptions::default()
            },
        )?;
        Ok(Arc::new(Self {
            root: root_path,
            config,
            index: Arc::new(RwLock::new(index)),
            _watcher: None,
            lsp,
            guard,
        }))
    }

    pub fn config(&self) -> &CodeIntelConfig {
        &self.config
    }

    pub fn stats(&self) -> (IndexStats, usize, Vec<Language>) {
        let idx = self.index.read().expect("code index lock poisoned");
        let langs: BTreeSet<Language> = idx.files().values().map(|f| f.language).collect();
        (
            idx.stats().clone(),
            idx.total_symbols(),
            langs.into_iter().collect(),
        )
    }

    pub fn lsp_statuses(&self) -> Vec<LspStatusEntry> {
        self.lsp.as_ref().map(|m| m.statuses()).unwrap_or_default()
    }

    /// Renders a PageRank-ranked, token-budgeted repo map using the configured budget
    /// (returns `None` when `repo_map` is disabled or the index has 0 symbols).
    pub fn render_repo_map(&self, focus_files: &[PathBuf]) -> Option<RepoMap> {
        self.render_repo_map_with_budget(focus_files, self.config.repo_map_tokens)
    }

    /// Renders a PageRank-ranked repo map clamped to `max_tokens` (e.g. for small context windows).
    pub fn render_repo_map_with_budget(
        &self,
        focus_files: &[PathBuf],
        max_tokens: u32,
    ) -> Option<RepoMap> {
        if !self.config.repo_map || max_tokens == 0 {
            return None;
        }
        let idx = self.index.read().expect("code index lock poisoned");
        let map = build_repo_map(
            &idx,
            &RepoMapOptions {
                max_tokens,
                focus_files: focus_files.to_vec(),
            },
        );
        if map.content.is_empty() {
            None
        } else {
            Some(map)
        }
    }

    /// Async wrapper for `render_repo_map` that runs PageRank off Tokio async worker threads.
    pub async fn render_repo_map_async(
        self: &Arc<Self>,
        focus_files: Vec<PathBuf>,
    ) -> Option<RepoMap> {
        let this = Arc::clone(self);
        tokio::task::spawn_blocking(move || this.render_repo_map(&focus_files))
            .await
            .ok()
            .flatten()
    }

    /// Registers `outline`, `find_definition`, and `find_references` into `registry`.
    pub fn register_tools(
        self: &Arc<Self>,
        registry: &mut Registry,
        prompts: &Prompts,
        timeout_secs: u64,
    ) {
        let lsp_nav: Option<Arc<dyn LspNavProvider>> = self
            .lsp
            .as_ref()
            .map(|m| Arc::clone(m) as Arc<dyn LspNavProvider>);

        registry.replace(OutlineTool::boxed(
            Arc::clone(&self.index),
            self.guard.clone(),
            prompts.tool("outline", timeout_secs),
        ));
        registry.replace(FindDefinitionTool::boxed(
            Arc::clone(&self.index),
            self.guard.clone(),
            lsp_nav.clone(),
            prompts.tool("find_definition", timeout_secs),
        ));
        registry.replace(FindReferencesTool::boxed(
            Arc::clone(&self.index),
            self.guard.clone(),
            lsp_nav,
            prompts.tool("find_references", timeout_secs),
        ));
    }

    /// Returns a `PostEditHook` handle suitable for `EditFileTool` and `WriteFileTool`.
    pub fn post_edit_hook(self: &Arc<Self>) -> Arc<dyn PostEditHook> {
        Arc::clone(self) as Arc<dyn PostEditHook>
    }

    /// Returns a concise single-line startup summary suitable for dim CLI/TUI banners.
    pub fn startup_summary(&self) -> String {
        let (stats, total_symbols, langs) = self.stats();
        let lang_list = if langs.is_empty() {
            "none".to_string()
        } else {
            langs
                .iter()
                .map(|l| l.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let lsp_part = if !self.config.lsp {
            "lsp off".to_string()
        } else {
            let statuses = self.lsp_statuses();
            if statuses.is_empty() {
                "lsp idle".to_string()
            } else {
                statuses
                    .iter()
                    .map(|s| format!("{}: {}", s.language, s.state))
                    .collect::<Vec<_>>()
                    .join("; ")
            }
        };
        format!(
            "code intelligence: {} files, {} symbols ({lang_list}, {}ms) · {lsp_part}",
            stats.files_indexed, total_symbols, stats.build_duration_ms
        )
    }

    /// Formats detailed status output for `/codeintel`.
    pub fn format_status(&self) -> String {
        let (stats, total_symbols, langs) = self.stats();
        let lang_list = if langs.is_empty() {
            "(none)".to_string()
        } else {
            langs
                .iter()
                .map(|l| l.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut out = format!(
            "Code intelligence:\n  root: {}\n  indexed: {} files ({} symbols, {} parses, initial build {}ms)\n  languages: {lang_list}\n  repo map: {} (budget: {} tokens)\n  LSP: {} (timeout: {}ms, max diagnostics: {})\n",
            self.root.display(),
            stats.files_indexed,
            total_symbols,
            stats.parse_count,
            stats.build_duration_ms,
            if self.config.repo_map { "on" } else { "off" },
            self.config.repo_map_tokens,
            if self.config.lsp { "on" } else { "off" },
            self.config.lsp_timeout_ms,
            self.config.max_diagnostics,
        );
        let statuses = self.lsp_statuses();
        if !statuses.is_empty() {
            out.push_str("  servers:\n");
            for s in statuses {
                out.push_str(&format!("    - {}: {}\n", s.language, s.state));
            }
        }
        out
    }

    /// Gracefully shuts down all running LSP child processes.
    pub async fn shutdown(&self) {
        if let Some(ref lsp) = self.lsp {
            lsp.shutdown_all().await;
        }
    }
}

impl PostEditHook for CodeIntel {
    fn on_file_written<'a>(
        &'a self,
        abs_path: PathBuf,
        rel_display: String,
        content: String,
    ) -> PostEditFuture<'a> {
        let index = Arc::clone(&self.index);
        let lsp = self.lsp.clone();
        Box::pin(async move {
            let abs_for_index = abs_path.clone();
            let _ = tokio::task::spawn_blocking(move || refresh_index_sync(&index, &abs_for_index))
                .await;

            if let Some(manager) = lsp {
                manager
                    .post_edit_diagnostics(&abs_path, &rel_display, &content)
                    .await
            } else {
                None
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsp::{LspClient, ServerSpec, detect_server_for};
    use capy_tools::{EditFileTool, WriteFileTool};
    use serde_json::json;
    use std::fs;
    use std::time::Duration;
    use tempfile::TempDir;

    const MOCK_LSP_PY: &str = r#"
import json, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()

def read_msg():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode("ascii", errors="ignore").strip()
        if not s:
            if length is not None:
                break
            continue
        if s.lower().startswith("content-length:"):
            length = int(s.split(":", 1)[1].strip())
    return json.loads(sys.stdin.buffer.read(length).decode("utf-8"))

docs = {}
while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {"definitionProvider": True, "referencesProvider": True, "textDocumentSync": 1}}})
    elif method == "textDocument/didOpen":
        docs[params["textDocument"]["uri"]] = params["textDocument"]["text"]
    elif method == "textDocument/didChange":
        docs[params["textDocument"]["uri"]] = params["contentChanges"][0]["text"]
    elif method == "textDocument/didSave":
        uri = params["textDocument"]["uri"]
        text = params.get("text") or docs.get(uri, "")
        diags = []
        for idx, line in enumerate(text.splitlines()):
            if "\"not_a_number\"" in line:
                diags.append({
                    "range": {"start": {"line": idx, "character": 4}, "end": {"line": idx, "character": 18}},
                    "severity": 1,
                    "code": "E0308",
                    "message": "mismatched types: expected `u32`, found `&str`"
                })
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}})
    elif method == "textDocument/definition":
        uri = params["textDocument"]["uri"]
        send({"jsonrpc": "2.0", "id": req_id, "result": {
            "uri": uri,
            "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 10}}
        }})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": req_id, "result": None})
    elif method == "exit":
        break
"#;

    #[tokio::test]
    async fn edit_file_and_write_file_surface_lsp_diagnostics_and_upgrade_find_definition() {
        let dir = TempDir::new().unwrap();
        let script = dir.path().join("mock_lsp.py");
        fs::write(&script, MOCK_LSP_PY).unwrap();
        let src_dir = dir.path().join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(
            src_dir.join("lib.rs"),
            "pub fn add(a: u32, b: u32) -> u32 {\n    a + b\n}\n\npub fn caller() -> u32 {\n    add(1, 2)\n}\n",
        )
        .unwrap();

        let client = LspClient::start(
            dir.path(),
            ServerSpec {
                language: Language::Rust,
                program: "python3".into(),
                args: vec!["-u".into(), script.to_string_lossy().into_owned()],
                language_id: "rust",
            },
        )
        .await
        .unwrap();

        let cfg = CodeIntelConfig::default();
        let lsp = LspManager::from_client(
            dir.path(),
            client,
            cfg.lsp_timeout_ms,
            cfg.diagnostic_severity,
            cfg.max_diagnostics,
        );
        let guard = PathGuard::default_for(dir.path()).unwrap();
        let ci = CodeIntel::with_lsp_manager(dir.path(), guard.clone(), cfg, Some(lsp)).unwrap();

        let edit = EditFileTool::boxed_with_description_and_hook(
            guard.clone(),
            "edit_file",
            Some(ci.post_edit_hook()),
        );
        let write = WriteFileTool::boxed_with_description_and_hook(
            guard.clone(),
            "write_file",
            Some(ci.post_edit_hook()),
        );

        // Broken edit surfaces LSP diagnostic right inside edit_file's output!
        let edit_result = edit
            .run(json!({
                "path": "src/lib.rs",
                "old_string": "    a + b",
                "new_string": "    \"not_a_number\""
            }))
            .await
            .unwrap();
        assert!(edit_result.contains("edited src/lib.rs"), "{edit_result}");
        assert!(
            edit_result.contains("LSP diagnostics:") && edit_result.contains("error[E0308]"),
            "expected post-edit LSP diagnostic: {edit_result}"
        );

        // Fixing via write_file clears diagnostics cleanly.
        let write_result = write
            .run(json!({
                "path": "src/lib.rs",
                "content": "pub fn add(a: u32, b: u32) -> u32 {\n    a + b\n}\n\npub fn caller() -> u32 {\n    add(1, 2)\n}\n"
            }))
            .await
            .unwrap();
        assert!(write_result.contains("wrote src/lib.rs"), "{write_result}");
        assert!(
            !write_result.contains("error[E0308]"),
            "clean write should not report old errors: {write_result}"
        );

        // find_definition upgrades to LSP when ready.
        let mut reg = Registry::new();
        ci.register_tools(&mut reg, &Prompts::builtin(), 30);
        let def_out = reg
            .get("find_definition")
            .unwrap()
            .run(json!({ "symbol": "add" }))
            .await
            .unwrap();
        assert!(def_out.contains("(via LSP)"), "{def_out}");
        assert!(def_out.contains("src/lib.rs:1"), "{def_out}");

        ci.shutdown().await;
    }

    #[tokio::test]
    async fn live_rust_analyzer_definition_and_broken_edit_diagnostics() {
        let Some(spec) = detect_server_for(Language::Rust) else {
            eprintln!("skipping live rust-analyzer test: binary not found on $PATH");
            return;
        };

        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nname = \"tiny_ra_fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        let lib_rs = dir.path().join("src/lib.rs");
        fs::write(
            &lib_rs,
            "pub fn compute(x: u32) -> u32 {\n    x + 1\n}\n\npub fn caller() -> u32 {\n    compute(41)\n}\n",
        )
        .unwrap();

        let client = match LspClient::start(dir.path(), spec).await {
            Ok(c) => c,
            Err(err) => {
                eprintln!("skipping live rust-analyzer test (failed to start): {err}");
                return;
            }
        };

        // Wait up to 15s for rust-analyzer to finish initial workspace load on this tiny crate.
        let mut resolved = Vec::new();
        let warm_deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        while tokio::time::Instant::now() < warm_deadline {
            if let Ok(locs) = client.goto_definition(&lib_rs, 6, 4).await
                && !locs.is_empty()
            {
                resolved = locs;
                break;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        assert!(
            !resolved.is_empty(),
            "rust-analyzer did not resolve definition for `compute` within 15s"
        );
        assert_eq!(resolved[0].rel_path, Path::new("src/lib.rs"));
        assert_eq!(resolved[0].line, 1);

        // Now wire CodeIntel + EditFileTool and introduce a real Rust type mismatch!
        let cfg = CodeIntelConfig {
            lsp_timeout_ms: 8_000,
            ..CodeIntelConfig::default()
        };
        let lsp = LspManager::from_client(
            dir.path(),
            client,
            cfg.lsp_timeout_ms,
            cfg.diagnostic_severity,
            cfg.max_diagnostics,
        );
        let guard = PathGuard::default_for(dir.path()).unwrap();
        let ci = CodeIntel::with_lsp_manager(dir.path(), guard.clone(), cfg, Some(lsp)).unwrap();
        let edit = EditFileTool::boxed_with_description_and_hook(
            guard,
            "edit_file",
            Some(ci.post_edit_hook()),
        );

        let result = edit
            .run(json!({
                "path": "src/lib.rs",
                "old_string": "    x + 1",
                "new_string": "    let bad: u32 = \"wrong_type\";\n    bad"
            }))
            .await
            .unwrap();
        assert!(result.contains("edited src/lib.rs"), "{result}");
        assert!(
            result.contains("LSP diagnostics:")
                && (result.to_ascii_lowercase().contains("mismatched types")
                    || result.to_ascii_lowercase().contains("expected")
                    || result.contains("E0308")),
            "expected live rust-analyzer type mismatch diagnostic in edit_file result: {result}"
        );

        ci.shutdown().await;
    }

    #[tokio::test]
    async fn start_if_eligible_gates_on_min_files_and_ignores_vendor_dirs() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("src");
        let nm = dir.path().join("node_modules/pkg");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&nm).unwrap();

        // 5 real source files + 30 vendor files inside node_modules (must be ignored)
        // + 10 files ignored via `.gitignore` (without `.git/`) + 1 oversized file (>512 KiB).
        std::fs::write(dir.path().join(".gitignore"), "ignored_gen/\n").unwrap();
        let ignored = dir.path().join("ignored_gen");
        std::fs::create_dir_all(&ignored).unwrap();
        for i in 0..10 {
            std::fs::write(ignored.join(format!("g{i}.ts")), "export const g = 1;\n").unwrap();
        }
        std::fs::write(
            src.join("huge.ts"),
            "a".repeat(crate::MAX_INDEX_FILE_BYTES as usize + 10),
        )
        .unwrap();
        for i in 0..5 {
            std::fs::write(
                src.join(format!("m{i}.ts")),
                format!("export const v{i} = {i};\n"),
            )
            .unwrap();
        }
        for i in 0..30 {
            std::fs::write(
                nm.join(format!("dep{i}.ts")),
                format!("export const d{i} = {i};\n"),
            )
            .unwrap();
        }

        let guard = PathGuard::default_for(dir.path()).unwrap();
        let cfg = CodeIntelConfig {
            lsp: false,
            min_files: 20,
            ..CodeIntelConfig::default()
        };
        assert!(
            CodeIntel::start_if_eligible(dir.path(), guard.clone(), cfg.clone(), false)
                .await
                .unwrap()
                .is_none(),
            "5 source files must skip codeintel when min_files = 20 (ignoring node_modules, .gitignore, oversized)"
        );

        // enabled = false with min_files = 0 must still stay disabled.
        let disabled_cfg = CodeIntelConfig {
            enabled: false,
            lsp: false,
            min_files: 0,
            ..CodeIntelConfig::default()
        };
        assert!(
            CodeIntel::start_if_eligible(dir.path(), guard.clone(), disabled_cfg, false)
                .await
                .unwrap()
                .is_none()
        );

        // min_files = 0 forces enable even on tiny repos.
        let force_cfg = CodeIntelConfig {
            lsp: false,
            min_files: 0,
            ..CodeIntelConfig::default()
        };
        assert!(
            CodeIntel::start_if_eligible(dir.path(), guard.clone(), force_cfg, false)
                .await
                .unwrap()
                .is_some()
        );

        // Boundary: 19 files still skips (even with symlinks present); 20 activates.
        for i in 5..19 {
            std::fs::write(
                src.join(format!("m{i}.ts")),
                format!("export const v{i} = {i};\n"),
            )
            .unwrap();
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(src.join("m0.ts"), src.join("link.ts")).unwrap();
        }
        assert!(
            CodeIntel::start_if_eligible(dir.path(), guard.clone(), cfg.clone(), false)
                .await
                .unwrap()
                .is_none(),
            "19 real files (+ symlink) must still skip when min_files = 20"
        );

        std::fs::write(src.join("m19.ts"), "export const v19 = 19;\n").unwrap();
        let ci = CodeIntel::start_if_eligible(dir.path(), guard, cfg, false)
            .await
            .unwrap()
            .expect("20 source files must activate codeintel");
        assert_eq!(ci.stats().0.files_indexed, 20);
        ci.shutdown().await;
    }
}
