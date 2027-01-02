use crate::model::Language;
use crate::tools::{LspLocation, LspNavFuture, LspNavProvider};
use capy_core::config::DiagnosticSeverityFilter;
use capy_core::tool::truncate_line;
use lsp_types::{
    ClientCapabilities, Diagnostic, DiagnosticSeverity, DidChangeTextDocumentParams,
    DidOpenTextDocumentParams, DidSaveTextDocumentParams, GotoDefinitionParams,
    GotoDefinitionResponse, InitializeParams, InitializedParams, Location, Position,
    PublishDiagnosticsParams, ReferenceContext, ReferenceParams, TextDocumentContentChangeEvent,
    TextDocumentIdentifier, TextDocumentItem, TextDocumentPositionParams, Uri,
    VersionedTextDocumentIdentifier, WorkDoneProgressParams, WorkspaceFolder,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Notify, mpsc, oneshot};

/// Cloud LLM API keys stripped from LSP child processes so untrusted projects
/// cannot read credentials exported for `capy`.
const STRIPPED_ENV_VARS: &[&str] = &["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"];

const INIT_TIMEOUT: Duration = Duration::from_secs(15);
const NAV_REQUEST_TIMEOUT: Duration = Duration::from_millis(1_500);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(150);
const EXIT_FLUSH_GRACE: Duration = Duration::from_millis(40);
const CLEAN_DIAGNOSTICS_GRACE: Duration = Duration::from_millis(500);
const MAX_RPC_MESSAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_RPC_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_RPC_HEADERS: usize = 64;
const MAX_STDERR_LINE_BYTES: usize = 4 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum LspError {
    #[error("failed to spawn LSP server `{program}`: {source}")]
    Spawn {
        program: String,
        #[source]
        source: std::io::Error,
    },
    #[error("LSP transport closed")]
    Closed,
    #[error("LSP request `{method}` timed out after {timeout:?}")]
    Timeout { method: String, timeout: Duration },
    #[error("LSP server error ({code}): {message}")]
    Rpc { code: i64, message: String },
    #[error("invalid LSP URI for {}: {detail}", path.display())]
    InvalidUri { path: PathBuf, detail: String },
    #[error("LSP serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Command specification for launching a language server over stdio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerSpec {
    pub language: Language,
    pub program: String,
    pub args: Vec<String>,
    pub language_id: &'static str,
}

/// Detects an installed language server binary on `$PATH` for `language`.
pub fn detect_server_for(language: Language) -> Option<ServerSpec> {
    let candidates: &[(&str, &[&str], &str)] = match language {
        Language::Rust => &[("rust-analyzer", &[], "rust")],
        Language::Python => &[
            ("basedpyright-langserver", &["--stdio"], "python"),
            ("pyright-langserver", &["--stdio"], "python"),
        ],
        Language::Go => &[("gopls", &[], "go")],
        Language::TypeScript => &[("typescript-language-server", &["--stdio"], "typescript")],
        Language::JavaScript => &[("typescript-language-server", &["--stdio"], "javascript")],
        Language::Java => &[("jdtls", &[], "java")],
        Language::C => &[("clangd", &[], "c")],
        Language::Cpp => &[("clangd", &[], "cpp")],
    };
    for &(program, args, language_id) in candidates {
        if find_in_path(program).is_some() {
            return Some(ServerSpec {
                language,
                program: program.to_string(),
                args: args.iter().map(|s| (*s).to_string()).collect(),
                language_id,
            });
        }
    }
    None
}

pub fn find_in_path(program: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(program);
        if is_executable(&candidate) {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{program}.exe"));
            if is_executable(&exe) {
                return Some(exe);
            }
        }
    }
    None
}

fn is_executable(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Ensures an LSP child process and all of its descendants are killed on drop.
struct ProcessGroupGuard {
    #[cfg(unix)]
    pgid: Option<libc::pid_t>,
}

impl ProcessGroupGuard {
    fn new(#[cfg_attr(not(unix), allow(unused_variables))] pid: Option<u32>) -> Self {
        #[cfg(unix)]
        let pgid = pid
            .and_then(|p| libc::pid_t::try_from(p).ok())
            .filter(|&p| p > 1);
        Self {
            #[cfg(unix)]
            pgid,
        }
    }

    fn kill_now(&mut self) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take()
            && pgid > 1
        {
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Returns the LSP `languageId` for `path` (handling `.tsx`, `.jsx`, `.js`, and C/C++ variants
/// even when multiple languages share one server process like `typescript-language-server` or `clangd`).
pub fn language_id_for(spec: &ServerSpec, path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match (spec.language, ext.as_deref()) {
        (Language::TypeScript | Language::JavaScript, Some("tsx")) => "typescriptreact",
        (Language::TypeScript | Language::JavaScript, Some("ts" | "mts" | "cts")) => "typescript",
        (Language::TypeScript | Language::JavaScript, Some("jsx")) => "javascriptreact",
        (Language::TypeScript | Language::JavaScript, Some("js" | "mjs" | "cjs")) => "javascript",
        (Language::C | Language::Cpp, Some("c" | "h")) => "c",
        (
            Language::C | Language::Cpp,
            Some("cc" | "cpp" | "cxx" | "c++" | "hh" | "hpp" | "hxx" | "h++" | "ipp" | "tpp"),
        ) => "cpp",
        _ => spec.language_id,
    }
}

/// Lifecycle state of an LSP server connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerState {
    Starting,
    Ready,
    Stopped,
}

#[derive(Debug, Clone)]
struct StoredDiagnostics {
    seq: u64,
    version: Option<i32>,
    diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Clone)]
struct OpenDoc {
    version: i32,
    last_text: String,
}

/// Result of waiting for post-edit diagnostics from an LSP server.
#[derive(Debug, Clone)]
pub enum DiagnosticsWait {
    /// Diagnostics arrived after the edit (may be empty if the file is clean).
    Received(Vec<Diagnostic>),
    /// Server is still starting/indexing or did not publish within the timeout window.
    TimedOut,
}

type PendingMap = Arc<Mutex<HashMap<i64, oneshot::Sender<Result<Value, LspError>>>>>;

/// Crash-tolerant stdio JSON-RPC 2.0 LSP client for one language server process.
pub struct LspClient {
    spec: ServerSpec,
    root: PathBuf,
    writer_tx: mpsc::UnboundedSender<Value>,
    pending: PendingMap,
    next_id: AtomicI64,
    open_docs: Mutex<HashMap<PathBuf, OpenDoc>>,
    diagnostics: Arc<Mutex<HashMap<String, StoredDiagnostics>>>,
    diag_notify: Arc<Notify>,
    ready: Arc<Mutex<ServerState>>,
    child: Arc<Mutex<Option<Child>>>,
    pgid_guard: Mutex<ProcessGroupGuard>,
    _ephemeral_data_dir: Option<tempfile::TempDir>,
    _tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

fn prepare_jdtls_data_dir(spec: &ServerSpec) -> Result<Option<tempfile::TempDir>, LspError> {
    if spec.language != Language::Java {
        return Ok(None);
    }
    let bin = Path::new(&spec.program)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if !bin.eq_ignore_ascii_case("jdtls") && !bin.eq_ignore_ascii_case("jdtls.exe") {
        return Ok(None);
    }
    if spec.args.iter().any(|a| a == "-data") {
        return Ok(None);
    }
    tempfile::Builder::new()
        .prefix("capy-jdtls-")
        .tempdir()
        .map(Some)
        .map_err(|source| LspError::Spawn {
            program: spec.program.clone(),
            source,
        })
}

impl LspClient {
    /// Spawns the configured LSP server and completes the `initialize` / `initialized` handshake.
    pub async fn start(root: impl AsRef<Path>, spec: ServerSpec) -> Result<Arc<Self>, LspError> {
        let root = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());

        let ephemeral_data_dir = prepare_jdtls_data_dir(&spec)?;
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args);
        if let Some(ref data_dir) = ephemeral_data_dir {
            cmd.arg("-data").arg(data_dir.path());
        }
        cmd.current_dir(&root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for var in STRIPPED_ENV_VARS {
            cmd.env_remove(var);
        }
        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = cmd.spawn().map_err(|source| LspError::Spawn {
            program: spec.program.clone(),
            source,
        })?;
        let pgid_guard = ProcessGroupGuard::new(child.id());

        let stdin = child.stdin.take().ok_or(LspError::Closed)?;
        let stdout = child.stdout.take().ok_or(LspError::Closed)?;
        let stderr = child.stderr.take();

        let (writer_tx, mut writer_rx) = mpsc::unbounded_channel::<Value>();
        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let diagnostics: Arc<Mutex<HashMap<String, StoredDiagnostics>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let diag_seq = Arc::new(AtomicU64::new(0));
        let diag_notify = Arc::new(Notify::new());
        let ready = Arc::new(Mutex::new(ServerState::Starting));
        let child_slot = Arc::new(Mutex::new(Some(child)));

        let mut tasks = Vec::new();

        // Writer task: frames JSON-RPC messages with Content-Length headers.
        let writer_handle = tokio::spawn(async move {
            let mut stdin = stdin;
            while let Some(msg) = writer_rx.recv().await {
                let Ok(body) = serde_json::to_vec(&msg) else {
                    continue;
                };
                let header = format!("Content-Length: {}\r\n\r\n", body.len());
                if stdin.write_all(header.as_bytes()).await.is_err() {
                    break;
                }
                if stdin.write_all(&body).await.is_err() {
                    break;
                }
                if stdin.flush().await.is_err() {
                    break;
                }
            }
        });
        tasks.push(writer_handle);

        // Stderr drain task: read raw bytes and discard bytes past `MAX_STDERR_LINE_BYTES`
        // until `\n` so long server logs or non-UTF-8 output never close the pipe (SIGPIPE).
        if let Some(stderr) = stderr {
            let prog = spec.program.clone();
            tasks.push(tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut buf = Vec::with_capacity(256);
                loop {
                    buf.clear();
                    match read_line_bytes_bounded(
                        &mut reader,
                        &mut buf,
                        MAX_STDERR_LINE_BYTES,
                        false,
                    )
                    .await
                    {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let line = String::from_utf8_lossy(&buf);
                            let trimmed = line.trim_end_matches(['\r', '\n']);
                            if !trimmed.is_empty() {
                                tracing::debug!(
                                    target: "capy_codeintel::lsp",
                                    server = %prog,
                                    "{trimmed}"
                                );
                            }
                        }
                    }
                }
            }));
        }

        // Reader task: parses Content-Length framed messages and dispatches responses/notifications.
        let pending_reader = Arc::clone(&pending);
        let diagnostics_reader = Arc::clone(&diagnostics);
        let diag_seq_reader = Arc::clone(&diag_seq);
        let diag_notify_reader = Arc::clone(&diag_notify);
        let writer_reply_tx = writer_tx.clone();
        let ready_reader = Arc::clone(&ready);
        let child_reader = Arc::clone(&child_slot);

        let reader_handle = tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            while let Some(msg) = read_rpc_message(&mut reader).await {
                let has_id = msg.get("id").is_some_and(|v| !v.is_null());
                let method = msg.get("method").and_then(Value::as_str);

                match (has_id, method) {
                    // Response to our request.
                    (true, None) => {
                        if let Some(id) = msg.get("id").and_then(Value::as_i64)
                            && let Some(tx) = pending_reader.lock().unwrap().remove(&id)
                        {
                            if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
                                let code =
                                    err.get("code").and_then(Value::as_i64).unwrap_or(-32603);
                                let message = err
                                    .get("message")
                                    .and_then(Value::as_str)
                                    .unwrap_or("unknown LSP error")
                                    .to_string();
                                let _ = tx.send(Err(LspError::Rpc { code, message }));
                            } else {
                                let result = msg.get("result").cloned().unwrap_or(Value::Null);
                                let _ = tx.send(Ok(result));
                            }
                        }
                    }
                    // Server-to-client request (e.g. window/workDoneProgress/create,
                    // client/registerCapability, workspace/configuration). Reply immediately
                    // so servers like rust-analyzer never deadlock waiting for an answer.
                    (true, Some(req_method)) => {
                        let id = msg.get("id").cloned().unwrap_or(Value::Null);
                        let result = if req_method == "workspace/configuration" {
                            let count = msg
                                .pointer("/params/items")
                                .and_then(Value::as_array)
                                .map_or(1, Vec::len);
                            Value::Array(vec![Value::Null; count])
                        } else {
                            Value::Null
                        };
                        let _ = writer_reply_tx.send(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": result,
                        }));
                    }
                    // Server notification.
                    (false, Some("textDocument/publishDiagnostics")) => {
                        if let Some(params_val) = msg.get("params")
                            && let Ok(params) = serde_json::from_value::<PublishDiagnosticsParams>(
                                params_val.clone(),
                            )
                        {
                            let uri_key = normalize_uri_key(&params.uri);
                            let seq = diag_seq_reader.fetch_add(1, Ordering::SeqCst) + 1;
                            diagnostics_reader.lock().unwrap().insert(
                                uri_key,
                                StoredDiagnostics {
                                    seq,
                                    version: params.version,
                                    diagnostics: params.diagnostics,
                                },
                            );
                            diag_notify_reader.notify_waiters();
                        }
                    }
                    _ => {}
                }
            }

            // Transport closed: fail all pending requests, mark stopped, and reap exited child.
            let drained: Vec<_> = pending_reader
                .lock()
                .unwrap()
                .drain()
                .map(|(_, tx)| tx)
                .collect();
            for tx in drained {
                let _ = tx.send(Err(LspError::Closed));
            }
            *ready_reader.lock().unwrap() = ServerState::Stopped;
            diag_notify_reader.notify_waiters();
            if let Ok(mut slot) = child_reader.lock()
                && let Some(mut c) = slot.take()
            {
                tokio::spawn(async move {
                    let _ = tokio::time::timeout(Duration::from_millis(200), c.wait()).await;
                    let _ = c.start_kill();
                });
            }
        });
        tasks.push(reader_handle);

        let client = Arc::new(Self {
            spec,
            root,
            writer_tx,
            pending,
            next_id: AtomicI64::new(1),
            open_docs: Mutex::new(HashMap::new()),
            diagnostics,
            diag_notify,
            ready,
            child: child_slot,
            pgid_guard: Mutex::new(pgid_guard),
            _ephemeral_data_dir: ephemeral_data_dir,
            _tasks: Mutex::new(tasks),
        });

        client.initialize().await?;
        Ok(client)
    }

    async fn initialize(&self) -> Result<(), LspError> {
        let root_uri = path_to_uri(&self.root)?;
        let folder_name = self
            .root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace")
            .to_string();

        #[allow(deprecated)]
        let params = InitializeParams {
            process_id: Some(std::process::id()),
            root_uri: Some(root_uri.clone()),
            workspace_folders: Some(vec![WorkspaceFolder {
                uri: root_uri,
                name: folder_name,
            }]),
            capabilities: ClientCapabilities::default(),
            ..InitializeParams::default()
        };

        let _resp = self
            .request("initialize", serde_json::to_value(params)?, INIT_TIMEOUT)
            .await?;
        self.notify("initialized", serde_json::to_value(InitializedParams {})?)?;

        *self.ready.lock().unwrap() = ServerState::Ready;
        Ok(())
    }

    pub fn spec(&self) -> &ServerSpec {
        &self.spec
    }

    pub fn state(&self) -> ServerState {
        self.ready.lock().unwrap().clone()
    }

    pub fn is_ready(&self) -> bool {
        matches!(self.state(), ServerState::Ready)
    }

    /// Sends a JSON-RPC request and awaits its response up to `timeout`.
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, LspError> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);

        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if self.writer_tx.send(payload).is_err() {
            self.pending.lock().unwrap().remove(&id);
            return Err(LspError::Closed);
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(LspError::Closed),
            Err(_) => {
                self.pending.lock().unwrap().remove(&id);
                let _ = self.notify("$/cancelRequest", json!({ "id": id }));
                Err(LspError::Timeout {
                    method: method.to_string(),
                    timeout,
                })
            }
        }
    }

    /// Sends a JSON-RPC notification without expecting a response.
    pub fn notify(&self, method: &str, params: Value) -> Result<(), LspError> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.writer_tx.send(payload).map_err(|_| LspError::Closed)
    }

    /// Ensures a document is opened and synchronized with current on-disk contents.
    ///
    /// Holds `open_docs` across the non-blocking channel enqueue so concurrent calls never
    /// emit duplicate `didOpen` or out-of-order `didChange` versions, and resyncs files modified
    /// externally (e.g. by `bash` or `git checkout`).
    pub async fn ensure_open(&self, abs_path: &Path) -> Result<Uri, LspError> {
        let canon = tokio::fs::canonicalize(abs_path)
            .await
            .unwrap_or_else(|_| abs_path.to_path_buf());
        let uri = path_to_uri(&canon)?;

        let text = match tokio::fs::metadata(&canon).await {
            Ok(meta) if meta.len() <= crate::MAX_INDEX_FILE_BYTES => {
                tokio::fs::read_to_string(&canon).await.unwrap_or_default()
            }
            _ => String::new(),
        };

        let lang_id = language_id_for(&self.spec, &canon);
        let mut docs = self.open_docs.lock().unwrap();
        match docs.entry(canon) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                let params = DidOpenTextDocumentParams {
                    text_document: TextDocumentItem {
                        uri: uri.clone(),
                        language_id: lang_id.to_string(),
                        version: 1,
                        text: text.clone(),
                    },
                };
                self.notify("textDocument/didOpen", serde_json::to_value(params)?)?;
                slot.insert(OpenDoc {
                    version: 1,
                    last_text: text,
                });
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let doc = slot.get_mut();
                if !text.is_empty() && doc.last_text != text {
                    let next_ver = doc.version + 1;
                    let change_params = DidChangeTextDocumentParams {
                        text_document: VersionedTextDocumentIdentifier {
                            uri: uri.clone(),
                            version: next_ver,
                        },
                        content_changes: vec![TextDocumentContentChangeEvent {
                            range: None,
                            range_length: None,
                            text: text.clone(),
                        }],
                    };
                    self.notify(
                        "textDocument/didChange",
                        serde_json::to_value(change_params)?,
                    )?;
                    doc.version = next_ver;
                    doc.last_text = text;
                }
            }
        }
        Ok(uri)
    }

    /// Synchronizes an edited file (`didOpen` if needed, `didChange`, and `didSave`) and waits
    /// up to `timeout` for updated `textDocument/publishDiagnostics`.
    pub async fn sync_and_wait_diagnostics(
        &self,
        abs_path: &Path,
        content: &str,
        timeout: Duration,
    ) -> Result<DiagnosticsWait, LspError> {
        match self.state() {
            ServerState::Stopped => return Err(LspError::Closed),
            ServerState::Starting => return Ok(DiagnosticsWait::TimedOut),
            ServerState::Ready => {}
        }
        let canon = tokio::fs::canonicalize(abs_path)
            .await
            .unwrap_or_else(|_| abs_path.to_path_buf());
        let uri = path_to_uri(&canon)?;
        let uri_key = normalize_uri_key(&uri);

        let before_seq = self
            .diagnostics
            .lock()
            .unwrap()
            .get(&uri_key)
            .map_or(0, |d| d.seq);

        // Register waiter BEFORE sending notifications AND call `.enable()` so a fast reply
        // arriving before the first `.await` can never be missed.
        let notified = self.diag_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let lang_id = language_id_for(&self.spec, &canon);
        let expected_version = {
            let mut docs = self.open_docs.lock().unwrap();
            let ver = match docs.entry(canon) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    let open_params = DidOpenTextDocumentParams {
                        text_document: TextDocumentItem {
                            uri: uri.clone(),
                            language_id: lang_id.to_string(),
                            version: 1,
                            text: content.to_string(),
                        },
                    };
                    self.notify("textDocument/didOpen", serde_json::to_value(open_params)?)?;
                    slot.insert(OpenDoc {
                        version: 1,
                        last_text: content.to_string(),
                    });
                    1
                }
                std::collections::hash_map::Entry::Occupied(mut slot) => {
                    let doc = slot.get_mut();
                    let next_ver = doc.version + 1;
                    let change_params = DidChangeTextDocumentParams {
                        text_document: VersionedTextDocumentIdentifier {
                            uri: uri.clone(),
                            version: next_ver,
                        },
                        content_changes: vec![TextDocumentContentChangeEvent {
                            range: None,
                            range_length: None,
                            text: content.to_string(),
                        }],
                    };
                    self.notify(
                        "textDocument/didChange",
                        serde_json::to_value(change_params)?,
                    )?;
                    doc.version = next_ver;
                    doc.last_text = content.to_string();
                    next_ver
                }
            };
            // Enqueue `didSave` under the same lock so wire order stays strictly serialized.
            let save_params = DidSaveTextDocumentParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                text: Some(content.to_string()),
            };
            self.notify("textDocument/didSave", serde_json::to_value(save_params)?)?;
            ver
        };

        let deadline = Instant::now()
            .checked_add(timeout)
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(300));

        loop {
            if matches!(self.state(), ServerState::Stopped) {
                return Err(LspError::Closed);
            }
            let current = self.diagnostics.lock().unwrap().get(&uri_key).cloned();
            if let Some(stored) = current
                && stored.seq > before_seq
                && stored.version.is_none_or(|v| v >= expected_version)
            {
                if !stored.diagnostics.is_empty() {
                    return Ok(DiagnosticsWait::Received(stored.diagnostics));
                }
                // If an empty diagnostic notification arrives (e.g. rust-analyzer flushing prior
                // state on `didChange`/`didSave` right before flycheck finishes), wait briefly
                // (bounded by deadline) for any follow-up non-empty notification for THIS document.
                let grace_deadline = deadline.min(Instant::now() + CLEAN_DIAGNOSTICS_GRACE);
                let mut empty_seq = stored.seq;
                loop {
                    if matches!(self.state(), ServerState::Stopped) {
                        return Err(LspError::Closed);
                    }
                    let grace_wait = self.diag_notify.notified();
                    tokio::pin!(grace_wait);
                    grace_wait.as_mut().enable();
                    if let Some(latest) = self.diagnostics.lock().unwrap().get(&uri_key).cloned()
                        && latest.seq > empty_seq
                        && latest.version.is_none_or(|v| v >= expected_version)
                    {
                        if !latest.diagnostics.is_empty() {
                            return Ok(DiagnosticsWait::Received(latest.diagnostics));
                        }
                        // Another empty flush arrived before flycheck; keep waiting until grace_deadline.
                        empty_seq = latest.seq;
                    }
                    let rem = grace_deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() || tokio::time::timeout(rem, &mut grace_wait).await.is_err() {
                        let latest = self
                            .diagnostics
                            .lock()
                            .unwrap()
                            .get(&uri_key)
                            .filter(|d| d.version.is_none_or(|v| v >= expected_version))
                            .map(|d| d.diagnostics.clone())
                            .unwrap_or_default();
                        return Ok(DiagnosticsWait::Received(latest));
                    }
                }
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(DiagnosticsWait::TimedOut);
            }

            if tokio::time::timeout(remaining, &mut notified)
                .await
                .is_err()
            {
                return Ok(DiagnosticsWait::TimedOut);
            }
            notified.set(self.diag_notify.notified());
            notified.as_mut().enable();
        }
    }

    /// Queries `textDocument/definition` at a 1-based line and 0-based UTF-16 column.
    pub async fn goto_definition(
        &self,
        abs_path: &Path,
        line_1based: usize,
        col_utf16: usize,
    ) -> Result<Vec<LspLocation>, LspError> {
        if !self.is_ready() {
            return Ok(Vec::new());
        }
        let uri = self.ensure_open(abs_path).await?;
        let params = GotoDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: Position {
                    line: line_1based.saturating_sub(1) as u32,
                    character: col_utf16 as u32,
                },
            },
            work_done_progress_params: WorkDoneProgressParams::default(),
            partial_result_params: Default::default(),
        };

        let val = self
            .request(
                "textDocument/definition",
                serde_json::to_value(params)?,
                NAV_REQUEST_TIMEOUT,
            )
            .await?;
        if val.is_null() {
            return Ok(Vec::new());
        }
        let resp: GotoDefinitionResponse = serde_json::from_value(val)?;
        let mut out = Vec::new();
        match resp {
            GotoDefinitionResponse::Scalar(loc) => {
                if let Some(l) = location_to_rel(&self.root, &loc) {
                    out.push(l);
                }
            }
            GotoDefinitionResponse::Array(locs) => {
                for loc in locs {
                    if let Some(l) = location_to_rel(&self.root, &loc) {
                        out.push(l);
                    }
                }
            }
            GotoDefinitionResponse::Link(links) => {
                for link in links {
                    if let Some(rel_path) = uri_to_rel_path(&self.root, &link.target_uri) {
                        out.push(LspLocation {
                            rel_path,
                            line: link.target_selection_range.start.line as usize + 1,
                            col_utf16: link.target_selection_range.start.character as usize,
                        });
                    }
                }
            }
        }
        Ok(out)
    }

    /// Queries `textDocument/references` at a 1-based line and 0-based UTF-16 column.
    pub async fn find_references(
        &self,
        abs_path: &Path,
        line_1based: usize,
        col_utf16: usize,
    ) -> Result<Vec<LspLocation>, LspError> {
        if !self.is_ready() {
            return Ok(Vec::new());
        }
        let uri = self.ensure_open(abs_path).await?;
        let params = ReferenceParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: Position {
                    line: line_1based.saturating_sub(1) as u32,
                    character: col_utf16 as u32,
                },
            },
            work_done_progress_params: WorkDoneProgressParams::default(),
            partial_result_params: Default::default(),
            context: ReferenceContext {
                include_declaration: false,
            },
        };

        let val = self
            .request(
                "textDocument/references",
                serde_json::to_value(params)?,
                NAV_REQUEST_TIMEOUT,
            )
            .await?;
        if val.is_null() {
            return Ok(Vec::new());
        }
        let locs: Vec<Location> = serde_json::from_value(val)?;
        Ok(locs
            .iter()
            .filter_map(|loc| location_to_rel(&self.root, loc))
            .collect())
    }

    /// Gracefully sends `shutdown` + `exit`, gives the server a brief grace window to exit
    /// cleanly, and then terminates the process group.
    pub async fn shutdown(&self) {
        let _ = self
            .request("shutdown", Value::Null, SHUTDOWN_TIMEOUT)
            .await;
        let _ = self.notify("exit", Value::Null);
        *self.ready.lock().unwrap() = ServerState::Stopped;
        let maybe_child = self.child.lock().ok().and_then(|mut s| s.take());
        if let Some(mut child) = maybe_child {
            let _ = tokio::time::timeout(EXIT_FLUSH_GRACE, child.wait()).await;
            let _ = child.start_kill();
        }
        self.terminate_now();
    }

    fn terminate_now(&self) {
        if let Ok(mut guard) = self.pgid_guard.lock() {
            guard.kill_now();
        }
        if let Ok(mut child_slot) = self.child.lock()
            && let Some(mut child) = child_slot.take()
        {
            let _ = child.start_kill();
        }
        if let Ok(mut tasks) = self._tasks.lock() {
            for handle in tasks.drain(..) {
                handle.abort();
            }
        }
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        self.terminate_now();
    }
}

/// Manages eagerly-spawned background LSP clients per detected project language.
pub struct LspManager {
    clients: Arc<Mutex<BTreeMap<Language, LspSlot>>>,
    start_tasks: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>>,
    shutting_down: Arc<AtomicBool>,
    timeout: Duration,
    severity_filter: DiagnosticSeverityFilter,
    max_diagnostics: usize,
}

#[derive(Clone)]
enum LspSlot {
    Starting { program: String },
    Ready(Arc<LspClient>),
    Unavailable { reason: String },
    Stopped { program: String },
}

/// Snapshot of one language server's status for `/codeintel` and startup notices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspStatusEntry {
    pub language: Language,
    pub state: String,
}

impl LspManager {
    /// Starts background LSP initialization for every detected language present in `languages`.
    ///
    /// Never fails if a language server binary is missing — unavailable languages degrade
    /// silently to tree-sitter-only mode.
    pub fn start_background(
        root: impl AsRef<Path>,
        languages: impl IntoIterator<Item = Language>,
        timeout_ms: u64,
        severity_filter: DiagnosticSeverityFilter,
        max_diagnostics: usize,
    ) -> Arc<Self> {
        let resolved: Vec<(Language, Option<ServerSpec>)> = languages
            .into_iter()
            .map(|lang| (lang, detect_server_for(lang)))
            .collect();
        Self::start_background_resolved(
            root,
            resolved,
            timeout_ms,
            severity_filter,
            max_diagnostics,
        )
    }

    fn start_background_resolved(
        root: impl AsRef<Path>,
        resolved: Vec<(Language, Option<ServerSpec>)>,
        timeout_ms: u64,
        severity_filter: DiagnosticSeverityFilter,
        max_diagnostics: usize,
    ) -> Arc<Self> {
        let root = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());
        let clients = Arc::new(Mutex::new(BTreeMap::new()));
        let start_tasks = Arc::new(Mutex::new(Vec::new()));
        let shutting_down = Arc::new(AtomicBool::new(false));

        let manager = Arc::new(Self {
            clients: Arc::clone(&clients),
            start_tasks: Arc::clone(&start_tasks),
            shutting_down: Arc::clone(&shutting_down),
            timeout: Duration::from_millis(timeout_ms),
            severity_filter,
            max_diagnostics,
        });

        // Deduplicate shared LSP binaries across languages (e.g. `typescript-language-server`
        // for TS+JS, `clangd` for C+C++) so a single process serves the whole workspace.
        let mut grouped: Vec<(ServerSpec, Vec<Language>)> = Vec::new();
        for (lang, maybe_spec) in resolved {
            if let Some(spec) = maybe_spec {
                let prog = spec.program.clone();
                clients.lock().unwrap().insert(
                    lang,
                    LspSlot::Starting {
                        program: prog.clone(),
                    },
                );
                if let Some((_, langs)) = grouped
                    .iter_mut()
                    .find(|(s, _)| s.program == spec.program && s.args == spec.args)
                {
                    if !langs.contains(&lang) {
                        langs.push(lang);
                    }
                } else {
                    grouped.push((spec, vec![lang]));
                }
            } else {
                clients.lock().unwrap().insert(
                    lang,
                    LspSlot::Unavailable {
                        reason: "language server not found on $PATH".into(),
                    },
                );
            }
        }

        for (spec, langs) in grouped {
            let prog = spec.program.clone();
            let clients_bg = Arc::clone(&clients);
            let shutting_bg = Arc::clone(&shutting_down);
            let root_bg = root.clone();
            let handle = tokio::spawn(async move {
                match LspClient::start(&root_bg, spec).await {
                    Ok(client) => {
                        let aborted = {
                            let mut guard = clients_bg.lock().unwrap();
                            if shutting_bg.load(Ordering::SeqCst) {
                                true
                            } else {
                                tracing::debug!(
                                    target: "capy_codeintel::lsp",
                                    languages = ?langs,
                                    server = %prog,
                                    "LSP server ready"
                                );
                                for lang in langs {
                                    guard.insert(lang, LspSlot::Ready(Arc::clone(&client)));
                                }
                                false
                            }
                        };
                        if aborted {
                            client.shutdown().await;
                        }
                    }
                    Err(err) => {
                        let mut guard = clients_bg.lock().unwrap();
                        if shutting_bg.load(Ordering::SeqCst) {
                            return;
                        }
                        tracing::debug!(
                            target: "capy_codeintel::lsp",
                            languages = ?langs,
                            server = %prog,
                            %err,
                            "LSP server failed to start; falling back to tree-sitter"
                        );
                        for lang in langs {
                            guard.insert(
                                lang,
                                LspSlot::Unavailable {
                                    reason: format!("{prog}: {err}"),
                                },
                            );
                        }
                    }
                }
            });
            start_tasks.lock().unwrap().push(handle);
        }

        manager
    }

    /// Creates a manager pre-populated with a single ready client (useful for tests/mock LSPs).
    pub fn from_client(
        _root: impl AsRef<Path>,
        client: Arc<LspClient>,
        timeout_ms: u64,
        severity_filter: DiagnosticSeverityFilter,
        max_diagnostics: usize,
    ) -> Arc<Self> {
        let mut map = BTreeMap::new();
        map.insert(client.spec().language, LspSlot::Ready(client));
        Arc::new(Self {
            clients: Arc::new(Mutex::new(map)),
            start_tasks: Arc::new(Mutex::new(Vec::new())),
            shutting_down: Arc::new(AtomicBool::new(false)),
            timeout: Duration::from_millis(timeout_ms),
            severity_filter,
            max_diagnostics,
        })
    }

    pub fn statuses(&self) -> Vec<LspStatusEntry> {
        let guard = self.clients.lock().unwrap();
        guard
            .iter()
            .map(|(&language, slot)| {
                let state = match slot {
                    LspSlot::Starting { program } => format!("starting ({program})"),
                    LspSlot::Ready(c) => match c.state() {
                        ServerState::Ready => format!("ready ({})", c.spec().program),
                        ServerState::Starting => format!("starting ({})", c.spec().program),
                        ServerState::Stopped => format!("stopped ({})", c.spec().program),
                    },
                    LspSlot::Unavailable { reason } => format!("unavailable ({reason})"),
                    LspSlot::Stopped { program } => format!("stopped ({program})"),
                };
                LspStatusEntry { language, state }
            })
            .collect()
    }

    fn client_for(&self, language: Language) -> Option<Result<Arc<LspClient>, bool>> {
        let guard = self.clients.lock().unwrap();
        match guard.get(&language)? {
            LspSlot::Ready(c) if c.is_ready() => Some(Ok(Arc::clone(c))),
            LspSlot::Starting { .. } => Some(Err(true)),
            _ => None,
        }
    }

    /// Syncs a written file and formats post-edit diagnostics (or a brief deferred/indexing note).
    pub async fn post_edit_diagnostics(
        &self,
        abs_path: &Path,
        rel_display: &str,
        content: &str,
    ) -> Option<String> {
        let lang = Language::from_path(abs_path)?;
        let client = match self.client_for(lang)? {
            Ok(c) => c,
            Err(_starting) => {
                return Some("[lsp: still indexing, diagnostics unavailable]".into());
            }
        };

        match client
            .sync_and_wait_diagnostics(abs_path, content, self.timeout)
            .await
        {
            Ok(DiagnosticsWait::Received(diags)) => format_diagnostics(
                rel_display,
                &diags,
                self.severity_filter,
                self.max_diagnostics,
            ),
            Ok(DiagnosticsWait::TimedOut) => {
                Some("[lsp: still indexing, diagnostics unavailable]".into())
            }
            Err(err) => {
                tracing::debug!(target: "capy_codeintel::lsp", %err, "post-edit LSP sync failed");
                None
            }
        }
    }

    /// Gracefully shuts down all running and in-flight language server processes.
    pub async fn shutdown_all(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        if let Ok(mut tasks) = self.start_tasks.lock() {
            for handle in tasks.drain(..) {
                handle.abort();
            }
        }
        let ready_clients: Vec<Arc<LspClient>> = {
            let mut guard = self.clients.lock().unwrap();
            let mut out: Vec<Arc<LspClient>> = Vec::new();
            for slot in guard.values_mut() {
                match slot {
                    LspSlot::Ready(c) => {
                        let prog = c.spec().program.clone();
                        if !out.iter().any(|existing| Arc::ptr_eq(existing, c)) {
                            out.push(Arc::clone(c));
                        }
                        *slot = LspSlot::Stopped { program: prog };
                    }
                    LspSlot::Starting { program } => {
                        let prog = program.clone();
                        *slot = LspSlot::Stopped { program: prog };
                    }
                    _ => {}
                }
            }
            out
        };
        let mut set = tokio::task::JoinSet::new();
        for c in ready_clients {
            set.spawn(async move {
                c.shutdown().await;
            });
        }
        while set.join_next().await.is_some() {}
    }
}

impl Drop for LspManager {
    fn drop(&mut self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        if let Ok(mut tasks) = self.start_tasks.lock() {
            for handle in tasks.drain(..) {
                handle.abort();
            }
        }
        if let Ok(guard) = self.clients.lock() {
            let mut seen: Vec<*const LspClient> = Vec::new();
            for slot in guard.values() {
                if let LspSlot::Ready(c) = slot {
                    let ptr = Arc::as_ptr(c);
                    if !seen.contains(&ptr) {
                        seen.push(ptr);
                        c.terminate_now();
                    }
                }
            }
        }
    }
}

impl LspNavProvider for LspManager {
    fn goto_definition<'a>(
        &'a self,
        language: Language,
        abs_path: PathBuf,
        line_1based: usize,
        col_utf16: usize,
    ) -> LspNavFuture<'a> {
        Box::pin(async move {
            let Ok(client) = self.client_for(language)? else {
                return None;
            };
            client
                .goto_definition(&abs_path, line_1based, col_utf16)
                .await
                .ok()
                .filter(|v| !v.is_empty())
        })
    }

    fn find_references<'a>(
        &'a self,
        language: Language,
        abs_path: PathBuf,
        line_1based: usize,
        col_utf16: usize,
    ) -> LspNavFuture<'a> {
        Box::pin(async move {
            let Ok(client) = self.client_for(language)? else {
                return None;
            };
            client
                .find_references(&abs_path, line_1based, col_utf16)
                .await
                .ok()
                .filter(|v| !v.is_empty())
        })
    }
}

/// Formats LSP diagnostics for a single edited file: errors first, then warnings (if enabled),
/// capped to `max_diagnostics`. Returns `None` when there are no matching diagnostics.
pub fn format_diagnostics(
    rel_display: &str,
    diagnostics: &[Diagnostic],
    filter: DiagnosticSeverityFilter,
    max_diagnostics: usize,
) -> Option<String> {
    if max_diagnostics == 0 {
        return None;
    }

    let mut filtered: Vec<&Diagnostic> = diagnostics
        .iter()
        .filter(|d| match d.severity {
            Some(DiagnosticSeverity::ERROR) | None => true,
            Some(DiagnosticSeverity::WARNING) => {
                matches!(filter, DiagnosticSeverityFilter::ErrorsAndWarnings)
            }
            _ => false,
        })
        .collect();

    if filtered.is_empty() {
        return None;
    }

    // Sort: errors before warnings, then by line and column.
    filtered.sort_by_key(|d| {
        let sev_rank = match d.severity {
            Some(DiagnosticSeverity::ERROR) | None => 0u8,
            Some(DiagnosticSeverity::WARNING) => 1u8,
            _ => 2u8,
        };
        (sev_rank, d.range.start.line, d.range.start.character)
    });

    let total = filtered.len();
    let mut out = String::from("LSP diagnostics:\n");
    for d in filtered.into_iter().take(max_diagnostics) {
        let line = d.range.start.line + 1;
        let col = d.range.start.character + 1;
        let sev = match d.severity {
            Some(DiagnosticSeverity::WARNING) => "warning",
            _ => "error",
        };
        let code = match &d.code {
            Some(lsp_types::NumberOrString::String(s)) => format!("[{s}]"),
            Some(lsp_types::NumberOrString::Number(n)) => format!("[{n}]"),
            None => String::new(),
        };
        let first_line = truncate_line(d.message.lines().next().unwrap_or("").trim());
        out.push_str(&format!(
            "{rel_display}:{line}:{col} {sev}{code}: {first_line}\n"
        ));
    }
    if total > max_diagnostics {
        out.push_str(&format!(
            "[showing first {max_diagnostics} of {total} diagnostics]\n"
        ));
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// JSON-RPC Content-Length framing & URI helpers
// ---------------------------------------------------------------------------

async fn read_line_bytes_bounded<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
    error_on_overflow: bool,
) -> std::io::Result<usize> {
    let mut total = 0usize;
    loop {
        let avail = reader.fill_buf().await?;
        if avail.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            let keep = take.min(max_bytes.saturating_sub(out.len()));
            out.extend_from_slice(&avail[..keep]);
            reader.consume(take);
            total += take;
            return Ok(total);
        }
        let len = avail.len();
        let keep = len.min(max_bytes.saturating_sub(out.len()));
        out.extend_from_slice(&avail[..keep]);
        reader.consume(len);
        total += len;
        if error_on_overflow && total > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "header/line exceeded maximum allowed bytes",
            ));
        }
    }
}

async fn read_rpc_message<R: tokio::io::AsyncBufRead + Unpin>(reader: &mut R) -> Option<Value> {
    let mut content_length: Option<usize> = None;
    let mut header_count = 0usize;
    let mut raw_line = Vec::with_capacity(128);

    loop {
        raw_line.clear();
        let n = read_line_bytes_bounded(reader, &mut raw_line, MAX_RPC_HEADER_LINE_BYTES, true)
            .await
            .ok()?;
        if n == 0 {
            return None;
        }
        let line = std::str::from_utf8(&raw_line).ok()?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if content_length.is_some() {
                break;
            }
            continue;
        }
        header_count += 1;
        if header_count > MAX_RPC_HEADERS {
            return None;
        }
        if let Some((key, val)) = trimmed.split_once(':')
            && key.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = val.trim().parse::<usize>()
        {
            if len > MAX_RPC_MESSAGE_BYTES {
                return None;
            }
            content_length = Some(len);
        }
    }

    let len = content_length?;
    if len > MAX_RPC_MESSAGE_BYTES {
        return None;
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await.ok()?;
    serde_json::from_slice(&buf).ok()
}

pub fn path_to_uri(path: &Path) -> Result<Uri, LspError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let raw = abs.to_string_lossy();
    #[cfg(windows)]
    let raw = raw.replace('\\', "/");
    let encoded = percent_encode_path(&raw);
    let uri_str = if encoded.starts_with('/') {
        format!("file://{encoded}")
    } else {
        format!("file:///{encoded}")
    };
    Uri::from_str(&uri_str).map_err(|err| LspError::InvalidUri {
        path: abs,
        detail: err.to_string(),
    })
}

pub fn uri_to_path(uri: &Uri) -> Option<PathBuf> {
    let s = uri.as_str();
    let rest = s.strip_prefix("file://")?;
    let rest = rest
        .strip_prefix("localhost")
        .filter(|r| r.starts_with('/'))
        .unwrap_or(rest);
    let decoded = percent_decode(rest);
    #[cfg(windows)]
    let decoded = decoded
        .strip_prefix('/')
        .filter(|d| d.as_bytes().get(1) == Some(&b':'))
        .map(ToString::to_string)
        .unwrap_or(decoded);
    Some(PathBuf::from(decoded))
}

fn normalize_uri_key(uri: &Uri) -> String {
    if let Some(p) = uri_to_path(uri) {
        let canon = p.canonicalize().unwrap_or(p);
        return canon.to_string_lossy().into_owned();
    }
    uri.as_str().to_string()
}

/// Resolves an LSP `file://` URI to a normalized relative path strictly inside canonical `root`.
/// Returns `None` if the target does not exist, is a symlink escaping `root`, or lies outside `root`.
fn uri_to_rel_path(root: &Path, uri: &Uri) -> Option<PathBuf> {
    let path = uri_to_path(uri)?;
    let canon = path.canonicalize().ok()?;
    let rel = canon.strip_prefix(root).ok()?;
    Some(rel.to_path_buf())
}

fn location_to_rel(root: &Path, loc: &Location) -> Option<LspLocation> {
    let rel_path = uri_to_rel_path(root, &loc.uri)?;
    Some(LspLocation {
        rel_path,
        line: loc.range.start.line as usize + 1,
        col_utf16: loc.range.start.character as usize,
    })
}

fn percent_encode_path(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        let safe =
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~' | b':');
        if safe {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    /// Minimal self-contained Python 3 mock LSP server that speaks Content-Length JSON-RPC 2.0,
    /// handles initialize/initialized/didOpen/didChange/didSave/definition/references/shutdown/exit,
    /// and emits a type-mismatch diagnostic whenever a file contains `BROKEN_TYPE`.
    const MOCK_LSP_PY: &str = r#"
import json, os, sys

pid_file = sys.argv[1]
with open(pid_file, "w") as f:
    f.write(str(os.getpid()))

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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode("utf-8"))

docs = {}

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        # Test that client responds to server-to-client requests cleanly.
        send({"jsonrpc": "2.0", "id": 999, "method": "window/workDoneProgress/create", "params": {"token": "t1"}})
        send({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {"definitionProvider": True, "referencesProvider": True, "textDocumentSync": 1}}})
    elif method == "textDocument/didOpen":
        td = params["textDocument"]
        docs[td["uri"]] = td["text"]
    elif method == "textDocument/didChange":
        uri = params["textDocument"]["uri"]
        docs[uri] = params["contentChanges"][0]["text"]
    elif method == "textDocument/didSave":
        uri = params["textDocument"]["uri"]
        text = params.get("text") or docs.get(uri, "")
        diags = []
        for idx, line in enumerate(text.splitlines()):
            if "BROKEN_TYPE" in line:
                diags.append({
                    "range": {"start": {"line": idx, "character": 4}, "end": {"line": idx, "character": 15}},
                    "severity": 1,
                    "code": "E0308",
                    "message": "mismatched types: expected `u32`, found `&str`"
                })
            if "UNUSED_WARN" in line:
                diags.append({
                    "range": {"start": {"line": idx, "character": 0}, "end": {"line": idx, "character": 11}},
                    "severity": 2,
                    "message": "unused variable"
                })
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}})
    elif method == "textDocument/definition":
        uri = params["textDocument"]["uri"]
        send({"jsonrpc": "2.0", "id": req_id, "result": {
            "uri": uri,
            "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 13}}
        }})
    elif method == "textDocument/references":
        uri = params["textDocument"]["uri"]
        send({"jsonrpc": "2.0", "id": req_id, "result": [
            {"uri": uri, "range": {"start": {"line": 2, "character": 4}, "end": {"line": 2, "character": 10}}}
        ]})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": req_id, "result": None})
    elif method == "exit":
        break
"#;

    #[test]
    fn uri_roundtrip_handles_spaces_unicode_localhost_and_tsx_language_id() {
        let p = Path::new("/tmp/capy test/café 🦀/lib.rs");
        let uri = path_to_uri(p).unwrap();
        let back = uri_to_path(&uri).unwrap();
        assert_eq!(back, p);

        let localhost_uri = Uri::from_str("file://localhost/tmp/foo.rs").unwrap();
        assert_eq!(
            uri_to_path(&localhost_uri),
            Some(PathBuf::from("/tmp/foo.rs"))
        );

        let ts_spec = ServerSpec {
            language: Language::TypeScript,
            program: "typescript-language-server".into(),
            args: vec!["--stdio".into()],
            language_id: "typescript",
        };
        assert_eq!(
            language_id_for(&ts_spec, Path::new("App.tsx")),
            "typescriptreact"
        );
        assert_eq!(language_id_for(&ts_spec, Path::new("api.ts")), "typescript");
        assert_eq!(
            language_id_for(&ts_spec, Path::new("App.jsx")),
            "javascriptreact"
        );
        assert_eq!(
            language_id_for(&ts_spec, Path::new("index.mjs")),
            "javascript"
        );

        let c_spec = ServerSpec {
            language: Language::C,
            program: "clangd".into(),
            args: vec![],
            language_id: "c",
        };
        assert_eq!(language_id_for(&c_spec, Path::new("main.c")), "c");
        assert_eq!(language_id_for(&c_spec, Path::new("engine.h")), "c");
        assert_eq!(language_id_for(&c_spec, Path::new("router.cpp")), "cpp");
        assert_eq!(language_id_for(&c_spec, Path::new("router.hpp")), "cpp");

        // jdtls gets a unique private `-data` workspace directory that cleans up on drop.
        let jdtls_spec = ServerSpec {
            language: Language::Java,
            program: "jdtls".into(),
            args: vec![],
            language_id: "java",
        };
        let d1 = prepare_jdtls_data_dir(&jdtls_spec)
            .unwrap()
            .expect("jdtls temp data dir");
        let d2 = prepare_jdtls_data_dir(&jdtls_spec)
            .unwrap()
            .expect("second unique jdtls dir");
        assert_ne!(d1.path(), d2.path());
        assert!(d1.path().is_dir());
        let p1 = d1.path().to_path_buf();
        drop(d1);
        assert!(!p1.exists(), "TempDir should clean up on drop");
        drop(d2);

        let explicit_jdtls = ServerSpec {
            language: Language::Java,
            program: "jdtls".into(),
            args: vec!["-data".into(), "/custom".into()],
            language_id: "java",
        };
        assert!(prepare_jdtls_data_dir(&explicit_jdtls).unwrap().is_none());
    }

    #[tokio::test]
    async fn read_rpc_message_rejects_oversized_content_length_and_handles_lf_headers() {
        let huge = b"Content-Length: 999999999999\r\n\r\n{}";
        let mut cursor = tokio::io::BufReader::new(&huge[..]);
        assert!(read_rpc_message(&mut cursor).await.is_none());

        let valid_lf = b"content-length: 11\n\n{\"ok\":true}";
        let mut cursor2 = tokio::io::BufReader::new(&valid_lf[..]);
        let msg = read_rpc_message(&mut cursor2).await.unwrap();
        assert_eq!(msg["ok"], true);

        // Stderr drain mode (`error_on_overflow = false`) discards excess bytes past
        // MAX_STDERR_LINE_BYTES without failing or dropping subsequent lines.
        let mut big_stderr = vec![b'x'; MAX_STDERR_LINE_BYTES * 3];
        big_stderr.extend_from_slice(b"\nsecond line\n");
        let mut cursor3 = tokio::io::BufReader::with_capacity(512, &big_stderr[..]);
        let mut line = Vec::new();
        let n1 = read_line_bytes_bounded(&mut cursor3, &mut line, MAX_STDERR_LINE_BYTES, false)
            .await
            .unwrap();
        assert_eq!(n1, MAX_STDERR_LINE_BYTES * 3 + 1);
        assert_eq!(line.len(), MAX_STDERR_LINE_BYTES);
        line.clear();
        let n2 = read_line_bytes_bounded(&mut cursor3, &mut line, MAX_STDERR_LINE_BYTES, false)
            .await
            .unwrap();
        assert_eq!(n2, "second line\n".len());
        assert_eq!(line, b"second line\n");
    }

    #[test]
    fn uri_to_rel_path_rejects_outside_and_symlink_escapes_and_format_truncates() {
        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let inside = root.join("src/a.rs");
        fs::create_dir_all(inside.parent().unwrap()).unwrap();
        fs::write(&inside, "fn a() {}\n").unwrap();
        let out_file = outside.path().join("secret.rs");
        fs::write(&out_file, "fn s() {}\n").unwrap();

        assert_eq!(
            uri_to_rel_path(&root, &path_to_uri(&inside).unwrap()),
            Some(PathBuf::from("src/a.rs"))
        );
        assert!(uri_to_rel_path(&root, &path_to_uri(&out_file).unwrap()).is_none());

        #[cfg(unix)]
        {
            let link = root.join("src/escape.rs");
            std::os::unix::fs::symlink(&out_file, &link).unwrap();
            assert!(uri_to_rel_path(&root, &path_to_uri(&link).unwrap()).is_none());
        }

        let long_diag = Diagnostic {
            range: lsp_types::Range::default(),
            severity: Some(DiagnosticSeverity::ERROR),
            message: "x".repeat(2000),
            ..Diagnostic::default()
        };
        let rendered = format_diagnostics(
            "src/a.rs",
            &[long_diag],
            DiagnosticSeverityFilter::ErrorsOnly,
            5,
        )
        .unwrap();
        assert!(
            rendered.len() < 600,
            "diagnostic line should be truncated: {}",
            rendered.len()
        );
    }

    #[tokio::test]
    async fn mock_stdio_lsp_lifecycle_diagnostics_definition_and_clean_drop() {
        let dir = TempDir::new().unwrap();
        let script = dir.path().join("mock_lsp.py");
        let pid_file = dir.path().join("server.pid");
        let src_file = dir.path().join("src/lib.rs");
        fs::create_dir_all(src_file.parent().unwrap()).unwrap();
        fs::write(&script, MOCK_LSP_PY).unwrap();
        fs::write(
            &src_file,
            "pub fn target() -> u32 { 1 }\npub fn caller() {\n    target();\n}\n",
        )
        .unwrap();

        let spec = ServerSpec {
            language: Language::Rust,
            program: "python3".into(),
            args: vec![
                "-u".into(),
                script.to_string_lossy().into_owned(),
                pid_file.to_string_lossy().into_owned(),
            ],
            language_id: "rust",
        };

        let client = LspClient::start(dir.path(), spec).await.unwrap();
        assert!(client.is_ready());

        // Definition & references roundtrip.
        let defs = client.goto_definition(&src_file, 3, 4).await.unwrap();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].rel_path, Path::new("src/lib.rs"));
        assert_eq!(defs[0].line, 1);

        let refs = client.find_references(&src_file, 1, 7).await.unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].line, 3);

        // Post-edit diagnostics: errors sorted ahead of warnings.
        let broken = "UNUSED_WARN\npub fn target() -> u32 { BROKEN_TYPE }\n";
        fs::write(&src_file, broken).unwrap();
        let wait = client
            .sync_and_wait_diagnostics(&src_file, broken, Duration::from_millis(1500))
            .await
            .unwrap();
        let DiagnosticsWait::Received(diags) = wait else {
            panic!("expected diagnostics from mock LSP");
        };
        let formatted = format_diagnostics(
            "src/lib.rs",
            &diags,
            DiagnosticSeverityFilter::ErrorsAndWarnings,
            10,
        )
        .unwrap();
        let err_pos = formatted.find("error[E0308]").unwrap();
        let warn_pos = formatted.find("warning:").unwrap();
        assert!(err_pos < warn_pos, "errors must sort first: {formatted}");

        // Errors-only filter hides warnings.
        let errors_only = format_diagnostics(
            "src/lib.rs",
            &diags,
            DiagnosticSeverityFilter::ErrorsOnly,
            10,
        )
        .unwrap();
        assert!(errors_only.contains("error[E0308]"));
        assert!(!errors_only.contains("warning:"));

        // Drop without explicit shutdown still kills the child process cleanly.
        let pid: i32 = fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        drop(client);
        tokio::time::sleep(Duration::from_millis(100)).await;
        #[cfg(unix)]
        {
            // kill(pid, 0) fails with ESRCH once process is gone.
            let alive = unsafe { libc::kill(pid, 0) == 0 };
            assert!(
                !alive,
                "expected LSP child pid {pid} to be terminated on drop"
            );
        }
    }

    #[tokio::test]
    async fn shared_lsp_server_deduplicates_startup_and_shutdown_across_languages() {
        let dir = TempDir::new().unwrap();
        let script = dir.path().join("mock_shared_lsp.py");
        let pid_log = dir.path().join("pids.log");
        let ts_file = dir.path().join("src/app.ts");
        let js_file = dir.path().join("src/widget.jsx");
        fs::create_dir_all(ts_file.parent().unwrap()).unwrap();
        // Append each spawned process PID to `pids.log` so duplicate spawns are caught.
        let shared_script = MOCK_LSP_PY.replace(
            "open(sys.argv[1], \"w\").write(str(os.getpid()))",
            "open(sys.argv[1], \"a\").write(f\"{os.getpid()}\\n\")",
        );
        fs::write(&script, shared_script).unwrap();
        fs::write(&ts_file, "export const x: number = 1;\n").unwrap();
        fs::write(&js_file, "export function Widget() { return <div/>; }\n").unwrap();

        let shared_args = vec![
            "-u".into(),
            script.to_string_lossy().into_owned(),
            pid_log.to_string_lossy().into_owned(),
        ];
        let ts_spec = ServerSpec {
            language: Language::TypeScript,
            program: "python3".into(),
            args: shared_args.clone(),
            language_id: "typescript",
        };
        let js_spec = ServerSpec {
            language: Language::JavaScript,
            program: "python3".into(),
            args: shared_args,
            language_id: "javascript",
        };

        let mgr = LspManager::start_background_resolved(
            dir.path(),
            vec![
                (Language::TypeScript, Some(ts_spec)),
                (Language::JavaScript, Some(js_spec)),
            ],
            1500,
            DiagnosticSeverityFilter::ErrorsOnly,
            10,
        );

        // Wait until both languages transition to Ready.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let statuses = mgr.statuses();
            if statuses.len() == 2 && statuses.iter().all(|s| s.state.starts_with("ready (")) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "shared LSP did not become ready: {statuses:?}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        // Only ONE child process was spawned and both slots share the same Arc<LspClient>.
        let pids: Vec<i32> = fs::read_to_string(&pid_log)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse().unwrap())
            .collect();
        assert_eq!(
            pids.len(),
            1,
            "expected 1 shared server process, got {pids:?}"
        );
        {
            let guard = mgr.clients.lock().unwrap();
            let LspSlot::Ready(ts_client) = guard.get(&Language::TypeScript).unwrap() else {
                panic!("expected Ready slot for TypeScript");
            };
            let LspSlot::Ready(js_client) = guard.get(&Language::JavaScript).unwrap() else {
                panic!("expected Ready slot for JavaScript");
            };
            assert!(
                Arc::ptr_eq(ts_client, js_client),
                "expected TS and JS to share one LspClient instance"
            );
        }

        // Post-edit diagnostics work for both TS and JSX through the single shared client.
        let js_diag = mgr
            .post_edit_diagnostics(&js_file, "src/widget.jsx", "BROKEN_TYPE\n")
            .await
            .expect("expected JSX diagnostics from shared server");
        assert!(js_diag.contains("error[E0308]"), "{js_diag}");

        // shutdown_all cleanly stops both slots and terminates the single server process.
        mgr.shutdown_all().await;
        let stopped = mgr.statuses();
        assert!(
            stopped.iter().all(|s| s.state.starts_with("stopped (")),
            "expected all slots stopped: {stopped:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
        #[cfg(unix)]
        {
            let alive = unsafe { libc::kill(pids[0], 0) == 0 };
            assert!(
                !alive,
                "expected shared LSP child pid {} to be terminated on shutdown_all",
                pids[0]
            );
        }
    }

    #[tokio::test]
    async fn sync_and_wait_diagnostics_waits_past_empty_flush_for_delayed_flycheck() {
        let dir = TempDir::new().unwrap();
        let script = dir.path().join("mock_delayed_diag_lsp.py");
        let src_file = dir.path().join("src/lib.rs");
        fs::create_dir_all(src_file.parent().unwrap()).unwrap();
        fs::write(&src_file, "pub fn ok() -> u32 { 1 }\n").unwrap();
        // On didChange/didOpen, immediately flush empty diagnostics (like rust-analyzer),
        // then emit the real flycheck error 100ms later.
        let delayed_script = r#"import json, sys, time

def read_msg():
    content_length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        line_s = line.decode("utf-8", errors="replace").strip()
        if not line_s:
            if content_length is not None:
                break
            continue
        if line_s.lower().startswith("content-length:"):
            content_length = int(line_s.split(":", 1)[1].strip())
    body = sys.stdin.buffer.read(content_length)
    return json.loads(body.decode("utf-8"))

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {}}})
    elif method in ("textDocument/didOpen", "textDocument/didChange"):
        td = params["textDocument"]
        uri = td["uri"]
        ver = td.get("version")
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
              "params": {"uri": uri, "version": ver, "diagnostics": []}})
        time.sleep(0.10)
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
              "params": {"uri": uri, "version": ver, "diagnostics": [{
                  "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 5}},
                  "severity": 1, "code": "E0308", "message": "delayed flycheck error"
              }]}})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": req_id, "result": None})
    elif method == "exit":
        break
"#;
        fs::write(&script, delayed_script).unwrap();

        let spec = ServerSpec {
            language: Language::Rust,
            program: "python3".into(),
            args: vec!["-u".into(), script.to_string_lossy().into_owned()],
            language_id: "rust",
        };
        let client = LspClient::start(dir.path(), spec).await.unwrap();
        let wait = client
            .sync_and_wait_diagnostics(
                &src_file,
                "pub fn broken() -> u32 { \"nope\" }\n",
                Duration::from_millis(1500),
            )
            .await
            .unwrap();
        let DiagnosticsWait::Received(diags) = wait else {
            panic!("expected delayed diagnostics after empty flush");
        };
        assert_eq!(diags.len(), 1, "delayed flycheck error must not be dropped");
        assert!(diags[0].message.contains("delayed flycheck error"));
    }
}
