use crate::model::Language;
use crate::tools::{LspLocation, LspNavFuture, LspNavProvider};
use capy_core::config::DiagnosticSeverityFilter;
use lsp_types::{
    ClientCapabilities, Diagnostic, DiagnosticSeverity, DidChangeTextDocumentParams,
    DidOpenTextDocumentParams, DidSaveTextDocumentParams, GotoDefinitionParams,
    GotoDefinitionResponse, InitializeParams, InitializedParams, Location, Position,
    PublishDiagnosticsParams, ReferenceContext, ReferenceParams,
    TextDocumentContentChangeEvent, TextDocumentIdentifier, TextDocumentItem,
    TextDocumentPositionParams, Uri, VersionedTextDocumentIdentifier, WorkDoneProgressParams,
    WorkspaceFolder,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Notify, mpsc, oneshot};

/// Cloud LLM API keys stripped from LSP child processes so untrusted projects
/// cannot read credentials exported for `capy`.
const STRIPPED_ENV_VARS: &[&str] = &["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"];

const INIT_TIMEOUT: Duration = Duration::from_secs(15);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(1);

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

/// Lifecycle state of an LSP server connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerState {
    Starting,
    Ready,
    Unavailable(String),
    Stopped,
}

#[derive(Debug, Clone)]
struct StoredDiagnostics {
    seq: u64,
    #[allow(dead_code)]
    version: Option<i32>,
    diagnostics: Vec<Diagnostic>,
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
    open_docs: Mutex<HashMap<PathBuf, i32>>,
    diagnostics: Arc<Mutex<HashMap<String, StoredDiagnostics>>>,
    diag_notify: Arc<Notify>,
    ready: Arc<Mutex<ServerState>>,
    ready_notify: Arc<Notify>,
    _child: Mutex<Option<Child>>,
    pgid_guard: Mutex<ProcessGroupGuard>,
    _tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

impl LspClient {
    /// Spawns the configured LSP server and completes the `initialize` / `initialized` handshake.
    pub async fn start(root: impl AsRef<Path>, spec: ServerSpec) -> Result<Arc<Self>, LspError> {
        let root = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());

        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args)
            .current_dir(&root)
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
        let ready_notify = Arc::new(Notify::new());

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

        // Stderr drain task: route server diagnostics to tracing so stdout/TUI stay clean.
        if let Some(stderr) = stderr {
            let prog = spec.program.clone();
            tasks.push(tokio::spawn(async move {
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    tracing::debug!(target: "capy_codeintel::lsp", server = %prog, "{line}");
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
        let ready_notify_reader = Arc::clone(&ready_notify);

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
                            if let Some(err) = msg.get("error") {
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
                            && let Ok(params) =
                                serde_json::from_value::<PublishDiagnosticsParams>(params_val.clone())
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

            // Transport closed: fail all pending requests and mark stopped.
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
            ready_notify_reader.notify_waiters();
            diag_notify_reader.notify_waiters();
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
            ready_notify,
            _child: Mutex::new(Some(child)),
            pgid_guard: Mutex::new(pgid_guard),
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
        self.ready_notify.notify_waiters();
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

    /// Ensures a document is opened on the server (using disk contents if not yet open).
    pub fn ensure_open(&self, abs_path: &Path) -> Result<Uri, LspError> {
        let canon = abs_path
            .canonicalize()
            .unwrap_or_else(|_| abs_path.to_path_buf());
        let uri = path_to_uri(&canon)?;

        let already_open = self.open_docs.lock().unwrap().contains_key(&canon);
        if !already_open {
            let text = std::fs::read_to_string(&canon).unwrap_or_default();
            self.open_docs.lock().unwrap().insert(canon, 1);
            let params = DidOpenTextDocumentParams {
                text_document: TextDocumentItem {
                    uri: uri.clone(),
                    language_id: self.spec.language_id.to_string(),
                    version: 1,
                    text,
                },
            };
            self.notify("textDocument/didOpen", serde_json::to_value(params)?)?;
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
        if !self.is_ready() {
            return Ok(DiagnosticsWait::TimedOut);
        }
        let canon = abs_path
            .canonicalize()
            .unwrap_or_else(|_| abs_path.to_path_buf());
        let uri = path_to_uri(&canon)?;
        let uri_key = normalize_uri_key(&uri);

        let before_seq = self
            .diagnostics
            .lock()
            .unwrap()
            .get(&uri_key)
            .map_or(0, |d| d.seq);

        // Register waiter BEFORE sending notifications so we can't miss a fast reply.
        let notified = self.diag_notify.notified();
        tokio::pin!(notified);

        let was_open = {
            let mut docs = self.open_docs.lock().unwrap();
            if let Some(ver) = docs.get_mut(&canon) {
                *ver += 1;
                Some(*ver)
            } else {
                docs.insert(canon.clone(), 1);
                None
            }
        };

        match was_open {
            None => {
                let open_params = DidOpenTextDocumentParams {
                    text_document: TextDocumentItem {
                        uri: uri.clone(),
                        language_id: self.spec.language_id.to_string(),
                        version: 1,
                        text: content.to_string(),
                    },
                };
                self.notify("textDocument/didOpen", serde_json::to_value(open_params)?)?;
            }
            Some(version) => {
                let change_params = DidChangeTextDocumentParams {
                    text_document: VersionedTextDocumentIdentifier {
                        uri: uri.clone(),
                        version,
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
            }
        }

        // The file has already been atomically written to disk by `edit_file`/`write_file`;
        // sending `didSave` lets servers like rust-analyzer trigger `checkOnSave`.
        let save_params = DidSaveTextDocumentParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            text: Some(content.to_string()),
        };
        self.notify("textDocument/didSave", serde_json::to_value(save_params)?)?;

        let deadline = Instant::now() + timeout;

        loop {
            if !self.is_ready() {
                return Ok(DiagnosticsWait::TimedOut);
            }
            let current = self.diagnostics.lock().unwrap().get(&uri_key).cloned();
            if let Some(stored) = current
                && stored.seq > before_seq
            {
                if !stored.diagnostics.is_empty() {
                    return Ok(DiagnosticsWait::Received(stored.diagnostics));
                }
                // If an empty diagnostic notification arrives (e.g. rust-analyzer flushing prior
                // state right before flycheck finishes), give it a short grace window up to
                // 300ms (bounded by overall deadline) before concluding the file is clean.
                let remaining = deadline.saturating_duration_since(Instant::now());
                let grace = remaining.min(Duration::from_millis(300));
                if grace.is_zero() {
                    return Ok(DiagnosticsWait::Received(Vec::new()));
                }
                let _ = tokio::time::timeout(grace, self.diag_notify.notified()).await;
                let latest = self
                    .diagnostics
                    .lock()
                    .unwrap()
                    .get(&uri_key)
                    .map(|d| d.diagnostics.clone())
                    .unwrap_or_default();
                return Ok(DiagnosticsWait::Received(latest));
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(DiagnosticsWait::TimedOut);
            }

            if tokio::time::timeout(remaining, &mut notified).await.is_err() {
                return Ok(DiagnosticsWait::TimedOut);
            }
            notified.set(self.diag_notify.notified());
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
        let uri = self.ensure_open(abs_path)?;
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
                REQUEST_TIMEOUT,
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
                    if let Some(path) = uri_to_path(&link.target_uri)
                        && let Ok(rel) = path.strip_prefix(&self.root)
                    {
                        out.push(LspLocation {
                            rel_path: rel.to_path_buf(),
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
        let uri = self.ensure_open(abs_path)?;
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
                REQUEST_TIMEOUT,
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

    /// Gracefully sends `shutdown` + `exit` and terminates the process group.
    pub async fn shutdown(&self) {
        let _ = self.request("shutdown", Value::Null, SHUTDOWN_TIMEOUT).await;
        let _ = self.notify("exit", Value::Null);
        *self.ready.lock().unwrap() = ServerState::Stopped;
        self.terminate_now();
    }

    fn terminate_now(&self) {
        if let Ok(mut guard) = self.pgid_guard.lock() {
            guard.kill_now();
        }
        if let Ok(mut child_slot) = self._child.lock()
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
    root: PathBuf,
    clients: Arc<Mutex<BTreeMap<Language, LspSlot>>>,
    timeout: Duration,
    severity_filter: DiagnosticSeverityFilter,
    max_diagnostics: usize,
}

#[derive(Clone)]
enum LspSlot {
    Starting { program: String },
    Ready(Arc<LspClient>),
    Unavailable { reason: String },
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
        let root = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());
        let clients = Arc::new(Mutex::new(BTreeMap::new()));

        let manager = Arc::new(Self {
            root: root.clone(),
            clients: Arc::clone(&clients),
            timeout: Duration::from_millis(timeout_ms),
            severity_filter,
            max_diagnostics,
        });

        for lang in languages {
            if let Some(spec) = detect_server_for(lang) {
                let prog = spec.program.clone();
                clients
                    .lock()
                    .unwrap()
                    .insert(lang, LspSlot::Starting { program: prog.clone() });
                let clients_bg = Arc::clone(&clients);
                let root_bg = root.clone();
                tokio::spawn(async move {
                    match LspClient::start(&root_bg, spec).await {
                        Ok(client) => {
                            tracing::debug!(
                                target: "capy_codeintel::lsp",
                                %lang,
                                server = %prog,
                                "LSP server ready"
                            );
                            clients_bg
                                .lock()
                                .unwrap()
                                .insert(lang, LspSlot::Ready(client));
                        }
                        Err(err) => {
                            tracing::debug!(
                                target: "capy_codeintel::lsp",
                                %lang,
                                server = %prog,
                                %err,
                                "LSP server failed to start; falling back to tree-sitter"
                            );
                            clients_bg.lock().unwrap().insert(
                                lang,
                                LspSlot::Unavailable {
                                    reason: format!("{prog}: {err}"),
                                },
                            );
                        }
                    }
                });
            } else {
                clients.lock().unwrap().insert(
                    lang,
                    LspSlot::Unavailable {
                        reason: "language server not found on $PATH".into(),
                    },
                );
            }
        }

        manager
    }

    /// Creates a manager pre-populated with a single ready client (useful for tests/mock LSPs).
    pub fn from_client(
        root: impl AsRef<Path>,
        client: Arc<LspClient>,
        timeout_ms: u64,
        severity_filter: DiagnosticSeverityFilter,
        max_diagnostics: usize,
    ) -> Arc<Self> {
        let root = root
            .as_ref()
            .canonicalize()
            .unwrap_or_else(|_| root.as_ref().to_path_buf());
        let mut map = BTreeMap::new();
        map.insert(client.spec().language, LspSlot::Ready(client));
        Arc::new(Self {
            root,
            clients: Arc::new(Mutex::new(map)),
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
                    LspSlot::Ready(c) => format!("ready ({})", c.spec().program),
                    LspSlot::Unavailable { reason } => format!("unavailable ({reason})"),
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
            Ok(DiagnosticsWait::Received(diags)) => {
                format_diagnostics(rel_display, &diags, self.severity_filter, self.max_diagnostics)
            }
            Ok(DiagnosticsWait::TimedOut) => {
                Some("[lsp: still indexing, diagnostics unavailable]".into())
            }
            Err(err) => {
                tracing::debug!(target: "capy_codeintel::lsp", %err, "post-edit LSP sync failed");
                None
            }
        }
    }

    /// Gracefully shuts down all running language server processes.
    pub async fn shutdown_all(&self) {
        let ready_clients: Vec<Arc<LspClient>> = {
            let mut guard = self.clients.lock().unwrap();
            let mut out = Vec::new();
            for slot in guard.values_mut() {
                if let LspSlot::Ready(c) = slot {
                    out.push(Arc::clone(c));
                }
            }
            out
        };
        for c in ready_clients {
            c.shutdown().await;
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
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
        let first_line = d.message.lines().next().unwrap_or("").trim();
        out.push_str(&format!("{rel_display}:{line}:{col} {sev}{code}: {first_line}\n"));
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

async fn read_rpc_message<R: tokio::io::AsyncBufRead + Unpin>(reader: &mut R) -> Option<Value> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line).await.ok()?;
        if n == 0 {
            return None;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if content_length.is_some() {
                break;
            }
            continue;
        }
        if let Some((key, val)) = trimmed.split_once(':')
            && key.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = val.trim().parse::<usize>()
        {
            content_length = Some(len);
        }
    }

    let len = content_length?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await.ok()?;
    serde_json::from_slice(&buf).ok()
}

pub fn path_to_uri(path: &Path) -> Result<Uri, LspError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_default()
            .join(path)
    };
    let raw = abs.to_string_lossy();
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

fn location_to_rel(root: &Path, loc: &Location) -> Option<LspLocation> {
    let path = uri_to_path(&loc.uri)?;
    let canon = path.canonicalize().unwrap_or(path);
    let rel = canon.strip_prefix(root).ok()?;
    Some(LspLocation {
        rel_path: rel.to_path_buf(),
        line: loc.range.start.line as usize + 1,
        col_utf16: loc.range.start.character as usize,
    })
}

fn percent_encode_path(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        let safe = b.is_ascii_alphanumeric()
            || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~' | b':');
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
    fn uri_roundtrip_handles_spaces_and_unicode() {
        let p = Path::new("/tmp/capy test/café 🦀/lib.rs");
        let uri = path_to_uri(p).unwrap();
        let back = uri_to_path(&uri).unwrap();
        assert_eq!(back, p);
    }

    #[tokio::test]
    async fn mock_stdio_lsp_lifecycle_diagnostics_definition_and_clean_drop() {
        let dir = TempDir::new().unwrap();
        let script = dir.path().join("mock_lsp.py");
        let pid_file = dir.path().join("server.pid");
        let src_file = dir.path().join("src/lib.rs");
        fs::create_dir_all(src_file.parent().unwrap()).unwrap();
        fs::write(&script, MOCK_LSP_PY).unwrap();
        fs::write(&src_file, "pub fn target() -> u32 { 1 }\npub fn caller() {\n    target();\n}\n")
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
        let pid: i32 = fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
        drop(client);
        tokio::time::sleep(Duration::from_millis(100)).await;
        #[cfg(unix)]
        {
            // kill(pid, 0) fails with ESRCH once process is gone.
            let alive = unsafe { libc::kill(pid, 0) == 0 };
            assert!(!alive, "expected LSP child pid {pid} to be terminated on drop");
        }
    }
}
