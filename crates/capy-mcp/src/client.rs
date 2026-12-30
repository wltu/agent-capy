use capy_core::sse::SseParser;
use capy_core::tool::{ToolError, truncate};
use rmcp::ServiceExt;
use rmcp::model::{CallToolRequestParams, ContentBlock};
use rmcp::service::{Peer, RoleClient, RunningService};
use rmcp::transport::TokioChildProcess;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::{Mutex, oneshot};

/// Cloud LLM API keys stripped from MCP server subprocesses so third-party
/// servers only receive credentials explicitly listed in `[mcp_servers.<name>.env]`.
const STRIPPED_ENV_VARS: &[&str] = &["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"];
const MAX_ERROR_BODY_BYTES: usize = 4 * 1024;
const MAX_JSON_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_TOOLS_PAGES: usize = 100;

#[derive(Clone, Default, PartialEq, Eq)]
pub struct McpServerSpec {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub url: Option<String>,
    pub transport: Option<String>,
    pub headers: BTreeMap<String, String>,
}

impl fmt::Debug for McpServerSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_env: BTreeMap<&str, &str> = self
            .env
            .keys()
            .map(|k| (k.as_str(), "[REDACTED]"))
            .collect();
        let redacted_headers: BTreeMap<&str, &str> = self
            .headers
            .keys()
            .map(|k| (k.as_str(), "[REDACTED]"))
            .collect();
        f.debug_struct("McpServerSpec")
            .field("name", &self.name)
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env", &redacted_env)
            .field("url", &self.url)
            .field("transport", &self.transport)
            .field("headers", &redacted_headers)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct McpToolInfo {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, thiserror::Error)]
pub enum McpError {
    #[error("couldn't open MCP log file for `{server}` at {}: {source}", path.display())]
    LogFile {
        server: String,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("couldn't spawn MCP server `{server}` (`{command}`): {source}")]
    Spawn {
        server: String,
        command: String,
        #[source]
        source: io::Error,
    },
    #[error(
        "MCP server `{server}` timed out during startup after {timeout:?} (see {})",
        log_path.display()
    )]
    StartupTimeout {
        server: String,
        timeout: Duration,
        log_path: PathBuf,
    },
    #[error(
        "MCP server `{server}` handshake failed: {message} (see {})",
        log_path.display()
    )]
    Handshake {
        server: String,
        message: String,
        log_path: PathBuf,
    },
    #[error(
        "MCP server `{server}` failed to list tools: {message} (see {})",
        log_path.display()
    )]
    ListTools {
        server: String,
        message: String,
        log_path: PathBuf,
    },
}

enum McpBackend {
    Stdio {
        peer: Peer<RoleClient>,
        service: Mutex<Option<RunningService<RoleClient, ()>>>,
    },
    Sse(SseBackend),
    StreamableHttp(StreamableHttpBackend),
}

type PendingMap = Arc<Mutex<Option<HashMap<u64, oneshot::Sender<Value>>>>>;

struct SseBackend {
    client: reqwest::Client,
    post_url: String,
    headers: BTreeMap<String, String>,
    next_id: AtomicU64,
    pending: PendingMap,
    reader_task: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl Drop for SseBackend {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.reader_task.lock()
            && let Some(task) = guard.take()
        {
            task.abort();
        }
    }
}

struct StreamableHttpBackend {
    client: reqwest::Client,
    url: String,
    headers: BTreeMap<String, String>,
    session_id: Mutex<Option<String>>,
    next_id: AtomicU64,
}

#[derive(Clone, Copy)]
enum HttpTransport<'a> {
    Sse(&'a SseBackend),
    Streamable(&'a StreamableHttpBackend),
}

impl HttpTransport<'_> {
    fn next_id(&self) -> u64 {
        match self {
            Self::Sse(b) => b.next_id.fetch_add(1, Ordering::Relaxed),
            Self::Streamable(b) => b.next_id.fetch_add(1, Ordering::Relaxed),
        }
    }

    async fn rpc_request(
        &self,
        id: u64,
        payload: Value,
        deadline: tokio::time::Instant,
        timeout: Duration,
    ) -> Result<Value, String> {
        match self {
            Self::Sse(b) => b.rpc_request(id, payload, deadline, timeout).await,
            Self::Streamable(b) => b.rpc_request(id, payload, deadline, timeout).await,
        }
    }
}

pub struct McpSession {
    server_name: String,
    log_path: PathBuf,
    backend: McpBackend,
}

impl McpSession {
    pub async fn connect(
        spec: &McpServerSpec,
        log_path: PathBuf,
        startup_timeout: Duration,
    ) -> Result<Self, McpError> {
        if let Some(url) = spec.url.as_deref().map(str::trim).filter(|u| !u.is_empty()) {
            let transport = spec
                .transport
                .as_deref()
                .map(str::trim)
                .unwrap_or("sse")
                .to_ascii_lowercase();
            let backend = match transport.as_str() {
                "streamable-http" | "http" => {
                    let b = StreamableHttpBackend::connect(
                        &spec.name,
                        url,
                        &spec.headers,
                        &log_path,
                        startup_timeout,
                    )
                    .await?;
                    McpBackend::StreamableHttp(b)
                }
                _ => match SseBackend::connect(
                    &spec.name,
                    url,
                    &spec.headers,
                    &log_path,
                    startup_timeout,
                )
                .await
                {
                    Ok(b) => McpBackend::Sse(b),
                    Err(SseConnectError::MethodNotAllowed) => {
                        let b = StreamableHttpBackend::connect(
                            &spec.name,
                            url,
                            &spec.headers,
                            &log_path,
                            startup_timeout,
                        )
                        .await?;
                        McpBackend::StreamableHttp(b)
                    }
                    Err(SseConnectError::Fatal(e)) => return Err(e),
                },
            };
            return Ok(Self {
                server_name: spec.name.clone(),
                log_path,
                backend,
            });
        }

        if let Some(parent) = log_path.parent() {
            let mut builder = DirBuilder::new();
            builder.recursive(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            builder.create(parent).map_err(|source| McpError::LogFile {
                server: spec.name.clone(),
                path: log_path.clone(),
                source,
            })?;
        }
        let mut open_opts = OpenOptions::new();
        open_opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open_opts.mode(0o600);
        }
        let log_file = open_opts
            .open(&log_path)
            .map_err(|source| McpError::LogFile {
                server: spec.name.clone(),
                path: log_path.clone(),
                source,
            })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&log_path, fs::Permissions::from_mode(0o600));
        }

        let cmd = build_command(spec);

        let (transport, _stderr) = TokioChildProcess::builder(cmd)
            .stderr(Stdio::from(log_file))
            .spawn()
            .map_err(|source| McpError::Spawn {
                server: spec.name.clone(),
                command: spec.command.clone(),
                source,
            })?;

        let service = match tokio::time::timeout(startup_timeout, ().serve(transport)).await {
            Ok(Ok(svc)) => svc,
            Ok(Err(err)) => {
                return Err(McpError::Handshake {
                    server: spec.name.clone(),
                    message: err.to_string(),
                    log_path,
                });
            }
            Err(_) => {
                return Err(McpError::StartupTimeout {
                    server: spec.name.clone(),
                    timeout: startup_timeout,
                    log_path,
                });
            }
        };

        let peer = service.peer().clone();
        Ok(Self {
            server_name: spec.name.clone(),
            log_path,
            backend: McpBackend::Stdio {
                peer,
                service: Mutex::new(Some(service)),
            },
        })
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    pub async fn list_tools(&self, timeout: Duration) -> Result<Vec<McpToolInfo>, McpError> {
        match &self.backend {
            McpBackend::Stdio { peer, .. } => {
                let tools = match tokio::time::timeout(timeout, peer.list_all_tools()).await {
                    Ok(Ok(tools)) => tools,
                    Ok(Err(err)) => {
                        return Err(McpError::ListTools {
                            server: self.server_name.clone(),
                            message: err.to_string(),
                            log_path: self.log_path.clone(),
                        });
                    }
                    Err(_) => {
                        return Err(McpError::ListTools {
                            server: self.server_name.clone(),
                            message: format!("timed out after {timeout:?}"),
                            log_path: self.log_path.clone(),
                        });
                    }
                };

                Ok(tools
                    .into_iter()
                    .map(|t| McpToolInfo {
                        name: t.name.into_owned(),
                        description: t.description.map(|d| d.into_owned()).unwrap_or_default(),
                        input_schema: Value::Object((*t.input_schema).clone()),
                    })
                    .collect())
            }
            McpBackend::Sse(sse) => {
                rpc_list_tools(
                    HttpTransport::Sse(sse),
                    &self.server_name,
                    &self.log_path,
                    timeout,
                )
                .await
            }
            McpBackend::StreamableHttp(http) => {
                rpc_list_tools(
                    HttpTransport::Streamable(http),
                    &self.server_name,
                    &self.log_path,
                    timeout,
                )
                .await
            }
        }
    }

    pub async fn call_tool(
        &self,
        tool_name: &str,
        args: Value,
        timeout: Duration,
    ) -> Result<String, ToolError> {
        let map: Map<String, Value> = match args {
            Value::Object(m) => m,
            other => {
                return Err(ToolError::InvalidInput(format!(
                    "MCP tool `{tool_name}` expects a JSON object of arguments, got {other}"
                )));
            }
        };

        match &self.backend {
            McpBackend::Stdio { peer, .. } => {
                let params = CallToolRequestParams::new(tool_name.to_string()).with_arguments(map);
                let result = match tokio::time::timeout(timeout, peer.call_tool(params)).await {
                    Ok(Ok(res)) => res,
                    Ok(Err(err)) => {
                        return Err(ToolError::Execution(format!(
                            "MCP server `{}` failed or disconnected while calling `{tool_name}`: {err} (see {})",
                            self.server_name,
                            self.log_path.display()
                        )));
                    }
                    Err(_) => return Err(ToolError::Timeout(timeout)),
                };

                let mut parts = Vec::with_capacity(result.content.len());
                for item in &result.content {
                    match item {
                        ContentBlock::Text(t) => parts.push(t.text.clone()),
                        ContentBlock::Image(img) => {
                            let mime = if img.mime_type.contains('/') {
                                img.mime_type.clone()
                            } else {
                                format!("image/{}", img.mime_type)
                            };
                            parts.push(format!("[non-text content: {mime}]"));
                        }
                        ContentBlock::Audio(aud) => {
                            let mime = if aud.mime_type.contains('/') {
                                aud.mime_type.clone()
                            } else {
                                format!("audio/{}", aud.mime_type)
                            };
                            parts.push(format!("[non-text content: {mime}]"));
                        }
                        ContentBlock::Resource(_) | ContentBlock::ResourceLink(_) => {
                            parts.push("[non-text content: resource]".to_string());
                        }
                        _ => {
                            parts.push("[non-text content]".to_string());
                        }
                    }
                }
                if parts.is_empty()
                    && let Some(structured) = &result.structured_content
                    && let Ok(rendered) = serde_json::to_string_pretty(structured)
                {
                    parts.push(rendered);
                }

                let joined = parts.join("\n");
                let total_bytes = joined.len() as u64;
                let capped = truncate(joined, total_bytes);

                if result.is_error == Some(true) {
                    let msg = if capped.trim().is_empty() {
                        format!("MCP tool `{tool_name}` returned an error")
                    } else {
                        capped
                    };
                    return Err(ToolError::Execution(msg));
                }

                Ok(capped)
            }
            McpBackend::Sse(sse) => {
                rpc_call_tool(
                    HttpTransport::Sse(sse),
                    &self.server_name,
                    tool_name,
                    map,
                    timeout,
                )
                .await
            }
            McpBackend::StreamableHttp(http) => {
                rpc_call_tool(
                    HttpTransport::Streamable(http),
                    &self.server_name,
                    tool_name,
                    map,
                    timeout,
                )
                .await
            }
        }
    }

    pub async fn shutdown(&self) {
        match &self.backend {
            McpBackend::Stdio { service, .. } => {
                let svc = service.lock().await.take();
                if let Some(svc) = svc {
                    // Must exceed rmcp's 3s stdin-EOF wait + 3s SIGTERM wait (6s total)
                    // so child process groups receive SIGKILL instead of detaching as orphans.
                    let _ = tokio::time::timeout(Duration::from_secs(8), svc.cancel()).await;
                }
            }
            McpBackend::Sse(sse) => {
                if let Ok(mut guard) = sse.reader_task.lock()
                    && let Some(task) = guard.take()
                {
                    task.abort();
                }
            }
            McpBackend::StreamableHttp(_) => {}
        }
    }
}

enum SseConnectError {
    MethodNotAllowed,
    Fatal(McpError),
}

fn is_loopback_url(url: &str) -> bool {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .is_some_and(|h| {
            h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "[::1]" || h == "::1"
        })
}

fn build_http_client(url: &str, connect_timeout: Duration) -> Result<reqwest::Client, String> {
    let mut builder = reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .redirect(reqwest::redirect::Policy::none());
    if is_loopback_url(url) {
        builder = builder.no_proxy();
    }
    builder.build().map_err(|e| e.to_string())
}

async fn read_bounded_bytes(
    mut resp: reqwest::Response,
    max_bytes: usize,
    deadline: tokio::time::Instant,
    timeout: Duration,
    truncate_on_limit: bool,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let chunk = tokio::time::timeout_at(deadline, resp.chunk())
            .await
            .map_err(|_| format!("timed out after {timeout:?}"))?
            .map_err(|e| e.to_string())?;
        let Some(chunk) = chunk else {
            break;
        };
        let remaining = max_bytes.saturating_sub(out.len());
        if chunk.len() > remaining {
            if truncate_on_limit {
                out.extend_from_slice(&chunk[..remaining]);
                break;
            }
            return Err(format!("HTTP response body exceeded {max_bytes} bytes"));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

async fn read_error_snippet(
    resp: reqwest::Response,
    deadline: tokio::time::Instant,
    timeout: Duration,
) -> String {
    match read_bounded_bytes(resp, MAX_ERROR_BODY_BYTES, deadline, timeout, true).await {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(_) => String::new(),
    }
}

fn is_jsonrpc_response(val: &Value) -> bool {
    val.get("method").is_none() && (val.get("result").is_some() || val.get("error").is_some())
}

fn apply_headers(
    mut req: reqwest::RequestBuilder,
    headers: &BTreeMap<String, String>,
) -> reqwest::RequestBuilder {
    for (k, v) in headers {
        req = req.header(k, v);
    }
    req
}

fn initialize_payload(id: u64) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "capy",
                "version": env!("CARGO_PKG_VERSION"),
            }
        }
    })
}

fn extract_jsonrpc_result(resp: Value, context: &str) -> Result<Value, String> {
    if let Some(err) = resp.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        return Err(format!("{context}: {msg}"));
    }
    resp.get("result")
        .cloned()
        .ok_or_else(|| format!("{context}: JSON-RPC response missing `result` and `error`"))
}

fn parse_tools_page(result: &Value) -> (Vec<McpToolInfo>, Option<String>) {
    let mut out = Vec::new();
    if let Some(arr) = result.get("tools").and_then(Value::as_array) {
        for item in arr {
            let Some(name) = item.get("name").and_then(Value::as_str) else {
                continue;
            };
            let description = item
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let input_schema = item
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            out.push(McpToolInfo {
                name: name.to_string(),
                description,
                input_schema,
            });
        }
    }
    let next_cursor = result
        .get("nextCursor")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    (out, next_cursor)
}

fn format_jsonrpc_tool_call_result(tool_name: &str, result: &Value) -> Result<String, ToolError> {
    let mut parts = Vec::new();
    if let Some(content) = result.get("content").and_then(Value::as_array) {
        for item in content {
            let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
            match kind {
                "text" => {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        parts.push(text.to_string());
                    }
                }
                "image" => {
                    let mime = item
                        .get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("image");
                    parts.push(format!("[non-text content: {mime}]"));
                }
                "audio" => {
                    let mime = item
                        .get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("audio");
                    parts.push(format!("[non-text content: {mime}]"));
                }
                "resource" | "resource_link" => {
                    if let Some(text) = item
                        .get("resource")
                        .and_then(|r| r.get("text"))
                        .and_then(Value::as_str)
                    {
                        parts.push(text.to_string());
                    } else {
                        parts.push("[non-text content: resource]".to_string());
                    }
                }
                _ => parts.push("[non-text content]".to_string()),
            }
        }
    }
    if parts.is_empty()
        && let Some(structured) = result.get("structuredContent")
        && let Ok(rendered) = serde_json::to_string_pretty(structured)
    {
        parts.push(rendered);
    }

    let joined = parts.join("\n");
    let total_bytes = joined.len() as u64;
    let capped = truncate(joined, total_bytes);

    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        let msg = if capped.trim().is_empty() {
            format!("MCP tool `{tool_name}` returned an error")
        } else {
            capped
        };
        return Err(ToolError::Execution(msg));
    }

    Ok(capped)
}

fn resolve_relative_url(base: &str, relative: &str) -> Result<String, String> {
    let parsed_base =
        reqwest::Url::parse(base).map_err(|e| format!("invalid MCP URL `{base}`: {e}"))?;
    let joined = parsed_base
        .join(relative.trim())
        .map_err(|e| format!("invalid SSE endpoint `{relative}`: {e}"))?;
    if !matches!(joined.scheme(), "http" | "https") || joined.origin() != parsed_base.origin() {
        return Err(format!(
            "SSE endpoint `{joined}` does not match server origin `{}`",
            parsed_base.origin().ascii_serialization()
        ));
    }
    Ok(joined.into())
}

async fn rpc_list_tools(
    transport: HttpTransport<'_>,
    server_name: &str,
    log_path: &Path,
    timeout: Duration,
) -> Result<Vec<McpToolInfo>, McpError> {
    let deadline = tokio::time::Instant::now() + timeout;
    let mut all = Vec::new();
    let mut cursor: Option<String> = None;
    let mut seen_cursors: HashSet<String> = HashSet::new();
    for _ in 0..MAX_TOOLS_PAGES {
        let id = transport.next_id();
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let res = transport
            .rpc_request(
                id,
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "tools/list",
                    "params": params,
                }),
                deadline,
                timeout,
            )
            .await
            .map_err(|message| McpError::ListTools {
                server: server_name.to_string(),
                message,
                log_path: log_path.to_path_buf(),
            })?;
        let (page, next) = parse_tools_page(&res);
        all.extend(page);
        match next {
            Some(c) => {
                if !seen_cursors.insert(c.clone()) {
                    return Err(McpError::ListTools {
                        server: server_name.to_string(),
                        message: format!("tools/list pagination repeated cursor `{c}`"),
                        log_path: log_path.to_path_buf(),
                    });
                }
                cursor = Some(c);
            }
            None => return Ok(all),
        }
    }
    Err(McpError::ListTools {
        server: server_name.to_string(),
        message: format!("tools/list pagination exceeded {MAX_TOOLS_PAGES} pages"),
        log_path: log_path.to_path_buf(),
    })
}

async fn rpc_call_tool(
    transport: HttpTransport<'_>,
    server_name: &str,
    tool_name: &str,
    args: Map<String, Value>,
    timeout: Duration,
) -> Result<String, ToolError> {
    let deadline = tokio::time::Instant::now() + timeout;
    let id = transport.next_id();
    let res = transport
        .rpc_request(
            id,
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": Value::Object(args),
                }
            }),
            deadline,
            timeout,
        )
        .await
        .map_err(|e| {
            if e.starts_with("timed out") {
                ToolError::Timeout(timeout)
            } else {
                ToolError::Execution(format!(
                    "MCP server `{server_name}` failed while calling `{tool_name}`: {e}"
                ))
            }
        })?;
    format_jsonrpc_tool_call_result(tool_name, &res)
}

impl SseBackend {
    async fn connect(
        server_name: &str,
        url: &str,
        headers: &BTreeMap<String, String>,
        log_path: &Path,
        startup_timeout: Duration,
    ) -> Result<Self, SseConnectError> {
        let deadline = tokio::time::Instant::now() + startup_timeout;
        let client = build_http_client(url, startup_timeout).map_err(|msg| {
            SseConnectError::Fatal(McpError::Handshake {
                server: server_name.to_string(),
                message: msg,
                log_path: log_path.to_path_buf(),
            })
        })?;
        let req = apply_headers(
            client.get(url).header("Accept", "text/event-stream"),
            headers,
        );
        let resp = match tokio::time::timeout_at(deadline, req.send()).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                return Err(SseConnectError::Fatal(McpError::Handshake {
                    server: server_name.to_string(),
                    message: format!("failed to connect to SSE endpoint `{url}`: {e}"),
                    log_path: log_path.to_path_buf(),
                }));
            }
            Err(_) => {
                return Err(SseConnectError::Fatal(McpError::StartupTimeout {
                    server: server_name.to_string(),
                    timeout: startup_timeout,
                    log_path: log_path.to_path_buf(),
                }));
            }
        };

        if resp.status() == reqwest::StatusCode::METHOD_NOT_ALLOWED {
            return Err(SseConnectError::MethodNotAllowed);
        }
        if !resp.status().is_success() {
            let status = resp.status();
            let body = read_error_snippet(resp, deadline, startup_timeout).await;
            return Err(SseConnectError::Fatal(McpError::Handshake {
                server: server_name.to_string(),
                message: format!("SSE endpoint `{url}` returned HTTP {status}: {body}"),
                log_path: log_path.to_path_buf(),
            }));
        }

        let (ep_tx, ep_rx) = oneshot::channel::<Result<String, String>>();
        let pending: PendingMap = Arc::new(Mutex::new(Some(HashMap::new())));
        let pending_bg = Arc::clone(&pending);
        let base_url = url.to_string();

        let reader_task = tokio::spawn(async move {
            let mut resp = resp;
            let mut ep_tx = Some(ep_tx);
            let mut parser = SseParser::new();
            let mut stream_err: Option<String> = None;

            'read: while let Ok(Some(chunk)) = resp.chunk().await {
                if let Err(err) = parser.push_bytes(&chunk) {
                    stream_err = Some(err.to_string());
                    break;
                }
                loop {
                    match parser.next_event() {
                        Ok(Some(ev)) => {
                            if ev.event.as_deref() == Some("endpoint") {
                                if let Some(tx) = ep_tx.take() {
                                    let _ = tx.send(resolve_relative_url(&base_url, &ev.data));
                                }
                            } else if let Ok(val) = serde_json::from_str::<Value>(&ev.data)
                                && is_jsonrpc_response(&val)
                                && let Some(id) = val.get("id").and_then(Value::as_u64)
                                && let Some(map) = pending_bg.lock().await.as_mut()
                                && let Some(tx) = map.remove(&id)
                            {
                                let _ = tx.send(val);
                            }
                        }
                        Ok(None) => break,
                        Err(err) => {
                            stream_err = Some(err.to_string());
                            break 'read;
                        }
                    }
                }
            }
            if let Some(tx) = ep_tx.take() {
                let msg = stream_err.unwrap_or_else(|| {
                    "SSE stream closed before sending endpoint event".to_string()
                });
                let _ = tx.send(Err(msg));
            }
            // Mark stream closed so current and future callers fail fast instead of hanging.
            *pending_bg.lock().await = None;
        });

        let post_url = match tokio::time::timeout_at(deadline, ep_rx).await {
            Ok(Ok(Ok(u))) => u,
            Ok(Ok(Err(msg))) => {
                reader_task.abort();
                return Err(SseConnectError::Fatal(McpError::Handshake {
                    server: server_name.to_string(),
                    message: msg,
                    log_path: log_path.to_path_buf(),
                }));
            }
            Ok(Err(_)) => {
                reader_task.abort();
                return Err(SseConnectError::Fatal(McpError::Handshake {
                    server: server_name.to_string(),
                    message: "SSE stream ended unexpectedly during handshake".into(),
                    log_path: log_path.to_path_buf(),
                }));
            }
            Err(_) => {
                reader_task.abort();
                return Err(SseConnectError::Fatal(McpError::StartupTimeout {
                    server: server_name.to_string(),
                    timeout: startup_timeout,
                    log_path: log_path.to_path_buf(),
                }));
            }
        };

        let backend = Self {
            client,
            post_url,
            headers: headers.clone(),
            next_id: AtomicU64::new(1),
            pending,
            reader_task: std::sync::Mutex::new(Some(reader_task)),
        };

        // Run MCP initialize + notifications/initialized handshake.
        let init_id = backend.next_id.fetch_add(1, Ordering::Relaxed);
        if let Err(err) = backend
            .rpc_request(
                init_id,
                initialize_payload(init_id),
                deadline,
                startup_timeout,
            )
            .await
        {
            if let Ok(mut guard) = backend.reader_task.lock()
                && let Some(t) = guard.take()
            {
                t.abort();
            }
            return Err(SseConnectError::Fatal(if err.starts_with("timed out") {
                McpError::StartupTimeout {
                    server: server_name.to_string(),
                    timeout: startup_timeout,
                    log_path: log_path.to_path_buf(),
                }
            } else {
                McpError::Handshake {
                    server: server_name.to_string(),
                    message: err,
                    log_path: log_path.to_path_buf(),
                }
            }));
        }
        let _ = backend
            .send_notification(
                json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                }),
                deadline,
                startup_timeout,
            )
            .await;

        Ok(backend)
    }

    async fn send_notification(
        &self,
        payload: Value,
        deadline: tokio::time::Instant,
        timeout: Duration,
    ) -> Result<(), String> {
        let req = apply_headers(
            self.client
                .post(&self.post_url)
                .header("Content-Type", "application/json")
                .json(&payload),
            &self.headers,
        );
        let _ = tokio::time::timeout_at(deadline, req.send())
            .await
            .map_err(|_| format!("timed out after {timeout:?}"))?
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    async fn remove_pending(&self, id: u64) {
        if let Some(map) = self.pending.lock().await.as_mut() {
            map.remove(&id);
        }
    }

    async fn rpc_request(
        &self,
        id: u64,
        payload: Value,
        deadline: tokio::time::Instant,
        timeout: Duration,
    ) -> Result<Value, String> {
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.pending.lock().await;
            let Some(map) = guard.as_mut() else {
                return Err("SSE stream disconnected".into());
            };
            map.insert(id, tx);
        }

        let req = apply_headers(
            self.client
                .post(&self.post_url)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json, text/event-stream")
                .json(&payload),
            &self.headers,
        );
        let resp = match tokio::time::timeout_at(deadline, req.send()).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                self.remove_pending(id).await;
                return Err(format!("POST `{}` failed: {e}", self.post_url));
            }
            Err(_) => {
                self.remove_pending(id).await;
                return Err(format!("timed out after {timeout:?}"));
            }
        };

        if !resp.status().is_success() {
            self.remove_pending(id).await;
            let status = resp.status();
            let body = read_error_snippet(resp, deadline, timeout).await;
            return Err(format!("HTTP {status}: {body}"));
        }

        // Some SSE servers return 202 Accepted (body empty) and deliver the response on
        // the SSE stream; others may reply inline with JSON. Handle both.
        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ct.contains("application/json") {
            let bytes =
                match read_bounded_bytes(resp, MAX_JSON_BODY_BYTES, deadline, timeout, false).await
                {
                    Ok(b) => b,
                    Err(e) => {
                        self.remove_pending(id).await;
                        return Err(e);
                    }
                };
            if let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                && is_jsonrpc_response(&val)
            {
                self.remove_pending(id).await;
                return extract_jsonrpc_result(val, "MCP RPC error");
            }
        }

        match tokio::time::timeout_at(deadline, rx).await {
            Ok(Ok(val)) => extract_jsonrpc_result(val, "MCP RPC error"),
            Ok(Err(_)) => Err("SSE stream disconnected before response arrived".into()),
            Err(_) => {
                self.remove_pending(id).await;
                Err(format!("timed out after {timeout:?}"))
            }
        }
    }
}

impl StreamableHttpBackend {
    async fn connect(
        server_name: &str,
        url: &str,
        headers: &BTreeMap<String, String>,
        log_path: &Path,
        startup_timeout: Duration,
    ) -> Result<Self, McpError> {
        let deadline = tokio::time::Instant::now() + startup_timeout;
        let client =
            build_http_client(url, startup_timeout).map_err(|message| McpError::Handshake {
                server: server_name.to_string(),
                message,
                log_path: log_path.to_path_buf(),
            })?;
        let backend = Self {
            client,
            url: url.to_string(),
            headers: headers.clone(),
            session_id: Mutex::new(None),
            next_id: AtomicU64::new(1),
        };
        let init_id = backend.next_id.fetch_add(1, Ordering::Relaxed);
        backend
            .rpc_request(
                init_id,
                initialize_payload(init_id),
                deadline,
                startup_timeout,
            )
            .await
            .map_err(|message| {
                if message.starts_with("timed out") {
                    McpError::StartupTimeout {
                        server: server_name.to_string(),
                        timeout: startup_timeout,
                        log_path: log_path.to_path_buf(),
                    }
                } else {
                    McpError::Handshake {
                        server: server_name.to_string(),
                        message,
                        log_path: log_path.to_path_buf(),
                    }
                }
            })?;
        let _ = backend
            .send_notification(
                json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                }),
                deadline,
                startup_timeout,
            )
            .await;
        Ok(backend)
    }

    async fn send_notification(
        &self,
        payload: Value,
        deadline: tokio::time::Instant,
        timeout: Duration,
    ) -> Result<(), String> {
        let mut req = apply_headers(
            self.client
                .post(&self.url)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json, text/event-stream")
                .json(&payload),
            &self.headers,
        );
        if let Some(sid) = self.session_id.lock().await.as_deref() {
            req = req.header("Mcp-Session-Id", sid);
        }
        let _ = tokio::time::timeout_at(deadline, req.send())
            .await
            .map_err(|_| format!("timed out after {timeout:?}"))?
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    async fn rpc_request(
        &self,
        id: u64,
        payload: Value,
        deadline: tokio::time::Instant,
        timeout: Duration,
    ) -> Result<Value, String> {
        let mut req = apply_headers(
            self.client
                .post(&self.url)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json, text/event-stream")
                .json(&payload),
            &self.headers,
        );
        if let Some(sid) = self.session_id.lock().await.as_deref() {
            req = req.header("Mcp-Session-Id", sid);
        }
        let mut resp = tokio::time::timeout_at(deadline, req.send())
            .await
            .map_err(|_| format!("timed out after {timeout:?}"))?
            .map_err(|e| format!("POST `{}` failed: {e}", self.url))?;

        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            *self.session_id.lock().await = Some(sid.to_string());
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let body = read_error_snippet(resp, deadline, timeout).await;
            return Err(format!("HTTP {status}: {body}"));
        }

        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ct.contains("text/event-stream") {
            let mut parser = SseParser::new();
            let fut = async {
                while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
                    parser.push_bytes(&chunk).map_err(|e| e.to_string())?;
                    while let Some(ev) = parser.next_event().map_err(|e| e.to_string())? {
                        if let Ok(val) = serde_json::from_str::<Value>(&ev.data)
                            && is_jsonrpc_response(&val)
                            && val.get("id").and_then(Value::as_u64) == Some(id)
                        {
                            return extract_jsonrpc_result(val, "MCP RPC error");
                        }
                    }
                }
                if let Some(ev) = parser.finish().map_err(|e| e.to_string())?
                    && let Ok(val) = serde_json::from_str::<Value>(&ev.data)
                    && is_jsonrpc_response(&val)
                    && val.get("id").and_then(Value::as_u64) == Some(id)
                {
                    return extract_jsonrpc_result(val, "MCP RPC error");
                }
                Err("SSE response ended without matching JSON-RPC result".into())
            };
            return tokio::time::timeout_at(deadline, fut)
                .await
                .map_err(|_| format!("timed out after {timeout:?}"))?;
        }

        let bytes = read_bounded_bytes(resp, MAX_JSON_BODY_BYTES, deadline, timeout, false).await?;
        let val: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("invalid JSON-RPC response: {e}"))?;
        extract_jsonrpc_result(val, "MCP RPC error")
    }
}

fn build_command(spec: &McpServerSpec) -> Command {
    let mut cmd = Command::new(&spec.command);
    cmd.kill_on_drop(true);
    for var in STRIPPED_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.args(&spec.args).envs(&spec.env);
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn build_command_strips_cloud_api_keys_unless_explicitly_configured() {
        let mut env = BTreeMap::new();
        env.insert("OPENAI_API_KEY".into(), "explicit-key".into());
        env.insert("CUSTOM_VAR".into(), "ok".into());
        let spec = McpServerSpec {
            name: "docs".into(),
            command: "echo".into(),
            args: vec!["hi".into()],
            env,
            ..McpServerSpec::default()
        };

        let cmd = build_command(&spec);
        let envs: BTreeMap<&OsStr, Option<&OsStr>> = cmd.as_std().get_envs().collect();
        assert_eq!(envs.get(OsStr::new("ANTHROPIC_API_KEY")), Some(&None));
        assert_eq!(envs.get(OsStr::new("GEMINI_API_KEY")), Some(&None));
        assert_eq!(
            envs.get(OsStr::new("OPENAI_API_KEY")),
            Some(&Some(OsStr::new("explicit-key")))
        );
        assert_eq!(
            envs.get(OsStr::new("CUSTOM_VAR")),
            Some(&Some(OsStr::new("ok")))
        );
    }

    #[tokio::test]
    async fn sse_mcp_session_connects_lists_and_calls_tools() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::mpsc;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (sse_tx, sse_rx) = mpsc::channel::<String>(16);
        let mut sse_rx = Some(sse_rx);

        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                if req.starts_with("GET /sse ") {
                    if let Some(mut rx) = sse_rx.take() {
                        tokio::spawn(async move {
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\nevent: endpoint\ndata: /messages?session=abc\n\n";
                            let _ = sock.write_all(head.as_bytes()).await;
                            let _ = sock.flush().await;
                            while let Some(msg) = rx.recv().await {
                                let frame = format!("event: message\ndata: {msg}\n\n");
                                if sock.write_all(frame.as_bytes()).await.is_err() {
                                    break;
                                }
                                let _ = sock.flush().await;
                            }
                        });
                    }
                    continue;
                } else if req.starts_with("POST /messages?session=abc ") {
                    let body = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
                    let parsed: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                    let method = parsed.get("method").and_then(Value::as_str).unwrap_or("");
                    let id = parsed.get("id").and_then(Value::as_u64);
                    let _ = sock
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    if let Some(id) = id {
                        let reply = match method {
                            "initialize" => json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2024-11-05",
                                    "capabilities": {},
                                    "serverInfo": { "name": "fake-sse", "version": "1.0" }
                                }
                            }),
                            "tools/list" => json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{
                                        "name": "browser_navigate",
                                        "description": "Navigate to URL",
                                        "inputSchema": {
                                            "type": "object",
                                            "properties": { "url": { "type": "string" } }
                                        }
                                    }]
                                }
                            }),
                            "tools/call" => {
                                let url =
                                    parsed["params"]["arguments"]["url"].as_str().unwrap_or("");
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "content": [{ "type": "text", "text": format!("loaded {url}") }]
                                    }
                                })
                            }
                            _ => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
                        };
                        let _ = sse_tx.send(reply.to_string()).await;
                    }
                }
            }
        });

        let spec = McpServerSpec {
            name: "playwright".into(),
            url: Some(format!("http://{addr}/sse")),
            transport: Some("sse".into()),
            ..McpServerSpec::default()
        };
        let session = McpSession::connect(
            &spec,
            std::env::temp_dir().join("capy-sse-test.log"),
            Duration::from_secs(5),
        )
        .await
        .expect("SSE MCP handshake should succeed");

        let tools = session.list_tools(Duration::from_secs(5)).await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "browser_navigate");

        let out = session
            .call_tool(
                "browser_navigate",
                json!({ "url": "https://example.com" }),
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(out, "loaded https://example.com");

        session.shutdown().await;
        server.abort();
    }

    #[tokio::test]
    async fn streamable_http_mcp_session_connects_lists_and_calls_tools() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                let body = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
                let parsed: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                let method = parsed.get("method").and_then(Value::as_str).unwrap_or("");
                let id = parsed.get("id").and_then(Value::as_u64);

                let resp_body = match (method, id) {
                    ("initialize", Some(id)) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "protocolVersion": "2024-11-05", "capabilities": {} }
                    })
                    .to_string(),
                    ("tools/list", Some(id)) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [{
                                "name": "ping",
                                "description": "Ping server",
                                "inputSchema": { "type": "object", "properties": {} }
                            }]
                        }
                    })
                    .to_string(),
                    ("tools/call", Some(id)) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": [{ "type": "text", "text": "pong" }] }
                    })
                    .to_string(),
                    _ => String::new(),
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = sock.write_all(head.as_bytes()).await;
            }
        });

        let spec = McpServerSpec {
            name: "http_srv".into(),
            url: Some(format!("http://{addr}/mcp")),
            transport: Some("streamable-http".into()),
            ..McpServerSpec::default()
        };
        let session = McpSession::connect(
            &spec,
            std::env::temp_dir().join("capy-http-mcp-test.log"),
            Duration::from_secs(5),
        )
        .await
        .expect("Streamable HTTP MCP handshake should succeed");

        let tools = session.list_tools(Duration::from_secs(5)).await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "ping");

        let out = session
            .call_tool("ping", json!({}), Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(out, "pong");

        session.shutdown().await;
        server.abort();
    }

    #[test]
    fn resolve_relative_url_rejects_cross_origin_and_debug_redacts_secrets() {
        assert_eq!(
            resolve_relative_url("http://127.0.0.1:8080/sse", "/messages?session=1").unwrap(),
            "http://127.0.0.1:8080/messages?session=1"
        );
        assert!(
            resolve_relative_url("http://127.0.0.1:8080/sse", "https://evil.test/steal").is_err()
        );
        assert!(resolve_relative_url("https://mcp.example/sse", "http://mcp.example/msg").is_err());

        let spec = McpServerSpec {
            name: "remote".into(),
            url: Some("https://mcp.example/sse".into()),
            env: BTreeMap::from([("SECRET_ENV".into(), "env-val".into())]),
            headers: BTreeMap::from([("Authorization".into(), "Bearer top-secret".into())]),
            ..McpServerSpec::default()
        };
        let dbg = format!("{spec:?}");
        assert!(!dbg.contains("top-secret"), "{dbg}");
        assert!(!dbg.contains("env-val"), "{dbg}");
        assert!(dbg.contains("Authorization"), "{dbg}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
    }

    #[tokio::test]
    async fn sse_405_falls_back_to_streamable_http_with_headers_session_id_and_sse_response() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_headers = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_bg = Arc::clone(&seen_headers);

        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = vec![0u8; 8192];
                let n = sock.read(&mut raw).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&raw[..n]).into_owned();
                seen_bg.lock().unwrap().push(req.clone());

                if req.starts_with("GET ") {
                    let _ = sock
                        .write_all(
                            b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                    continue;
                }

                let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let parsed: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                let method = parsed.get("method").and_then(Value::as_str).unwrap_or("");
                let id = parsed.get("id").and_then(Value::as_u64);

                if method == "tools/call"
                    && let Some(id) = id
                {
                    // Stream SSE response with a colliding server-initiated request ID first,
                    // followed by a multi-byte UTF-8 result split mid-character across writes.
                    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(head.as_bytes()).await;
                    let ping = json!({"jsonrpc": "2.0", "id": id, "method": "ping"}).to_string();
                    let real = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": [{ "type": "text", "text": "café 🎉" }] }
                    })
                    .to_string();
                    let payload = format!("data: {ping}\n\ndata: {real}\n\n");
                    let bytes = payload.as_bytes();
                    for chunk in bytes.chunks(3) {
                        let _ = sock.write_all(chunk).await;
                    }
                    continue;
                }

                let resp_body = match (method, id) {
                    ("initialize", Some(id)) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "protocolVersion": "2024-11-05", "capabilities": {} }
                    })
                    .to_string(),
                    ("tools/list", Some(id)) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "tools": [{ "name": "greet", "description": "hi", "inputSchema": {"type":"object"} }] }
                    })
                    .to_string(),
                    _ => String::new(),
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-42\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = sock.write_all(head.as_bytes()).await;
            }
        });

        let spec = McpServerSpec {
            name: "fallback_srv".into(),
            url: Some(format!("http://{addr}/mcp")),
            transport: Some("sse".into()),
            headers: BTreeMap::from([("X-Api-Key".into(), "secret-123".into())]),
            ..McpServerSpec::default()
        };
        let session = McpSession::connect(
            &spec,
            std::env::temp_dir().join("capy-fallback-mcp-test.log"),
            Duration::from_secs(5),
        )
        .await
        .expect("405 fallback to Streamable HTTP should succeed");

        let tools = session.list_tools(Duration::from_secs(5)).await.unwrap();
        assert_eq!(tools.len(), 1);
        let out = session
            .call_tool("greet", json!({}), Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(out, "café 🎉");

        let reqs = seen_headers.lock().unwrap();
        assert!(reqs[0].starts_with("GET "));
        assert!(
            reqs.iter()
                .all(|r| r.to_ascii_lowercase().contains("x-api-key: secret-123"))
        );
        // Every POST after initialize must echo `Mcp-Session-Id: sess-42`.
        assert!(
            reqs.iter()
                .skip(2)
                .all(|r| r.to_ascii_lowercase().contains("mcp-session-id: sess-42")),
            "{reqs:?}"
        );

        server.abort();
    }

    #[tokio::test]
    async fn sse_disconnect_fails_fast_and_list_tools_rejects_cursor_cycle() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. SSE backend that drops the SSE stream immediately after initialize.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (close_tx, close_rx) = oneshot::channel::<()>();
        let close_rx = Arc::new(Mutex::new(Some(close_rx)));
        let close_bg = Arc::clone(&close_rx);

        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = vec![0u8; 4096];
                let n = sock.read(&mut raw).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&raw[..n]).into_owned();
                if req.starts_with("GET ") {
                    let close_rx = close_bg.lock().await.take();
                    tokio::spawn(async move {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: endpoint\ndata: /msg\n\n",
                            )
                            .await;
                        if let Some(rx) = close_rx {
                            let _ = rx.await;
                        }
                    });
                } else {
                    let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                    let parsed: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                    let id = parsed.get("id").and_then(Value::as_u64).unwrap_or(1);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "protocolVersion": "2024-11-05", "capabilities": {} }
                    })
                    .to_string();
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp.len(),
                        resp
                    );
                    let _ = sock.write_all(head.as_bytes()).await;
                }
            }
        });

        let spec = McpServerSpec {
            name: "drop_srv".into(),
            url: Some(format!("http://{addr}/sse")),
            transport: Some("sse".into()),
            ..McpServerSpec::default()
        };
        let session = McpSession::connect(
            &spec,
            std::env::temp_dir().join("capy-drop-mcp-test.log"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let _ = close_tx.send(());
        tokio::time::sleep(Duration::from_millis(50)).await;

        let started = std::time::Instant::now();
        let err = session
            .call_tool("any", json!({}), Duration::from_secs(5))
            .await
            .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "disconnected SSE backend should fail fast, took {:?}",
            started.elapsed()
        );
        assert!(err.to_string().contains("disconnected"), "{err}");
        server.abort();

        // 2. Streamable HTTP server repeating the same `nextCursor` must error instead of looping.
        let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let server2 = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener2.accept().await else {
                    break;
                };
                let mut raw = vec![0u8; 4096];
                let n = sock.read(&mut raw).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&raw[..n]).into_owned();
                let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let parsed: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                let method = parsed.get("method").and_then(Value::as_str).unwrap_or("");
                let id = parsed.get("id").and_then(Value::as_u64).unwrap_or(1);
                let resp = if method == "initialize" {
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "protocolVersion": "2024-11-05", "capabilities": {} }
                    })
                    .to_string()
                } else {
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "tools": [], "nextCursor": "loop-forever" }
                    })
                    .to_string()
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp.len(),
                    resp
                );
                let _ = sock.write_all(head.as_bytes()).await;
            }
        });

        let spec2 = McpServerSpec {
            name: "cycle_srv".into(),
            url: Some(format!("http://{addr2}/mcp")),
            transport: Some("streamable-http".into()),
            ..McpServerSpec::default()
        };
        let session2 = McpSession::connect(
            &spec2,
            std::env::temp_dir().join("capy-cycle-mcp-test.log"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let err2 = session2
            .list_tools(Duration::from_secs(5))
            .await
            .unwrap_err();
        assert!(err2.to_string().contains("repeated cursor"), "{err2}");
        server2.abort();
    }
}
