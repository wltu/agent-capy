use crate::openai_compat::{CompatProfile, OpenAiCompatClient};
use capy_core::message::Message;
#[cfg(unix)]
use capy_core::message::ToolCall;
use capy_core::provider::{ChatFuture, ChatOptions, Provider, ProviderError, StreamEvent};
#[cfg(unix)]
use capy_core::provider::{Reply, RequestTiming, StreamProgress};
use capy_core::tool::ToolSpec;
#[cfg(unix)]
use serde::Deserialize;
use serde::Serialize;
use serde_json::{Value, json};
#[cfg(unix)]
use std::time::Instant;
use tokio::sync::mpsc;

pub const DEFAULT_SOCKET_PATH: &str = "/tmp/capy-infer.sock";
#[cfg(unix)]
const MAX_NDJSON_LINE_BYTES: usize = 16 * 1024 * 1024;

const HTTP_PROFILE: CompatProfile = CompatProfile {
    id: "capy-infer",
    display_name: "capy-infer",
    unreachable_hint: " Is `capy-infer serve --http ...` running?",
    status_hint: http_status_hint,
    send_session_id: true,
    retry_transient: false,
    supports_images: false,
};

fn http_status_hint(status: reqwest::StatusCode) -> &'static str {
    use reqwest::StatusCode;
    match status {
        StatusCode::BAD_REQUEST => {
            "\nhint: capy-infer rejected the request (check tool schemas or parameters with --dry-run)"
        }
        StatusCode::SERVICE_UNAVAILABLE => {
            "\nhint: capy-infer inference worker is busy or still loading weights"
        }
        s if s.is_server_error() => {
            "\nhint: check the capy-infer server log for engine or memory errors"
        }
        _ => "",
    }
}

#[derive(Debug, Clone)]
enum Transport {
    Unix(String),
    Http(OpenAiCompatClient),
}

/// Native client for the local `capy-infer` MLX daemon.
///
/// Zero ML dependencies are linked into the `capy` binary. By default this
/// client speaks single-line NDJSON over a Unix domain socket (relying on
/// socket drop for immediate cooperative cancellation). When given an
/// `http://` or `https://` endpoint (e.g. from inside a Docker container
/// reaching `http://host.docker.internal:8080/v1`), it speaks SSE over
/// `capy-infer`'s OpenAI-compatible HTTP endpoint while still forwarding
/// `max_completion_tokens` and `session_id` for disk KV persistence.
#[derive(Debug, Clone)]
pub struct CapyInferProvider {
    transport: Transport,
    model: String,
    max_tokens: Option<u32>,
}

pub(crate) fn is_http_endpoint(endpoint: &str) -> bool {
    let trimmed = endpoint.trim();
    trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || trimmed
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

pub(crate) fn normalize_http_v1_base(endpoint: &str) -> String {
    let base = endpoint.trim().trim_end_matches('/');
    if let Some(prefix) = base.strip_suffix("/chat/completions") {
        prefix.trim_end_matches('/').to_string()
    } else if base.ends_with("/v1") {
        base.to_string()
    } else {
        format!("{base}/v1")
    }
}

fn normalize_http_url(endpoint: &str) -> String {
    format!("{}/chat/completions", normalize_http_v1_base(endpoint))
}

impl CapyInferProvider {
    pub fn new(endpoint: &str, model: impl Into<String>, max_tokens: Option<u32>) -> Self {
        let model = model.into();
        let trimmed = endpoint.trim();
        let transport = if is_http_endpoint(trimmed) {
            let url = normalize_http_url(trimmed);
            Transport::Http(OpenAiCompatClient::new(
                HTTP_PROFILE,
                url,
                model.clone(),
                None,
                max_tokens,
            ))
        } else {
            let socket_path = trimmed
                .strip_prefix("unix://")
                .unwrap_or(trimmed)
                .to_string();
            let socket_path = if socket_path.is_empty() {
                DEFAULT_SOCKET_PATH.to_string()
            } else {
                socket_path
            };
            Transport::Unix(socket_path)
        };
        Self {
            transport,
            model,
            max_tokens,
        }
    }

    fn build_request_payload(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        options: ChatOptions<'_>,
    ) -> UdsRequestPayload {
        let wire_messages: Vec<Value> = messages
            .iter()
            .map(|msg| match msg {
                Message::System(content) => json!({ "role": "system", "content": content }),
                Message::User(content) => json!({ "role": "user", "content": content }),
                Message::Assistant {
                    text,
                    reasoning,
                    tool_calls,
                } => {
                    let mut obj = serde_json::Map::new();
                    obj.insert("role".into(), json!("assistant"));
                    if let Some(t) = text {
                        obj.insert("content".into(), json!(t));
                    } else if tool_calls.is_empty() {
                        obj.insert("content".into(), json!(""));
                    } else {
                        obj.insert("content".into(), Value::Null);
                    }
                    if let Some(r) = reasoning.as_deref().filter(|s| !s.is_empty()) {
                        obj.insert("reasoning_content".into(), json!(r));
                    }
                    if !tool_calls.is_empty() {
                        let calls: Vec<Value> = tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                    }
                                })
                            })
                            .collect();
                        obj.insert("tool_calls".into(), Value::Array(calls));
                    }
                    Value::Object(obj)
                }
                Message::ToolResult {
                    call_id, content, ..
                } => json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": capy_core::media::display_text(content),
                }),
            })
            .collect();

        let wire_tools = if tools.is_empty() {
            None
        } else {
            Some(
                tools
                    .iter()
                    .map(|t| {
                        json!({
                            "type": "function",
                            "function": {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.parameters,
                            }
                        })
                    })
                    .collect(),
            )
        };

        UdsRequestPayload {
            messages: wire_messages,
            tools: wire_tools,
            max_tokens: self.max_tokens.map(|m| m as usize),
            temperature: options.temperature,
            reasoning_effort: options.reasoning_effort.map(str::to_owned),
            session_id: options.session_id.map(str::to_owned),
        }
    }
}

#[derive(Debug, Serialize)]
struct UdsRequestPayload {
    messages: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<String>,
}

#[cfg(unix)]
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum UdsEvent {
    TextDelta {
        text: String,
    },
    ReasoningDelta {
        text: String,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
    },
    Done {
        usage: UdsUsage,
        #[serde(default)]
        decode_ms: Option<f64>,
        #[serde(default)]
        finish_reason: Option<String>,
    },
    Error {
        message: String,
    },
}

#[cfg(unix)]
#[derive(Debug, Deserialize)]
struct UdsUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

#[cfg(unix)]
async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<bool> {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt};

    buf.clear();
    let n = reader
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', buf)
        .await?;
    if n == 0 {
        return Ok(false);
    }
    if buf.len() > max_bytes && !buf.ends_with(b"\n") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("capy-infer NDJSON line exceeded {max_bytes} bytes"),
        ));
    }
    Ok(true)
}

impl Provider for CapyInferProvider {
    fn name(&self) -> &str {
        "capy-infer"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn endpoint_display(&self) -> &str {
        match &self.transport {
            Transport::Unix(path) => path,
            Transport::Http(client) => client.endpoint_display(),
        }
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        let socket_path = match &self.transport {
            Transport::Http(client) => return client.chat_stream(messages, tools, options, sink),
            Transport::Unix(path) => path.clone(),
        };
        let payload = self.build_request_payload(messages, tools, options);

        Box::pin(async move {
            #[cfg(not(unix))]
            {
                let _ = (payload, sink);
                Err(ProviderError::Unreachable {
                    provider: "capy-infer",
                    url: socket_path,
                    hint: " Unix domain sockets are only supported on Unix/macOS.",
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::Unsupported,
                        "Unix domain sockets are unavailable on this platform",
                    )),
                })
            }

            #[cfg(unix)]
            {
                use tokio::io::{AsyncWriteExt, BufReader};
                use tokio::net::UnixStream;

                let started = Instant::now();
                let stream =
                    tokio::time::timeout(crate::CONNECT_TIMEOUT, UnixStream::connect(&socket_path))
                        .await
                        .map_err(|_| ProviderError::Unreachable {
                            provider: "capy-infer",
                            url: socket_path.clone(),
                            hint: " Timed out connecting — is `capy-infer serve` hung?",
                            source: Box::new(std::io::Error::new(
                                std::io::ErrorKind::TimedOut,
                                "timed out connecting to capy-infer Unix socket",
                            )),
                        })?
                        .map_err(|source| ProviderError::Unreachable {
                            provider: "capy-infer",
                            url: socket_path.clone(),
                            hint: " Is `capy-infer serve` running?",
                            source: Box::new(source),
                        })?;

                let (reader, mut writer) = stream.into_split();
                let mut progress = StreamProgress {
                    text_bytes: 0,
                    reasoning_bytes: 0,
                    tool_calls: 0,
                };
                let mut line = serde_json::to_string(&payload).map_err(|source| {
                    ProviderError::StreamRead {
                        provider: "capy-infer",
                        progress,
                        source: Box::new(source),
                    }
                })?;
                line.push('\n');

                tokio::time::timeout(crate::CONNECT_TIMEOUT, async {
                    writer.write_all(line.as_bytes()).await?;
                    writer.flush().await
                })
                .await
                .map_err(|_| ProviderError::StreamRead {
                    provider: "capy-infer",
                    progress,
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "timed out writing request to capy-infer Unix socket",
                    )),
                })?
                .map_err(|source| ProviderError::StreamRead {
                    provider: "capy-infer",
                    progress,
                    source: Box::new(source),
                })?;

                let mut reader = BufReader::new(reader);
                let mut line_buf = Vec::new();
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut tool_calls = Vec::new();
                let mut first_token_ms: Option<u64> = None;
                let mut stopped_early = false;

                while tokio::time::timeout(
                    crate::READ_TIMEOUT,
                    read_bounded_line(&mut reader, &mut line_buf, MAX_NDJSON_LINE_BYTES),
                )
                .await
                .map_err(|_| ProviderError::StreamRead {
                    provider: "capy-infer",
                    progress,
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "timed out waiting for capy-infer response frame",
                    )),
                })?
                .map_err(|source| ProviderError::StreamRead {
                    provider: "capy-infer",
                    progress,
                    source: Box::new(source),
                })? {
                    let raw_line =
                        std::str::from_utf8(&line_buf).map_err(|e| ProviderError::StreamRead {
                            provider: "capy-infer",
                            progress,
                            source: Box::new(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!("invalid UTF-8 in capy-infer stream: {e}"),
                            )),
                        })?;
                    let trimmed = raw_line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let event: UdsEvent = serde_json::from_str(trimmed).map_err(|source| {
                        ProviderError::ParseChunk {
                            provider: "capy-infer",
                            progress,
                            snippet: crate::snippet(trimmed),
                            source,
                        }
                    })?;

                    match event {
                        UdsEvent::TextDelta { text: delta } => {
                            if first_token_ms.is_none() && !delta.is_empty() {
                                first_token_ms = Some(started.elapsed().as_millis() as u64);
                            }
                            progress.text_bytes += delta.len();
                            text.push_str(&delta);
                            if !crate::emit_sink(&sink, StreamEvent::Text(delta)).await {
                                stopped_early = true;
                                break;
                            }
                        }
                        UdsEvent::ReasoningDelta { text: delta } => {
                            if first_token_ms.is_none() && !delta.is_empty() {
                                first_token_ms = Some(started.elapsed().as_millis() as u64);
                            }
                            progress.reasoning_bytes += delta.len();
                            reasoning.push_str(&delta);
                            if !crate::emit_sink(&sink, StreamEvent::Reasoning(delta)).await {
                                stopped_early = true;
                                break;
                            }
                        }
                        UdsEvent::ToolCall {
                            id,
                            name,
                            arguments,
                        } => {
                            if first_token_ms.is_none() {
                                first_token_ms = Some(started.elapsed().as_millis() as u64);
                            }
                            progress.tool_calls += 1;
                            let args_str = match arguments {
                                Value::String(s) => s,
                                other => other.to_string(),
                            };
                            let keep = crate::emit_sink(
                                &sink,
                                StreamEvent::ToolCallStarted {
                                    id: id.clone(),
                                    name: name.clone(),
                                },
                            )
                            .await;
                            tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments: args_str,
                                opaque_metadata: None,
                            });
                            if !keep {
                                stopped_early = true;
                                break;
                            }
                        }
                        UdsEvent::Done {
                            usage,
                            decode_ms,
                            finish_reason,
                        } => {
                            let total_ms = started.elapsed().as_millis() as u64;
                            let ttft_ms = first_token_ms.unwrap_or(total_ms);
                            let decode_ms = decode_ms
                                .filter(|ms| ms.is_finite() && *ms > 0.0)
                                .map(|ms| ms.round() as u64);
                            let truncated = finish_reason.as_deref() == Some("length")
                                || (finish_reason.is_none()
                                    && self
                                        .max_tokens
                                        .is_some_and(|m| m > 0 && usage.completion_tokens >= m));
                            return Ok(Reply {
                                text: (!text.is_empty()).then_some(text),
                                reasoning: (!reasoning.is_empty()).then_some(reasoning),
                                tool_calls,
                                usage: Some((usage.prompt_tokens, usage.completion_tokens)),
                                cached_tokens: None,
                                cost_usd: None,
                                timing: Some(RequestTiming {
                                    prompt_tokens: usage.prompt_tokens,
                                    ttft_ms,
                                    total_ms,
                                    decode_ms,
                                }),
                                truncated,
                            });
                        }
                        UdsEvent::Error { message } => {
                            return Err(ProviderError::StreamApiError {
                                provider: "capy-infer",
                                kind: "daemon_error".into(),
                                message,
                                progress,
                            });
                        }
                    }
                }

                if stopped_early {
                    return Ok(Reply {
                        text: (!text.is_empty()).then_some(text),
                        reasoning: (!reasoning.is_empty()).then_some(reasoning),
                        tool_calls,
                        usage: None,
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    });
                }

                Err(ProviderError::StreamDropped { progress })
            }
        })
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        match &self.transport {
            Transport::Http(client) => client.dry_run_request(messages, tools),
            Transport::Unix(_) => serde_json::to_value(self.build_request_payload(
                messages,
                tools,
                ChatOptions::default(),
            ))
            .expect("UdsRequestPayload serialization is infallible"),
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;

    #[tokio::test]
    async fn capy_infer_provider_streams_text_reasoning_tool_calls_and_timing() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("capy-infer-test.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (reader, mut writer) = stream.into_split();
            let mut lines = BufReader::new(reader).lines();
            let req_line = lines.next_line().await.unwrap().unwrap();
            let req: Value = serde_json::from_str(&req_line).unwrap();
            assert_eq!(req["messages"][0]["role"], "user");
            assert_eq!(req["messages"][0]["content"], "read main.rs");
            assert_eq!(req["reasoning_effort"], "low");
            assert_eq!(req["temperature"], 0.0);
            assert_eq!(req["session_id"], "sess-kv-42");
            assert_eq!(req["tools"][0]["function"]["name"], "read_file");

            let frames = [
                json!({"type": "reasoning_delta", "text": "Need to inspect main.rs."}),
                json!({"type": "text_delta", "text": "Checking "}),
                json!({"type": "text_delta", "text": "now."}),
                json!({
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "read_file",
                    "arguments": {"path": "src/main.rs"}
                }),
                json!({
                    "type": "done",
                    "usage": {"prompt_tokens": 42, "completion_tokens": 18},
                    "prompt_eval_ms": 112.4,
                    "decode_ms": 340.0,
                    "cache_hit_tokens": 30,
                    "finish_reason": "tool_calls"
                }),
            ];
            for frame in frames {
                let mut s = serde_json::to_string(&frame).unwrap();
                s.push('\n');
                writer.write_all(s.as_bytes()).await.unwrap();
            }
            writer.flush().await.unwrap();
        });

        let endpoint = format!("unix://{}", sock.display());
        let provider = CapyInferProvider::new(&endpoint, "muse-glimmer-1.5-4bit", Some(2048));
        assert_eq!(provider.name(), "capy-infer");
        assert_eq!(provider.model(), "muse-glimmer-1.5-4bit");
        assert_eq!(provider.endpoint_display(), sock.to_string_lossy());

        let tools = [ToolSpec {
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        }];
        let msgs = [Message::User("read main.rs".into())];
        let (tx, mut rx) = mpsc::channel(16);

        let (reply, events) = tokio::join!(
            provider.chat_stream(
                &msgs,
                &tools,
                ChatOptions {
                    reasoning_effort: Some("low"),
                    temperature: Some(0.0),
                    seed: None,
                    session_id: Some("sess-kv-42"),
                },
                Some(tx),
            ),
            async move {
                let mut out = Vec::new();
                while let Some(ev) = rx.recv().await {
                    out.push(ev);
                }
                out
            }
        );

        server.await.unwrap();
        let reply = reply.unwrap();
        assert_eq!(reply.text.as_deref(), Some("Checking now."));
        assert_eq!(reply.reasoning.as_deref(), Some("Need to inspect main.rs."));
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments, r#"{"path":"src/main.rs"}"#);
        assert_eq!(reply.usage, Some((42, 18)));
        let timing = reply.timing.unwrap();
        assert_eq!(timing.prompt_tokens, 42);
        assert_eq!(timing.decode_ms, Some(340));
        let tok_s = timing.decode_tok_s(18).unwrap();
        assert!(
            (tok_s - 50.0).abs() < 0.01,
            "expected 50.0 tok/s, got {tok_s}"
        );
        assert_eq!(
            events,
            vec![
                StreamEvent::Reasoning("Need to inspect main.rs.".into()),
                StreamEvent::Text("Checking ".into()),
                StreamEvent::Text("now.".into()),
                StreamEvent::ToolCallStarted {
                    id: "call_1".into(),
                    name: "read_file".into(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn capy_infer_provider_reports_unreachable_socket_cleanly() {
        let provider = CapyInferProvider::new(
            "/tmp/capy-infer-nonexistent-test-999999.sock",
            "muse-glimmer-1.5-4bit",
            None,
        );
        let err = provider
            .chat_stream(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("capy-infer"), "unexpected error: {msg}");
        assert!(msg.contains("capy-infer serve"), "missing hint: {msg}");
    }

    #[test]
    fn empty_endpoint_defaults_and_dry_run_serializes_multi_turn_messages() {
        let provider = CapyInferProvider::new("unix://", "muse-glimmer-1.5-4bit", Some(512));
        assert_eq!(provider.endpoint_display(), DEFAULT_SOCKET_PATH);

        let msgs = [
            Message::System("sys".into()),
            Message::User("hi".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"a.rs"}"#.into(),
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "fn main() {}".into(),
                is_error: false,
            },
        ];
        let payload = provider.dry_run_request(&msgs, &[]);
        assert_eq!(payload["max_tokens"], 512);
        assert_eq!(payload["messages"][2]["content"], Value::Null);
        assert_eq!(payload["messages"][2]["tool_calls"][0]["id"], "c1");
        assert_eq!(payload["messages"][3]["role"], "tool");
        assert_eq!(payload["messages"][3]["tool_call_id"], "c1");
    }

    #[tokio::test]
    async fn read_bounded_line_rejects_oversized_frame() {
        let mut cursor = tokio::io::BufReader::new(std::io::Cursor::new(b"abcdefghij".to_vec()));
        let mut buf = Vec::new();
        let err = read_bounded_line(&mut cursor, &mut buf, 5)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn early_sink_close_returns_partial_ok_and_error_frames_surface_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("capy-infer-edge.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let server = tokio::spawn(async move {
            // 1. Early sink close during text stream.
            let (stream, _) = listener.accept().await.unwrap();
            let (reader, mut writer) = stream.into_split();
            let mut lines = BufReader::new(reader).lines();
            let _ = lines.next_line().await;
            let _ = writer
                .write_all(b"{\"type\":\"text_delta\",\"text\":\"part1\"}\n{\"type\":\"text_delta\",\"text\":\"part2\"}\n")
                .await;
            let _ = writer.flush().await;
            drop(writer);

            // 2. Daemon error frame.
            let (stream, _) = listener.accept().await.unwrap();
            let (reader, mut writer) = stream.into_split();
            let mut lines = BufReader::new(reader).lines();
            let _ = lines.next_line().await;
            let _ = writer
                .write_all(b"{\"type\":\"error\",\"message\":\"bad schema\"}\n")
                .await;
            let _ = writer.flush().await;

            // 3. Corrupt JSON frame -> ParseChunk.
            let (stream, _) = listener.accept().await.unwrap();
            let (reader, mut writer) = stream.into_split();
            let mut lines = BufReader::new(reader).lines();
            let _ = lines.next_line().await;
            let _ = writer.write_all(b"{not-json}\n").await;
            let _ = writer.flush().await;

            // 4. Premature EOF without Done -> StreamDropped.
            let (stream, _) = listener.accept().await.unwrap();
            let (reader, mut writer) = stream.into_split();
            let mut lines = BufReader::new(reader).lines();
            let _ = lines.next_line().await;
            let _ = writer
                .write_all(b"{\"type\":\"text_delta\",\"text\":\"cut\"}\n")
                .await;
            let _ = writer.flush().await;
        });

        let provider = CapyInferProvider::new(sock.to_str().unwrap(), "m", None);
        let msgs = [Message::User("hi".into())];

        // 1. Drop receiver immediately -> Ok(Reply) with partial text.
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let partial = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), Some(tx))
            .await
            .unwrap();
        assert_eq!(partial.text.as_deref(), Some("part1"));

        // 2. Daemon error frame.
        let err = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ProviderError::StreamApiError { ref message, .. } if message == "bad schema")
        );

        // 3. ParseChunk error.
        let err = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), None)
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::ParseChunk { .. }));

        // 4. StreamDropped error.
        let err = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), None)
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::StreamDropped {
                progress: StreamProgress { text_bytes: 3, .. }
            }
        ));

        server.await.unwrap();
    }

    #[tokio::test]
    async fn uds_done_event_sets_truncated_from_finish_reason_and_max_tokens_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("capy-infer-trunc.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let server = tokio::spawn(async move {
            let frames = [
                r#"{"type":"done","usage":{"prompt_tokens":10,"completion_tokens":64},"finish_reason":"length"}"#,
                r#"{"type":"done","usage":{"prompt_tokens":10,"completion_tokens":128},"finish_reason":"stop"}"#,
                r#"{"type":"done","usage":{"prompt_tokens":10,"completion_tokens":128}}"#,
                r#"{"type":"done","usage":{"prompt_tokens":10,"completion_tokens":127}}"#,
            ];
            for frame in frames {
                let (stream, _) = listener.accept().await.unwrap();
                let (reader, mut writer) = stream.into_split();
                let mut lines = BufReader::new(reader).lines();
                let _ = lines.next_line().await;
                writer.write_all(frame.as_bytes()).await.unwrap();
                writer.write_all(b"\n").await.unwrap();
                writer.flush().await.unwrap();
            }
        });

        let provider = CapyInferProvider::new(sock.to_str().unwrap(), "m", Some(128));
        let msgs = [Message::User("hi".into())];

        let r1 = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), None)
            .await
            .unwrap();
        assert!(r1.truncated, "finish_reason=length must set truncated");

        let r2 = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), None)
            .await
            .unwrap();
        assert!(
            !r2.truncated,
            "finish_reason=stop must not set truncated even at max_tokens"
        );

        let r3 = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), None)
            .await
            .unwrap();
        assert!(
            r3.truncated,
            "missing finish_reason at completion_tokens >= max_tokens must fall back to truncated"
        );

        let r4 = provider
            .chat_stream(&msgs, &[], ChatOptions::default(), None)
            .await
            .unwrap();
        assert!(
            !r4.truncated,
            "missing finish_reason below max_tokens must not set truncated"
        );

        server.await.unwrap();
    }
}

#[cfg(test)]
mod http_tests {
    use super::*;

    #[tokio::test]
    async fn capy_infer_provider_http_forwards_session_id_and_max_tokens() {
        let raw = include_str!("../../../fixtures/stream_plain.txt");
        let (url, seen_reqs) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;

        let normalized = CapyInferProvider::new(
            "http://host.docker.internal:8080/v1/",
            "muse-glimmer-1.5-4bit",
            Some(4096),
        );
        assert_eq!(normalized.name(), "capy-infer");
        assert_eq!(
            normalized.endpoint_display(),
            "http://host.docker.internal:8080/v1/chat/completions"
        );
        let dry = normalized.dry_run_request(&[Message::User("hi".into())], &[]);
        assert_eq!(dry["max_completion_tokens"], 4096);

        let base_no_v1 =
            CapyInferProvider::new("HTTP://127.0.0.1:8080", "muse-glimmer-1.5-4bit", Some(4096));
        assert_eq!(
            base_no_v1.endpoint_display(),
            "HTTP://127.0.0.1:8080/v1/chat/completions"
        );

        let provider = CapyInferProvider::new(&url, "muse-glimmer-1.5-4bit", Some(4096));
        let msgs = [Message::User("hello over http".into())];
        let reply = provider
            .chat_stream(
                &msgs,
                &[],
                ChatOptions {
                    reasoning_effort: Some("medium"),
                    temperature: Some(0.0),
                    seed: None,
                    session_id: Some("sess-http-99"),
                },
                None,
            )
            .await
            .unwrap();
        assert!(reply.text.is_some());

        let reqs = seen_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0]["max_completion_tokens"], 4096);
        assert_eq!(reqs[0]["session_id"], "sess-http-99");
        assert_eq!(reqs[0]["model"], "muse-glimmer-1.5-4bit");
    }

    #[test]
    fn capy_infer_dry_run_forwards_reasoning_content_on_both_transports() {
        let msgs = [
            Message::User("task".into()),
            Message::Assistant {
                text: None,
                reasoning: Some("full design plan".into()),
                tool_calls: vec![capy_core::message::ToolCall {
                    id: "call_1".into(),
                    name: "todo_write".into(),
                    arguments: r#"{"todos":[]}"#.into(),
                    opaque_metadata: None,
                }],
            },
        ];

        for endpoint in ["http://127.0.0.1:8080/v1", "/tmp/capy-infer.sock"] {
            let provider = CapyInferProvider::new(endpoint, "muse-glimmer-1.5-4bit", Some(4096));
            let payload = provider.dry_run_request(&msgs, &[]);
            assert_eq!(
                payload["messages"][1]["reasoning_content"], "full design plan",
                "endpoint={endpoint} payload={payload}"
            );
        }
    }
}
