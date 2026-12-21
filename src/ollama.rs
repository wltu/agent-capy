use crate::message::{Message, ToolCall};
use crate::tools::ToolSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamProgress {
    pub text_bytes: usize,
    pub reasoning_bytes: usize,
    pub tool_calls: usize,
}

impl std::fmt::Display for StreamProgress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.tool_calls == 0 {
            write!(
                f,
                "{} bytes of text, {} bytes of reasoning",
                self.text_bytes, self.reasoning_bytes
            )
        } else {
            write!(
                f,
                "{} bytes of text, {} bytes of reasoning, {} tool call(s)",
                self.text_bytes, self.reasoning_bytes, self.tool_calls
            )
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("couldn't reach Ollama at {url}. Is `ollama serve` running?")]
    Unreachable {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("model call failed ({status}): {snippet}{hint}")]
    HttpStatus {
        status: reqwest::StatusCode,
        snippet: String,
        hint: &'static str,
    },
    #[error("stream error reading Ollama's response after {progress}")]
    StreamRead {
        progress: StreamProgress,
        #[source]
        source: reqwest::Error,
    },
    #[error("invalid UTF-8 in SSE stream after {progress}")]
    InvalidUtf8 {
        progress: StreamProgress,
        #[source]
        source: std::str::Utf8Error,
    },
    #[error("Ollama sent an SSE chunk capy can't parse (after {progress}): {snippet}")]
    ParseChunk {
        progress: StreamProgress,
        snippet: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("stream ended unexpectedly before completion (received {progress})")]
    StreamDropped { progress: StreamProgress },
}

pub struct Reply {
    pub text: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<(u32, u32)>, // (prompt, completion); a small struct is nicer later
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Text(String),
    Reasoning(String),
    ToolCallStarted { id: String, name: String },
}

pub fn build_request<'a>(
    model: &'a str,
    messages: &'a [Message],
    tools: &'a [ToolSpec],
) -> PostData<'a> {
    build_request_with_reasoning(model, messages, tools, None)
}

pub fn build_request_with_reasoning<'a>(
    model: &'a str,
    messages: &'a [Message],
    tools: &'a [ToolSpec],
    reasoning_effort: Option<&'a str>,
) -> PostData<'a> {
    PostData {
        model,
        messages: messages.iter().map(to_wire).collect(),
        tools: tools.iter().map(WireTool::from).collect(),
        stream: true,
        stream_options: StreamOptions {
            include_usage: true,
        },
        reasoning_effort,
    }
}

async fn send_request(
    client: &reqwest::Client,
    url: &str,
    payload: &PostData<'_>,
) -> Result<reqwest::Response, ProviderError> {
    let response = client
        .post(url)
        .json(payload)
        .send()
        .await
        .map_err(|source| ProviderError::Unreachable {
            url: url.to_string(),
            source,
        })?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(ProviderError::HttpStatus {
            status,
            snippet: snippet(&body),
            hint: status_hint(status),
        });
    }
    Ok(response)
}

// Buffers raw bytes until `\n` so TCP splits mid-line or mid-UTF-8 char never corrupt decoding.
fn next_sse_event(
    buf: &mut Vec<u8>,
    event_data: &mut String,
    progress: StreamProgress,
) -> Result<Option<String>, ProviderError> {
    while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
        let mut raw: Vec<u8> = buf.drain(..=nl).collect();
        while raw.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
            raw.pop();
        }
        let line = std::str::from_utf8(&raw)
            .map_err(|source| ProviderError::InvalidUtf8 { progress, source })?;
        if line.is_empty() {
            if !event_data.is_empty() {
                return Ok(Some(std::mem::take(event_data)));
            }
        } else if let Some(rest) = line.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            if !event_data.is_empty() {
                event_data.push('\n');
            }
            event_data.push_str(payload);
        }
    }
    Ok(None)
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
    announced: bool,
}

async fn handle_tool_call(
    call: StreamToolCall,
    tool_calls: &mut std::collections::BTreeMap<usize, PartialToolCall>,
    on_event: &mut impl AsyncFnMut(StreamEvent) -> bool,
) -> bool {
    let entry = tool_calls.entry(call.index).or_default();
    if let Some(id) = call.id
        && !id.is_empty()
        && entry.id.is_empty()
    {
        entry.id = id;
    }
    if let Some(func) = call.function {
        if let Some(name) = func.name
            && !name.is_empty()
            && entry.name.is_empty()
        {
            entry.name = name;
        }
        if let Some(args) = func.arguments {
            entry.arguments.push_str(&args);
        }
    }
    if !entry.announced && !entry.name.is_empty() {
        entry.announced = true;
        if !on_event(StreamEvent::ToolCallStarted {
            id: entry.id.clone(),
            name: entry.name.clone(),
        })
        .await
        {
            return true;
        }
    }
    false
}

pub async fn chat_stream(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    messages: &[Message],
    tools: &[ToolSpec],
    on_event: impl AsyncFnMut(StreamEvent) -> bool,
) -> Result<Reply, ProviderError> {
    chat_stream_with_reasoning(client, url, model, messages, tools, None, on_event).await
}

pub async fn chat_stream_with_reasoning(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    messages: &[Message],
    tools: &[ToolSpec],
    reasoning_effort: Option<&str>,
    mut on_event: impl AsyncFnMut(StreamEvent) -> bool,
) -> Result<Reply, ProviderError> {
    let payload = build_request_with_reasoning(model, messages, tools, reasoning_effort);
    let mut response = send_request(client, url, &payload).await?;

    let mut buf = Vec::new();
    let mut event_data = String::new();
    let mut text = String::new();
    let mut reasoning_bytes = 0usize;
    let mut tool_calls: std::collections::BTreeMap<usize, PartialToolCall> =
        std::collections::BTreeMap::new();
    let mut usage = None;
    let mut saw_done = false;
    let mut saw_finish_reason = false;
    let mut stopped_early = false;

    'outer: while let Some(bytes) =
        response
            .chunk()
            .await
            .map_err(|source| ProviderError::StreamRead {
                progress: StreamProgress {
                    text_bytes: text.len(),
                    reasoning_bytes,
                    tool_calls: tool_calls.len(),
                },
                source,
            })?
    {
        buf.extend_from_slice(&bytes);

        while let Some(data) = next_sse_event(
            &mut buf,
            &mut event_data,
            StreamProgress {
                text_bytes: text.len(),
                reasoning_bytes,
                tool_calls: tool_calls.len(),
            },
        )? {
            if data.trim() == "[DONE]" {
                saw_done = true;
                break 'outer;
            }
            let parsed: StreamChunk =
                serde_json::from_str(&data).map_err(|source| ProviderError::ParseChunk {
                    progress: StreamProgress {
                        text_bytes: text.len(),
                        reasoning_bytes,
                        tool_calls: tool_calls.len(),
                    },
                    snippet: snippet(&data),
                    source,
                })?;
            if let Some(u) = parsed.usage {
                usage = Some(u);
            }
            if let Some(choice) = parsed.choices.into_iter().next() {
                if choice.finish_reason.is_some() {
                    saw_finish_reason = true;
                }
                if let Some(reason) = choice.delta.reasoning
                    && !reason.is_empty()
                {
                    reasoning_bytes += reason.len();
                    if !on_event(StreamEvent::Reasoning(reason)).await {
                        stopped_early = true;
                        break 'outer;
                    }
                }
                if let Some(content) = choice.delta.content
                    && !content.is_empty()
                {
                    text.push_str(&content);
                    if !on_event(StreamEvent::Text(content)).await {
                        stopped_early = true;
                        break 'outer;
                    }
                }
                for call in choice.delta.tool_calls.unwrap_or_default() {
                    if handle_tool_call(call, &mut tool_calls, &mut on_event).await {
                        stopped_early = true;
                        break 'outer;
                    }
                }
            }
        }
    }

    // Ollama terminates `data: [DONE]` with a single newline and no blank line after it.
    if !saw_done
        && !stopped_early
        && ((buf.is_empty() && event_data.trim() == "[DONE]")
            || std::str::from_utf8(&buf).ok().map(str::trim) == Some("data: [DONE]"))
    {
        saw_done = true;
    }

    if !stopped_early && !(saw_done || saw_finish_reason) {
        return Err(ProviderError::StreamDropped {
            progress: StreamProgress {
                text_bytes: text.len(),
                reasoning_bytes,
                tool_calls: tool_calls.len(),
            },
        });
    }

    let tool_calls = tool_calls
        .into_values()
        .map(|call| ToolCall {
            id: call.id,
            name: call.name,
            arguments: call.arguments,
        })
        .collect();

    Ok(Reply {
        text: (!text.is_empty()).then_some(text),
        tool_calls,
        usage: usage.map(|u| (u.prompt_tokens, u.completion_tokens)),
    })
}

const SNIPPET_LIMIT: usize = 200;

// Bodies can be huge (or sensitive), so errors show only the start.
fn snippet(body: &str) -> String {
    let body = body.trim();
    if body.len() <= SNIPPET_LIMIT {
        return body.to_string();
    }
    let cut = body.floor_char_boundary(SNIPPET_LIMIT);
    format!("{}… [first {cut} of {} bytes]", &body[..cut], body.len())
}

// What to try next, by status. Specific codes come before the range guards.
fn status_hint(status: reqwest::StatusCode) -> &'static str {
    use reqwest::StatusCode;
    match status {
        StatusCode::NOT_FOUND => {
            "\nhint: `ollama list` shows installed models; check --model and --endpoint"
        }
        StatusCode::BAD_REQUEST => {
            "\nhint: the message above says why. If it's about tools, pick a model that \
             supports them; otherwise run with --dry-run to see the request"
        }
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => {
            "\nhint: Ollama is busy; try again shortly"
        }
        s if s.is_server_error() => {
            "\nhint: check the Ollama server log; the model may not fit in memory, \
             so a smaller one may work"
        }
        _ => "",
    }
}

#[derive(Debug, Serialize)]
struct WireRequestMessage<'a> {
    role: &'static str, // "system" | "user" | "assistant" | "tool"
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<WireToolCall<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>, // only for role "tool"
}

#[derive(Debug, Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Debug, Serialize)]
pub struct PostData<'a> {
    model: &'a str,
    messages: Vec<WireRequestMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    stream: bool,
    stream_options: StreamOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
}

#[derive(Debug, Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamDelta {
    content: Option<String>,
    reasoning: Option<String>,
    tool_calls: Option<Vec<StreamToolCall>>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamToolCall {
    #[serde(default)]
    index: usize,
    id: Option<String>,
    function: Option<StreamFunction>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamFunction {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

#[derive(Debug, Serialize)]
struct WireToolCall<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireFunction<'a>,
}

#[derive(Debug, Serialize)]
struct WireFunction<'a> {
    name: &'a str,
    arguments: &'a str,
}

fn to_wire(m: &Message) -> WireRequestMessage<'_> {
    match m {
        Message::System(text) => WireRequestMessage {
            role: "system",
            content: Some(text.as_str()),
            tool_calls: None,
            tool_call_id: None,
        },
        Message::User(text) => WireRequestMessage {
            role: "user",
            content: Some(text.as_str()),
            tool_calls: None,
            tool_call_id: None,
        },
        Message::Assistant { text, tool_calls } => WireRequestMessage {
            role: "assistant",
            // strict servers reject an assistant message with neither content nor tool_calls
            content: text
                .as_deref()
                .or_else(|| tool_calls.is_empty().then_some("")),
            tool_calls: (!tool_calls.is_empty()).then(|| {
                tool_calls
                    .iter()
                    .map(|c| WireToolCall {
                        id: c.id.as_str(),
                        kind: "function",
                        function: WireFunction {
                            name: c.name.as_str(),
                            arguments: c.arguments.as_str(),
                        },
                    })
                    .collect()
            }),
            tool_call_id: None,
        },
        Message::ToolResult { call_id, content } => WireRequestMessage {
            role: "tool",
            content: Some(content.as_str()),
            tool_calls: None,
            tool_call_id: Some(call_id.as_str()),
        },
    }
}

#[derive(Debug, Serialize)]
struct WireTool<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: &'a ToolSpec,
}

impl<'a> From<&'a ToolSpec> for WireTool<'a> {
    fn from(t: &'a ToolSpec) -> Self {
        WireTool {
            kind: "function",
            function: t,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tool_result_serializes_with_call_id() {
        let m = Message::ToolResult {
            call_id: "abc".into(),
            content: "ok".into(),
        };
        assert_eq!(
            serde_json::to_value(to_wire(&m)).unwrap(),
            serde_json::json!({"role": "tool", "content": "ok", "tool_call_id": "abc"})
        );
    }

    #[test]
    fn system_message_serializes() {
        let m = Message::System("hello world".into());
        assert_eq!(
            serde_json::to_value(to_wire(&m)).unwrap(),
            serde_json::json!({"role": "system", "content": "hello world"})
        );
    }

    #[test]
    fn assistant_tool_call_serializes_nested() {
        let m = Message::Assistant {
            text: None,
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"Cargo.toml"}"#.into(),
            }],
        };
        let v = serde_json::to_value(to_wire(&m)).unwrap();
        let call = &v["tool_calls"][0];
        assert_eq!(v["role"], "assistant");
        assert_eq!(call["id"], "call_1");
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "read_file");
        // arguments must stay a JSON *string*, not become an object
        assert_eq!(call["function"]["arguments"], r#"{"path":"Cargo.toml"}"#);
        assert!(v.get("tool_call_id").is_none());
    }

    #[test]
    fn assistant_without_tool_calls_omits_the_key() {
        let m = Message::Assistant {
            text: Some("hi".into()),
            tool_calls: vec![],
        };
        let v = serde_json::to_value(to_wire(&m)).unwrap();
        assert!(v.get("tool_calls").is_none());
        assert_eq!(v["content"], "hi");
    }

    #[test]
    fn empty_assistant_still_sends_content() {
        let m = Message::Assistant {
            text: None,
            tool_calls: vec![],
        };
        assert_eq!(
            serde_json::to_value(to_wire(&m)).unwrap(),
            serde_json::json!({"role": "assistant", "content": ""})
        );
    }

    #[test]
    fn request_includes_tools_in_ollama_shape() {
        let raw = include_str!("../fixtures/request_tools.json");
        let fixture: serde_json::Value = serde_json::from_str(raw).unwrap();
        let sent = &fixture["tools"];

        let tool = vec![ToolSpec {
            name: "read_file".into(),
            description: "Read a UTF-8 text file from the project and return its contents.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path relative to the project root" }
                },
                "required": ["path"]
            }),
        }];
        let req = build_request("test", &[], &tool);
        assert_eq!(serde_json::to_value(&req.tools).unwrap(), *sent);
    }

    #[test]
    fn empty_tools_are_omitted() {
        let v = serde_json::to_value(build_request("test", &[], &[])).unwrap();
        assert!(v.get("tools").is_none());
        assert!(v.get("reasoning_effort").is_none());
        assert_eq!(v["stream"], true);
        assert_eq!(v["stream_options"]["include_usage"], true);

        let low = serde_json::to_value(build_request_with_reasoning("test", &[], &[], Some("low")))
            .unwrap();
        assert_eq!(low["reasoning_effort"], "low");
    }

    #[tokio::test]
    async fn chat_stream_replays_plain_fixture() {
        let raw = include_str!("../fixtures/stream_plain.txt");
        let (url, seen) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;

        let mut events = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "qwen3.8-27b",
            &[Message::User("say hi in three words".into())],
            &[],
            async |ev| {
                events.push(ev);
                true
            },
        )
        .await
        .unwrap();

        let requests = seen.lock().unwrap();
        assert_eq!(requests[0]["stream"], true);
        assert_eq!(requests[0]["stream_options"]["include_usage"], true);

        assert_eq!(reply.text.as_deref(), Some("Hi my friend"));
        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert!(reasoning.starts_with("We need to respond"), "{reasoning}");
        assert!(reasoning.ends_with("three words."), "{reasoning}");
        assert_eq!(reply.usage, Some((57, 170)));
        assert!(reply.tool_calls.is_empty());

        let text_deltas: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text_deltas, vec!["Hi", " my", " friend"]);
    }

    #[tokio::test]
    async fn chat_stream_handles_arbitrary_chunks_and_multibyte_utf8() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning\":\"Café 🤔\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Héllo \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"🌍!\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n"
        );
        // 5-byte chunks intentionally split across lines and multi-byte UTF-8 sequences.
        let chunks: Vec<Vec<u8>> = sse.as_bytes().chunks(5).map(|c| c.to_vec()).collect();
        let (url, _) =
            crate::testutil::fake_ollama_stream(vec![(200, "text/event-stream", chunks)]).await;

        let mut events = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |ev| {
                events.push(ev);
                true
            },
        )
        .await
        .unwrap();

        assert_eq!(reply.text.as_deref(), Some("Héllo 🌍!"));
        assert_eq!(reply.usage, None);
        assert_eq!(
            events,
            vec![
                StreamEvent::Reasoning("Café 🤔".into()),
                StreamEvent::Text("Héllo ".into()),
                StreamEvent::Text("🌍!".into()),
            ]
        );
    }

    #[tokio::test]
    async fn chat_stream_handles_no_usage_and_both_done_endings() {
        for done in ["data: [DONE]\n\n", "data: [DONE]\n", "data: [DONE]"] {
            let sse = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"ok\"}}}}]}}\n\n\
                 data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
                 {done}"
            );
            let (url, _) = crate::testutil::fake_ollama_stream(vec![(
                200,
                "text/event-stream",
                vec![sse.into_bytes()],
            )])
            .await;

            let reply = chat_stream(
                &reqwest::Client::new(),
                &url,
                "fake",
                &[Message::User("hi".into())],
                &[],
                async |_| true,
            )
            .await
            .unwrap();
            assert_eq!(reply.text.as_deref(), Some("ok"));
            assert_eq!(reply.usage, None);
        }
    }

    #[tokio::test]
    async fn chat_stream_http_errors_match_chat() {
        for (status, body, hint) in [
            (
                404,
                r#"{"error":"model \"fake\" not found"}"#,
                "ollama list",
            ),
            (500, r#"{"error":"out of memory"}"#, "server log"),
        ] {
            let (url, _) = crate::testutil::fake_ollama_stream(vec![(
                status,
                "application/json",
                vec![body.as_bytes().to_vec()],
            )])
            .await;

            let err = chat_stream(
                &reqwest::Client::new(),
                &url,
                "fake",
                &[Message::User("hi".into())],
                &[],
                async |_| true,
            )
            .await
            .err()
            .unwrap();
            let msg = format!("{err}");
            assert!(
                matches!(err, ProviderError::HttpStatus { status: s, .. } if s.as_u16() == status),
                "{err:?}"
            );
            assert!(msg.contains(&status.to_string()), "{msg}");
            assert!(msg.contains("error"), "{msg}");
            assert!(msg.contains(hint), "{msg}");
        }
    }

    #[tokio::test]
    async fn chat_stream_errors_on_malformed_json_with_snippet() {
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\
                   data: {not-valid-json\n\n";
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;

        let err = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |_| true,
        )
        .await
        .err()
        .unwrap();
        let msg = format!("{err}");
        assert!(
            matches!(
                err,
                ProviderError::ParseChunk {
                    progress: StreamProgress {
                        text_bytes: 2,
                        reasoning_bytes: 0,
                        tool_calls: 0
                    },
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(msg.contains("not-valid-json"), "{msg}");
        assert!(msg.contains("2 bytes of text"), "{msg}");
    }

    #[tokio::test]
    async fn chat_stream_errors_on_mid_stream_drop_naming_received_bytes() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning\":\"hmm\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
        );
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;

        let err = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |_| true,
        )
        .await
        .err()
        .unwrap();
        let msg = format!("{err}");
        assert!(
            matches!(
                err,
                ProviderError::StreamDropped {
                    progress: StreamProgress {
                        text_bytes: 5,
                        reasoning_bytes: 3,
                        tool_calls: 0
                    }
                }
            ),
            "{err:?}"
        );
        assert!(msg.contains("ended unexpectedly"), "{msg}");
        assert!(msg.contains("5 bytes of text"), "{msg}");
        assert!(msg.contains("3 bytes of reasoning"), "{msg}");
    }

    #[tokio::test]
    async fn chat_stream_stops_cleanly_when_sink_returns_false() {
        let raw = include_str!("../fixtures/stream_plain.txt");
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;

        let mut seen = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |ev| {
                seen.push(ev);
                false
            },
        )
        .await
        .unwrap();

        assert_eq!(seen, vec![StreamEvent::Reasoning("We".into())]);
        assert_eq!(reply.text, None);
    }

    #[tokio::test]
    async fn chat_stream_completes_on_tool_calls_finish_reason_without_done() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"
        );
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;

        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |_| true,
        )
        .await
        .unwrap();
        assert_eq!(reply.text, None);
        assert!(reply.tool_calls.is_empty());
    }

    #[tokio::test]
    async fn chat_stream_replays_whole_and_fragmented_tool_call_fixtures_identically() {
        let whole_raw = include_str!("../fixtures/stream_tool_call.txt");
        let frag_raw = include_str!("../fixtures/stream_tool_call_fragmented.txt");
        let json_raw = include_str!("../fixtures/chat_tool_call.json");

        let (whole_url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![whole_raw.as_bytes().to_vec()],
        )])
        .await;
        let mut whole_events = Vec::new();
        let whole_reply = chat_stream(
            &reqwest::Client::new(),
            &whole_url,
            "qwen3.8-27b",
            &[Message::User("read Cargo.toml".into())],
            &[],
            async |ev| {
                whole_events.push(ev);
                true
            },
        )
        .await
        .unwrap();

        assert_eq!(whole_reply.text, None);
        assert!(
            whole_events
                .iter()
                .any(|e| matches!(e, StreamEvent::Reasoning(r) if !r.is_empty()))
        );
        assert_eq!(whole_reply.usage, Some((336, 44)));
        assert_eq!(
            whole_reply.tool_calls,
            vec![ToolCall {
                id: "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"Cargo.toml"}"#.into(),
            }]
        );
        assert!(
            matches!(
                whole_events.last(),
                Some(StreamEvent::ToolCallStarted { id, name })
                    if id == "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T" && name == "read_file"
            ),
            "{whole_events:?}"
        );
        assert_eq!(
            whole_events
                .iter()
                .filter(|e| matches!(e, StreamEvent::ToolCallStarted { .. }))
                .count(),
            1
        );

        let (frag_url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![frag_raw.as_bytes().to_vec()],
        )])
        .await;
        let mut frag_events = Vec::new();
        let frag_reply = chat_stream(
            &reqwest::Client::new(),
            &frag_url,
            "qwen3.8-27b",
            &[Message::User("read Cargo.toml".into())],
            &[],
            async |ev| {
                frag_events.push(ev);
                true
            },
        )
        .await
        .unwrap();

        assert_eq!(frag_reply.tool_calls, whole_reply.tool_calls);
        assert_eq!(
            frag_events,
            vec![StreamEvent::ToolCallStarted {
                id: "pw7VQHoUpKq6uK62JAL75tLE9SXmdD6T".into(),
                name: "read_file".into(),
            }]
        );

        // Verify streamed tool call round-trips back to wire JSON in the expected shape.
        let expected_fixture: serde_json::Value = serde_json::from_str(json_raw).unwrap();
        let expected_call = &expected_fixture["choices"][0]["message"]["tool_calls"][0];
        let back = serde_json::to_value(to_wire(&Message::Assistant {
            text: whole_reply.text.clone(),
            tool_calls: whole_reply.tool_calls.clone(),
        }))
        .unwrap();
        assert_eq!(back["tool_calls"][0]["type"], expected_call["type"]);
        assert_eq!(back["tool_calls"][0]["function"], expected_call["function"]);
    }

    #[tokio::test]
    async fn chat_stream_announces_tool_call_on_first_chunk_before_arguments_arrive() {
        let first_chunk = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"tool_calls\":[{\"index\":0,",
            "\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"write_file\",",
            "\"arguments\":\"\"}}]}}]}\n\n"
        );
        // Drop the stream right after chunk 1 without `[DONE]` to prove `ToolCallStarted`
        // fired immediately when chunk 1 arrived, before any argument chunks existed.
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![first_chunk.as_bytes().to_vec()],
        )])
        .await;

        let mut events = Vec::new();
        let err = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[Message::User("write".into())],
            &[],
            async |ev| {
                events.push(ev);
                true
            },
        )
        .await
        .err()
        .unwrap();
        assert!(err.to_string().contains("1 tool call(s)"), "{err}");
        assert_eq!(
            events,
            vec![StreamEvent::ToolCallStarted {
                id: "c1".into(),
                name: "write_file".into(),
            }]
        );
    }

    #[tokio::test]
    async fn chat_stream_combines_reasoning_text_tool_calls_and_usage() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"Need Cargo.toml\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Let me read it.\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_exact_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Cargo.toml\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25}}\n\n",
            "data: [DONE]\n"
        );

        let (stream_url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;

        let client = reqwest::Client::new();
        let mut events = Vec::new();
        let stream_reply = chat_stream(&client, &stream_url, "fake", &[], &[], async |ev| {
            events.push(ev);
            true
        })
        .await
        .unwrap();

        assert_eq!(stream_reply.text.as_deref(), Some("Let me read it."));
        assert!(events.contains(&StreamEvent::Reasoning("Need Cargo.toml".into())));
        assert_eq!(
            stream_reply.tool_calls,
            vec![ToolCall {
                id: "call_exact_1".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"Cargo.toml"}"#.into(),
            }]
        );
        assert_eq!(stream_reply.usage, Some((100, 25)));
    }

    #[tokio::test]
    async fn chat_stream_replays_two_calls_fixture_in_index_order() {
        let raw = include_str!("../fixtures/stream_two_calls.txt");
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;

        let mut started = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "qwen3.8-27b",
            &[Message::User("read Cargo.toml and README.md".into())],
            &[],
            async |ev| {
                if let StreamEvent::ToolCallStarted { id, name } = ev {
                    started.push((id, name));
                }
                true
            },
        )
        .await
        .unwrap();

        assert_eq!(reply.usage, Some((338, 91)));
        assert_eq!(
            reply.tool_calls,
            vec![
                ToolCall {
                    id: "ozTheFDxbua019WMwBA7lVRlS1iM8Csf".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"Cargo.toml"}"#.into(),
                },
                ToolCall {
                    id: "MnyZ2RS9oxVadk0GIlKDYTe1uwIKygIM".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"README.md"}"#.into(),
                },
            ]
        );
        assert_eq!(
            started,
            vec![
                (
                    "ozTheFDxbua019WMwBA7lVRlS1iM8Csf".into(),
                    "read_file".into()
                ),
                (
                    "MnyZ2RS9oxVadk0GIlKDYTe1uwIKygIM".into(),
                    "read_file".into()
                ),
            ]
        );
    }

    #[tokio::test]
    async fn chat_stream_accumulates_interleaved_and_sparse_tool_calls_across_tiny_chunks() {
        let sse = concat!(
            // index 2 arrives before index 0, plus repeated id/name and empty id on later chunks
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":2,\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c0\",\"type\":\"function\",\"function\":{\"name\":\"glob\",\"arguments\":\"{\\\"pat\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":2,\"id\":\"c2\",\"function\":{\"name\":\"read_file\",\"arguments\":\":\\\"README.md\\\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"\",\"function\":{\"arguments\":\"tern\\\":\\\"src/**\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":2,\"function\":{\"arguments\":\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n"
        );
        let chunks: Vec<Vec<u8>> = sse.as_bytes().chunks(7).map(|c| c.to_vec()).collect();
        let (url, _) =
            crate::testutil::fake_ollama_stream(vec![(200, "text/event-stream", chunks)]).await;

        let mut started = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[],
            &[],
            async |ev| {
                if let StreamEvent::ToolCallStarted { id, name } = ev {
                    started.push((id, name));
                }
                true
            },
        )
        .await
        .unwrap();

        assert_eq!(
            started,
            vec![
                ("c2".into(), "read_file".into()),
                ("c0".into(), "glob".into()),
            ]
        );
        // Output is ordered by ascending index (0, then 2), without mixing arguments or doubling id/name.
        assert_eq!(
            reply.tool_calls,
            vec![
                ToolCall {
                    id: "c0".into(),
                    name: "glob".into(),
                    arguments: r#"{"pattern":"src/**"}"#.into(),
                },
                ToolCall {
                    id: "c2".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"README.md"}"#.into(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn chat_stream_preserves_malformed_arguments_and_empty_name_for_agent_recovery() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{oo\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ps\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c2\",\"function\":{\"name\":\"\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n"
        );
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;

        let mut events = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[],
            &[],
            async |ev| {
                events.push(ev);
                true
            },
        )
        .await
        .unwrap();

        assert_eq!(
            events,
            vec![StreamEvent::ToolCallStarted {
                id: "c1".into(),
                name: "read_file".into(),
            }]
        );
        assert_eq!(
            reply.tool_calls,
            vec![
                ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: "{oops".into(),
                },
                ToolCall {
                    id: "c2".into(),
                    name: String::new(),
                    arguments: "{}".into(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn chat_stream_stops_cleanly_when_sink_returns_false_on_tool_call() {
        let raw = include_str!("../fixtures/stream_two_calls.txt");
        let (url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;

        let mut seen = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[],
            &[],
            async |ev| {
                let stop = matches!(ev, StreamEvent::ToolCallStarted { .. });
                seen.push(ev);
                !stop
            },
        )
        .await
        .unwrap();

        assert_eq!(
            seen.iter()
                .filter(|e| matches!(e, StreamEvent::ToolCallStarted { .. }))
                .count(),
            1
        );
        assert_eq!(reply.tool_calls.len(), 1);
    }
}
