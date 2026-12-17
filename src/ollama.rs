use crate::message::{Message, ToolCall};
use crate::tools::ToolSpec;
use anyhow::Context;
use futures::StreamExt;
use serde::{Deserialize, Serialize};

pub struct Reply {
    pub text: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub reasoning: Option<String>, // display only, never sent back
    pub usage: Option<(u32, u32)>, // (prompt, completion); a small struct is nicer later
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Text(String),
    Reasoning(String),
    ToolCallStarted { id: String, name: String },
}

pub fn build_request(model: &str, messages: &[Message], tools: &[ToolSpec]) -> PostData {
    PostData {
        model: model.into(),
        messages: messages.iter().map(to_wire).collect(),
        tools: tools.iter().map(WireTool::from).collect(),
        stream: None,
        stream_options: None,
    }
}

pub fn build_stream_request(model: &str, messages: &[Message], tools: &[ToolSpec]) -> PostData {
    let mut req = build_request(model, messages, tools);
    req.stream = Some(true);
    req.stream_options = Some(StreamOptions {
        include_usage: true,
    });
    req
}

async fn send_request(
    client: &reqwest::Client,
    url: &str,
    payload: &PostData,
) -> anyhow::Result<reqwest::Response> {
    let response = client
        .post(url)
        .json(payload)
        .send()
        .await
        .with_context(|| format!("couldn't reach Ollama at {url}. Is `ollama serve` running?"))?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        anyhow::bail!(
            "model call failed ({status}): {}{}",
            snippet(&body),
            status_hint(status)
        );
    }
    Ok(response)
}

pub async fn chat(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    messages: &[Message],
    tools: &[ToolSpec],
) -> anyhow::Result<Reply> {
    let payload = build_request(model, messages, tools);
    let response = send_request(client, url, &payload).await?;

    // text first, then parse: `.json()` would consume the body, leaving
    // nothing to show when parsing fails
    let body = response
        .text()
        .await
        .context("couldn't read Ollama's response")?;
    let data: ChatResponse = serde_json::from_str(&body).with_context(|| {
        format!(
            "Ollama sent a response capy can't parse ({} bytes): {}",
            body.len(),
            snippet(&body)
        )
    })?;

    let ChatResponse { choices, usage } = data; // split the struct
    let mut wire = choices
        .into_iter()
        .next()
        .context("Ollama returned no choices")?
        .message;
    let reasoning = wire.reasoning.take(); // move it out before `.into()` consumes `wire`

    Ok(Reply {
        text: wire.content.filter(|c| !c.is_empty()),
        tool_calls: wire
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(|tool_call| ToolCall {
                id: tool_call.id,
                name: tool_call.function.name,
                arguments: tool_call.function.arguments,
            })
            .collect(),
        reasoning,
        usage: usage.map(|u| (u.prompt_tokens, u.completion_tokens)),
    })
}

// Buffers raw bytes until `\n` so TCP splits mid-line or mid-UTF-8 char never corrupt decoding.
fn next_sse_event(
    buf: &mut Vec<u8>,
    event_data: &mut String,
    progress: (usize, usize, usize),
) -> anyhow::Result<Option<String>> {
    while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
        let mut raw: Vec<u8> = buf.drain(..=nl).collect();
        while raw.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
            raw.pop();
        }
        let line = std::str::from_utf8(&raw).with_context(|| {
            format!(
                "invalid UTF-8 in SSE stream after {}",
                progress_summary(progress.0, progress.1, progress.2)
            )
        })?;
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

fn progress_summary(text_bytes: usize, reasoning_bytes: usize, tool_calls: usize) -> String {
    if tool_calls == 0 {
        format!("{text_bytes} bytes of text, {reasoning_bytes} bytes of reasoning")
    } else {
        format!(
            "{text_bytes} bytes of text, {reasoning_bytes} bytes of reasoning, {tool_calls} tool call(s)"
        )
    }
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
    mut on_event: impl AsyncFnMut(StreamEvent) -> bool,
) -> anyhow::Result<Reply> {
    let payload = build_stream_request(model, messages, tools);
    let response = send_request(client, url, &payload).await?;

    let mut stream = std::pin::pin!(response.bytes_stream());
    let mut buf = Vec::new();
    let mut event_data = String::new();
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: std::collections::BTreeMap<usize, PartialToolCall> =
        std::collections::BTreeMap::new();
    let mut usage = None;
    let mut saw_done = false;
    let mut saw_finish_reason = false;
    let mut stopped_early = false;

    'outer: while let Some(chunk) = stream.next().await {
        let bytes = chunk.with_context(|| {
            format!(
                "stream error reading Ollama's response after {}",
                progress_summary(text.len(), reasoning.len(), tool_calls.len())
            )
        })?;
        buf.extend_from_slice(&bytes);

        while let Some(data) = next_sse_event(
            &mut buf,
            &mut event_data,
            (text.len(), reasoning.len(), tool_calls.len()),
        )? {
            if data.trim() == "[DONE]" {
                saw_done = true;
                break 'outer;
            }
            let parsed: StreamChunk = serde_json::from_str(&data).with_context(|| {
                format!(
                    "Ollama sent an SSE chunk capy can't parse (after {}): {}",
                    progress_summary(text.len(), reasoning.len(), tool_calls.len()),
                    snippet(&data)
                )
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
                    reasoning.push_str(&reason);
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
        anyhow::bail!(
            "stream ended unexpectedly before completion (received {})",
            progress_summary(text.len(), reasoning.len(), tool_calls.len())
        );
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
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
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
pub struct WireRequestMessage {
    pub role: &'static str, // "system" | "user" | "assistant" | "tool"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<WireToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>, // only for role "tool"
}

#[derive(Debug, Serialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Serialize)]
pub struct PostData {
    pub model: String,
    pub messages: Vec<WireRequestMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<WireTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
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
pub struct ChatResponse {
    pub choices: Vec<Choice>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
pub struct Choice {
    pub message: WireMessage,
}

#[derive(Debug, Deserialize)]
pub struct WireMessage {
    pub content: Option<String>, // null when the model only makes tool calls
    pub reasoning: Option<String>, // Ollama extra; thinking models fill it
    pub tool_calls: Option<Vec<WireToolCall>>,
}

#[derive(Debug, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WireToolCall {
    #[serde(default)] // some backends omit it
    pub id: String,
    #[serde(rename = "type", default = "function_kind")]
    pub kind: String,
    pub function: WireFunction,
}

fn function_kind() -> String {
    "function".into()
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WireFunction {
    pub name: String,
    pub arguments: String,
}

impl From<WireMessage> for Message {
    fn from(w: WireMessage) -> Self {
        Message::Assistant {
            text: w.content.filter(|c| !c.is_empty()),
            tool_calls: w
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|tool_call| ToolCall {
                    id: tool_call.id,
                    name: tool_call.function.name,
                    arguments: tool_call.function.arguments,
                })
                .collect(),
        }
    }
}

// Owned wire structs copy every message on each request. A borrowed
// WireRequestMessage<'a> would remove the clones; worth it once histories get long (Phase 4).
pub fn to_wire(m: &Message) -> WireRequestMessage {
    match m {
        Message::System(text) => WireRequestMessage {
            role: "system",
            content: Some(text.clone()),
            tool_calls: None,
            tool_call_id: None,
        },
        Message::User(text) => WireRequestMessage {
            role: "user",
            content: Some(text.clone()),
            tool_calls: None,
            tool_call_id: None,
        },
        Message::Assistant { text, tool_calls } => WireRequestMessage {
            role: "assistant",
            // strict servers reject an assistant message with neither content nor tool_calls
            content: text
                .clone()
                .or_else(|| tool_calls.is_empty().then(String::new)),
            tool_calls: (!tool_calls.is_empty()).then(|| {
                tool_calls
                    .iter()
                    .map(|c| WireToolCall {
                        id: c.id.clone(),
                        kind: function_kind(),
                        function: WireFunction {
                            name: c.name.clone(),
                            arguments: c.arguments.clone(),
                        },
                    })
                    .collect()
            }),
            tool_call_id: None,
        },
        Message::ToolResult { call_id, content } => WireRequestMessage {
            role: "tool",
            content: Some(content.clone()),
            tool_calls: None,
            tool_call_id: Some(call_id.clone()),
        },
    }
}

#[derive(Debug, Serialize)]
pub struct WireTool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolSpec,
}

impl From<&ToolSpec> for WireTool {
    fn from(t: &ToolSpec) -> Self {
        WireTool {
            kind: "function".into(),
            function: t.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn converts_tool_call_reply() {
        let raw = include_str!("../fixtures/chat_tool_call.json");
        let resp: ChatResponse = serde_json::from_str(raw).unwrap();
        let msg: Message = resp.choices.into_iter().next().unwrap().message.into();
        assert_eq!(
            msg,
            Message::Assistant {
                text: None,
                tool_calls: vec![ToolCall {
                    id: "kCM5JwEAHh9LUBJntaVdoTvShk1Fnf0O".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"Cargo.toml"}"#.into()
                }]
            }
        )
    }

    #[test]
    fn converts_plain_reply() {
        let raw = include_str!("../fixtures/chat_plain.json");
        let resp: ChatResponse = serde_json::from_str(raw).unwrap();
        let msg: Message = resp.choices.into_iter().next().unwrap().message.into();
        assert_eq!(
            msg,
            Message::Assistant {
                text: Some("Hello! How can I help you today?".into()),
                tool_calls: vec![]
            }
        )
    }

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
    fn tool_call_reply_survives_round_trip() {
        let raw = include_str!("../fixtures/chat_tool_call.json");
        let fixture: serde_json::Value = serde_json::from_str(raw).unwrap();
        let sent = &fixture["choices"][0]["message"]["tool_calls"][0];

        let resp: ChatResponse = serde_json::from_str(raw).unwrap();
        let msg: Message = resp.choices.into_iter().next().unwrap().message.into();
        let back = serde_json::to_value(to_wire(&msg)).unwrap();
        let got = &back["tool_calls"][0];

        assert_eq!(got["id"], sent["id"]);
        assert_eq!(got["type"], sent["type"]);
        assert_eq!(got["function"], sent["function"]);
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
        assert!(v.get("stream").is_none());
        assert!(v.get("stream_options").is_none());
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
        let reasoning = reply.reasoning.as_deref().unwrap();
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
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::Reasoning(_)))
        );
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
        assert_eq!(reply.reasoning.as_deref(), Some("Café 🤔"));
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
            let msg = format!("{err:#}");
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
        let msg = format!("{err:#}");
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
        let msg = format!("{err:#}");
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

        assert_eq!(seen.len(), 1);
        assert_eq!(reply.reasoning.as_deref(), Some("We"));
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
            whole_reply
                .reasoning
                .as_deref()
                .is_some_and(|r| !r.is_empty())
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

        // Verify parity with non-streaming `ollama::chat` on `chat_tool_call.json`.
        let (chat_url, _) = crate::testutil::fake_ollama(vec![(200, json_raw.into())]).await;
        let chat_reply = chat(
            &reqwest::Client::new(),
            &chat_url,
            "qwen3.8-27b",
            &[Message::User("read Cargo.toml".into())],
            &[],
        )
        .await
        .unwrap();
        assert_eq!(chat_reply.tool_calls.len(), 1);
        assert_eq!(
            chat_reply.tool_calls[0].name,
            whole_reply.tool_calls[0].name
        );
        assert_eq!(
            chat_reply.tool_calls[0].arguments,
            whole_reply.tool_calls[0].arguments
        );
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
        assert!(format!("{err:#}").contains("1 tool call(s)"), "{err:#}");
        assert_eq!(
            events,
            vec![StreamEvent::ToolCallStarted {
                id: "c1".into(),
                name: "write_file".into(),
            }]
        );
    }

    #[tokio::test]
    async fn chat_stream_matches_synthetic_non_streaming_chat_exactly() {
        let non_stream = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Let me read it.",
                    "reasoning": "Need Cargo.toml",
                    "tool_calls": [{
                        "id": "call_exact_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": r#"{"path":"Cargo.toml"}"#
                        }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 100, "completion_tokens": 25 }
        });
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"Need Cargo.toml\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Let me read it.\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_exact_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Cargo.toml\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25}}\n\n",
            "data: [DONE]\n"
        );

        let (chat_url, _) = crate::testutil::fake_ollama(vec![(200, non_stream.to_string())]).await;
        let (stream_url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;

        let client = reqwest::Client::new();
        let chat_reply = chat(&client, &chat_url, "fake", &[], &[]).await.unwrap();
        let stream_reply = chat_stream(&client, &stream_url, "fake", &[], &[], async |_| true)
            .await
            .unwrap();

        assert_eq!(stream_reply.text, chat_reply.text);
        assert_eq!(stream_reply.reasoning, chat_reply.reasoning);
        assert_eq!(stream_reply.tool_calls, chat_reply.tool_calls);
        assert_eq!(stream_reply.usage, chat_reply.usage);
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
