use crate::sse::SseParser;
use capy_core::message::{Message, ToolCall};
use capy_core::provider::{
    ChatFuture, ChatOptions, Provider, ProviderError, Reply, RequestTiming, StreamEvent,
    StreamProgress,
};
use capy_core::tool::ToolSpec;
use serde::Serialize;
use serde_json::Value;
#[cfg(test)]
use serde_json::json;
use std::collections::BTreeMap;
use std::fmt;
use tokio::sync::mpsc;

pub const ANTHROPIC_VERSION: &str = "2023-06-01";
pub const API_KEY_ENV: &str = "ANTHROPIC_API_KEY";
const PROVIDER_DISPLAY_NAME: &str = "Anthropic";
const UNREACHABLE_HINT: &str = " Check your network connection and API endpoint.";

pub struct AnthropicProvider {
    pub(crate) client: reqwest::Client,
    pub(crate) url: String,
    pub(crate) model: String,
    pub(crate) api_key: String,
    pub(crate) max_tokens: u32,
    max_transient_retries: u32,
    retry_base_delay: std::time::Duration,
}

impl fmt::Debug for AnthropicProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicProvider")
            .field("url", &self.url)
            .field("model", &self.model)
            .field("api_key", &"[REDACTED]")
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

impl AnthropicProvider {
    pub fn new(
        endpoint: &str,
        model: impl Into<String>,
        api_key: impl Into<String>,
        max_tokens: u32,
    ) -> Self {
        let url = format!("{}/messages", endpoint.trim_end_matches('/'));
        Self::with_url(url, model, api_key, max_tokens)
    }

    pub fn with_url(
        url: impl Into<String>,
        model: impl Into<String>,
        api_key: impl Into<String>,
        max_tokens: u32,
    ) -> Self {
        Self {
            client: crate::http_client(),
            url: url.into(),
            model: model.into(),
            api_key: api_key.into(),
            max_tokens,
            max_transient_retries: crate::MAX_TRANSIENT_RETRIES,
            retry_base_delay: crate::DEFAULT_RETRY_BASE_DELAY,
        }
    }

    #[cfg(test)]
    fn with_retry_policy(mut self, max_retries: u32, base_delay: std::time::Duration) -> Self {
        self.max_transient_retries = max_retries;
        self.retry_base_delay = base_delay;
        self
    }
}

impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn endpoint_display(&self) -> &str {
        &self.url
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        Box::pin(self.chat_stream_inner(messages, tools, options.temperature, sink))
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        let payload = build_request(&self.model, self.max_tokens, messages, tools, true, None);
        serde_json::to_value(payload).expect("AnthropicRequest serialization should not fail")
    }
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct AnthropicStreamAcc {
    text: String,
    reasoning: String,
    tool_calls: BTreeMap<usize, PartialToolCall>,
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    cached_tokens: Option<u32>,
    cache_creation_tokens: Option<u32>,
    stop_reason: Option<String>,
    saw_done: bool,
    stopped_early: bool,
}

impl AnthropicStreamAcc {
    fn progress(&self) -> StreamProgress {
        StreamProgress {
            text_bytes: self.text.len(),
            reasoning_bytes: self.reasoning.len(),
            tool_calls: self.tool_calls.len(),
        }
    }
}

async fn process_anthropic_sse_data(
    data: &str,
    acc: &mut AnthropicStreamAcc,
    sink: &Option<mpsc::Sender<StreamEvent>>,
) -> Result<(), ProviderError> {
    let progress = acc.progress();
    let raw: Value = serde_json::from_str(data).map_err(|source| ProviderError::ParseChunk {
        provider: PROVIDER_DISPLAY_NAME,
        progress,
        snippet: crate::snippet(data),
        source,
    })?;

    let event_type = raw.get("type").and_then(Value::as_str).unwrap_or("");
    match event_type {
        "message_start" => {
            if let Some(u) = raw.pointer("/message/usage") {
                if let Some(inp) = u.get("input_tokens").and_then(Value::as_u64) {
                    acc.input_tokens = Some(inp as u32);
                }
                if let Some(out) = u.get("output_tokens").and_then(Value::as_u64) {
                    acc.output_tokens = Some(out as u32);
                }
                if let Some(cached) = u.get("cache_read_input_tokens").and_then(Value::as_u64) {
                    acc.cached_tokens = Some(cached as u32);
                }
                if let Some(created) = u.get("cache_creation_input_tokens").and_then(Value::as_u64)
                {
                    acc.cache_creation_tokens = Some(created as u32);
                }
            }
        }
        "content_block_start" => {
            let index = raw.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(block) = raw.get("content_block")
                && block.get("type").and_then(Value::as_str) == Some("tool_use")
            {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let initial_args = match block.get("input") {
                    Some(Value::Object(map)) if !map.is_empty() => {
                        serde_json::to_string(map).unwrap_or_default()
                    }
                    _ => String::new(),
                };
                acc.tool_calls.insert(
                    index,
                    PartialToolCall {
                        id: id.clone(),
                        name: name.clone(),
                        arguments: initial_args,
                    },
                );
                if !crate::emit_sink(sink, StreamEvent::ToolCallStarted { id, name }).await {
                    acc.stopped_early = true;
                }
            }
        }
        "content_block_delta" => {
            let index = raw.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(delta) = raw.get("delta") {
                match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text_delta" => {
                        if let Some(chunk) = delta.get("text").and_then(Value::as_str)
                            && !chunk.is_empty()
                        {
                            acc.text.push_str(chunk);
                            if !crate::emit_sink(sink, StreamEvent::Text(chunk.to_string())).await {
                                acc.stopped_early = true;
                            }
                        }
                    }
                    "thinking_delta" => {
                        if let Some(chunk) = delta.get("thinking").and_then(Value::as_str)
                            && !chunk.is_empty()
                        {
                            acc.reasoning.push_str(chunk);
                            if !crate::emit_sink(sink, StreamEvent::Reasoning(chunk.to_string()))
                                .await
                            {
                                acc.stopped_early = true;
                            }
                        }
                    }
                    "input_json_delta" => {
                        if let Some(part) = delta.get("partial_json").and_then(Value::as_str)
                            && let Some(entry) = acc.tool_calls.get_mut(&index)
                        {
                            entry.arguments.push_str(part);
                        }
                    }
                    _ => {}
                }
            }
        }
        "content_block_stop" => {
            let index = raw.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(entry) = acc.tool_calls.get_mut(&index)
                && entry.arguments.trim().is_empty()
            {
                entry.arguments = "{}".to_string();
            }
        }
        "message_delta" => {
            if let Some(sr) = raw
                .pointer("/delta/stop_reason")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                acc.stop_reason = Some(sr.to_string());
            }
            // Cumulative usage counts: overwrite rather than add.
            if let Some(out) = raw.pointer("/usage/output_tokens").and_then(Value::as_u64) {
                acc.output_tokens = Some(out as u32);
            }
            if let Some(cached) = raw
                .pointer("/usage/cache_read_input_tokens")
                .and_then(Value::as_u64)
            {
                acc.cached_tokens = Some(cached as u32);
            }
            if let Some(created) = raw
                .pointer("/usage/cache_creation_input_tokens")
                .and_then(Value::as_u64)
            {
                acc.cache_creation_tokens = Some(created as u32);
            }
        }
        "message_stop" => {
            acc.saw_done = true;
        }
        "error" => {
            let kind = raw
                .pointer("/error/type")
                .and_then(Value::as_str)
                .unwrap_or("api_error")
                .to_string();
            let message = raw
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("unknown error")
                .to_string();
            return Err(ProviderError::StreamApiError {
                provider: PROVIDER_DISPLAY_NAME,
                kind,
                message,
                progress,
            });
        }
        // "ping" and unknown future event types are ignored safely.
        _ => {}
    }
    Ok(())
}

impl AnthropicProvider {
    async fn read_sse_stream(
        mut response: reqwest::Response,
        started: std::time::Instant,
        sink: &Option<mpsc::Sender<StreamEvent>>,
    ) -> Result<Reply, ProviderError> {
        let mut first_token_ms: Option<u64> = None;
        let mut parser = SseParser::new();
        let mut acc = AnthropicStreamAcc::default();

        'outer: while let Some(bytes) =
            response
                .chunk()
                .await
                .map_err(|source| ProviderError::StreamRead {
                    provider: PROVIDER_DISPLAY_NAME,
                    progress: acc.progress(),
                    source: Box::new(source),
                })?
        {
            parser.push_bytes(&bytes, acc.progress())?;
            while let Some(ev) = parser.next_event(acc.progress())? {
                process_anthropic_sse_data(&ev.data, &mut acc, sink).await?;
                if first_token_ms.is_none()
                    && (!acc.text.is_empty()
                        || !acc.reasoning.is_empty()
                        || !acc.tool_calls.is_empty())
                {
                    first_token_ms = Some(started.elapsed().as_millis() as u64);
                }
                if acc.saw_done || acc.stopped_early {
                    break 'outer;
                }
            }
        }

        // Flush any trailing event at EOF (e.g. `message_stop` or `error` without a trailing blank line).
        if !acc.stopped_early
            && !acc.saw_done
            && let Some(ev) = parser.finish(acc.progress())?
        {
            process_anthropic_sse_data(&ev.data, &mut acc, sink).await?;
            if first_token_ms.is_none()
                && (!acc.text.is_empty() || !acc.reasoning.is_empty() || !acc.tool_calls.is_empty())
            {
                first_token_ms = Some(started.elapsed().as_millis() as u64);
            }
        }

        if !acc.stopped_early && !acc.saw_done {
            return Err(ProviderError::StreamDropped {
                progress: acc.progress(),
            });
        }

        let tool_calls = acc
            .tool_calls
            .into_values()
            .map(|call| ToolCall {
                id: call.id,
                name: call.name,
                arguments: if call.arguments.trim().is_empty() {
                    "{}".to_string()
                } else {
                    call.arguments
                },
                opaque_metadata: None,
            })
            .collect();

        // Anthropic reports `input_tokens` excluding cache read/creation tokens; sum them so
        // total prompt tokens match OpenAI/Gemini semantics for compaction and cost accounting.
        let usage = match (acc.input_tokens, acc.output_tokens) {
            (Some(inp), Some(out)) => {
                let total_in = inp
                    .saturating_add(acc.cache_creation_tokens.unwrap_or(0))
                    .saturating_add(acc.cached_tokens.unwrap_or(0));
                Some((total_in, out))
            }
            _ => None,
        };
        let total_ms = started.elapsed().as_millis() as u64;
        let ttft_ms = first_token_ms.unwrap_or(total_ms);

        Ok(Reply {
            text: (!acc.text.is_empty()).then_some(acc.text),
            reasoning: (!acc.reasoning.is_empty()).then_some(acc.reasoning),
            tool_calls,
            usage,
            cached_tokens: acc.cached_tokens,
            cost_usd: None,
            timing: Some(RequestTiming {
                prompt_tokens: usage.map(|(p, _)| p).unwrap_or(0),
                ttft_ms,
                total_ms,
                decode_ms: None,
            }),
            truncated: acc.stop_reason.as_deref() == Some("max_tokens"),
        })
    }

    async fn chat_stream_inner(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        temperature: Option<f32>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> Result<Reply, ProviderError> {
        let payload = build_request(
            &self.model,
            self.max_tokens,
            messages,
            tools,
            true,
            temperature,
        );
        let mut transient_attempt: u32 = 0;

        loop {
            let started = std::time::Instant::now();
            let (err, retry_after) =
                match send_request(&self.client, &self.url, &self.api_key, &payload).await {
                    Ok(response) => match Self::read_sse_stream(response, started, &sink).await {
                        Ok(reply) => return Ok(reply),
                        Err(err) => (err, None),
                    },
                    Err(pair) => pair,
                };

            if crate::is_transient_error(&err, &self.url)
                && transient_attempt < self.max_transient_retries
            {
                let delay =
                    crate::backoff_delay(self.retry_base_delay, transient_attempt, retry_after);
                transient_attempt += 1;
                tokio::time::sleep(delay).await;
                continue;
            }
            return Err(err);
        }
    }
}

pub fn api_key_from_env() -> Result<String, ProviderError> {
    let resolved =
        capy_core::credentials::resolve_api_key(capy_core::config::ProviderKind::Anthropic)
            .map(|(k, _)| k);
    crate::api_key_from_value(API_KEY_ENV, resolved)
}

pub(crate) async fn send_request(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    payload: &AnthropicRequest<'_>,
) -> Result<reqwest::Response, (ProviderError, Option<std::time::Duration>)> {
    let response = client
        .post(url)
        .header("x-api-key", api_key)
        .header("anthropic-version", ANTHROPIC_VERSION)
        .json(payload)
        .send()
        .await
        .map_err(|source| {
            (
                ProviderError::Unreachable {
                    provider: PROVIDER_DISPLAY_NAME,
                    url: url.to_string(),
                    hint: UNREACHABLE_HINT,
                    source: Box::new(source),
                },
                None,
            )
        })?;
    let status = response.status();
    if !status.is_success() {
        let retry_after = crate::parse_retry_after(response.headers());
        let snippet = crate::read_error_snippet(response).await;
        return Err((
            ProviderError::HttpStatus {
                status: status.as_u16(),
                snippet,
                hint: status_hint(status.as_u16()),
            },
            retry_after,
        ));
    }
    Ok(response)
}

#[derive(Debug, Serialize)]
pub(crate) struct AnthropicRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<WireMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    stream: bool,
}

#[derive(Debug, Serialize)]
struct WireTool<'a> {
    name: &'a str,
    description: &'a str,
    input_schema: &'a Value,
}

#[derive(Debug, Serialize)]
struct WireMessage {
    role: &'static str,
    content: Vec<ContentBlock>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum ToolResultContent {
    Text(String),
    Blocks(Vec<ToolResultBlock>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ToolResultBlock {
    Text { text: String },
    Image { source: AnthropicImageSource },
}

#[derive(Debug, Serialize)]
struct AnthropicImageSource {
    #[serde(rename = "type")]
    kind: &'static str,
    media_type: String,
    data: String,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: ToolResultContent,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        is_error: bool,
    },
}

fn push_blocks(out: &mut Vec<WireMessage>, role: &'static str, blocks: Vec<ContentBlock>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.role == role
    {
        last.content.extend(blocks);
    } else {
        out.push(WireMessage {
            role,
            content: blocks,
        });
    }
}

pub(crate) fn build_request<'a>(
    model: &'a str,
    max_tokens: u32,
    messages: &'a [Message],
    tools: &'a [ToolSpec],
    stream: bool,
    temperature: Option<f32>,
) -> AnthropicRequest<'a> {
    let mut system_parts = Vec::new();
    let mut wire_messages: Vec<WireMessage> = Vec::new();

    for msg in messages {
        match msg {
            Message::System(text) => {
                if !text.is_empty() {
                    system_parts.push(text.as_str());
                }
            }
            Message::User(text) => {
                if !text.is_empty() {
                    push_blocks(
                        &mut wire_messages,
                        "user",
                        vec![ContentBlock::Text { text: text.clone() }],
                    );
                }
            }
            Message::Assistant {
                text, tool_calls, ..
            } => {
                let mut blocks = Vec::new();
                if let Some(t) = text
                    && !t.is_empty()
                {
                    blocks.push(ContentBlock::Text { text: t.clone() });
                }
                for tc in tool_calls {
                    blocks.push(ContentBlock::ToolUse {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        input: crate::parse_json_object_or_empty(&tc.arguments),
                    });
                }
                push_blocks(&mut wire_messages, "assistant", blocks);
            }
            Message::ToolResult {
                call_id,
                content,
                is_error,
            } => {
                let block_content = if !*is_error
                    && let Some(img) = capy_core::media::parse_image_tool_result(content)
                {
                    ToolResultContent::Blocks(vec![
                        ToolResultBlock::Text { text: img.summary },
                        ToolResultBlock::Image {
                            source: AnthropicImageSource {
                                kind: "base64",
                                media_type: img.mime_type,
                                data: img.base64.to_string(),
                            },
                        },
                    ])
                } else {
                    ToolResultContent::Text(content.clone())
                };
                push_blocks(
                    &mut wire_messages,
                    "user",
                    vec![ContentBlock::ToolResult {
                        tool_use_id: call_id.clone(),
                        content: block_content,
                        is_error: *is_error,
                    }],
                );
            }
        }
    }

    let system = (!system_parts.is_empty()).then(|| system_parts.join("\n\n"));
    let wire_tools = tools
        .iter()
        .map(|t| WireTool {
            name: t.name.as_str(),
            description: t.description.as_str(),
            input_schema: &t.parameters,
        })
        .collect();

    AnthropicRequest {
        model,
        max_tokens,
        system,
        messages: wire_messages,
        tools: wire_tools,
        temperature,
        stream,
    }
}

pub(crate) fn status_hint(status: u16) -> &'static str {
    match status {
        401 => "\nhint: check that ANTHROPIC_API_KEY is valid and exported",
        403 => "\nhint: your ANTHROPIC_API_KEY lacks permission for this request",
        404 => "\nhint: check the Claude model name (--model) and endpoint",
        429 => "\nhint: Anthropic rate limit reached; wait briefly and retry",
        529 => "\nhint: Anthropic API is temporarily overloaded; try again shortly",
        500..=599 => "\nhint: Anthropic server error; try again shortly",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_api_key() {
        let secret = "sk-ant-super-secret-value-12345";
        let endpoint = capy_core::config::ProviderKind::Anthropic.default_endpoint();
        let provider = AnthropicProvider::new(endpoint, "claude-sonnet-4-6", secret, 4096);
        let debug = format!("{provider:?}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
        assert!(!debug.contains(secret), "secret leaked in Debug: {debug}");
        assert!(debug.contains("https://api.anthropic.com/v1/messages"));
    }

    #[test]
    fn api_key_validation_rejects_missing_or_blank() {
        assert!(matches!(
            crate::api_key_from_value(API_KEY_ENV, None),
            Err(ProviderError::MissingApiKey {
                env_var: "ANTHROPIC_API_KEY"
            })
        ));
        assert!(matches!(
            crate::api_key_from_value(API_KEY_ENV, Some("   \t ".into())),
            Err(ProviderError::MissingApiKey {
                env_var: "ANTHROPIC_API_KEY"
            })
        ));
        assert_eq!(
            crate::api_key_from_value(API_KEY_ENV, Some("  sk-ant-ok \n".into())).unwrap(),
            "sk-ant-ok"
        );
    }

    #[test]
    fn build_request_extracts_system_and_maps_tools_without_function_wrapper() {
        let msgs = [
            Message::System("sys one".into()),
            Message::System("sys two".into()),
            Message::User("hello".into()),
        ];
        let tools = [ToolSpec {
            name: "read_file".into(),
            description: "Read a file.".into(),
            parameters: json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        }];

        let req = serde_json::to_value(build_request(
            "claude-sonnet-4-6",
            4096,
            &msgs,
            &tools,
            true,
            None,
        ))
        .unwrap();

        assert_eq!(req["model"], "claude-sonnet-4-6");
        assert_eq!(req["max_tokens"], 4096);
        assert_eq!(req["stream"], true);
        assert!(req.get("temperature").is_none());

        let with_temp = serde_json::to_value(build_request(
            "claude-sonnet-4-6",
            4096,
            &msgs,
            &tools,
            true,
            Some(0.0),
        ))
        .unwrap();
        assert_eq!(with_temp["temperature"], 0.0);
        assert_eq!(req["system"], "sys one\n\nsys two");
        assert_eq!(req["messages"].as_array().unwrap().len(), 1);
        assert_eq!(req["messages"][0]["role"], "user");
        assert_eq!(req["messages"][0]["content"][0]["text"], "hello");

        let tool = &req["tools"][0];
        assert_eq!(tool["name"], "read_file");
        assert_eq!(tool["description"], "Read a file.");
        assert_eq!(tool["input_schema"]["type"], "object");
        assert!(tool.get("function").is_none());
    }

    #[test]
    fn parallel_tool_calls_merge_tool_results_into_one_user_message() {
        let msgs = [
            Message::System("be terse".into()),
            Message::User("check both files".into()),
            Message::Assistant {
                reasoning: None,
                text: Some("".into()), // empty text block must be omitted!
                tool_calls: vec![
                    ToolCall {
                        id: "toolu_1".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"a.rs"}"#.into(),
                        opaque_metadata: None,
                    },
                    ToolCall {
                        id: "toolu_2".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"b.rs"}"#.into(),
                        opaque_metadata: None,
                    },
                ],
            },
            Message::ToolResult {
                call_id: "toolu_1".into(),
                content: "error: ordinary log line".into(),
                is_error: false,
            },
            Message::ToolResult {
                call_id: "toolu_2".into(),
                content: "error: not found".into(),
                is_error: true,
            },
        ];

        let req = serde_json::to_value(build_request(
            "claude-sonnet-4-6",
            4096,
            &msgs,
            &[],
            false,
            None,
        ))
        .unwrap();

        let wire_msgs = req["messages"].as_array().unwrap();
        assert_eq!(wire_msgs.len(), 3);
        assert_eq!(wire_msgs[0]["role"], "user");
        assert_eq!(wire_msgs[1]["role"], "assistant");
        let assistant_blocks = wire_msgs[1]["content"].as_array().unwrap();
        assert_eq!(
            assistant_blocks.len(),
            2,
            "empty text block must be skipped"
        );
        assert_eq!(assistant_blocks[0]["type"], "tool_use");
        assert_eq!(assistant_blocks[0]["input"], json!({"path": "a.rs"}));
        assert_eq!(assistant_blocks[1]["input"], json!({"path": "b.rs"}));

        assert_eq!(wire_msgs[2]["role"], "user");
        let result_blocks = wire_msgs[2]["content"].as_array().unwrap();
        assert_eq!(result_blocks.len(), 2);
        assert_eq!(result_blocks[0]["type"], "tool_result");
        assert_eq!(result_blocks[0]["tool_use_id"], "toolu_1");
        assert!(result_blocks[0].get("is_error").is_none());
        assert_eq!(result_blocks[1]["tool_use_id"], "toolu_2");
        assert_eq!(result_blocks[1]["is_error"], true);
    }

    #[test]
    fn adjacent_tool_result_and_user_merge_without_consecutive_user_roles() {
        let msgs = [
            Message::User("first".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "echo".into(),
                    arguments: "{oops".into(), // malformed JSON falls back to {}
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "error: bad json".into(),
                is_error: true,
            },
            Message::User("try again".into()),
        ];

        let req = serde_json::to_value(build_request(
            "claude-sonnet-4-6",
            2048,
            &msgs,
            &[],
            true,
            None,
        ))
        .unwrap();
        let wire_msgs = req["messages"].as_array().unwrap();
        assert_eq!(wire_msgs.len(), 3);
        assert_eq!(wire_msgs[1]["content"][0]["input"], json!({}));
        assert_eq!(wire_msgs[2]["role"], "user");
        let blocks = wire_msgs[2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "tool_result");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "try again");
    }

    #[test]
    fn http_status_hints_cover_anthropic_codes() {
        assert!(status_hint(401).contains("ANTHROPIC_API_KEY"));
        assert!(status_hint(403).contains("permission"));
        assert!(status_hint(404).contains("model"));
        assert!(status_hint(429).contains("rate limit"));
        assert!(status_hint(529).contains("overloaded"));
        assert!(status_hint(500).contains("server error"));
    }

    #[tokio::test]
    async fn streams_plain_fixture_across_tiny_chunks_and_sends_auth_headers() {
        let raw = include_str!("../../../fixtures/anthropic_stream_plain.txt");
        let chunks: Vec<Vec<u8>> = raw.as_bytes().chunks(7).map(|c| c.to_vec()).collect();
        let (base_url, captured) =
            crate::testutil::fake_http_stream(vec![(200, "text/event-stream", chunks)]).await;

        let provider = AnthropicProvider::new(&base_url, "claude-sonnet-4-6", "sk-ant-test", 4096);
        let msgs = [Message::User("hi".into())];
        let (tx, mut rx) = mpsc::channel(32);
        let (reply, events) = tokio::join!(
            provider.chat_stream(&msgs, &[], ChatOptions::default(), Some(tx)),
            async move {
                let mut out = Vec::new();
                while let Some(ev) = rx.recv().await {
                    out.push(ev);
                }
                out
            }
        );

        let reply = reply.unwrap();
        assert_eq!(reply.text.as_deref(), Some("Hello from Claude!"));
        assert_eq!(reply.usage, Some((42, 9)));
        assert_eq!(
            events,
            vec![
                StreamEvent::Text("Hello ".into()),
                StreamEvent::Text("from Claude!".into()),
            ]
        );

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].target, "/messages");
        assert_eq!(
            reqs[0].headers.get("x-api-key").map(String::as_str),
            Some("sk-ant-test")
        );
        assert_eq!(
            reqs[0].headers.get("anthropic-version").map(String::as_str),
            Some(ANTHROPIC_VERSION)
        );
    }

    #[tokio::test]
    async fn streams_tool_call_fixture_with_thinking_sparse_index_and_cumulative_usage() {
        let raw = include_str!("../../../fixtures/anthropic_stream_tool_call.txt");
        let chunks: Vec<Vec<u8>> = raw.as_bytes().chunks(11).map(|c| c.to_vec()).collect();
        let (base_url, _) =
            crate::testutil::fake_http_stream(vec![(200, "text/event-stream", chunks)]).await;

        let provider = AnthropicProvider::new(&base_url, "claude-sonnet-4-6", "sk-ant-test", 4096);
        let msgs = [Message::User("read Cargo.toml".into())];
        let (tx, mut rx) = mpsc::channel(32);
        let (reply, events) = tokio::join!(
            provider.chat_stream(&msgs, &[], ChatOptions::default(), Some(tx)),
            async move {
                let mut out = Vec::new();
                while let Some(ev) = rx.recv().await {
                    out.push(ev);
                }
                out
            }
        );

        let reply = reply.unwrap();
        assert_eq!(reply.text.as_deref(), Some("Reading Cargo.toml."));
        // Output tokens overwritten from 31 -> 38 (not summed to 69!).
        assert_eq!(reply.usage, Some((150, 38)));
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].id, "toolu_01abc");
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
        assert_eq!(
            events,
            vec![
                StreamEvent::Reasoning("Let me inspect Cargo.toml.".into()),
                StreamEvent::Text("Reading Cargo.toml.".into()),
                StreamEvent::ToolCallStarted {
                    id: "toolu_01abc".into(),
                    name: "read_file".into(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn handles_zero_arg_and_two_tool_calls_plus_unknown_events() {
        let sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
            "event: future_event\n",
            "data: {\"type\":\"future_event\",\"payload\":123}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"no_args\",\"input\":{}}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t2\",\"name\":\"echo\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":7}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let (base_url, _) = crate::testutil::fake_http_stream(vec![(
            200,
            "text/event-stream",
            vec![sse.as_bytes().to_vec()],
        )])
        .await;

        let provider = AnthropicProvider::new(&base_url, "claude-sonnet-4-6", "sk-test", 1024)
            .with_retry_policy(0, std::time::Duration::ZERO);
        let reply = provider
            .chat_stream(
                &[Message::User("go".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(reply.tool_calls.len(), 2);
        assert_eq!(reply.tool_calls[0].id, "t1");
        assert_eq!(reply.tool_calls[0].arguments, "{}");
        assert_eq!(reply.tool_calls[1].id, "t2");
        assert_eq!(reply.tool_calls[1].arguments, r#"{"x":1}"#);
    }

    #[tokio::test]
    async fn mid_stream_error_and_dropped_stream_return_typed_errors() {
        let err_sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n",
            "event: error\n",
            "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
        );
        let (base_url, _) = crate::testutil::fake_http_stream(vec![(
            200,
            "text/event-stream",
            vec![err_sse.as_bytes().to_vec()],
        )])
        .await;
        let provider = AnthropicProvider::new(&base_url, "claude-sonnet-4-6", "sk-test", 1024)
            .with_retry_policy(0, std::time::Duration::ZERO);
        let err = provider
            .chat_stream(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, ProviderError::StreamApiError { ref kind, .. } if kind == "overloaded_error"),
            "{err:?}"
        );

        let dropped_sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n",
        );
        let (base_url2, _) = crate::testutil::fake_http_stream(vec![(
            200,
            "text/event-stream",
            vec![dropped_sse.as_bytes().to_vec()],
        )])
        .await;
        let provider2 = AnthropicProvider::new(&base_url2, "claude-sonnet-4-6", "sk-test", 1024);
        let err2 = provider2
            .chat_stream(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(
                err2,
                ProviderError::StreamDropped {
                    progress: StreamProgress { text_bytes: 7, .. }
                }
            ),
            "{err2:?}"
        );
    }

    #[tokio::test]
    async fn anthropic_provider_runs_full_agent_tool_loop() {
        let turn1 = include_str!("../../../fixtures/anthropic_stream_tool_call.txt");
        let turn2 = include_str!("../../../fixtures/anthropic_stream_plain.txt");
        let (base_url, captured) = crate::testutil::fake_http_stream(vec![
            (200, "text/event-stream", vec![turn1.as_bytes().to_vec()]),
            (200, "text/event-stream", vec![turn2.as_bytes().to_vec()]),
        ])
        .await;

        let provider = AnthropicProvider::new(&base_url, "claude-sonnet-4-6", "sk-ant-loop", 4096);
        let mut registry = capy_core::tool::Registry::new();
        registry.register(capy_tools::ReadFileTool::boxed(
            capy_tools::PathGuard::default_for(".").unwrap(),
        ));
        let mut policy = capy_core::policy::Policy::default();
        let mut context = capy_core::context::ContextManager::default();
        let mut history = vec![
            Message::System("You are capy.".into()),
            Message::User("Read Cargo.toml".into()),
        ];
        let cfg = capy_core::agent::Config {
            max_turns: 5,
            temperature: None,
        };
        let rt = capy_core::agent::Runtime {
            provider: &provider,
            config: &cfg,
            registry: &registry,
        };
        let state = capy_core::agent::TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };
        let (tx, mut rx) = mpsc::channel(64);
        let (outcome, streamed) = tokio::join!(
            capy_core::agent::run_cancellable(rt, state, tx, std::future::pending::<()>()),
            async move {
                let mut text = String::new();
                while let Some(ev) = rx.recv().await {
                    if let capy_core::agent::AgentEvent::TextDelta(s) = ev {
                        text.push_str(&s);
                    }
                }
                text
            }
        );

        assert!(matches!(
            outcome,
            capy_core::agent::TurnOutcome::Completed(Ok(()))
        ));
        assert!(streamed.contains("Hello from Claude!"), "{streamed}");

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        // Turn 2 must have top-level system + merged user tool_result block.
        assert_eq!(reqs[1].body["system"], "You are capy.");
        let turn2_msgs = reqs[1].body["messages"].as_array().unwrap();
        assert_eq!(turn2_msgs.len(), 3);
        assert_eq!(turn2_msgs[2]["role"], "user");
        assert_eq!(turn2_msgs[2]["content"][0]["type"], "tool_result");
        assert_eq!(turn2_msgs[2]["content"][0]["tool_use_id"], "toolu_01abc");
        assert!(
            turn2_msgs[2]["content"][0]["content"]
                .as_str()
                .unwrap()
                .contains("[package]")
        );
    }

    #[tokio::test]
    async fn process_anthropic_sse_data_surfaces_error_event() {
        let mut acc = AnthropicStreamAcc::default();
        let err = process_anthropic_sse_data(
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            &mut acc,
            &None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                err,
                ProviderError::StreamApiError { ref kind, ref message, .. }
                    if kind == "overloaded_error" && message == "Overloaded"
            ),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn process_anthropic_sse_data_tracks_max_tokens_stop_reason() {
        let mut truncated_acc = AnthropicStreamAcc::default();
        process_anthropic_sse_data(
            r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":16384}}"#,
            &mut truncated_acc,
            &None,
        )
        .await
        .unwrap();
        assert_eq!(truncated_acc.stop_reason.as_deref(), Some("max_tokens"));
        assert_eq!(truncated_acc.output_tokens, Some(16384));

        let mut normal_acc = AnthropicStreamAcc::default();
        process_anthropic_sse_data(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":42}}"#,
            &mut normal_acc,
            &None,
        )
        .await
        .unwrap();
        assert_eq!(normal_acc.stop_reason.as_deref(), Some("end_turn"));
        assert_ne!(normal_acc.stop_reason.as_deref(), Some("max_tokens"));
    }

    #[tokio::test]
    async fn process_anthropic_sse_data_tracks_cache_read_input_tokens() {
        let mut acc = AnthropicStreamAcc::default();
        process_anthropic_sse_data(
            r#"{"type":"message_start","message":{"usage":{"input_tokens":120,"cache_read_input_tokens":2048,"output_tokens":0}}}"#,
            &mut acc,
            &None,
        )
        .await
        .unwrap();
        assert_eq!(acc.input_tokens, Some(120));
        assert_eq!(acc.cached_tokens, Some(2048));

        // Cumulative update in message_delta overwrites rather than sums.
        process_anthropic_sse_data(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":55,"cache_read_input_tokens":4096}}"#,
            &mut acc,
            &None,
        )
        .await
        .unwrap();
        assert_eq!(acc.output_tokens, Some(55));
        assert_eq!(acc.cached_tokens, Some(4096));
    }

    #[test]
    fn build_request_encodes_image_tool_result_as_content_blocks() {
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x10\x00\x00\x00\x10\x08\x02\x00\x00\x00";
        let encoded = capy_core::media::encode_image_tool_result("a.png", "image/png", png);
        let msgs = [Message::ToolResult {
            call_id: "t1".into(),
            content: encoded,
            is_error: false,
        }];
        let req =
            serde_json::to_value(build_request("claude", 1024, &msgs, &[], true, None)).unwrap();
        let blocks = req["messages"][0]["content"][0]["content"]
            .as_array()
            .unwrap();
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[1]["type"], "image");
        assert_eq!(blocks[1]["source"]["type"], "base64");
        assert_eq!(blocks[1]["source"]["media_type"], "image/png");
    }

    #[tokio::test]
    async fn anthropic_retries_transient_529_preserves_reasoning_and_sums_cached_input_tokens() {
        let ok_sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":100,\"cache_creation_input_tokens\":50,\"cache_read_input_tokens\":2000,\"output_tokens\":0}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan first\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"done\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":12}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let (base_url, seen) = crate::testutil::fake_http_stream(vec![
            (
                529,
                "application/json",
                vec![b"{\"error\":{\"type\":\"overloaded_error\"}}".to_vec()],
            ),
            (200, "text/event-stream", vec![ok_sse.as_bytes().to_vec()]),
        ])
        .await;

        let provider = AnthropicProvider::new(&base_url, "claude-sonnet-4-6", "sk-test", 1024)
            .with_retry_policy(2, std::time::Duration::from_millis(1));
        let reply = provider
            .chat_stream(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert_eq!(reply.reasoning.as_deref(), Some("plan first"));
        assert_eq!(reply.text.as_deref(), Some("done"));
        assert_eq!(reply.usage, Some((2150, 12)));
        assert_eq!(reply.cached_tokens, Some(2000));
    }
}
