use crate::sse::SseParser;
use capy_core::message::{Message, ToolCall};
use capy_core::provider::{
    ChatFuture, ChatOptions, Provider, ProviderError, Reply, RequestTiming, StreamEvent,
    StreamProgress,
};
use capy_core::tool::ToolSpec;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc;

static NEXT_FALLBACK_CALL_ID: AtomicU64 = AtomicU64::new(1);

pub const API_KEY_ENV: &str = "GEMINI_API_KEY";
const PROVIDER_DISPLAY_NAME: &str = "Gemini";
const UNREACHABLE_HINT: &str = " Check your network connection and API endpoint.";

pub struct GeminiProvider {
    client: reqwest::Client,
    url: String,
    model: String,
    api_key: String,
    max_output_tokens: u32,
    max_transient_retries: u32,
    retry_base_delay: std::time::Duration,
}

impl fmt::Debug for GeminiProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiProvider")
            .field("url", &self.url)
            .field("model", &self.model)
            .field("api_key", &"[REDACTED]")
            .field("max_output_tokens", &self.max_output_tokens)
            .finish()
    }
}

impl GeminiProvider {
    pub fn new(
        endpoint: &str,
        model: impl Into<String>,
        api_key: impl Into<String>,
        max_output_tokens: u32,
    ) -> Self {
        let raw_model = model.into();
        let model = raw_model
            .strip_prefix("models/")
            .unwrap_or(&raw_model)
            .to_string();
        let encoded_model = encode_gemini_model_segment(&model);
        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            endpoint.trim_end_matches('/'),
            encoded_model
        );
        Self {
            client: crate::http_client(),
            url,
            model,
            api_key: api_key.into(),
            max_output_tokens,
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

pub fn api_key_from_env() -> Result<String, ProviderError> {
    let resolved = capy_core::credentials::resolve_api_key(capy_core::config::ProviderKind::Gemini)
        .map(|(k, _)| k);
    crate::api_key_from_value(API_KEY_ENV, resolved)
}

impl Provider for GeminiProvider {
    fn name(&self) -> &str {
        "gemini"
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
        let seed = options.seed.map(|s| s.min(i32::MAX as u32) as i32);
        Box::pin(self.chat_stream_inner(messages, tools, options.temperature, seed, sink))
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        let payload = build_request(self.max_output_tokens, None, None, messages, tools);
        serde_json::to_value(payload).expect("GeminiRequest serialization should not fail")
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<SystemInstruction>,
    contents: Vec<Content>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<ToolGroup<'a>>,
    generation_config: GenerationConfig,
}

#[derive(Debug, Serialize)]
struct SystemInstruction {
    parts: Vec<Value>,
}

#[derive(Debug, Serialize)]
struct Content {
    role: &'static str, // "user" | "model"
    parts: Vec<Value>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolGroup<'a> {
    function_declarations: Vec<FunctionDeclaration<'a>>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FunctionDeclaration<'a> {
    name: &'a str,
    description: &'a str,
    parameters_json_schema: &'a Value,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig {
    max_output_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i32>,
}

fn push_parts(contents: &mut Vec<Content>, role: &'static str, parts: Vec<Value>) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.role == role
    {
        last.parts.extend(parts);
    } else {
        contents.push(Content { role, parts });
    }
}

fn build_request<'a>(
    max_output_tokens: u32,
    temperature: Option<f32>,
    seed: Option<i32>,
    messages: &'a [Message],
    tools: &'a [ToolSpec],
) -> GeminiRequest<'a> {
    let mut system_parts = Vec::new();
    let mut contents: Vec<Content> = Vec::new();
    let mut call_names: HashMap<&str, &str> = HashMap::new();

    for msg in messages {
        match msg {
            Message::System(text) => {
                if !text.is_empty() {
                    system_parts.push(text.as_str());
                }
            }
            Message::User(text) => {
                if !text.is_empty() {
                    push_parts(&mut contents, "user", vec![json!({ "text": text })]);
                }
            }
            Message::Assistant {
                text, tool_calls, ..
            } => {
                let mut parts = Vec::new();
                if let Some(t) = text
                    && !t.is_empty()
                {
                    parts.push(json!({ "text": t }));
                }
                for tc in tool_calls {
                    call_names.insert(tc.id.as_str(), tc.name.as_str());
                    let mut fc = serde_json::Map::new();
                    if !tc.id.is_empty() {
                        fc.insert("id".into(), Value::String(tc.id.clone()));
                    }
                    fc.insert("name".into(), Value::String(tc.name.clone()));
                    fc.insert(
                        "args".into(),
                        crate::parse_json_object_or_empty(&tc.arguments),
                    );

                    let mut part = serde_json::Map::new();
                    part.insert("functionCall".into(), Value::Object(fc));
                    if let Some(sig) = tc
                        .opaque_metadata
                        .as_ref()
                        .and_then(|m| m.get("thoughtSignature"))
                        .and_then(Value::as_str)
                    {
                        part.insert("thoughtSignature".into(), Value::String(sig.to_string()));
                    }
                    parts.push(Value::Object(part));
                }
                push_parts(&mut contents, "model", parts);
            }
            Message::ToolResult {
                call_id,
                content,
                is_error,
            } => {
                let name = call_names
                    .get(call_id.as_str())
                    .copied()
                    .unwrap_or("unknown_tool");
                let parsed_img = (!*is_error)
                    .then(|| capy_core::media::parse_image_tool_result(content))
                    .flatten();
                let response_obj = if *is_error {
                    json!({ "error": content })
                } else if let Some(ref img) = parsed_img {
                    json!({ "result": img.summary })
                } else {
                    json!({ "result": content })
                };
                let mut fr = serde_json::Map::new();
                if !call_id.is_empty() {
                    fr.insert("id".into(), Value::String(call_id.clone()));
                }
                fr.insert("name".into(), Value::String(name.to_string()));
                fr.insert("response".into(), response_obj);
                let mut parts = vec![json!({ "functionResponse": Value::Object(fr) })];
                if let Some(img) = parsed_img {
                    parts.push(json!({
                        "inlineData": {
                            "mimeType": img.mime_type,
                            "data": img.base64,
                        }
                    }));
                }
                push_parts(&mut contents, "user", parts);
            }
        }
    }

    let system_instruction = (!system_parts.is_empty()).then(|| SystemInstruction {
        parts: vec![json!({ "text": system_parts.join("\n\n") })],
    });
    let tools = if tools.is_empty() {
        Vec::new()
    } else {
        vec![ToolGroup {
            function_declarations: tools
                .iter()
                .map(|t| FunctionDeclaration {
                    name: t.name.as_str(),
                    description: t.description.as_str(),
                    parameters_json_schema: &t.parameters,
                })
                .collect(),
        }]
    };

    GeminiRequest {
        system_instruction,
        contents,
        tools,
        generation_config: GenerationConfig {
            max_output_tokens,
            temperature,
            seed,
        },
    }
}

async fn send_request(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    payload: &GeminiRequest<'_>,
) -> Result<reqwest::Response, (ProviderError, Option<std::time::Duration>)> {
    let response = client
        .post(url)
        .header("x-goog-api-key", api_key)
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

fn encode_gemini_model_segment(model: &str) -> String {
    let mut out = String::with_capacity(model.len());
    let bytes = model.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        let is_dotdot =
            b == b'.' && (bytes.get(idx + 1) == Some(&b'.') || (idx > 0 && bytes[idx - 1] == b'.'));
        if !is_dotdot && (b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[derive(Default)]
struct GeminiStreamAcc {
    text: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    usage: Option<(u32, u32)>,
    cached_tokens: Option<u32>,
    saw_done: bool,
    truncated: bool,
}

impl GeminiStreamAcc {
    fn progress(&self) -> StreamProgress {
        StreamProgress {
            text_bytes: self.text.len(),
            reasoning_bytes: self.reasoning.len(),
            tool_calls: self.tool_calls.len(),
        }
    }

    fn has_first_output(&self) -> bool {
        !self.text.is_empty() || !self.reasoning.is_empty() || !self.tool_calls.is_empty()
    }
}

async fn process_sse_data(
    data: &str,
    acc: &mut GeminiStreamAcc,
    sink: &Option<mpsc::Sender<StreamEvent>>,
) -> Result<bool, ProviderError> {
    let progress = acc.progress();
    let raw: Value = serde_json::from_str(data).map_err(|source| ProviderError::ParseChunk {
        provider: PROVIDER_DISPLAY_NAME,
        progress,
        snippet: crate::snippet(data),
        source,
    })?;

    if let Some(err_obj) = raw.get("error") {
        let kind = err_obj
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("api_error")
            .to_string();
        let message = err_obj
            .get("message")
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

    if let Some(u) = raw.get("usageMetadata") {
        let prompt = u
            .get("promptTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let candidates = u
            .get("candidatesTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let thoughts = u
            .get("thoughtsTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        acc.usage = Some((prompt, candidates.saturating_add(thoughts)));
        if let Some(cached) = u.get("cachedContentTokenCount").and_then(Value::as_u64) {
            acc.cached_tokens = Some(cached as u32);
        }
    }

    if let Some(candidate) = raw
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        if let Some(reason) = candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .filter(|r| !r.is_empty())
        {
            acc.saw_done = true;
            if reason == "MAX_TOKENS" {
                acc.truncated = true;
            }
        }
        if let Some(parts) = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for part in parts {
                let is_thought = part
                    .get("thought")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if let Some(chunk) = part.get("text").and_then(Value::as_str)
                    && !chunk.is_empty()
                {
                    if is_thought {
                        acc.reasoning.push_str(chunk);
                        if !crate::emit_sink(sink, StreamEvent::Reasoning(chunk.to_string())).await
                        {
                            return Ok(true);
                        }
                    } else {
                        acc.text.push_str(chunk);
                        if !crate::emit_sink(sink, StreamEvent::Text(chunk.to_string())).await {
                            return Ok(true);
                        }
                    }
                }
                if let Some(fc) = part.get("functionCall") {
                    let name = fc
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let id = fc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            format!(
                                "gemini_call_{}",
                                NEXT_FALLBACK_CALL_ID.fetch_add(1, Ordering::Relaxed)
                            )
                        });
                    let arguments = match fc.get("args") {
                        Some(Value::Null) | None => "{}".to_string(),
                        Some(other) => {
                            serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string())
                        }
                    };
                    let opaque_metadata = part
                        .get("thoughtSignature")
                        .and_then(Value::as_str)
                        .map(|sig| json!({ "thoughtSignature": sig }));

                    if !crate::emit_sink(
                        sink,
                        StreamEvent::ToolCallStarted {
                            id: id.clone(),
                            name: name.clone(),
                        },
                    )
                    .await
                    {
                        return Ok(true);
                    }
                    acc.tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments,
                        opaque_metadata,
                    });
                }
            }
        }
    }

    Ok(false)
}

impl GeminiProvider {
    async fn read_sse_stream(
        mut response: reqwest::Response,
        started: std::time::Instant,
        sink: &Option<mpsc::Sender<StreamEvent>>,
    ) -> Result<Reply, ProviderError> {
        let mut first_token_ms: Option<u64> = None;
        let mut parser = SseParser::new();
        let mut acc = GeminiStreamAcc::default();
        let mut stopped_early = false;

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
                let stop = process_sse_data(&ev.data, &mut acc, sink).await?;
                if first_token_ms.is_none() && acc.has_first_output() {
                    first_token_ms = Some(started.elapsed().as_millis() as u64);
                }
                if stop {
                    stopped_early = true;
                    break 'outer;
                }
            }
        }

        if !stopped_early && let Some(ev) = parser.finish(acc.progress())? {
            stopped_early = process_sse_data(&ev.data, &mut acc, sink).await?;
            if first_token_ms.is_none() && acc.has_first_output() {
                first_token_ms = Some(started.elapsed().as_millis() as u64);
            }
        }

        if !stopped_early && !acc.saw_done {
            return Err(ProviderError::StreamDropped {
                progress: acc.progress(),
            });
        }

        let total_ms = started.elapsed().as_millis() as u64;
        let ttft_ms = first_token_ms.unwrap_or(total_ms);

        Ok(Reply {
            text: (!acc.text.is_empty()).then_some(acc.text),
            reasoning: (!acc.reasoning.is_empty()).then_some(acc.reasoning),
            tool_calls: acc.tool_calls,
            usage: acc.usage,
            cached_tokens: acc.cached_tokens,
            cost_usd: None,
            timing: Some(RequestTiming {
                prompt_tokens: acc.usage.map(|(p, _)| p).unwrap_or(0),
                ttft_ms,
                total_ms,
                decode_ms: None,
            }),
            truncated: acc.truncated,
        })
    }

    async fn chat_stream_inner(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        temperature: Option<f32>,
        seed: Option<i32>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> Result<Reply, ProviderError> {
        let payload = build_request(self.max_output_tokens, temperature, seed, messages, tools);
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

fn status_hint(status: u16) -> &'static str {
    match status {
        400 => "\nhint: check the request payload or tool schemas with --dry-run",
        401 | 403 => "\nhint: check that GEMINI_API_KEY is valid and exported",
        404 => "\nhint: check the Gemini model name (--model) and endpoint",
        429 => "\nhint: Gemini rate limit or quota reached; wait briefly and retry",
        500..=599 => "\nhint: Gemini server error; try again shortly",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_api_key_and_url_never_contains_key() {
        let secret = "AIzaSySecretKeyNeverLeak";
        let endpoint = capy_core::config::ProviderKind::Gemini.default_endpoint();
        let provider = GeminiProvider::new(endpoint, "gemini-2.5-pro", secret, 4096);
        let debug = format!("{provider:?}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
        assert!(!debug.contains(secret), "secret leaked in Debug: {debug}");
        assert!(!provider.endpoint_display().contains(secret));
        assert_eq!(
            provider.endpoint_display(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        );

        let prefixed = GeminiProvider::new(endpoint, "models/gemini-2.5-flash", secret, 4096);
        assert_eq!(prefixed.model(), "gemini-2.5-flash");
        assert_eq!(
            prefixed.endpoint_display(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn api_key_validation_rejects_missing_or_blank() {
        assert!(matches!(
            crate::api_key_from_value(API_KEY_ENV, None),
            Err(ProviderError::MissingApiKey {
                env_var: "GEMINI_API_KEY"
            })
        ));
        assert!(matches!(
            crate::api_key_from_value(API_KEY_ENV, Some("  \n".into())),
            Err(ProviderError::MissingApiKey {
                env_var: "GEMINI_API_KEY"
            })
        ));
        assert_eq!(
            crate::api_key_from_value(API_KEY_ENV, Some(" AIza-ok ".into())).unwrap(),
            "AIza-ok"
        );
    }

    #[test]
    fn build_request_maps_system_tools_thought_signature_and_merged_function_responses() {
        let msgs = [
            Message::System("be concise".into()),
            Message::User("read two files".into()),
            Message::Assistant {
                reasoning: None,
                text: None,
                tool_calls: vec![
                    ToolCall {
                        id: "g1".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"a.rs"}"#.into(),
                        opaque_metadata: Some(json!({ "thoughtSignature": "sig_abc" })),
                    },
                    ToolCall {
                        id: "g2".into(),
                        name: "read_file".into(),
                        arguments: "{broken".into(),
                        opaque_metadata: None,
                    },
                ],
            },
            Message::ToolResult {
                call_id: "g1".into(),
                content: "error: not actually an error".into(),
                is_error: false,
            },
            Message::ToolResult {
                call_id: "g2".into(),
                content: "error: missing".into(),
                is_error: true,
            },
        ];
        let tools = [ToolSpec {
            name: "read_file".into(),
            description: "Read a file.".into(),
            parameters: json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
        }];

        let req = serde_json::to_value(build_request(4096, None, None, &msgs, &tools)).unwrap();
        assert_eq!(req["systemInstruction"]["parts"][0]["text"], "be concise");
        assert_eq!(req["generationConfig"]["maxOutputTokens"], 4096);
        assert!(req["generationConfig"].get("temperature").is_none());

        let req_temp =
            serde_json::to_value(build_request(4096, Some(0.0), Some(1001), &msgs, &tools))
                .unwrap();
        assert_eq!(req_temp["generationConfig"]["temperature"], 0.0);
        assert_eq!(
            req["tools"][0]["functionDeclarations"][0]["name"],
            "read_file"
        );
        assert_eq!(
            req["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["type"],
            "object"
        );

        let contents = req["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[1]["parts"][0]["thoughtSignature"], "sig_abc");
        assert_eq!(
            contents[1]["parts"][0]["functionCall"]["args"],
            json!({ "path": "a.rs" })
        );
        assert_eq!(contents[1]["parts"][1]["functionCall"]["args"], json!({}));

        assert_eq!(contents[2]["role"], "user");
        let parts = contents[2]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["functionResponse"]["name"], "read_file");
        assert_eq!(parts[0]["functionResponse"]["id"], "g1");
        assert_eq!(
            parts[0]["functionResponse"]["response"]["result"],
            "error: not actually an error"
        );
        assert!(
            parts[0]["functionResponse"]["response"]
                .get("error")
                .is_none()
        );
        assert_eq!(parts[1]["functionResponse"]["name"], "read_file");
        assert_eq!(
            parts[1]["functionResponse"]["response"]["error"],
            "error: missing"
        );
    }

    #[tokio::test]
    async fn fallback_tool_call_ids_never_collide_across_turns() {
        let chunk = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{ "functionCall": { "name": "read_file", "args": { "path": "a.rs" } } }]
                },
                "finishReason": "STOP"
            }]
        })
        .to_string();

        let mut acc1 = GeminiStreamAcc::default();
        process_sse_data(&chunk, &mut acc1, &None).await.unwrap();

        let mut acc2 = GeminiStreamAcc::default();
        process_sse_data(&chunk, &mut acc2, &None).await.unwrap();

        assert_eq!(acc1.tool_calls.len(), 1);
        assert_eq!(acc2.tool_calls.len(), 1);
        assert_ne!(acc1.tool_calls[0].id, acc2.tool_calls[0].id);
        assert!(!acc1.truncated);
        assert!(!acc2.truncated);

        let max_tokens_chunk = json!({
            "candidates": [{
                "content": { "parts": [{ "text": "thinking...", "thought": true }] },
                "finishReason": "MAX_TOKENS"
            }]
        })
        .to_string();
        let mut acc3 = GeminiStreamAcc::default();
        process_sse_data(&max_tokens_chunk, &mut acc3, &None)
            .await
            .unwrap();
        assert!(acc3.saw_done);
        assert!(acc3.truncated);
    }

    #[tokio::test]
    async fn streams_plain_fixture_and_sends_header_auth_never_in_url() {
        let raw = include_str!("../../../fixtures/gemini_stream_plain.txt");
        let chunks: Vec<Vec<u8>> = raw.as_bytes().chunks(7).map(|c| c.to_vec()).collect();
        let (base_url, captured) =
            crate::testutil::fake_http_stream(vec![(200, "text/event-stream", chunks)]).await;

        let provider = GeminiProvider::new(&base_url, "gemini-2.5-pro", "AIza-test-header", 4096);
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
        assert_eq!(reply.text.as_deref(), Some("Hello from Gemini!"));
        assert_eq!(reply.usage, Some((35, 8)));
        assert_eq!(
            events,
            vec![
                StreamEvent::Text("Hello ".into()),
                StreamEvent::Text("from Gemini!".into()),
            ]
        );

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].target,
            "/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        );
        assert!(!reqs[0].target.contains("AIza-test-header"));
        assert_eq!(
            reqs[0].headers.get("x-goog-api-key").map(String::as_str),
            Some("AIza-test-header")
        );
    }

    #[tokio::test]
    async fn streams_thinking_tool_call_and_round_trips_thought_signature_in_agent_loop() {
        let turn1 = include_str!("../../../fixtures/gemini_stream_tool_call.txt");
        let turn2 = include_str!("../../../fixtures/gemini_stream_plain.txt");
        let (base_url, captured) = crate::testutil::fake_http_stream(vec![
            (200, "text/event-stream", vec![turn1.as_bytes().to_vec()]),
            (200, "text/event-stream", vec![turn2.as_bytes().to_vec()]),
        ])
        .await;

        let provider = GeminiProvider::new(&base_url, "gemini-2.5-pro", "AIza-loop", 4096);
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
        let (outcome, (text, reasoning, usages)) = tokio::join!(
            capy_core::agent::run_cancellable(rt, state, tx, std::future::pending::<()>()),
            async move {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut usages = Vec::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        capy_core::agent::AgentEvent::TextDelta(s) => text.push_str(&s),
                        capy_core::agent::AgentEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        capy_core::agent::AgentEvent::Usage {
                            prompt_tokens,
                            completion_tokens,
                            ..
                        } => usages.push((prompt_tokens, completion_tokens)),
                        _ => {}
                    }
                }
                (text, reasoning, usages)
            }
        );

        assert!(matches!(
            outcome,
            capy_core::agent::TurnOutcome::Completed(Ok(()))
        ));
        assert!(text.contains("Hello from Gemini!"), "{text}");
        assert_eq!(reasoning, "I should inspect Cargo.toml first.");
        // Turn 1 output = candidates (22) + thoughts (14) = 36; Turn 2 = 8.
        assert_eq!(usages, vec![(120, 36), (35, 8)]);

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        let turn2_contents = reqs[1].body["contents"].as_array().unwrap();
        assert_eq!(turn2_contents.len(), 3);
        // Echoed thoughtSignature on the model's functionCall part!
        let fc_part = turn2_contents[1]["parts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p.get("functionCall").is_some())
            .unwrap();
        assert_eq!(fc_part["thoughtSignature"], "opaque_sig_v3_xyz");
        // Function response resolved tool name from preceding model turn!
        let fr = &turn2_contents[2]["parts"][0]["functionResponse"];
        assert_eq!(fr["name"], "read_file");
        assert_eq!(fr["id"], "gem_call_1");
        assert!(
            fr["response"]["result"]
                .as_str()
                .unwrap()
                .contains("[package]")
        );
    }

    #[tokio::test]
    async fn mid_stream_error_and_dropped_stream_return_typed_errors() {
        let err_sse = "data: {\"error\":{\"code\":503,\"message\":\"Unavailable\",\"status\":\"UNAVAILABLE\"}}\n\n";
        let (base_url, _) = crate::testutil::fake_http_stream(vec![(
            200,
            "text/event-stream",
            vec![err_sse.as_bytes().to_vec()],
        )])
        .await;
        let provider = GeminiProvider::new(&base_url, "gemini-2.5-pro", "AIza-err", 1024)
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
            matches!(err, ProviderError::StreamApiError { ref kind, .. } if kind == "UNAVAILABLE"),
            "{err:?}"
        );

        let dropped_sse = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"half\"}]}}]}\n\n";
        let (base_url2, _) = crate::testutil::fake_http_stream(vec![(
            200,
            "text/event-stream",
            vec![dropped_sse.as_bytes().to_vec()],
        )])
        .await;
        let provider2 = GeminiProvider::new(&base_url2, "gemini-2.5-pro", "AIza-err", 1024);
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
                    progress: StreamProgress { text_bytes: 4, .. }
                }
            ),
            "{err2:?}"
        );
    }

    #[test]
    fn gemini_provider_percent_encodes_traversal_and_query_in_model_segment() {
        let p = GeminiProvider::new(
            "https://generativelanguage.googleapis.com/v1beta",
            "../../v1beta/files?uploadType=media#",
            "AIza-test",
            1024,
        );
        assert!(
            !p.url.contains(".."),
            "encoded URL must never contain path traversal `..`: {}",
            p.url
        );
        assert!(
            p.url.ends_with(":streamGenerateContent?alt=sse"),
            "encoded URL must preserve endpoint suffix: {}",
            p.url
        );
        assert!(
            !p.url.contains("#"),
            "encoded URL must not contain raw `#` fragment: {}",
            p.url
        );
    }

    #[test]
    fn build_request_forwards_and_clamps_seed_in_generation_config() {
        let msgs = [Message::User("hi".into())];
        let req =
            serde_json::to_value(build_request(1024, Some(0.3), Some(1001), &msgs, &[])).unwrap();
        assert_eq!(req["generationConfig"]["seed"], 1001);

        let no_seed = serde_json::to_value(build_request(1024, None, None, &msgs, &[])).unwrap();
        assert!(
            no_seed["generationConfig"].get("seed").is_none(),
            "{no_seed}"
        );
    }

    #[tokio::test]
    async fn process_sse_data_tracks_cached_content_token_count() {
        let mut acc = GeminiStreamAcc::default();
        process_sse_data(
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1200,"candidatesTokenCount":40,"cachedContentTokenCount":1024}}"#,
            &mut acc,
            &None,
        )
        .await
        .unwrap();
        assert_eq!(acc.usage, Some((1200, 40)));
        assert_eq!(acc.cached_tokens, Some(1024));
    }

    #[test]
    fn build_request_attaches_inline_data_for_image_tool_result() {
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x10\x00\x00\x00\x10\x08\x02\x00\x00\x00";
        let encoded = capy_core::media::encode_image_tool_result("a.png", "image/png", png);
        let msgs = [
            Message::Assistant {
                text: None,
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"a.png"}"#.into(),
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: encoded,
                is_error: false,
            },
        ];
        let req = serde_json::to_value(build_request(1024, None, None, &msgs, &[])).unwrap();
        let parts = req["contents"][1]["parts"].as_array().unwrap();
        assert!(parts[0].get("functionResponse").is_some());
        assert_eq!(parts[1]["inlineData"]["mimeType"], "image/png");
    }

    #[tokio::test]
    async fn gemini_retries_transient_503_and_preserves_reasoning() {
        let ok_sse = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"think\",\"thought\":true},{\"text\":\"answer\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":20,\"candidatesTokenCount\":5}}\n\n";
        let (base_url, seen) = crate::testutil::fake_http_stream(vec![
            (
                503,
                "application/json",
                vec![b"{\"error\":{\"status\":\"UNAVAILABLE\"}}".to_vec()],
            ),
            (200, "text/event-stream", vec![ok_sse.as_bytes().to_vec()]),
        ])
        .await;

        let provider = GeminiProvider::new(&base_url, "gemini-2.5-pro", "AIza-retry", 1024)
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
        assert_eq!(reply.reasoning.as_deref(), Some("think"));
        assert_eq!(reply.text.as_deref(), Some("answer"));
    }
}
