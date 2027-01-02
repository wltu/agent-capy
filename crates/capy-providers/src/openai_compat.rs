use crate::sse::SseParser;
use capy_core::message::{Message, ToolCall};
use capy_core::provider::{
    ChatFuture, ChatOptions, Provider, ProviderError, Reply, RequestTiming, StreamEvent,
    StreamProgress,
};
use capy_core::tool::ToolSpec;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;
use tokio::sync::mpsc;

const MAX_TRANSIENT_RETRIES: u32 = 4;
const DEFAULT_RETRY_BASE_DELAY: Duration = Duration::from_secs(1);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(30);

#[derive(Clone, Copy)]
pub(crate) struct CompatProfile {
    pub(crate) id: &'static str,
    pub(crate) display_name: &'static str,
    pub(crate) unreachable_hint: &'static str,
    pub(crate) status_hint: fn(reqwest::StatusCode) -> &'static str,
    pub(crate) send_session_id: bool,
    pub(crate) retry_transient: bool,
}

#[derive(Clone)]
pub(crate) struct OpenAiCompatClient {
    profile: CompatProfile,
    client: reqwest::Client,
    url: String,
    model: String,
    api_key: Option<String>,
    max_completion_tokens: Option<u32>,
    max_transient_retries: u32,
    retry_base_delay: Duration,
}

impl fmt::Debug for OpenAiCompatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("OpenAiCompatClient");
        s.field("provider", &self.profile.id)
            .field("url", &self.url)
            .field("model", &self.model);
        if self.api_key.is_some() {
            s.field("api_key", &"[REDACTED]");
        } else {
            s.field("api_key", &None::<&str>);
        }
        s.field("max_completion_tokens", &self.max_completion_tokens)
            .finish()
    }
}

impl OpenAiCompatClient {
    pub(crate) fn new(
        profile: CompatProfile,
        url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        max_completion_tokens: Option<u32>,
    ) -> Self {
        Self {
            profile,
            client: crate::http_client(),
            url: url.into(),
            model: model.into(),
            api_key,
            max_completion_tokens,
            max_transient_retries: if profile.retry_transient {
                MAX_TRANSIENT_RETRIES
            } else {
                0
            },
            retry_base_delay: DEFAULT_RETRY_BASE_DELAY,
        }
    }
}

impl Provider for OpenAiCompatClient {
    fn name(&self) -> &str {
        self.profile.id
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
        Box::pin(self.chat_stream_inner(messages, tools, options, sink))
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> serde_json::Value {
        let payload = build_request_full(
            &self.model,
            messages,
            tools,
            ChatOptions::default(),
            WireRequestConfig {
                max_completion_tokens: self.max_completion_tokens,
                send_session_id: self.profile.send_session_id,
                send_reasoning_content: !crate::is_official_openai_host(&self.url),
                send_images: true,
            },
        );
        serde_json::to_value(payload).expect("PostData serialization should not fail")
    }
}

#[cfg(test)]
pub fn build_request<'a>(
    model: &'a str,
    messages: &'a [Message],
    tools: &'a [ToolSpec],
) -> PostData<'a> {
    build_request_full(
        model,
        messages,
        tools,
        ChatOptions::default(),
        WireRequestConfig::default(),
    )
}

#[cfg(test)]
pub fn build_request_with_reasoning<'a>(
    model: &'a str,
    messages: &'a [Message],
    tools: &'a [ToolSpec],
    reasoning_effort: Option<&'a str>,
) -> PostData<'a> {
    build_request_full(
        model,
        messages,
        tools,
        ChatOptions {
            reasoning_effort,
            temperature: None,
            seed: None,
            session_id: None,
        },
        WireRequestConfig::default(),
    )
}

#[derive(Debug, Clone, Copy)]
struct WireRequestConfig {
    max_completion_tokens: Option<u32>,
    send_session_id: bool,
    send_reasoning_content: bool,
    send_images: bool,
}

impl Default for WireRequestConfig {
    fn default() -> Self {
        Self {
            max_completion_tokens: None,
            send_session_id: false,
            send_reasoning_content: true,
            send_images: true,
        }
    }
}

fn is_openai_reasoning_model(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    m.starts_with("o1") || m.starts_with("o3") || m.starts_with("o4") || m.starts_with("gpt-5")
}

fn build_request_full<'a>(
    model: &'a str,
    messages: &'a [Message],
    tools: &'a [ToolSpec],
    options: ChatOptions<'a>,
    config: WireRequestConfig,
) -> PostData<'a> {
    let temperature = if is_openai_reasoning_model(model) {
        None
    } else {
        options.temperature
    };
    PostData {
        model,
        messages: build_wire_messages(messages, config.send_reasoning_content, config.send_images),
        tools: tools.iter().map(WireTool::from).collect(),
        stream: true,
        stream_options: StreamOptions {
            include_usage: true,
        },
        reasoning_effort: options.reasoning_effort,
        temperature,
        seed: options.seed,
        max_completion_tokens: config.max_completion_tokens,
        session_id: config
            .send_session_id
            .then_some(options.session_id)
            .flatten(),
    }
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim();
    let secs: u64 = raw.parse().ok()?;
    Some(Duration::from_secs(secs).min(MAX_RETRY_DELAY))
}

fn has_no_committed_output(progress: StreamProgress) -> bool {
    progress.text_bytes == 0 && progress.tool_calls == 0
}

fn is_loopback_endpoint(url: &str) -> bool {
    let Some(rest) = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn has_connection_refused(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>()
            && io_err.kind() == std::io::ErrorKind::ConnectionRefused
        {
            return true;
        }
        cur = e.source();
    }
    false
}

fn is_transient_error(err: &ProviderError, url: &str) -> bool {
    match err {
        ProviderError::Unreachable { source, .. } => {
            if let Some(req_err) = source.downcast_ref::<reqwest::Error>() {
                if req_err.is_builder() {
                    return false;
                }
                if is_loopback_endpoint(url) && has_connection_refused(req_err) {
                    return false;
                }
            }
            true
        }
        ProviderError::StreamRead { progress, .. } | ProviderError::StreamDropped { progress } => {
            has_no_committed_output(*progress)
        }
        ProviderError::HttpStatus { status, .. } => {
            *status == 408 || *status == 429 || (500..=599).contains(status)
        }
        ProviderError::StreamApiError { kind, progress, .. } => {
            if !has_no_committed_output(*progress) {
                return false;
            }
            let low = kind.to_ascii_lowercase();
            matches!(
                low.as_str(),
                "408"
                    | "429"
                    | "500"
                    | "502"
                    | "503"
                    | "504"
                    | "529"
                    | "rate_limit"
                    | "rate_limit_exceeded"
                    | "server_error"
                    | "overloaded"
                    | "overloaded_error"
                    | "timeout"
            )
        }
        _ => false,
    }
}

fn extract_error_kind_field(val: Option<&serde_json::Value>) -> Option<String> {
    let v = val?;
    v.as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| v.as_i64().map(|n| n.to_string()))
        .or_else(|| v.as_u64().map(|n| n.to_string()))
}

fn backoff_delay(base: Duration, attempt: u32, retry_after: Option<Duration>) -> Duration {
    let exp = base.saturating_mul(1u32.checked_shl(attempt).unwrap_or(u32::MAX));
    let capped = exp.min(MAX_RETRY_DELAY);
    let jitter_max_ms = (capped.as_millis() / 4) as u64;
    let jitter_ms = if jitter_max_ms > 0 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() as u64);
        nanos % (jitter_max_ms + 1)
    } else {
        0
    };
    let with_jitter = (capped + Duration::from_millis(jitter_ms)).min(MAX_RETRY_DELAY);
    retry_after.map_or(with_jitter, |ra| ra.max(with_jitter).min(MAX_RETRY_DELAY))
}

async fn send_request(
    profile: CompatProfile,
    client: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
    payload: &PostData<'_>,
) -> Result<reqwest::Response, (ProviderError, Option<Duration>)> {
    let mut req = client.post(url).json(payload);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let response = req.send().await.map_err(|source| {
        (
            ProviderError::Unreachable {
                provider: profile.display_name,
                url: url.to_string(),
                hint: profile.unreachable_hint,
                source: Box::new(source),
            },
            None,
        )
    })?;
    let status = response.status();
    if !status.is_success() {
        let retry_after = parse_retry_after(response.headers());
        let snippet = crate::read_error_snippet(response).await;
        return Err((
            ProviderError::HttpStatus {
                status: status.as_u16(),
                snippet,
                hint: (profile.status_hint)(status),
            },
            retry_after,
        ));
    }
    Ok(response)
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
    announced: bool,
}

trait EventSink {
    fn emit(&mut self, event: StreamEvent) -> impl std::future::Future<Output = bool>;
}

impl EventSink for Option<mpsc::Sender<StreamEvent>> {
    async fn emit(&mut self, event: StreamEvent) -> bool {
        match self {
            Some(tx) => tx.send(event).await.is_ok(),
            None => true,
        }
    }
}

#[cfg(test)]
struct ClosureSink<F>(F);

#[cfg(test)]
impl<F> EventSink for ClosureSink<F>
where
    F: AsyncFnMut(StreamEvent) -> bool,
{
    async fn emit(&mut self, event: StreamEvent) -> bool {
        (self.0)(event).await
    }
}

async fn handle_tool_call(
    call: StreamToolCall,
    tool_calls: &mut std::collections::BTreeMap<usize, PartialToolCall>,
    sink: &mut impl EventSink,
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
        if !sink
            .emit(StreamEvent::ToolCallStarted {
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

#[cfg(test)]
async fn chat_stream(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    messages: &[Message],
    tools: &[ToolSpec],
    on_event: impl AsyncFnMut(StreamEvent) -> bool,
) -> Result<Reply, ProviderError> {
    chat_stream_with_reasoning(client, url, model, messages, tools, None, on_event).await
}

#[cfg(test)]
async fn chat_stream_with_reasoning(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    messages: &[Message],
    tools: &[ToolSpec],
    reasoning_effort: Option<&str>,
    on_event: impl AsyncFnMut(StreamEvent) -> bool,
) -> Result<Reply, ProviderError> {
    let compat = OpenAiCompatClient {
        profile: crate::ollama::PROFILE,
        client: client.clone(),
        url: url.to_string(),
        model: model.to_string(),
        api_key: None,
        max_completion_tokens: None,
        max_transient_retries: MAX_TRANSIENT_RETRIES,
        retry_base_delay: Duration::from_millis(1),
    };
    compat
        .chat_stream_inner(
            messages,
            tools,
            ChatOptions {
                reasoning_effort,
                temperature: None,
                seed: None,
                session_id: None,
            },
            ClosureSink(on_event),
        )
        .await
}

impl OpenAiCompatClient {
    async fn read_sse_stream(
        &self,
        mut response: reqwest::Response,
        started: std::time::Instant,
        sink: &mut impl EventSink,
    ) -> Result<Reply, ProviderError> {
        let mut first_token_ms: Option<u64> = None;
        let mut parser = SseParser::new();
        let mut acc = OpenAiStreamAcc::default();

        'outer: while let Some(bytes) =
            response
                .chunk()
                .await
                .map_err(|source| ProviderError::StreamRead {
                    provider: self.profile.display_name,
                    progress: acc.progress(),
                    source: Box::new(source),
                })?
        {
            parser.push_bytes(&bytes, acc.progress())?;

            while let Some(ev) = parser.next_event(acc.progress())? {
                let control =
                    process_openai_sse_data(self.profile.display_name, &ev.data, &mut acc, sink)
                        .await?;
                if first_token_ms.is_none() && acc.has_first_output() {
                    first_token_ms = Some(started.elapsed().as_millis() as u64);
                }
                match control {
                    OpenAiEventControl::Continue => {}
                    OpenAiEventControl::Done => {
                        acc.saw_done = true;
                        break 'outer;
                    }
                    OpenAiEventControl::StoppedEarly => {
                        acc.stopped_early = true;
                        break 'outer;
                    }
                }
            }
        }

        // Flush any trailing event at EOF even when the server omitted the final blank line
        // (e.g. Ollama terminating `data: [DONE]` or a final chunk without a blank line).
        if !acc.saw_done
            && !acc.stopped_early
            && let Some(ev) = parser.finish(acc.progress())?
        {
            let control =
                process_openai_sse_data(self.profile.display_name, &ev.data, &mut acc, sink)
                    .await?;
            if first_token_ms.is_none() && acc.has_first_output() {
                first_token_ms = Some(started.elapsed().as_millis() as u64);
            }
            match control {
                OpenAiEventControl::Continue => {}
                OpenAiEventControl::Done => acc.saw_done = true,
                OpenAiEventControl::StoppedEarly => acc.stopped_early = true,
            }
        }

        if !acc.stopped_early && !(acc.saw_done || acc.finish_reason.is_some()) {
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

        let total_ms = started.elapsed().as_millis() as u64;
        let ttft_ms = first_token_ms.unwrap_or(total_ms);
        let usage = acc
            .usage
            .as_ref()
            .map(|u| (u.prompt_tokens, u.completion_tokens));
        let cached_tokens = acc
            .usage
            .as_ref()
            .and_then(|u| u.prompt_tokens_details.as_ref())
            .and_then(|d| d.cached_tokens);
        let cost_usd = acc.usage.as_ref().and_then(Usage::resolved_cost_usd);

        Ok(Reply {
            text: (!acc.text.is_empty()).then_some(acc.text),
            reasoning: (!acc.reasoning.is_empty()).then_some(acc.reasoning),
            tool_calls,
            usage,
            cached_tokens,
            cost_usd,
            timing: Some(RequestTiming {
                prompt_tokens: usage.map(|(p, _)| p).unwrap_or(0),
                ttft_ms,
                total_ms,
                decode_ms: None,
            }),
            truncated: acc.finish_reason.as_deref() == Some("length"),
        })
    }

    async fn chat_stream_inner(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        options: ChatOptions<'_>,
        mut sink: impl EventSink,
    ) -> Result<Reply, ProviderError> {
        let mut send_reasoning_content = !crate::is_official_openai_host(&self.url);
        let mut send_images = true;
        let mut drop_sampling = false;
        let mut transient_attempt: u32 = 0;

        loop {
            let effective_opts = if drop_sampling {
                ChatOptions {
                    temperature: None,
                    seed: None,
                    ..options
                }
            } else {
                options
            };
            let payload = build_request_full(
                &self.model,
                messages,
                tools,
                effective_opts,
                WireRequestConfig {
                    max_completion_tokens: self.max_completion_tokens,
                    send_session_id: self.profile.send_session_id,
                    send_reasoning_content,
                    send_images,
                },
            );
            let started = std::time::Instant::now();

            let (err, retry_after) = match send_request(
                self.profile,
                &self.client,
                &self.url,
                self.api_key.as_deref(),
                &payload,
            )
            .await
            {
                Ok(response) => match self.read_sse_stream(response, started, &mut sink).await {
                    Ok(reply) => return Ok(reply),
                    Err(err) => (err, None),
                },
                Err((
                    err @ ProviderError::HttpStatus {
                        status: status @ (400 | 404 | 422),
                        ..
                    },
                    _,
                )) => {
                    let ProviderError::HttpStatus { ref snippet, .. } = err else {
                        unreachable!();
                    };
                    let lower = snippet.to_ascii_lowercase();
                    let can_drop_sampling = status != 404
                        && !drop_sampling
                        && (payload.temperature.is_some() || payload.seed.is_some())
                        && (lower.contains("temperature") || lower.contains("seed"));
                    let can_drop_reasoning = status != 404
                        && send_reasoning_content
                        && lower.contains("reasoning_content");
                    let has_images = messages.iter().any(|m| {
                        matches!(
                            m,
                            Message::ToolResult {
                                content,
                                is_error: false,
                                ..
                            } if capy_core::media::parse_image_tool_result(content).is_some()
                        )
                    });
                    let can_drop_images = send_images
                        && has_images
                        && (lower.contains("image")
                            || lower.contains("vision")
                            || lower.contains("multimodal")
                            || lower.contains("image_url"));
                    if can_drop_sampling || can_drop_reasoning || can_drop_images {
                        if can_drop_sampling {
                            drop_sampling = true;
                        }
                        if can_drop_reasoning {
                            send_reasoning_content = false;
                        }
                        if can_drop_images {
                            send_images = false;
                        }
                        continue;
                    }
                    return Err(err);
                }
                Err(pair) => pair,
            };

            if is_transient_error(&err, &self.url) && transient_attempt < self.max_transient_retries
            {
                let delay = backoff_delay(self.retry_base_delay, transient_attempt, retry_after);
                transient_attempt += 1;
                tokio::time::sleep(delay).await;
                continue;
            }
            return Err(err);
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum WireContent<'a> {
    Text(std::borrow::Cow<'a, str>),
    Parts(Vec<WireContentPart<'a>>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireContentPart<'a> {
    Text { text: std::borrow::Cow<'a, str> },
    ImageUrl { image_url: WireImageUrl },
}

#[derive(Debug, Serialize)]
struct WireImageUrl {
    url: String,
}

#[derive(Debug, Serialize)]
struct WireRequestMessage<'a> {
    role: &'static str, // "system" | "user" | "assistant" | "tool"
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<WireContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'a str>,
}

#[derive(Default)]
struct OpenAiStreamAcc {
    text: String,
    reasoning: String,
    tool_calls: std::collections::BTreeMap<usize, PartialToolCall>,
    usage: Option<Usage>,
    saw_done: bool,
    finish_reason: Option<String>,
    stopped_early: bool,
}

impl OpenAiStreamAcc {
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

async fn process_openai_sse_data<S: EventSink>(
    display_name: &'static str,
    data: &str,
    acc: &mut OpenAiStreamAcc,
    sink: &mut S,
) -> Result<OpenAiEventControl, ProviderError> {
    if data.trim() == "[DONE]" {
        return Ok(OpenAiEventControl::Done);
    }
    let progress = acc.progress();
    let parsed: StreamChunk =
        serde_json::from_str(data).map_err(|source| ProviderError::ParseChunk {
            provider: display_name,
            progress,
            snippet: crate::snippet(data),
            source,
        })?;
    if let Some(err_val) = parsed.error {
        let kind = extract_error_kind_field(err_val.get("type"))
            .or_else(|| extract_error_kind_field(err_val.get("code")))
            .unwrap_or_else(|| "api_error".to_string());
        let message = err_val
            .get("message")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err_val.to_string());
        return Err(ProviderError::StreamApiError {
            provider: display_name,
            kind,
            message,
            progress,
        });
    }
    if let Some(u) = parsed.usage {
        acc.usage = Some(u);
    }
    if let Some(choice) = parsed.choices.into_iter().next() {
        if let Some(reason) = choice.finish_reason.filter(|r| !r.is_empty()) {
            acc.finish_reason = Some(reason);
        }
        let reasoning = choice
            .delta
            .reasoning
            .filter(|s| !s.is_empty())
            .or_else(|| choice.delta.reasoning_content.filter(|s| !s.is_empty()));
        if let Some(reason) = reasoning {
            acc.reasoning.push_str(&reason);
            if !sink.emit(StreamEvent::Reasoning(reason)).await {
                return Ok(OpenAiEventControl::StoppedEarly);
            }
        }
        if let Some(content) = choice.delta.content
            && !content.is_empty()
        {
            acc.text.push_str(&content);
            if !sink.emit(StreamEvent::Text(content)).await {
                return Ok(OpenAiEventControl::StoppedEarly);
            }
        }
        for call in choice.delta.tool_calls.unwrap_or_default() {
            if handle_tool_call(call, &mut acc.tool_calls, sink).await {
                return Ok(OpenAiEventControl::StoppedEarly);
            }
        }
    }
    Ok(OpenAiEventControl::Continue)
}

#[derive(Debug)]
enum OpenAiEventControl {
    Continue,
    Done,
    StoppedEarly,
}

#[derive(Debug, Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    usage: Option<Usage>,
    error: Option<serde_json::Value>,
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
    reasoning_content: Option<String>,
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
    #[serde(default)]
    prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    cost: Option<f64>,
    #[serde(default)]
    cost_details: Option<CostDetails>,
}

#[derive(Debug, Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct CostDetails {
    #[serde(default)]
    upstream_inference_cost: Option<f64>,
}

impl Usage {
    fn resolved_cost_usd(&self) -> Option<f64> {
        let valid = |v: Option<f64>| v.filter(|c| c.is_finite() && *c >= 0.0);
        let cost = valid(self.cost);
        let upstream = valid(
            self.cost_details
                .as_ref()
                .and_then(|d| d.upstream_inference_cost),
        );
        match (cost, upstream) {
            (Some(c), Some(u)) if c == 0.0 && u > 0.0 => Some(u),
            (Some(c), _) => Some(c),
            (None, Some(u)) => Some(u),
            (None, None) => None,
        }
    }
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

fn to_wire(m: &Message, send_reasoning_content: bool) -> WireRequestMessage<'_> {
    match m {
        Message::System(text) => WireRequestMessage {
            role: "system",
            content: Some(WireContent::Text(std::borrow::Cow::Borrowed(text.as_str()))),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        },
        Message::User(text) => WireRequestMessage {
            role: "user",
            content: Some(WireContent::Text(std::borrow::Cow::Borrowed(text.as_str()))),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        },
        Message::Assistant {
            text,
            reasoning,
            tool_calls,
        } => WireRequestMessage {
            role: "assistant",
            // strict servers reject an assistant message with neither content nor tool_calls
            content: text
                .as_deref()
                .or_else(|| tool_calls.is_empty().then_some(""))
                .map(|s| WireContent::Text(std::borrow::Cow::Borrowed(s))),
            reasoning_content: send_reasoning_content
                .then(|| reasoning.as_deref().filter(|s| !s.is_empty()))
                .flatten(),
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
        Message::ToolResult {
            call_id, content, ..
        } => WireRequestMessage {
            role: "tool",
            content: Some(WireContent::Text(std::borrow::Cow::Borrowed(
                content.as_str(),
            ))),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(call_id.as_str()),
        },
    }
}

fn flush_pending_images<'a>(
    out: &mut Vec<WireRequestMessage<'a>>,
    pending_images: &mut Vec<(String, String)>,
    trailing_user_text: Option<&'a str>,
) {
    if pending_images.is_empty() {
        return;
    }
    let mut header = String::from("Attached image(s) from tool results:");
    let mut parts =
        Vec::with_capacity(pending_images.len() + 1 + usize::from(trailing_user_text.is_some()));
    for (summary, _) in pending_images.iter() {
        header.push_str("\n- ");
        header.push_str(summary);
    }
    parts.push(WireContentPart::Text {
        text: std::borrow::Cow::Owned(header),
    });
    for (_, url) in pending_images.drain(..) {
        parts.push(WireContentPart::ImageUrl {
            image_url: WireImageUrl { url },
        });
    }
    if let Some(text) = trailing_user_text {
        parts.push(WireContentPart::Text {
            text: std::borrow::Cow::Borrowed(text),
        });
    }
    out.push(WireRequestMessage {
        role: "user",
        content: Some(WireContent::Parts(parts)),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
    });
}

fn build_wire_messages<'a>(
    messages: &'a [Message],
    send_reasoning_content: bool,
    send_images: bool,
) -> Vec<WireRequestMessage<'a>> {
    let mut out = Vec::with_capacity(messages.len());
    let mut pending_images: Vec<(String, String)> = Vec::new();

    for m in messages {
        match m {
            Message::ToolResult {
                call_id,
                content,
                is_error,
            } => {
                if !is_error && let Some(img) = capy_core::media::parse_image_tool_result(content) {
                    let text = if send_images {
                        let url = img.data_url();
                        pending_images.push((img.summary.clone(), url));
                        img.summary
                    } else {
                        format!(
                            "{} [image omitted: model or endpoint does not support vision]",
                            img.summary
                        )
                    };
                    out.push(WireRequestMessage {
                        role: "tool",
                        content: Some(WireContent::Text(std::borrow::Cow::Owned(text))),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: Some(call_id.as_str()),
                    });
                } else {
                    out.push(to_wire(m, send_reasoning_content));
                }
            }
            Message::User(text) if !pending_images.is_empty() => {
                // Merge into a single user turn so strict servers don't reject consecutive user messages.
                flush_pending_images(&mut out, &mut pending_images, Some(text.as_str()));
            }
            _ => {
                flush_pending_images(&mut out, &mut pending_images, None);
                out.push(to_wire(m, send_reasoning_content));
            }
        }
    }
    flush_pending_images(&mut out, &mut pending_images, None);
    out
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
            is_error: false,
        };
        assert_eq!(
            serde_json::to_value(to_wire(&m, true)).unwrap(),
            serde_json::json!({"role": "tool", "content": "ok", "tool_call_id": "abc"})
        );
    }

    #[test]
    fn system_message_serializes() {
        let m = Message::System("hello world".into());
        assert_eq!(
            serde_json::to_value(to_wire(&m, true)).unwrap(),
            serde_json::json!({"role": "system", "content": "hello world"})
        );
    }

    #[test]
    fn assistant_tool_call_serializes_nested() {
        let m = Message::Assistant {
            reasoning: None,
            text: None,
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"Cargo.toml"}"#.into(),
                opaque_metadata: None,
            }],
        };
        let v = serde_json::to_value(to_wire(&m, true)).unwrap();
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
            reasoning: None,
            text: Some("hi".into()),
            tool_calls: vec![],
        };
        let v = serde_json::to_value(to_wire(&m, true)).unwrap();
        assert!(v.get("tool_calls").is_none());
        assert_eq!(v["content"], "hi");
    }

    #[test]
    fn empty_assistant_still_sends_content() {
        let m = Message::Assistant {
            reasoning: None,
            text: None,
            tool_calls: vec![],
        };
        assert_eq!(
            serde_json::to_value(to_wire(&m, true)).unwrap(),
            serde_json::json!({"role": "assistant", "content": ""})
        );
    }

    #[test]
    fn request_includes_tools_in_ollama_shape() {
        let raw = include_str!("../../../fixtures/request_tools.json");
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
        let raw = include_str!("../../../fixtures/stream_plain.txt");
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
                matches!(err, ProviderError::HttpStatus { status: s, .. } if s == status),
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
        let raw = include_str!("../../../fixtures/stream_plain.txt");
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
        let whole_raw = include_str!("../../../fixtures/stream_tool_call.txt");
        let frag_raw = include_str!("../../../fixtures/stream_tool_call_fragmented.txt");
        let json_raw = include_str!("../../../fixtures/chat_tool_call.json");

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
                opaque_metadata: None,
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
        let back = serde_json::to_value(to_wire(
            &Message::Assistant {
                reasoning: None,
                text: whole_reply.text.clone(),
                tool_calls: whole_reply.tool_calls.clone(),
            },
            true,
        ))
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
        let compat = OpenAiCompatClient {
            profile: crate::ollama::PROFILE,
            client: reqwest::Client::new(),
            url,
            model: "fake".into(),
            api_key: None,
            max_completion_tokens: None,
            max_transient_retries: 0,
            retry_base_delay: Duration::from_millis(1),
        };
        let err = compat
            .chat_stream_inner(
                &[Message::User("write".into())],
                &[],
                ChatOptions::default(),
                ClosureSink(async |ev| {
                    events.push(ev);
                    true
                }),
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
                opaque_metadata: None,
            }]
        );
        assert_eq!(stream_reply.usage, Some((100, 25)));
    }

    #[tokio::test]
    async fn chat_stream_replays_two_calls_fixture_in_index_order() {
        let raw = include_str!("../../../fixtures/stream_two_calls.txt");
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
                    opaque_metadata: None,
                },
                ToolCall {
                    id: "MnyZ2RS9oxVadk0GIlKDYTe1uwIKygIM".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"README.md"}"#.into(),
                    opaque_metadata: None,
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
                    opaque_metadata: None,
                },
                ToolCall {
                    id: "c2".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"README.md"}"#.into(),
                    opaque_metadata: None,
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
                    opaque_metadata: None,
                },
                ToolCall {
                    id: "c2".into(),
                    name: String::new(),
                    arguments: "{}".into(),
                    opaque_metadata: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn chat_stream_stops_cleanly_when_sink_returns_false_on_tool_call() {
        let raw = include_str!("../../../fixtures/stream_two_calls.txt");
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

    #[tokio::test]
    async fn process_openai_sse_data_surfaces_mid_stream_errors() {
        let mut acc = OpenAiStreamAcc::default();
        let mut sink: Option<mpsc::Sender<StreamEvent>> = None;
        let err = process_openai_sse_data(
            "OpenAI",
            r#"{"error":{"message":"Rate limit exceeded","type":"rate_limit_error"}}"#,
            &mut acc,
            &mut sink,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                err,
                ProviderError::StreamApiError { ref kind, ref message, .. }
                    if kind == "rate_limit_error" && message.contains("Rate limit")
            ),
            "{err:?}"
        );
    }

    #[test]
    fn reasoning_models_omit_temperature_and_normal_models_forward_seed() {
        assert!(is_openai_reasoning_model("o1"));
        assert!(is_openai_reasoning_model("o3-mini"));
        assert!(is_openai_reasoning_model("o4-mini-high"));
        assert!(is_openai_reasoning_model("gpt-5"));
        assert!(!is_openai_reasoning_model("gpt-4.1"));
        assert!(!is_openai_reasoning_model("qwen2.5-coder:7b"));

        let msgs = [Message::User("hi".into())];
        let reasoning_req = serde_json::to_value(build_request_full(
            "o3-mini",
            &msgs,
            &[],
            ChatOptions {
                reasoning_effort: None,
                temperature: Some(0.7),
                seed: Some(1001),
                session_id: None,
            },
            WireRequestConfig {
                max_completion_tokens: None,
                send_session_id: false,
                send_reasoning_content: false,
                send_images: true,
            },
        ))
        .unwrap();
        assert!(
            reasoning_req.get("temperature").is_none(),
            "{reasoning_req}"
        );
        assert_eq!(reasoning_req["seed"], 1001);

        let normal_req = serde_json::to_value(build_request_full(
            "gpt-4.1",
            &msgs,
            &[],
            ChatOptions {
                reasoning_effort: None,
                temperature: Some(0.5),
                seed: Some(1002),
                session_id: Some("sess-ignored"),
            },
            WireRequestConfig {
                max_completion_tokens: None,
                send_session_id: false,
                send_reasoning_content: false,
                send_images: true,
            },
        ))
        .unwrap();
        assert_eq!(normal_req["temperature"], 0.5);
        assert_eq!(normal_req["seed"], 1002);
        assert!(
            normal_req.get("session_id").is_none(),
            "session_id must be omitted when send_session_id is false: {normal_req}"
        );

        let session_req = serde_json::to_value(build_request_full(
            "muse-glimmer-1.5-4bit",
            &msgs,
            &[],
            ChatOptions {
                reasoning_effort: None,
                temperature: Some(0.0),
                seed: None,
                session_id: Some("sess-kept"),
            },
            WireRequestConfig {
                max_completion_tokens: Some(4096),
                send_session_id: true,
                send_reasoning_content: true,
                send_images: true,
            },
        ))
        .unwrap();
        assert_eq!(session_req["session_id"], "sess-kept");
        assert_eq!(session_req["max_completion_tokens"], 4096);
    }

    #[test]
    fn reasoning_content_is_forwarded_for_compat_endpoints_and_omitted_for_official_openai() {
        assert!(crate::is_official_openai_host(
            "https://api.openai.com/v1/chat/completions"
        ));
        assert!(!crate::is_official_openai_host(
            "http://host.docker.internal:8080/v1/chat/completions"
        ));
        assert!(!crate::is_official_openai_host(
            "http://127.0.0.1:11434/v1/chat/completions"
        ));

        let msg = Message::Assistant {
            text: None,
            reasoning: Some("plan: inspect spec, then write pipeline".into()),
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "todo_write".into(),
                arguments: r#"{"todos":[]}"#.into(),
                opaque_metadata: None,
            }],
        };

        let compat = serde_json::to_value(to_wire(&msg, true)).unwrap();
        assert_eq!(
            compat["reasoning_content"],
            "plan: inspect spec, then write pipeline"
        );

        let official = serde_json::to_value(to_wire(&msg, false)).unwrap();
        assert!(
            official.get("reasoning_content").is_none(),
            "official OpenAI endpoint must not receive reasoning_content: {official}"
        );
    }

    #[tokio::test]
    async fn process_openai_sse_data_emits_reasoning_content_and_prefers_non_empty_reasoning() {
        let mut acc = OpenAiStreamAcc::default();
        let (tx, mut rx) = mpsc::channel(8);
        let mut sink = Some(tx);

        process_openai_sse_data(
            "OpenAI",
            r#"{"choices":[{"delta":{"reasoning_content":"step 1"}}]}"#,
            &mut acc,
            &mut sink,
        )
        .await
        .unwrap();
        // Proxies sending both fields (with empty `reasoning`) must not fail JSON parsing.
        process_openai_sse_data(
            "OpenAI",
            r#"{"choices":[{"delta":{"reasoning":"","reasoning_content":" step 2"}}]}"#,
            &mut acc,
            &mut sink,
        )
        .await
        .unwrap();
        drop(sink);

        let mut chunks = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let StreamEvent::Reasoning(r) = ev {
                chunks.push(r);
            }
        }
        assert_eq!(chunks, vec!["step 1", " step 2"]);
        assert_eq!(acc.reasoning, "step 1 step 2");
        assert_eq!(acc.progress().reasoning_bytes, "step 1 step 2".len());
    }

    #[tokio::test]
    async fn process_openai_sse_data_preserves_length_finish_reason_across_usage_chunk() {
        let mut acc = OpenAiStreamAcc::default();
        let mut sink: Option<mpsc::Sender<StreamEvent>> = None;

        process_openai_sse_data(
            "OpenAI",
            r#"{"choices":[{"delta":{"reasoning_content":"planning..."},"finish_reason":"length"}]}"#,
            &mut acc,
            &mut sink,
        )
        .await
        .unwrap();
        // Trailing usage chunk with empty choices or null finish_reason must not clear `"length"`.
        process_openai_sse_data(
            "OpenAI",
            r#"{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":16384}}"#,
            &mut acc,
            &mut sink,
        )
        .await
        .unwrap();
        process_openai_sse_data(
            "OpenAI",
            r#"{"choices":[{"delta":{},"finish_reason":null}]}"#,
            &mut acc,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(acc.finish_reason.as_deref(), Some("length"));
        assert_eq!(acc.reasoning, "planning...");
        assert!(acc.text.is_empty());
    }

    #[tokio::test]
    async fn chat_stream_retries_transient_http_and_pre_token_stream_drops_without_duplicating_output()
     {
        let pre_token_drop = ": keepalive\n\n";
        let ok_sse = "data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let (url, seen) = crate::testutil::fake_ollama_stream(vec![
            (
                502,
                "application/json",
                vec![b"{\"error\":\"bad gateway\"}".to_vec()],
            ),
            (
                429,
                "application/json",
                vec![b"{\"error\":\"rate limited\"}".to_vec()],
            ),
            (
                200,
                "text/event-stream",
                vec![pre_token_drop.as_bytes().to_vec()],
            ),
            (200, "text/event-stream", vec![ok_sse.as_bytes().to_vec()]),
        ])
        .await;

        let mut emitted = Vec::new();
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |ev| {
                emitted.push(ev);
                true
            },
        )
        .await
        .expect("transient 502/429/pre-token StreamDropped should recover");

        assert_eq!(reply.text.as_deref(), Some("recovered"));
        assert_eq!(emitted, vec![StreamEvent::Text("recovered".into())]);
        assert_eq!(seen.lock().unwrap().len(), 4);

        // Mid-stream drop AFTER emitting text must NOT retry (prevents duplicated output).
        let mid_drop = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
        let (url2, seen2) = crate::testutil::fake_ollama_stream(vec![
            (200, "text/event-stream", vec![mid_drop.as_bytes().to_vec()]),
            (200, "text/event-stream", vec![ok_sse.as_bytes().to_vec()]),
        ])
        .await;
        let mut emitted2 = Vec::new();
        let err = chat_stream(
            &reqwest::Client::new(),
            &url2,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |ev| {
                emitted2.push(ev);
                true
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err, ProviderError::StreamDropped { .. }));
        assert_eq!(emitted2, vec![StreamEvent::Text("partial".into())]);
        assert_eq!(seen2.lock().unwrap().len(), 1);

        // Mid-stream 502 after reasoning-only deltas (zero text/tool calls) MUST retry.
        let reasoning_then_502 = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking hard\"}}]}\n\n",
            "data: {\"error\":{\"code\":502,\"message\":\"Network connection lost.\"}}\n\n",
        );
        let (url3, seen3) = crate::testutil::fake_ollama_stream(vec![
            (
                200,
                "text/event-stream",
                vec![reasoning_then_502.as_bytes().to_vec()],
            ),
            (200, "text/event-stream", vec![ok_sse.as_bytes().to_vec()]),
        ])
        .await;
        let reply3 = chat_stream(
            &reqwest::Client::new(),
            &url3,
            "fake",
            &[Message::User("hi".into())],
            &[],
            async |_| true,
        )
        .await
        .expect("mid-reasoning 502 with zero text/tool calls should retry and recover");
        assert_eq!(reply3.text.as_deref(), Some("recovered"));
        assert_eq!(seen3.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn chat_stream_does_not_retry_non_transient_client_errors() {
        let (url, seen) = crate::testutil::fake_ollama_stream(vec![(
            401,
            "application/json",
            vec![b"{\"error\":\"unauthorized\"}".to_vec()],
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
        .unwrap_err();
        assert!(matches!(err, ProviderError::HttpStatus { status: 401, .. }));
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn chat_stream_retries_transient_stream_api_error_numeric_code_and_caps_exhaustion() {
        // Proxy sending `"type": null` must still fall back to numeric `"code": 502`.
        let transient_err =
            "data: {\"error\":{\"type\":null,\"code\":502,\"message\":\"upstream error\"}}\n\n";
        let ok_sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let (url, seen) = crate::testutil::fake_ollama_stream(vec![
            (
                200,
                "text/event-stream",
                vec![transient_err.as_bytes().to_vec()],
            ),
            (200, "text/event-stream", vec![ok_sse.as_bytes().to_vec()]),
        ])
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
        .expect("pre-token 502 error with null type should retry");
        assert_eq!(reply.text.as_deref(), Some("ok"));
        assert_eq!(seen.lock().unwrap().len(), 2);

        // Retry-After parsing and capping at MAX_RETRY_DELAY.
        let mut hdrs = reqwest::header::HeaderMap::new();
        hdrs.insert(reqwest::header::RETRY_AFTER, "5".parse().unwrap());
        assert_eq!(parse_retry_after(&hdrs), Some(Duration::from_secs(5)));
        hdrs.insert(reqwest::header::RETRY_AFTER, "999".parse().unwrap());
        assert_eq!(parse_retry_after(&hdrs), Some(MAX_RETRY_DELAY));
        hdrs.insert(reqwest::header::RETRY_AFTER, "not-a-num".parse().unwrap());
        assert_eq!(parse_retry_after(&hdrs), None);

        // Exhaustion runs exactly `max_transient_retries + 1` attempts.
        let (url_ex, seen_ex) = crate::testutil::fake_ollama_stream(vec![
            (503, "application/json", vec![b"busy".to_vec()]),
            (503, "application/json", vec![b"busy".to_vec()]),
            (503, "application/json", vec![b"busy".to_vec()]),
        ])
        .await;
        let compat = OpenAiCompatClient {
            profile: crate::ollama::PROFILE,
            client: reqwest::Client::new(),
            url: url_ex,
            model: "fake".into(),
            api_key: None,
            max_completion_tokens: None,
            max_transient_retries: 2,
            retry_base_delay: Duration::from_millis(1),
        };
        let err = compat
            .chat_stream_inner(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                ClosureSink(async |_| true),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::HttpStatus { status: 503, .. }));
        assert_eq!(seen_ex.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn chat_stream_parses_openrouter_cost_and_cached_tokens() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2492,\"completion_tokens\":209,\"prompt_tokens_details\":{\"cached_tokens\":256},\"cost\":0.000230784,\"cost_details\":{\"upstream_inference_cost\":0.00021}}}\n\n",
            "data: [DONE]\n\n",
        );
        let (url, _) =
            crate::testutil::fake_ollama_stream(vec![(200, "text/event-stream", vec![sse.into()])])
                .await;
        let reply = chat_stream(
            &reqwest::Client::new(),
            &url,
            "deepseek/deepseek-v4.1-flash-1214",
            &[Message::User("hi".into())],
            &[],
            async |_| true,
        )
        .await
        .expect("stream should succeed");
        assert_eq!(reply.usage, Some((2492, 209)));
        assert_eq!(reply.cached_tokens, Some(256));
        assert!((reply.cost_usd.unwrap() - 0.000230784).abs() < 1e-12);

        // BYOK OpenRouter response with zero top-level fee falls back to upstream_inference_cost.
        let byok_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":10,\"cost\":0.0,\"cost_details\":{\"upstream_inference_cost\":0.0042}}}\n\n",
            "data: [DONE]\n\n",
        );
        let (byok_url, _) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![byok_sse.into()],
        )])
        .await;
        let byok_reply = chat_stream(
            &reqwest::Client::new(),
            &byok_url,
            "deepseek/deepseek-v4.1-flash-1214",
            &[Message::User("hi".into())],
            &[],
            async |_| true,
        )
        .await
        .expect("byok stream should succeed");
        assert_eq!(byok_reply.cached_tokens, None);
        assert!((byok_reply.cost_usd.unwrap() - 0.0042).abs() < 1e-12);
    }

    #[test]
    fn build_wire_messages_attaches_tool_images_as_user_image_url() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&16u32.to_be_bytes());
        png.extend_from_slice(&16u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        let encoded = capy_core::media::encode_image_tool_result("swatch.png", "image/png", &png);

        let msgs = vec![
            Message::User("check image".into()),
            Message::Assistant {
                text: None,
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"swatch.png"}"#.into(),
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: encoded,
                is_error: false,
            },
        ];

        let wire = serde_json::to_value(build_wire_messages(&msgs, true, true)).unwrap();
        let arr = wire.as_array().unwrap();
        assert_eq!(arr.len(), 4);
        assert_eq!(arr[2]["role"], "tool");
        assert!(arr[2]["content"].as_str().unwrap().contains("swatch.png"));
        assert_eq!(arr[3]["role"], "user");
        let parts = arr[3]["content"].as_array().unwrap();
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        assert!(
            parts[1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );

        // Text-only fallback omits the synthetic user image message.
        let fallback = serde_json::to_value(build_wire_messages(&msgs, true, false)).unwrap();
        let farr = fallback.as_array().unwrap();
        assert_eq!(farr.len(), 3);
        assert!(
            farr[2]["content"]
                .as_str()
                .unwrap()
                .contains("does not support vision")
        );

        // Following User message merges into the same user turn instead of emitting two user messages.
        let mut with_followup = msgs.clone();
        with_followup.push(Message::User("now verify the colors".into()));
        let merged = serde_json::to_value(build_wire_messages(&with_followup, true, true)).unwrap();
        let marr = merged.as_array().unwrap();
        assert_eq!(marr.len(), 4);
        assert_eq!(marr[3]["role"], "user");
        let mparts = marr[3]["content"].as_array().unwrap();
        assert_eq!(mparts.len(), 3);
        assert_eq!(mparts[1]["type"], "image_url");
        assert_eq!(mparts[2]["type"], "text");
        assert_eq!(mparts[2]["text"], "now verify the colors");
    }

    #[tokio::test]
    async fn chat_stream_retries_without_images_when_model_rejects_vision() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&16u32.to_be_bytes());
        png.extend_from_slice(&16u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        let encoded = capy_core::media::encode_image_tool_result("swatch.png", "image/png", &png);

        let ok_sse = "data: {\"choices\":[{\"delta\":{\"content\":\"no vision\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let msgs = vec![
            Message::User("check".into()),
            Message::Assistant {
                text: None,
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"swatch.png"}"#.into(),
                    opaque_metadata: None,
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: encoded,
                is_error: false,
            },
        ];

        for (status, body) in [
            (
                400,
                r#"{"error":{"message":"image_url is not supported by this model"}}"#,
            ),
            (
                404,
                r#"{"error":{"message":"No endpoints found that support image input"}}"#,
            ),
        ] {
            let (url, seen) = crate::testutil::fake_ollama_stream(vec![
                (status, "application/json", vec![body.into()]),
                (200, "text/event-stream", vec![ok_sse.into()]),
            ])
            .await;

            let reply = chat_stream(
                &reqwest::Client::new(),
                &url,
                "text-only",
                &msgs,
                &[],
                async |_| true,
            )
            .await
            .expect("should fall back to text-only tool result");
            assert_eq!(reply.text.as_deref(), Some("no vision"));
            let reqs = seen.lock().unwrap();
            assert_eq!(reqs.len(), 2);
            assert!(reqs[0].to_string().contains("image_url"));
            assert!(!reqs[1].to_string().contains("image_url"));
        }
    }
}
