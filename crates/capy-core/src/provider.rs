use crate::message::{Message, ToolCall};
use crate::tool::ToolSpec;
use std::future::Future;
use std::pin::Pin;
use tokio::sync::mpsc;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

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
    #[error("couldn't reach {provider} at {url}.{hint}")]
    Unreachable {
        provider: &'static str,
        url: String,
        hint: &'static str,
        #[source]
        source: BoxError,
    },
    #[error("model call failed ({status}): {snippet}{hint}")]
    HttpStatus {
        status: u16,
        snippet: String,
        hint: &'static str,
    },
    #[error("stream error reading {provider}'s response after {progress}")]
    StreamRead {
        provider: &'static str,
        progress: StreamProgress,
        #[source]
        source: BoxError,
    },
    #[error("invalid UTF-8 in SSE stream after {progress}")]
    InvalidUtf8 {
        progress: StreamProgress,
        #[source]
        source: std::str::Utf8Error,
    },
    #[error("{provider} sent an SSE chunk capy can't parse (after {progress}): {snippet}")]
    ParseChunk {
        provider: &'static str,
        progress: StreamProgress,
        snippet: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("{provider} returned an error mid-stream ({kind}): {message} (after {progress})")]
    StreamApiError {
        provider: &'static str,
        kind: String,
        message: String,
        progress: StreamProgress,
    },
    #[error("stream ended unexpectedly before completion (received {progress})")]
    StreamDropped { progress: StreamProgress },
    #[error(
        "missing {env_var} environment variable; export {env_var} in your shell \
         (never put API keys in config.toml)"
    )]
    MissingApiKey { env_var: &'static str },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RequestTiming {
    pub prompt_tokens: u32,
    pub ttft_ms: u64,
    pub total_ms: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reply {
    pub text: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<(u32, u32)>, // (prompt, completion)
    pub timing: Option<RequestTiming>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Text(String),
    Reasoning(String),
    ToolCallStarted { id: String, name: String },
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ChatOptions<'a> {
    pub reasoning_effort: Option<&'a str>,
    pub temperature: Option<f32>,
    pub seed: Option<u32>,
}

pub type ChatFuture<'a> = Pin<Box<dyn Future<Output = Result<Reply, ProviderError>> + Send + 'a>>;

pub trait Provider: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    fn endpoint_display(&self) -> &str;
    fn chat_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a>;
    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> serde_json::Value;
}
