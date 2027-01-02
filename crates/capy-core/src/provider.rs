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
    /// Server-measured decode duration in milliseconds when reported by the backend
    /// (falls back to `total_ms.saturating_sub(ttft_ms)` when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<u64>,
}

impl RequestTiming {
    /// Decode duration in milliseconds, preferring server-reported `decode_ms` over
    /// client-measured `total_ms - ttft_ms`.
    pub fn effective_decode_ms(&self) -> u64 {
        self.decode_ms
            .unwrap_or_else(|| self.total_ms.saturating_sub(self.ttft_ms))
    }

    /// Compute decode throughput in tokens/sec for `completion_tokens`.
    pub fn decode_tok_s(&self, completion_tokens: u32) -> Option<f64> {
        decode_tok_s(completion_tokens, self.effective_decode_ms())
    }
}

/// Compute decode throughput (tokens/second) from completion tokens and decode duration in ms.
///
/// Uses `(completion_tokens - 1) / (decode_ms / 1000)` when `completion_tokens > 1` so the first
/// token (counted in TTFT / prefill) is excluded, matching standard inference benchmarks.
pub fn decode_tok_s(completion_tokens: u32, decode_ms: u64) -> Option<f64> {
    if completion_tokens == 0 || decode_ms == 0 {
        return None;
    }
    let tokens = if completion_tokens > 1 {
        f64::from(completion_tokens - 1)
    } else {
        1.0
    };
    let rate = tokens / (decode_ms as f64 / 1000.0);
    rate.is_finite().then_some(rate)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reply {
    pub text: Option<String>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<(u32, u32)>, // (prompt, completion)
    /// Prompt tokens served from the provider's prompt/prefix cache, when reported.
    pub cached_tokens: Option<u32>,
    /// Provider-reported request cost in USD (e.g. OpenRouter `usage.cost`), when reported.
    pub cost_usd: Option<f64>,
    pub timing: Option<RequestTiming>,
    /// True when the provider stopped generation because the output token limit was hit
    /// (e.g. OpenAI `"length"`, Anthropic `"max_tokens"`, Gemini `"MAX_TOKENS"`).
    pub truncated: bool,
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
    pub session_id: Option<&'a str>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_tok_s_prefers_server_decode_ms_and_handles_edges() {
        assert_eq!(decode_tok_s(0, 1000), None);
        assert_eq!(decode_tok_s(10, 0), None);
        let rate = decode_tok_s(51, 1000).unwrap();
        assert!((rate - 50.0).abs() < 1e-6);

        let timing_server = RequestTiming {
            prompt_tokens: 100,
            ttft_ms: 200,
            total_ms: 1400,
            decode_ms: Some(1000),
        };
        assert_eq!(timing_server.effective_decode_ms(), 1000);
        assert!((timing_server.decode_tok_s(51).unwrap() - 50.0).abs() < 1e-6);

        let timing_client = RequestTiming {
            prompt_tokens: 100,
            ttft_ms: 200,
            total_ms: 1200,
            decode_ms: None,
        };
        assert_eq!(timing_client.effective_decode_ms(), 1000);
        assert!((timing_client.decode_tok_s(51).unwrap() - 50.0).abs() < 1e-6);
    }
}
