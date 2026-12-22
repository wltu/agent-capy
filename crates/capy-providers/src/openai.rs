use crate::openai_compat::{CompatProfile, OpenAiCompatClient};
use capy_core::message::Message;
use capy_core::provider::{ChatFuture, ChatOptions, Provider, ProviderError, StreamEvent};
use capy_core::tool::ToolSpec;
use tokio::sync::mpsc;

pub const DEFAULT_ENDPOINT: &str = "https://api.openai.com/v1";
pub const API_KEY_ENV: &str = "OPENAI_API_KEY";

const PROFILE: CompatProfile = CompatProfile {
    id: "openai",
    display_name: "OpenAI",
    unreachable_hint: " Check your network connection and API endpoint.",
    status_hint,
};

fn status_hint(status: reqwest::StatusCode) -> &'static str {
    use reqwest::StatusCode;
    match status {
        StatusCode::UNAUTHORIZED => "\nhint: check that OPENAI_API_KEY is valid and exported",
        StatusCode::FORBIDDEN => {
            "\nhint: your OPENAI_API_KEY lacks permission for this model or endpoint"
        }
        StatusCode::NOT_FOUND => "\nhint: check the OpenAI model name (--model) and endpoint",
        StatusCode::TOO_MANY_REQUESTS => {
            "\nhint: OpenAI rate limit or quota reached; wait briefly or check billing"
        }
        s if s.is_server_error() => "\nhint: OpenAI server error; try again shortly",
        _ => "",
    }
}

pub fn api_key_from_env() -> Result<String, ProviderError> {
    crate::api_key_from_value(API_KEY_ENV, std::env::var(API_KEY_ENV).ok())
}

#[derive(Debug)]
pub struct OpenAiProvider(OpenAiCompatClient);

impl OpenAiProvider {
    pub fn new(
        endpoint: &str,
        model: impl Into<String>,
        api_key: impl Into<String>,
        max_completion_tokens: Option<u32>,
    ) -> Self {
        let url = format!("{}/chat/completions", endpoint.trim_end_matches('/'));
        Self::with_url(url, model, api_key, max_completion_tokens)
    }

    pub fn with_url(
        url: impl Into<String>,
        model: impl Into<String>,
        api_key: impl Into<String>,
        max_completion_tokens: Option<u32>,
    ) -> Self {
        Self(OpenAiCompatClient::new(
            PROFILE,
            url,
            model,
            Some(api_key.into()),
            max_completion_tokens,
        ))
    }

    pub fn from_env(
        endpoint: &str,
        model: impl Into<String>,
        max_completion_tokens: Option<u32>,
    ) -> Result<Self, ProviderError> {
        let api_key = api_key_from_env()?;
        Ok(Self::new(endpoint, model, api_key, max_completion_tokens))
    }
}

impl Provider for OpenAiProvider {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn model(&self) -> &str {
        self.0.model()
    }

    fn endpoint_display(&self) -> &str {
        self.0.endpoint_display()
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        self.0.chat_stream(messages, tools, options, sink)
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> serde_json::Value {
        self.0.dry_run_request(messages, tools)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ollama::OllamaProvider;

    #[test]
    fn openai_debug_redacts_api_key_and_validates_env_value() {
        let secret = "sk-proj-super-secret-openai-key";
        let openai = OpenAiProvider::new(DEFAULT_ENDPOINT, "gpt-4o", secret, Some(4096));
        let dbg = format!("{openai:?}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
        assert!(!dbg.contains(secret), "secret leaked: {dbg}");
        assert_eq!(openai.name(), "openai");
        assert_eq!(
            openai.endpoint_display(),
            "https://api.openai.com/v1/chat/completions"
        );

        let dry = openai.dry_run_request(&[Message::User("hi".into())], &[]);
        assert_eq!(dry["max_completion_tokens"], 4096);

        assert!(matches!(
            crate::api_key_from_value(API_KEY_ENV, None),
            Err(ProviderError::MissingApiKey {
                env_var: "OPENAI_API_KEY"
            })
        ));
        assert!(matches!(
            crate::api_key_from_value(API_KEY_ENV, Some("  ".into())),
            Err(ProviderError::MissingApiKey {
                env_var: "OPENAI_API_KEY"
            })
        ));
        assert_eq!(
            crate::api_key_from_value(API_KEY_ENV, Some(" sk-test\n".into())).unwrap(),
            "sk-test"
        );
    }

    #[tokio::test]
    async fn openai_sends_bearer_auth_and_ollama_omits_it() {
        let raw = include_str!("../../../fixtures/stream_plain.txt");
        let (base_url, captured) = crate::testutil::fake_http_stream(vec![
            (200, "text/event-stream", vec![raw.as_bytes().to_vec()]),
            (200, "text/event-stream", vec![raw.as_bytes().to_vec()]),
        ])
        .await;

        let openai = OpenAiProvider::new(&base_url, "gpt-4o", "sk-openai-test", Some(2048));
        let reply = openai
            .chat_stream(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap();
        assert!(reply.text.is_some());

        let ollama = OllamaProvider::new(&base_url, "qwen3:8b");
        let _ = ollama
            .chat_stream(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].target, "/chat/completions");
        assert_eq!(
            reqs[0].headers.get("authorization").map(String::as_str),
            Some("Bearer sk-openai-test")
        );
        assert_eq!(reqs[0].body["max_completion_tokens"], 2048);
        assert!(!reqs[1].headers.contains_key("authorization"));
        assert!(reqs[1].body.get("max_completion_tokens").is_none());
    }
}
