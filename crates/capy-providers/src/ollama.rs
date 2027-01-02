use crate::openai_compat::{CompatProfile, OpenAiCompatClient};
use capy_core::message::Message;
use capy_core::provider::{ChatFuture, ChatOptions, Provider, StreamEvent};
use capy_core::tool::ToolSpec;
use tokio::sync::mpsc;

pub(crate) const PROFILE: CompatProfile = CompatProfile {
    id: "ollama",
    display_name: "Ollama",
    unreachable_hint: " Is `ollama serve` running?",
    status_hint,
    send_session_id: false,
    retry_transient: false,
    supports_images: true,
};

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

#[derive(Debug)]
pub struct OllamaProvider(OpenAiCompatClient);

impl OllamaProvider {
    pub fn new(endpoint: &str, model: impl Into<String>) -> Self {
        let url = format!("{}/chat/completions", endpoint.trim_end_matches('/'));
        Self::with_url(url, model)
    }

    pub fn with_url(url: impl Into<String>, model: impl Into<String>) -> Self {
        Self(OpenAiCompatClient::new(PROFILE, url, model, None, None))
    }
}

impl Provider for OllamaProvider {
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

    #[tokio::test]
    async fn ollama_provider_works_behind_dyn_provider() {
        let raw = include_str!("../../../fixtures/stream_plain.txt");
        let (url, seen_reqs) = crate::testutil::fake_ollama_stream(vec![(
            200,
            "text/event-stream",
            vec![raw.as_bytes().to_vec()],
        )])
        .await;

        let normalized = OllamaProvider::new("http://localhost:11434/v1/", "qwen3:8b");
        assert_eq!(
            normalized.endpoint_display(),
            "http://localhost:11434/v1/chat/completions"
        );

        let concrete = OllamaProvider::with_url(url.clone(), "fake-model");
        let provider: &dyn Provider = &concrete;
        assert_eq!(provider.name(), "ollama");
        assert_eq!(provider.model(), "fake-model");
        assert_eq!(provider.endpoint_display(), url);

        let dry = provider.dry_run_request(&[Message::User("hi".into())], &[]);
        assert_eq!(dry["model"], "fake-model");
        assert_eq!(dry["messages"][0]["content"], "hi");
        assert!(dry.get("max_completion_tokens").is_none());

        let msgs = [Message::User("hi".into())];
        let (tx, mut rx) = mpsc::channel(32);
        let (reply, events) = tokio::join!(
            provider.chat_stream(
                &msgs,
                &[],
                ChatOptions {
                    reasoning_effort: Some("low"),
                    temperature: Some(0.0),
                    seed: None,
                    session_id: None,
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
        let reply = reply.unwrap();
        assert!(reply.text.as_deref().is_some_and(|t| !t.is_empty()));
        assert!(!events.is_empty());
        assert_eq!(seen_reqs.lock().unwrap()[0]["reasoning_effort"], "low");
        assert_eq!(seen_reqs.lock().unwrap()[0]["temperature"], 0.0);

        // None sink succeeds without emitting events (used by Stage 2 compaction).
        let silent = provider
            .chat_stream(
                &[Message::User("hi".into())],
                &[],
                ChatOptions::default(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(silent.text, reply.text);
        assert!(seen_reqs.lock().unwrap()[1].get("temperature").is_none());
    }
}
