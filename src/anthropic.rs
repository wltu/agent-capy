#![allow(dead_code)] // wired into main.rs in 5.5

use crate::message::{Message, ToolCall};
use crate::provider::{ProviderError, Reply};
use crate::tools::ToolSpec;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt;

pub const DEFAULT_ENDPOINT: &str = "https://api.anthropic.com/v1";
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
            client: reqwest::Client::new(),
            url: url.into(),
            model: model.into(),
            api_key: api_key.into(),
            max_tokens,
        }
    }

    pub fn from_env(
        endpoint: &str,
        model: impl Into<String>,
        max_tokens: u32,
    ) -> Result<Self, ProviderError> {
        let api_key = api_key_from_env()?;
        Ok(Self::new(endpoint, model, api_key, max_tokens))
    }

    pub async fn chat_once(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
    ) -> Result<Reply, ProviderError> {
        let payload = build_request(&self.model, self.max_tokens, messages, tools, false);
        let response = send_request(&self.client, &self.url, &self.api_key, &payload).await?;
        let body = response
            .text()
            .await
            .map_err(|source| ProviderError::StreamRead {
                provider: PROVIDER_DISPLAY_NAME,
                progress: crate::provider::StreamProgress {
                    text_bytes: 0,
                    reasoning_bytes: 0,
                    tool_calls: 0,
                },
                source: Box::new(source),
            })?;
        parse_response(&body)
    }
}

pub fn api_key_from_env() -> Result<String, ProviderError> {
    api_key_from_value(std::env::var(API_KEY_ENV).ok())
}

fn api_key_from_value(val: Option<String>) -> Result<String, ProviderError> {
    match val {
        Some(key) if !key.trim().is_empty() => Ok(key.trim().to_string()),
        _ => Err(ProviderError::MissingApiKey {
            env_var: API_KEY_ENV,
        }),
    }
}

pub(crate) async fn send_request(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    payload: &AnthropicRequest<'_>,
) -> Result<reqwest::Response, ProviderError> {
    let response = client
        .post(url)
        .header("x-api-key", api_key)
        .header("anthropic-version", ANTHROPIC_VERSION)
        .json(payload)
        .send()
        .await
        .map_err(|source| ProviderError::Unreachable {
            provider: PROVIDER_DISPLAY_NAME,
            url: url.to_string(),
            hint: UNREACHABLE_HINT,
            source: Box::new(source),
        })?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(ProviderError::HttpStatus {
            status: status.as_u16(),
            snippet: snippet(&body),
            hint: status_hint(status.as_u16()),
        });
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
        content: String,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        is_error: bool,
    },
}

fn parse_tool_input_object(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(map)) => Value::Object(map),
        _ => json!({}),
    }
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
            Message::Assistant { text, tool_calls } => {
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
                        input: parse_tool_input_object(&tc.arguments),
                    });
                }
                push_blocks(&mut wire_messages, "assistant", blocks);
            }
            Message::ToolResult {
                call_id,
                content,
                is_error,
            } => {
                push_blocks(
                    &mut wire_messages,
                    "user",
                    vec![ContentBlock::ToolResult {
                        tool_use_id: call_id.clone(),
                        content: content.clone(),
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
        stream,
    }
}

#[derive(Debug, Deserialize)]
struct MessageResponse {
    #[serde(default)]
    content: Vec<ResponseBlock>,
    usage: Option<ResponseUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct ResponseUsage {
    input_tokens: u32,
    output_tokens: u32,
}

fn parse_response(body: &str) -> Result<Reply, ProviderError> {
    let parsed: MessageResponse =
        serde_json::from_str(body).map_err(|source| ProviderError::ParseChunk {
            provider: PROVIDER_DISPLAY_NAME,
            progress: crate::provider::StreamProgress {
                text_bytes: 0,
                reasoning_bytes: 0,
                tool_calls: 0,
            },
            snippet: snippet(body),
            source,
        })?;
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for block in parsed.content {
        match block {
            ResponseBlock::Text { text: t } => text.push_str(&t),
            ResponseBlock::ToolUse { id, name, input } => {
                let arguments = match input {
                    Value::Null => "{}".to_string(),
                    other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
                };
                tool_calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
            ResponseBlock::Other => {}
        }
    }
    Ok(Reply {
        text: (!text.is_empty()).then_some(text),
        tool_calls,
        usage: parsed.usage.map(|u| (u.input_tokens, u.output_tokens)),
    })
}

const SNIPPET_LIMIT: usize = 200;

pub(crate) fn snippet(body: &str) -> String {
    let body = body.trim();
    if body.len() <= SNIPPET_LIMIT {
        return body.to_string();
    }
    let cut = body.floor_char_boundary(SNIPPET_LIMIT);
    format!("{}… [first {cut} of {} bytes]", &body[..cut], body.len())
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
        let provider = AnthropicProvider::new(DEFAULT_ENDPOINT, "claude-sonnet-4-6", secret, 4096);
        let debug = format!("{provider:?}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
        assert!(!debug.contains(secret), "secret leaked in Debug: {debug}");
        assert!(debug.contains("https://api.anthropic.com/v1/messages"));
    }

    #[test]
    fn api_key_validation_rejects_missing_or_blank() {
        assert!(matches!(
            api_key_from_value(None),
            Err(ProviderError::MissingApiKey {
                env_var: "ANTHROPIC_API_KEY"
            })
        ));
        assert!(matches!(
            api_key_from_value(Some("   \t ".into())),
            Err(ProviderError::MissingApiKey {
                env_var: "ANTHROPIC_API_KEY"
            })
        ));
        assert_eq!(
            api_key_from_value(Some("  sk-ant-ok \n".into())).unwrap(),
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
        ))
        .unwrap();

        assert_eq!(req["model"], "claude-sonnet-4-6");
        assert_eq!(req["max_tokens"], 4096);
        assert_eq!(req["stream"], true);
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
                text: Some("".into()), // empty text block must be omitted!
                tool_calls: vec![
                    ToolCall {
                        id: "toolu_1".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"a.rs"}"#.into(),
                    },
                    ToolCall {
                        id: "toolu_2".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"b.rs"}"#.into(),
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

        let req = serde_json::to_value(build_request("claude-sonnet-4-6", 4096, &msgs, &[], false))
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
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "echo".into(),
                    arguments: "{oops".into(), // malformed JSON falls back to {}
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                content: "error: bad json".into(),
                is_error: true,
            },
            Message::User("try again".into()),
        ];

        let req = serde_json::to_value(build_request("claude-sonnet-4-6", 2048, &msgs, &[], true))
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
    fn parses_non_streaming_response_with_text_and_tool_use() {
        let body = json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [
                { "type": "thinking", "thinking": "hmm", "signature": "sig" },
                { "type": "text", "text": "Checking Cargo.toml." },
                { "type": "tool_use", "id": "toolu_1", "name": "read_file", "input": { "path": "Cargo.toml" } }
            ],
            "usage": { "input_tokens": 120, "output_tokens": 45 }
        })
        .to_string();

        let reply = parse_response(&body).unwrap();
        assert_eq!(reply.text.as_deref(), Some("Checking Cargo.toml."));
        assert_eq!(reply.usage, Some((120, 45)));
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].id, "toolu_1");
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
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
}
