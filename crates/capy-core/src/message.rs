use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", content = "content", rename_all = "snake_case")]
pub enum Message {
    System(String),
    User(String),
    Assistant {
        text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
    ToolResult {
        call_id: String,
        content: String,
        is_error: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // still JSON text: parsed when the tool runs
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opaque_metadata: Option<Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase4_tool_call_json_without_opaque_metadata_deserializes() {
        let legacy = r#"{"id":"c1","name":"read_file","arguments":"{\"path\":\"a.rs\"}"}"#;
        let parsed: ToolCall = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.id, "c1");
        assert_eq!(parsed.name, "read_file");
        assert_eq!(parsed.arguments, r#"{"path":"a.rs"}"#);
        assert_eq!(parsed.opaque_metadata, None);

        let reserialized = serde_json::to_value(&parsed).unwrap();
        assert!(reserialized.get("opaque_metadata").is_none());
    }

    #[test]
    fn assistant_message_reasoning_is_backward_compatible_and_round_trips() {
        let legacy = r#"{"role":"assistant","content":{"text":"hi","tool_calls":[]}}"#;
        let parsed: Message = serde_json::from_str(legacy).unwrap();
        assert_eq!(
            parsed,
            Message::Assistant {
                text: Some("hi".into()),
                reasoning: None,
                tool_calls: Vec::new(),
            }
        );
        let legacy_out = serde_json::to_value(&parsed).unwrap();
        assert!(legacy_out["content"].get("reasoning").is_none());

        let with_reasoning = Message::Assistant {
            text: None,
            reasoning: Some("think step".into()),
            tool_calls: Vec::new(),
        };
        let encoded = serde_json::to_string(&with_reasoning).unwrap();
        assert!(encoded.contains("think step"), "{encoded}");
        let decoded: Message = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, with_reasoning);
    }
}
