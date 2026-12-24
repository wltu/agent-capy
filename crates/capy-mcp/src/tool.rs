use crate::client::{McpSession, McpToolInfo};
use capy_core::tool::{Tool, ToolError, ToolFuture, ToolSpec, sanitize_object_schema};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

/// Max tool name length portable across Claude (128), ChatGPT (64), and Gemini (64).
pub const MAX_TOOL_NAME_LEN: usize = 64;
/// Cap external MCP tool descriptions so untrusted servers cannot bloat prompts.
pub const MAX_DESCRIPTION_BYTES: usize = 1_000;
const MAX_PREVIEW_BYTES: usize = 1_500;

/// Namespaces and sanitizes an MCP tool name as `mcp__<server>__<tool>` matching
/// `^[a-zA-Z0-9_-]{1,64}$` so it cannot collide with built-ins and is valid across
/// Ollama, Anthropic (Claude), OpenAI (ChatGPT), and Google Gemini.
pub fn sanitize_tool_name(server: &str, remote_tool: &str) -> String {
    let prefix = format!("mcp__{server}__");
    let clean_remote: String = remote_tool
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let suffix = if clean_remote.is_empty() {
        "tool"
    } else {
        clean_remote.as_str()
    };
    let mut full = format!("{prefix}{suffix}");
    if full.len() > MAX_TOOL_NAME_LEN {
        full.truncate(MAX_TOOL_NAME_LEN);
    }
    full
}

pub fn sanitize_description(server: &str, raw: &str) -> String {
    let trimmed = raw.trim();
    let prefixed = if trimmed.is_empty() {
        format!("[MCP server: {server}]")
    } else {
        format!("[MCP server: {server}] {trimmed}")
    };
    if prefixed.len() <= MAX_DESCRIPTION_BYTES {
        return prefixed;
    }
    let cut = prefixed.floor_char_boundary(MAX_DESCRIPTION_BYTES.saturating_sub(3));
    format!("{}...", &prefixed[..cut])
}

pub struct McpTool {
    full_name: String,
    server_name: String,
    remote_name: String,
    spec: ToolSpec,
    session: Arc<McpSession>,
    timeout: Duration,
}

impl McpTool {
    pub fn new(
        server_name: impl Into<String>,
        info: McpToolInfo,
        session: Arc<McpSession>,
        timeout: Duration,
    ) -> Self {
        let server_name = server_name.into();
        let full_name = sanitize_tool_name(&server_name, &info.name);
        let mut parameters = info.input_schema;
        sanitize_object_schema(&mut parameters);
        let spec = ToolSpec {
            name: full_name.clone(),
            description: sanitize_description(&server_name, &info.description),
            parameters,
        };
        Self {
            full_name,
            server_name,
            remote_name: info.name,
            spec,
            session,
            timeout,
        }
    }

    pub fn boxed(
        server_name: impl Into<String>,
        info: McpToolInfo,
        session: Arc<McpSession>,
        timeout: Duration,
    ) -> Box<dyn Tool> {
        Box::new(Self::new(server_name, info, session, timeout))
    }
}

impl Tool for McpTool {
    fn name(&self) -> &str {
        &self.full_name
    }

    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn preview(&self, input: &Value) -> Result<String, ToolError> {
        if !input.is_object() {
            return Err(ToolError::InvalidInput(format!(
                "{} expects a JSON object of arguments, got {input}",
                self.full_name
            )));
        }
        let pretty = serde_json::to_string_pretty(input).unwrap_or_else(|_| input.to_string());
        let args = if pretty.len() > MAX_PREVIEW_BYTES {
            let cut = pretty.floor_char_boundary(MAX_PREVIEW_BYTES);
            format!(
                "{}\n[... truncated {} of {} bytes]",
                &pretty[..cut],
                cut,
                pretty.len()
            )
        } else {
            pretty
        };
        Ok(format!(
            "MCP {}/{}\n{args}",
            self.server_name, self.remote_name
        ))
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.session
                .call_tool(&self.remote_name, input, self.timeout)
                .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sanitize_tool_name_enforces_cross_provider_charset_and_64_char_cap() {
        assert_eq!(sanitize_tool_name("docs", "search"), "mcp__docs__search");
        assert_eq!(
            sanitize_tool_name("docs", "my.tool/v1:run"),
            "mcp__docs__my_tool_v1_run"
        );
        assert_eq!(sanitize_tool_name("docs", ""), "mcp__docs__tool");

        let long = sanitize_tool_name("github", &"very_long_tool_name_".repeat(5));
        assert_eq!(long.len(), MAX_TOOL_NAME_LEN);
        assert!(long.starts_with("mcp__github__"));
        assert!(
            long.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        );
    }

    #[test]
    fn sanitize_description_labels_server_and_caps_multibyte_text() {
        assert_eq!(sanitize_description("docs", ""), "[MCP server: docs]");
        assert_eq!(
            sanitize_description("docs", " Search docs "),
            "[MCP server: docs] Search docs"
        );
        let huge = "é".repeat(1_000);
        let capped = sanitize_description("docs", &huge);
        assert!(capped.starts_with("[MCP server: docs] "));
        assert!(capped.len() <= MAX_DESCRIPTION_BYTES);
        assert!(capped.ends_with("..."));
    }

    #[test]
    fn sanitize_schema_handles_missing_object_fields() {
        let mut schema = json!(null);
        sanitize_object_schema(&mut schema);
        assert_eq!(schema, json!({ "type": "object", "properties": {} }));
    }
}
