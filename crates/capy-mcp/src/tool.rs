use crate::client::{McpSession, McpToolInfo};
use capy_core::tool::{
    MAX_EXTERNAL_DESCRIPTION_BYTES, MAX_EXTERNAL_TOOL_NAME_LEN, Tool, ToolError, ToolFuture,
    ToolSpec, format_json_tool_preview, sanitize_external_description, sanitize_external_ident,
    sanitize_object_schema, truncate_hashed_tool_name,
};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

/// Max tool name length portable across Claude (128), ChatGPT (64), and Gemini (64).
pub const MAX_TOOL_NAME_LEN: usize = MAX_EXTERNAL_TOOL_NAME_LEN;
/// Cap external MCP tool descriptions so untrusted servers cannot bloat prompts.
pub const MAX_DESCRIPTION_BYTES: usize = MAX_EXTERNAL_DESCRIPTION_BYTES;

/// Namespaces and sanitizes an MCP tool name as `mcp__<server>__<tool>` matching
/// `^[a-zA-Z0-9_-]{1,64}$` so it cannot collide with built-ins and is valid across
/// Ollama, Anthropic (Claude), OpenAI (ChatGPT), and Google Gemini.
pub fn sanitize_tool_name(server: &str, remote_tool: &str) -> String {
    let clean_server = sanitize_external_ident(server, "server");
    let suffix = sanitize_external_ident(remote_tool, "tool");
    truncate_hashed_tool_name(format!("mcp__{clean_server}__{suffix}"))
}

pub fn sanitize_description(server: &str, raw: &str) -> String {
    sanitize_external_description(&format!("[MCP server: {server}]"), raw)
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
        format_json_tool_preview(
            &self.full_name,
            &format!("MCP {}/{}", self.server_name, self.remote_name),
            input,
        )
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

        // Two distinct >64-char tools sharing a long prefix must not collide after truncation.
        let a = sanitize_tool_name(
            "github",
            "get_pull_request_review_comments_by_repository_and_number",
        );
        let b = sanitize_tool_name(
            "github",
            "get_pull_request_review_comments_by_repository_and_review_id",
        );
        assert_eq!(a.len(), MAX_TOOL_NAME_LEN);
        assert_eq!(b.len(), MAX_TOOL_NAME_LEN);
        assert_ne!(a, b);

        // Non-ASCII server name must never panic during truncation.
        let utf8 = sanitize_tool_name(&"é".repeat(40), "run");
        assert!(utf8.len() <= MAX_TOOL_NAME_LEN);
        assert!(utf8.is_ascii());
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

        let mut bad = json!({ "type": "string", "properties": null });
        sanitize_object_schema(&mut bad);
        assert_eq!(bad, json!({ "type": "object", "properties": {} }));
    }
}
