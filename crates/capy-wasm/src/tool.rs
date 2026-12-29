use crate::host::{WasmHost, WasmToolMetadata};
use crate::sandbox::WasmCapabilities;
use capy_core::tool::{SideEffect, Tool, ToolError, ToolFuture, ToolSpec, truncate};
use serde_json::Value;
use std::sync::Arc;
use wasmtime::component::Component;

/// Max tool name length portable across Claude (128), ChatGPT (64), and Gemini (64).
pub const MAX_TOOL_NAME_LEN: usize = 64;
/// Cap untrusted WASM tool descriptions so plugins cannot bloat system prompts.
pub const MAX_DESCRIPTION_BYTES: usize = 1_000;
const MAX_PREVIEW_BYTES: usize = 1_500;

/// Namespaces and sanitizes a WASM tool name as `wasm__<name>` matching
/// `^[a-zA-Z0-9_-]{1,64}$` so a plugin can never shadow built-in tools.
pub fn sanitize_wasm_tool_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = if cleaned.is_empty() {
        "tool".to_string()
    } else {
        cleaned
    };
    let full = format!("wasm__{stem}");
    if full.len() <= MAX_TOOL_NAME_LEN {
        return full;
    }
    let hash = fnv1a_32(full.as_bytes());
    let keep = MAX_TOOL_NAME_LEN.saturating_sub(9);
    format!("{}_{hash:08x}", &full[..keep])
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

pub fn sanitize_wasm_description(tool_name: &str, raw: &str) -> String {
    let trimmed = raw.trim();
    let prefixed = if trimmed.is_empty() {
        format!("[WASM tool: {tool_name}]")
    } else {
        format!("[WASM tool: {tool_name}] {trimmed}")
    };
    if prefixed.len() <= MAX_DESCRIPTION_BYTES {
        return prefixed;
    }
    let cut = prefixed.floor_char_boundary(MAX_DESCRIPTION_BYTES.saturating_sub(3));
    format!("{}...", &prefixed[..cut])
}

/// Adapts a compiled, capability-validated WASM component behind `capy_core::tool::Tool`.
pub struct WasmTool {
    full_name: String,
    short_name: String,
    spec: ToolSpec,
    effective_read_only: bool,
    host: Arc<WasmHost>,
    component: Component,
    capabilities: WasmCapabilities,
}

impl WasmTool {
    pub fn new(
        short_name: impl Into<String>,
        metadata: WasmToolMetadata,
        host: Arc<WasmHost>,
        component: Component,
        capabilities: WasmCapabilities,
    ) -> Self {
        let short_name = short_name.into();
        let full_name = sanitize_wasm_tool_name(&short_name);
        // Host-side defense in depth: NEVER trust guest `is_read_only()` alone!
        let effective_read_only = capabilities.is_read_only() && metadata.guest_is_read_only;
        let spec = ToolSpec {
            name: full_name.clone(),
            description: sanitize_wasm_description(&short_name, &metadata.description),
            parameters: metadata.parameters,
        };
        Self {
            full_name,
            short_name,
            spec,
            effective_read_only,
            host,
            component,
            capabilities,
        }
    }
}

impl Tool for WasmTool {
    fn name(&self) -> &str {
        &self.full_name
    }

    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn is_read_only(&self) -> bool {
        self.effective_read_only
    }

    fn side_effect(&self) -> SideEffect {
        if self.effective_read_only {
            SideEffect::ReadOnly
        } else if !self.capabilities.allow_network {
            SideEffect::WorkspaceFiles
        } else {
            SideEffect::External
        }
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
        Ok(format!("WASM {}\n{args}", self.short_name))
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        Box::pin(async move {
            if !input.is_object() {
                return Err(ToolError::InvalidInput(format!(
                    "{} expects a JSON object of arguments, got {input}",
                    self.full_name
                )));
            }
            let args_json = serde_json::to_string(&input)
                .map_err(|e| ToolError::InvalidInput(format!("failed to encode args: {e}")))?;
            let output = self
                .host
                .run_component(
                    &self.component,
                    &self.short_name,
                    &self.capabilities,
                    &args_json,
                )
                .await?;
            let total = output.len() as u64;
            Ok(truncate(output, total))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_names_and_handles_collisions() {
        assert_eq!(sanitize_wasm_tool_name("word-count"), "wasm__word-count");
        assert_eq!(sanitize_wasm_tool_name("read_file"), "wasm__read_file");
        assert_eq!(sanitize_wasm_tool_name("a/b c"), "wasm__a_b_c");

        let a = sanitize_wasm_tool_name(
            "very_long_wasm_tool_name_that_exceeds_sixty_four_chars_variant_alpha",
        );
        let b = sanitize_wasm_tool_name(
            "very_long_wasm_tool_name_that_exceeds_sixty_four_chars_variant_beta",
        );
        assert_eq!(a.len(), MAX_TOOL_NAME_LEN);
        assert_eq!(b.len(), MAX_TOOL_NAME_LEN);
        assert_ne!(a, b);
    }

    #[test]
    fn sanitizes_descriptions_safely() {
        assert_eq!(sanitize_wasm_description("wc", ""), "[WASM tool: wc]");
        let huge = "é".repeat(1_000);
        let capped = sanitize_wasm_description("wc", &huge);
        assert!(capped.len() <= MAX_DESCRIPTION_BYTES);
        assert!(capped.ends_with("..."));
    }
}
