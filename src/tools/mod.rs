mod bash;
mod read_file;

pub use bash::{BashTool, DEFAULT_TIMEOUT};
pub use read_file::ReadFileTool;

use anyhow::Context;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::fmt;

// Fixed cap (~5k tokens worst case); size from the model's context in Phase 4.
const READ_LIMIT: usize = 10_000;

#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

pub trait Tool: Send + Sync {
    /// The name the model calls it by. `spec().name` uses it, so it's written once.
    fn name(&self) -> &str;
    fn spec(&self) -> ToolSpec;
    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a>;
    /// What the user is asked to approve, or None to run without asking.
    /// An Err here means the input is unusable (nothing to ask about).
    fn preview(&self, input: &Value) -> anyhow::Result<Option<String>>;
}

pub type ToolFuture<'a> =
    std::pin::Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send + 'a>>;

pub struct Registry {
    tools: Vec<Box<dyn Tool>>,
}

impl Registry {
    pub fn new() -> Self {
        Registry { tools: vec![] }
    }

    /// Adds a tool. Order of registration = order in the request's `tools` array.
    ///
    /// Panics if a tool with this name is already registered. That's a bug in
    /// main's setup, not something a run can recover from: `get` would only ever
    /// find the first, while the model is still offered both.
    pub fn register(&mut self, tool: Box<dyn Tool>) {
        assert!(
            self.get(tool.name()).is_none(),
            "tool {} registered twice",
            tool.name()
        );
        self.tools.push(tool);
    }

    /// The tool whose spec has this name, or None.
    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.name() == name)
            .map(|v| v.as_ref())
    }

    /// Every tool's spec, in registration order (what ollama::build_request takes).
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    /// Tool names, for the "unknown tool" error.
    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name().into()).collect()
    }
}

// What the model sees when its arguments don't fit: the tool, its schema, what it sent.
fn bad_args(spec: &ToolSpec, got: impl fmt::Display) -> String {
    format!("{} expected {}: got {got}", spec.name, spec.parameters)
}

/// The model's raw arguments string as JSON, for `tool`.
pub fn parse_input(tool: &dyn Tool, raw: &str) -> anyhow::Result<Value> {
    serde_json::from_str(raw).with_context(|| bad_args(&tool.spec(), raw))
}

// The input as a tool's args struct.
pub fn parse_args<T: DeserializeOwned>(spec: &ToolSpec, input: &Value) -> anyhow::Result<T> {
    T::deserialize(input).with_context(|| bad_args(spec, input))
}

// Cuts `contents` to READ_LIMIT and appends the notices: what was cut, and the
// `next` line to continue from.
fn truncate(mut contents: String, total: u64, next: Option<u64>) -> String {
    if contents.len() > READ_LIMIT {
        let keep = contents.floor_char_boundary(READ_LIMIT);
        contents.truncate(keep);
        contents.push_str(&format!(
            "\n[truncated: showing the first {keep} of {total} bytes]."
        ));
    }

    if let Some(next) = next {
        contents.push_str(&format!("\n[more: call again with offset={next}]"));
    }

    contents
}

// Tests of the Tool contract across tools, and helpers the tool files' tests share.
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // What the model would see from running `tool`: Ok text as-is, Err as its message chain.
    pub(super) async fn model_sees(tool: &dyn Tool, input: Value) -> String {
        match tool.run(input).await {
            Ok(text) => text,
            Err(e) => format!("{e:#}"),
        }
    }

    pub(super) fn bash() -> BashTool {
        BashTool::new(DEFAULT_TIMEOUT)
    }

    #[test]
    fn specs_are_valid_object_schemas() {
        for spec in [ReadFileTool.spec(), bash().spec()] {
            let p = &spec.parameters;
            assert_eq!(p["type"], "object", "{}", spec.name);
            for key in p["required"].as_array().expect("required list") {
                let key = key.as_str().unwrap();
                assert!(
                    p["properties"].get(key).is_some(),
                    "{}: required `{key}` missing from properties",
                    spec.name
                );
            }
        }
    }

    #[test]
    fn only_bash_asks_and_it_shows_the_command() {
        let read = ReadFileTool.preview(&json!({ "path": "Cargo.toml" }));
        assert_eq!(read.unwrap(), None);
        let cmd = bash().preview(&json!({ "command": "ls -la" }));
        assert_eq!(cmd.unwrap().as_deref(), Some("ls -la"));
    }

    #[tokio::test]
    async fn bad_arguments_are_err() {
        let err = format!("{:#}", parse_input(&ReadFileTool, "{oops").unwrap_err());
        assert!(err.contains("read_file") && err.contains("path"), "{err}");
        for input in [json!({}), json!({ "path": 7 })] {
            let err = model_sees(&ReadFileTool, input).await;
            assert!(err.contains("read_file") && err.contains("path"), "{err}");
        }
        // bash's args are checked in preview, before the user is asked
        for input in [json!({}), json!({ "command": 7 })] {
            let err = format!("{:#}", bash().preview(&input).unwrap_err());
            assert!(err.contains("bash") && err.contains("command"), "{err}");
        }
    }

    fn both() -> Registry {
        let mut registry = Registry::new();
        registry.register(Box::new(ReadFileTool));
        registry.register(Box::new(bash()));
        registry
    }

    // Registration order is the order of the request's tools array, which
    // request-JSON tests and provider prompt caching rely on.
    #[test]
    fn registry_keeps_registration_order() {
        let registry = both();
        assert_eq!(registry.names(), ["read_file", "bash"]);
        let specs: Vec<String> = registry.specs().into_iter().map(|s| s.name).collect();
        assert_eq!(specs, ["read_file", "bash"]);
    }

    #[test]
    fn registry_finds_tools_by_name_and_not_others() {
        let registry = both();
        assert_eq!(registry.get("bash").map(|t| t.name()), Some("bash"));
        assert!(registry.get("web_search").is_none());
        assert!(registry.get("Bash").is_none(), "names are case-sensitive");
        assert!(Registry::new().get("bash").is_none());
    }

    #[test]
    #[should_panic(expected = "tool bash registered twice")]
    fn registering_a_name_twice_panics() {
        let mut registry = both();
        registry.register(Box::new(bash()));
    }
}
