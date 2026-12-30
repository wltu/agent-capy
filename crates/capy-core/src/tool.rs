use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::fmt;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

/// Shared tool default & output-limit constants referenced by config, prompts,
/// built-in tools, and external tool adapters (such as MCP).
pub mod limits {
    use std::time::Duration;

    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
    pub const READ_LIMIT: usize = 10_000;
    pub const MAX_LINE_BYTES: usize = 250;
    pub const MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;
    pub const GLOB_MAX_RESULTS: usize = 200;
    pub const GREP_MAX_MATCHES: usize = 50;
    pub const GREP_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
}

#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("{expected}: {source}")]
    InvalidArgs {
        expected: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("{path} is outside the project; only paths under {} can be accessed", root.display())]
    OutsideProject { path: String, root: PathBuf },
    #[error("{0}")]
    NotFound(String),
    #[error("{0} is not UTF-8 text")]
    NotUtf8(String),
    #[error("{0} is a binary file")]
    BinaryFile(String),
    #[error("{path} is {size} bytes, over {limit_mb} MB limit{hint}")]
    TooLarge {
        path: String,
        size: u64,
        limit_mb: u64,
        hint: &'static str,
    },
    #[error("{0}")]
    EditFailed(String),
    #[error(
        "command timed out and was killed after {0:?}. It may have partly run \
         (check for changes it made); its output is not shown. Try a faster command, \
         limit its work (e.g. one test, `head`), or run it in the background."
    )]
    Timeout(Duration),
    #[error("denied by policy: {0}")]
    Denied(String),
    #[error("{0}")]
    Execution(String),
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    TaskFailed(#[from] tokio::task::JoinError),
}

impl ToolError {
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    pub fn outside_project(path: impl Into<String>, root: &Path) -> Self {
        Self::OutsideProject {
            path: path.into(),
            root: root.to_path_buf(),
        }
    }
}

/// Classifies whether a tool's effects can be undone by restoring workspace files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideEffect {
    /// Strictly read-only (safe to run concurrently and requires no checkpoint).
    ReadOnly,
    /// Modifies only files inside the workspace (reversible via checkpoint restore).
    WorkspaceFiles,
    /// May have external or irreversible side effects (`bash`, `run`, MCP, etc.).
    External,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Wraps a TypedTool as a `dyn Tool`: derives its schema from `T::Input` and
/// parses the model's input into it, so the tool itself only sees typed input.
pub struct Typed<T> {
    inner: T,
    spec: ToolSpec,
}

impl<T: TypedTool> Typed<T> {
    pub fn new(name: impl Into<String>, description: impl Into<String>, inner: T) -> Self {
        Self {
            inner,
            spec: ToolSpec {
                name: name.into(),
                description: description.into(),
                parameters: flat_schema::<T::Input>(),
            },
        }
    }
}

/// What a tool author writes: the input struct (its doc comments become the
/// schema's descriptions) and what to do with it. Wrap it in Typed to register it.
pub trait TypedTool {
    type Input: DeserializeOwned + JsonSchema;
    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a>;
    fn preview(&self, input: &Self::Input) -> Result<String, ToolError>;
    /// Whether this tool is strictly read-only and safe to run concurrently
    /// alongside other read-only calls in the same assistant turn.
    fn is_read_only(&self) -> bool {
        false
    }
    /// Side-effect classification used by checkpoints and `/undo` warnings.
    /// Non-read-only tools default to `SideEffect::External` unless they
    /// explicitly declare `SideEffect::WorkspaceFiles`.
    fn side_effect(&self) -> SideEffect {
        if self.is_read_only() {
            SideEffect::ReadOnly
        } else {
            SideEffect::External
        }
    }
}

pub trait Tool: Send + Sync {
    /// The name the model calls it by. `spec().name` uses it, so it's written once.
    fn name(&self) -> &str;
    fn spec(&self) -> ToolSpec;
    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a>;
    /// Concise description of the action shown when asking the user to approve.
    /// An Err here means the input is unusable (nothing to ask about).
    fn preview(&self, input: &Value) -> Result<String, ToolError>;
    /// Whether this tool is strictly read-only and safe to execute in parallel.
    fn is_read_only(&self) -> bool {
        false
    }
    /// Side-effect classification used by checkpoints and `/undo` warnings.
    fn side_effect(&self) -> SideEffect {
        if self.is_read_only() {
            SideEffect::ReadOnly
        } else {
            SideEffect::External
        }
    }
}

impl<T> Tool for Typed<T>
where
    T: TypedTool + Send + Sync,
{
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let input: T::Input = parse_args(&self.spec, &input)?;
            self.inner.run(input).await
        })
    }

    fn preview(&self, input: &Value) -> Result<String, ToolError> {
        let input: T::Input = parse_args(&self.spec, input)?;
        self.inner.preview(&input)
    }

    fn is_read_only(&self) -> bool {
        self.inner.is_read_only()
    }

    fn side_effect(&self) -> SideEffect {
        self.inner.side_effect()
    }
}

// T's schema, flattened for a weak model: no `$schema` or `title`, an optional
// field's `["integer", "null"]` reduced to `"integer"`, and no `format` (uint64
// and the like) on properties.
pub fn flat_schema<T: JsonSchema>() -> Value {
    let generator = schemars::generate::SchemaSettings::draft2020_12()
        .with(|s| s.inline_subschemas = true)
        .into_generator();
    let mut schema =
        serde_json::to_value(generator.into_root_schema_for::<T>()).expect("a schema is JSON");
    sanitize_object_schema(&mut schema);
    schema
}

/// Normalizes a JSON schema object (built-in or external MCP) into a flat
/// object schema accepted by local and cloud providers.
pub fn sanitize_object_schema(schema: &mut Value) {
    if !schema.is_object() {
        *schema = serde_json::json!({ "type": "object", "properties": {} });
        return;
    }
    let obj = schema.as_object_mut().expect("checked is_object");
    obj.remove("$schema");
    obj.remove("title");
    if obj.get("type").and_then(Value::as_str) != Some("object") {
        obj.insert("type".into(), Value::String("object".into()));
    }
    if !obj.get("properties").is_some_and(Value::is_object) {
        obj.insert("properties".into(), Value::Object(serde_json::Map::new()));
    }
    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        for prop in props.values_mut().filter_map(Value::as_object_mut) {
            prop.remove("format");
            if let Some(Value::Array(types)) = prop.get("type")
                && let Some(t) = types.iter().find(|t| *t != "null").cloned()
            {
                prop.insert("type".into(), t);
            }
        }
    }
}

pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>;

pub type PostEditFuture<'a> = Pin<Box<dyn Future<Output = Option<String>> + Send + 'a>>;

/// Optional post-edit hook invoked after `write_file` or `edit_file` atomically writes a file.
///
/// Implementations (such as `capy-codeintel`) synchronously refresh the syntax index and may
/// return concise diagnostics (e.g. from an active LSP server) appended to the tool result.
pub trait PostEditHook: Send + Sync {
    fn on_file_written<'a>(
        &'a self,
        abs_path: PathBuf,
        rel_display: String,
        content: String,
    ) -> PostEditFuture<'a>;
}

#[derive(Default)]
pub struct Registry {
    tools: Vec<Box<dyn Tool>>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tool. Order of registration = order in the request's `tools` array.
    ///
    /// Panics if a tool with this name is already registered.
    pub fn register(&mut self, tool: Box<dyn Tool>) {
        assert!(
            self.get(tool.name()).is_none(),
            "tool {} registered twice",
            tool.name()
        );
        self.tools.push(tool);
    }

    /// Replaces an existing tool with the same name in place, or appends it if absent.
    pub fn replace(&mut self, tool: Box<dyn Tool>) {
        if let Some(slot) = self.tools.iter_mut().find(|t| t.name() == tool.name()) {
            *slot = tool;
        } else {
            self.tools.push(tool);
        }
    }

    /// Removes a tool by name if registered.
    pub fn remove(&mut self, name: &str) {
        self.tools.retain(|t| t.name() != name);
    }

    /// The tool whose spec has this name, or None.
    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.name() == name)
            .map(|v| v.as_ref())
    }

    /// Every tool's spec, in registration order.
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    /// Specs for tools not statically denied by `policy`, in registration order.
    pub fn specs_for_policy(&self, policy: &crate::policy::Policy) -> Vec<ToolSpec> {
        self.tools
            .iter()
            .filter(|t| !policy.is_tool_statically_denied(t.as_ref()))
            .map(|t| t.spec())
            .collect()
    }

    /// Tool names, for the "unknown tool" error.
    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name().into()).collect()
    }
}

fn bad_args(spec: &ToolSpec, got: impl fmt::Display) -> String {
    format!("{} expected {}: got {got}", spec.name, spec.parameters)
}

/// The model's raw arguments string as JSON, for `tool`.
pub fn parse_input(tool: &dyn Tool, raw: &str) -> Result<Value, ToolError> {
    serde_json::from_str(raw).map_err(|source| ToolError::InvalidArgs {
        expected: bad_args(&tool.spec(), raw),
        source,
    })
}

fn parse_args<T: DeserializeOwned>(spec: &ToolSpec, input: &Value) -> Result<T, ToolError> {
    T::deserialize(input).map_err(|source| ToolError::InvalidArgs {
        expected: bad_args(spec, input),
        source,
    })
}

/// Cuts `contents` to `limits::READ_LIMIT` on a UTF-8 char boundary and appends a truncation note.
pub fn truncate(mut contents: String, total: u64) -> String {
    if contents.len() > limits::READ_LIMIT {
        let keep = contents.floor_char_boundary(limits::READ_LIMIT);
        contents.truncate(keep);
        contents.push_str(&format!(
            "\n[truncated: showing the first {keep} of {total} bytes]."
        ));
    }
    contents
}

/// Caps one line at `limits::MAX_LINE_BYTES` on a UTF-8 char boundary.
pub fn truncate_line(line: &str) -> Cow<'_, str> {
    if line.len() > limits::MAX_LINE_BYTES {
        let cut = line.floor_char_boundary(limits::MAX_LINE_BYTES);
        Cow::Owned(format!("{}…", &line[..cut]))
    } else {
        Cow::Borrowed(line)
    }
}
