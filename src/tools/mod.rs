mod bash;
mod edit_file;
mod exec;
mod file_ops;
mod glob;
mod grep;
mod read_file;
mod run;
mod write_file;

pub use bash::BashTool;
pub use edit_file::EditFileTool;
pub use exec::DEFAULT_TIMEOUT;
pub use glob::GlobTool;
pub use grep::GrepTool;
use ignore::WalkBuilder;
pub use read_file::ReadFileTool;
pub use run::RunTool;
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::borrow::Cow;
use std::fmt;
use std::path::{Path, PathBuf};
pub use write_file::WriteFileTool;

// Fixed cap (~5k tokens worst case); size from the model's context in Phase 4.
const READ_LIMIT: usize = 10_000;
const MAX_LINE_BYTES: usize = 250;
const MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;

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
    Timeout(std::time::Duration),
    #[error("denied by policy: {0}")]
    Denied(String),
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
    pub(super) fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    pub(super) fn outside_project(path: impl Into<String>, root: &Path) -> Self {
        Self::OutsideProject {
            path: path.into(),
            root: root.to_path_buf(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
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
}

pub trait Tool: Send + Sync {
    /// The name the model calls it by. `spec().name` uses it, so it's written once.
    fn name(&self) -> &str;
    fn spec(&self) -> ToolSpec;
    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a>;
    /// Concise description of the action shown when asking the user to approve.
    /// An Err here means the input is unusable (nothing to ask about).
    fn preview(&self, input: &Value) -> Result<String, ToolError>;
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

    // ponytail: the agent calls preview, then run, so input is parsed twice per
    // call. Parsing once needs preview to hand run the parsed input, a Tool change.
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
}

// T's schema, flattened for a weak model: no `$schema` or `title`, an optional
// field's `["integer", "null"]` reduced to `"integer"`, and no `format` (uint64
// and the like) on properties.
fn flat_schema<T: JsonSchema>() -> Value {
    let mut schema = serde_json::to_value(schemars::schema_for!(T)).expect("a schema is JSON");
    let obj = schema
        .as_object_mut()
        .expect("a struct's schema is an object");
    obj.remove("$schema");
    obj.remove("title");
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
    schema
}

pub type ToolFuture<'a> =
    std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>;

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
pub fn parse_input(tool: &dyn Tool, raw: &str) -> Result<Value, ToolError> {
    serde_json::from_str(raw).map_err(|source| ToolError::InvalidArgs {
        expected: bad_args(&tool.spec(), raw),
        source,
    })
}

// The input as a tool's args struct. On a mismatch the model gets the tool, its
// schema and what it sent, so it can correct itself on the next turn.
fn parse_args<T: DeserializeOwned>(spec: &ToolSpec, input: &Value) -> Result<T, ToolError> {
    T::deserialize(input).map_err(|source| ToolError::InvalidArgs {
        expected: bad_args(spec, input),
        source,
    })
}

// Cuts `contents` to READ_LIMIT and says so, with the full size in bytes.
fn truncate(mut contents: String, total: u64) -> String {
    if contents.len() > READ_LIMIT {
        let keep = contents.floor_char_boundary(READ_LIMIT);
        contents.truncate(keep);
        contents.push_str(&format!(
            "\n[truncated: showing the first {keep} of {total} bytes]."
        ));
    }

    contents
}

// Caps one line at MAX_LINE_BYTES on a UTF-8 char boundary.
fn truncate_line(line: &str) -> Cow<'_, str> {
    if line.len() > MAX_LINE_BYTES {
        let cut = line.floor_char_boundary(MAX_LINE_BYTES);
        Cow::Owned(format!("{}…", &line[..cut]))
    } else {
        Cow::Borrowed(line)
    }
}

async fn resolve_in_project(path: &str) -> Result<(PathBuf, PathBuf), ToolError> {
    // canonicalize resolves `..` and symlinks, so the prefix check can't be dodged
    let full = tokio::fs::canonicalize(path)
        .await
        .map_err(|e| ToolError::io(format!("can't open {path}"), e))?;
    let cwd = std::env::current_dir()
        .map_err(|e| ToolError::io("can't determine current directory", e))?;
    let root = tokio::fs::canonicalize(cwd)
        .await
        .map_err(|e| ToolError::io("can't resolve current directory", e))?;
    if !full.starts_with(&root) {
        return Err(ToolError::outside_project(path, &root));
    }
    Ok((full, root))
}

// Regular files under `start`, respecting `.gitignore`, skipping `.git/` and symlinks.
fn walk_files(start: &Path) -> impl Iterator<Item = PathBuf> {
    WalkBuilder::new(start)
        .hidden(false)
        .follow_links(false)
        .sort_by_file_path(Ord::cmp)
        .filter_entry(|e| e.file_name() != ".git")
        .build()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()))
        .map(ignore::DirEntry::into_path)
}

// Tests of the Tool contract across tools, and helpers the tool files' tests share.
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) struct TempTree {
        pub(super) root: PathBuf,
    }

    impl TempTree {
        pub(super) fn new(name: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let raw = std::env::temp_dir().join(format!("capy_{name}_{}_{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&raw);
            std::fs::create_dir_all(&raw).unwrap();
            // Canonicalize so /var -> /private/var on macOS matches WalkBuilder paths.
            let root = raw.canonicalize().unwrap();
            Self { root }
        }

        pub(super) fn write(&self, rel: &str, contents: impl AsRef<[u8]>) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(p, contents).unwrap();
        }

        pub(super) fn mkdir(&self, rel: &str) {
            std::fs::create_dir_all(self.root.join(rel)).unwrap();
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    // What the model would see from running `tool`: Ok text as-is, Err as its Display message.
    pub(super) async fn model_sees(tool: &dyn Tool, input: Value) -> String {
        match tool.run(input).await {
            Ok(text) => text,
            Err(e) => e.to_string(),
        }
    }

    pub(super) fn run_cmd() -> Box<dyn Tool> {
        RunTool::boxed(DEFAULT_TIMEOUT)
    }

    pub(super) fn bash() -> Box<dyn Tool> {
        BashTool::boxed(DEFAULT_TIMEOUT)
    }

    pub(super) fn read() -> Box<dyn Tool> {
        ReadFileTool::boxed()
    }

    pub(super) fn glob() -> Box<dyn Tool> {
        GlobTool::boxed()
    }

    pub(super) fn grep() -> Box<dyn Tool> {
        GrepTool::boxed()
    }

    pub(super) fn write_file() -> Box<dyn Tool> {
        WriteFileTool::boxed()
    }

    pub(super) fn edit_file() -> Box<dyn Tool> {
        EditFileTool::boxed()
    }

    #[test]
    fn specs_are_valid_object_schemas() {
        for spec in [
            read().spec(),
            run_cmd().spec(),
            bash().spec(),
            glob().spec(),
            grep().spec(),
            write_file().spec(),
            edit_file().spec(),
        ] {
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
    fn approval_preview_contract() {
        let read = read().preview(&json!({ "path": "Cargo.toml" }));
        assert_eq!(read.unwrap(), "read Cargo.toml");
        let glob = glob().preview(&json!({ "pattern": "*.rs" }));
        assert_eq!(glob.unwrap(), "glob *.rs");
        let grep = grep().preview(&json!({ "pattern": "fn main" }));
        assert_eq!(grep.unwrap(), "grep fn main");
        let run_preview = run_cmd().preview(&json!({ "program": "cargo", "args": ["test"] }));
        assert_eq!(run_preview.unwrap(), "cargo test");
        let cmd = bash().preview(&json!({ "command": "ls -la" }));
        assert_eq!(cmd.unwrap(), "ls -la");
        let write = write_file().preview(&json!({
            "path": "target/capy_preview_contract_test.txt",
            "content": "hello\n"
        }));
        assert!(!write.unwrap().is_empty());
        let edit = edit_file().preview(&json!({
            "path": "Cargo.toml",
            "old_string": "name = \"agent-capy\"",
            "new_string": "name = \"capy\""
        }));
        assert!(!edit.unwrap().is_empty());
    }

    #[tokio::test]
    async fn bad_arguments_are_err() {
        let raw_err = parse_input(&*read(), "{oops").unwrap_err();
        assert!(
            matches!(raw_err, ToolError::InvalidArgs { .. }),
            "{raw_err:?}"
        );
        let err = raw_err.to_string();
        assert!(err.contains("read_file") && err.contains("path"), "{err}");
        for input in [json!({}), json!({ "path": 7 })] {
            let err = model_sees(&*read(), input).await;
            assert!(err.contains("read_file") && err.contains("path"), "{err}");
        }
        // bash's args are checked in preview, before the user is asked
        for input in [json!({}), json!({ "command": 7 })] {
            let err = bash().preview(&input).unwrap_err();
            assert!(matches!(err, ToolError::InvalidArgs { .. }), "{err:?}");
            let msg = err.to_string();
            assert!(msg.contains("bash") && msg.contains("command"), "{msg}");
        }
    }

    fn registry_with_tools() -> Registry {
        let mut registry = Registry::new();
        registry.register(read());
        registry.register(run_cmd());
        registry.register(bash());
        registry.register(glob());
        registry.register(grep());
        registry.register(write_file());
        registry.register(edit_file());
        registry
    }

    // Registration order is the order of the request's tools array, which
    // request-JSON tests and provider prompt caching rely on.
    #[test]
    fn registry_keeps_registration_order() {
        let registry = registry_with_tools();
        let expected = [
            "read_file",
            "run",
            "bash",
            "glob",
            "grep",
            "write_file",
            "edit_file",
        ];
        assert_eq!(registry.names(), expected);
        let specs: Vec<String> = registry.specs().into_iter().map(|s| s.name).collect();
        assert_eq!(specs, expected);
    }

    #[test]
    fn registry_finds_tools_by_name_and_not_others() {
        let registry = registry_with_tools();
        assert_eq!(registry.get("bash").map(|t| t.name()), Some("bash"));
        assert!(registry.get("web_search").is_none());
        assert!(registry.get("Bash").is_none(), "names are case-sensitive");
        assert!(Registry::new().get("bash").is_none());
    }

    #[test]
    #[should_panic(expected = "tool bash registered twice")]
    fn registering_a_name_twice_panics() {
        let mut registry = registry_with_tools();
        registry.register(bash());
    }

    #[tokio::test]
    async fn resolve_in_project_accepts_dot_subdirs_and_normalized_paths() {
        let (dot, root) = resolve_in_project(".").await.unwrap();
        assert_eq!(dot, root);

        let (tools_dir, root) = resolve_in_project("src/tools").await.unwrap();
        assert_eq!(
            tools_dir.strip_prefix(&root).unwrap(),
            std::path::Path::new("src/tools")
        );

        let (cargo, root) = resolve_in_project("src/../Cargo.toml").await.unwrap();
        assert_eq!(cargo, root.join("Cargo.toml"));
    }

    #[tokio::test]
    async fn resolve_in_project_refuses_outside_and_missing_paths() {
        for outside in ["..", "/etc", "src/../../"] {
            let err = resolve_in_project(outside).await.unwrap_err();
            assert!(
                matches!(err, ToolError::OutsideProject { .. }),
                "{outside}: {err:?}"
            );
            assert!(
                err.to_string().contains("outside the project"),
                "{outside}: {err}"
            );
        }

        let err = resolve_in_project("no_such_path_xyz").await.unwrap_err();
        assert!(matches!(err, ToolError::Io { .. }), "{err:?}");
        assert!(err.to_string().contains("no_such_path_xyz"), "{err}");

        #[cfg(unix)]
        {
            let link = format!("target/capy_resolve_link_{}", std::process::id());
            std::os::unix::fs::symlink("/etc", &link).unwrap();
            let res = resolve_in_project(&link).await;
            std::fs::remove_file(&link).ok();
            let err = res.unwrap_err();
            assert!(matches!(err, ToolError::OutsideProject { .. }), "{err:?}");
            assert!(err.to_string().contains("outside the project"), "{err}");
        }
    }
}
