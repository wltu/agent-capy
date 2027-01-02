use super::bg_jobs::resolve_command_timeout;
use super::exec::exec_command_sandboxed;
use super::{Tool, ToolError, ToolFuture, Typed, TypedTool};
use capy_core::sandbox::SandboxRuntime;
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

pub struct RunTool {
    timeout: Duration,
    cwd: Option<PathBuf>,
    sandbox: Option<Arc<SandboxRuntime>>,
    extra_env: Vec<(String, String)>,
}

impl RunTool {
    pub fn boxed(timeout: Duration) -> Box<dyn Tool> {
        Self::boxed_with_description(
            timeout,
            capy_core::prompts::render_default_tool("run", timeout.as_secs()),
        )
    }

    pub fn boxed_with_description(
        timeout: Duration,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "run",
            description,
            RunTool {
                timeout,
                cwd: None,
                sandbox: None,
                extra_env: Vec::new(),
            },
        ))
    }

    pub fn boxed_in_dir(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "run",
            description,
            RunTool {
                timeout,
                cwd: Some(cwd),
                sandbox: None,
                extra_env: Vec::new(),
            },
        ))
    }

    pub fn boxed_in_dir_sandboxed(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
        sandbox: Arc<SandboxRuntime>,
    ) -> Box<dyn Tool> {
        Self::boxed_in_dir_sandboxed_with_env(cwd, timeout, description, sandbox, Vec::new())
    }

    pub fn boxed_in_dir_sandboxed_with_env(
        cwd: PathBuf,
        timeout: Duration,
        description: impl Into<String>,
        sandbox: Arc<SandboxRuntime>,
        extra_env: Vec<(String, String)>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "run",
            description,
            RunTool {
                timeout,
                cwd: Some(cwd),
                sandbox: Some(sandbox),
                extra_env,
            },
        ))
    }
}

impl TypedTool for RunTool {
    type Input = RunArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            let timeout = resolve_command_timeout(self.timeout, input.timeout_secs)?;
            exec_command_sandboxed(
                self.cwd.as_deref(),
                &input.program,
                &input.args,
                &self.extra_env,
                timeout,
                self.sandbox.as_deref(),
                true,
            )
            .await
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        if input.program.trim().is_empty() {
            return Err(ToolError::InvalidInput(
                "run needs a non-empty program".into(),
            ));
        }
        Ok(format_preview(&input.program, &input.args))
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct RunArgs {
    /// Executable name or path (e.g. "cargo", "git")
    program: String,
    /// Arguments passed directly to the program with no shell
    #[serde(default)]
    args: Vec<String>,
    /// Optional per-command timeout in seconds (default: tool timeout; max 600)
    #[schemars(range(min = 1, max = 600))]
    timeout_secs: Option<u64>,
}

fn format_preview(program: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_arg(program));
    for arg in args {
        parts.push(quote_arg(arg));
    }
    parts.join(" ")
}

fn quote_arg(arg: &str) -> String {
    if !arg.is_empty()
        && arg.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b':' | b'=' | b'+')
        })
    {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DEFAULT_TIMEOUT;
    use crate::tests::model_sees;
    use serde_json::json;

    fn run_tool() -> Box<dyn Tool> {
        RunTool::boxed(DEFAULT_TIMEOUT)
    }

    #[test]
    fn the_model_sees_a_flat_schema_from_the_args_struct() {
        let schema = run_tool().spec().parameters;
        assert_eq!(schema["type"], "object", "{schema}");
        assert!(schema.get("$schema").is_none(), "{schema}");
        assert!(schema.get("title").is_none(), "{schema}");
        assert_eq!(schema["required"], json!(["program"]), "{schema}");
        assert_eq!(schema["properties"]["program"]["type"], "string");
        assert_eq!(schema["properties"]["args"]["type"], "array");
        assert_eq!(schema["properties"]["args"]["items"]["type"], "string");
        assert!(schema["properties"]["args"].get("format").is_none());
    }

    #[test]
    fn omitting_args_deserializes_as_empty_vec() {
        let args: RunArgs = serde_json::from_value(json!({ "program": "pwd" })).unwrap();
        assert_eq!(args.program, "pwd");
        assert!(args.args.is_empty());
    }

    #[test]
    fn blank_program_is_err_in_preview() {
        for program in ["", "   ", "\n\t"] {
            let err = run_tool()
                .preview(&json!({ "program": program }))
                .unwrap_err();
            assert!(matches!(err, ToolError::InvalidInput(_)), "{err:?}");
        }
    }

    #[test]
    fn preview_quotes_spaces_empty_and_metacharacters() {
        let preview = run_tool()
            .preview(&json!({
                "program": "echo",
                "args": ["hello", "hello; rm -rf /", "", "it's ok", "a b"]
            }))
            .unwrap();
        assert_eq!(
            preview,
            "echo hello 'hello; rm -rf /' '' 'it'\\''s ok' 'a b'"
        );
    }

    #[tokio::test]
    async fn runs_program_reports_exit_stderr_and_timeout() {
        let ok = model_sees(&*run_tool(), json!({ "program": "echo", "args": ["hi"] })).await;
        assert!(ok.contains("exit status: 0"), "{ok}");
        assert!(ok.contains("hi"), "{ok}");

        let fail = model_sees(
            &*run_tool(),
            json!({ "program": "sh", "args": ["-c", "echo oops >&2; exit 3"] }),
        )
        .await;
        assert!(fail.contains("exit status: 3"), "{fail}");
        assert!(fail.contains("oops"), "{fail}");

        let slow = RunTool::boxed(Duration::from_millis(200));
        let err = slow
            .run(json!({ "program": "sleep", "args": ["5"] }))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
    }

    #[tokio::test]
    async fn metacharacters_and_expansions_are_passed_literally() {
        let marker = format!("target/capy_run_meta_{}", std::process::id());
        std::fs::remove_file(&marker).ok();
        let payload = format!("safe; touch {marker} && echo pwned | cat");

        let out = run_tool()
            .run(json!({
                "program": "echo",
                "args": [payload, "$(whoami)", "$HOME", "`id`"]
            }))
            .await
            .unwrap();

        assert!(out.contains("exit status: 0"), "{out}");
        assert!(out.contains(&payload), "{out}");
        assert!(out.contains("$(whoami)"), "{out}");
        assert!(out.contains("$HOME"), "{out}");
        assert!(out.contains("`id`"), "{out}");
        assert!(
            !std::path::Path::new(&marker).exists(),
            "shell metacharacters must never execute"
        );
        std::fs::remove_file(&marker).ok();
    }

    #[tokio::test]
    async fn nonexistent_program_names_it_and_hints_on_whitespace() {
        let err = run_tool()
            .run(json!({ "program": "capy_no_such_bin_xyz" }))
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("capy_no_such_bin_xyz"), "{msg}");

        let ws_err = run_tool()
            .run(json!({ "program": "cargo test" }))
            .await
            .unwrap_err();
        let ws_msg = ws_err.to_string();
        assert!(
            ws_msg.contains("cargo test") && ws_msg.contains("\"args\""),
            "{ws_msg}"
        );
    }

    #[tokio::test]
    async fn boxed_in_dir_runs_command_inside_target_directory() {
        let tree = crate::tests::TempTree::new("run_boxed_in_dir");
        let tool = RunTool::boxed_in_dir(tree.root.clone(), DEFAULT_TIMEOUT, "run");
        let out = tool.run(json!({ "program": "pwd" })).await.unwrap();
        let expected = tree.root.to_string_lossy();
        assert!(
            out.contains(expected.as_ref()),
            "expected pwd in {expected}, got: {out}"
        );
    }
}
